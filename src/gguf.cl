// SPDX-License-Identifier: Apache-2.0
// GGUF v3 reader. Only the header, key/value pairs and tensor table are read; tensor data stays on disk.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;

#[derive(Clone, Debug)]
pub enum MetaValue {
    Int(i64),
    U64(u64),
    Float(f64),
    Bool(bool),
    Str(String),
    Ints(Vec<i64>),
    U64s(Vec<u64>),
    Floats(Vec<f64>),
    Bools(Vec<bool>),
    Strs(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub file_idx: i64,
    /// Absolute byte offset in file `file_idx`.
    pub offset: u64,
    /// Dimensions, fastest first (ne0, ne1, ...).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub byte_size: u64,
}

pub struct TensorCatalog {
    pub paths: Vec<String>,
    pub file_sizes: Vec<u64>,
    pub tensors: HashMap<String, TensorInfo>,
    /// Tensor names in file order.
    pub order: Vec<String>,
    pub meta: HashMap<String, MetaValue>,
}

/// (elements per block, bytes per block) for a ggml type id.
pub fn type_layout(t: u32) -> Option<(u64, u64)> {
    let l: (u64, u64) = match t {
        0 => (1, 4),
        1 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 58),
        20 => (32, 18),
        21 => (256, 114),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        26 => (1, 4),
        27 => (1, 8),
        28 => (1, 8),
        29 => (256, 56),
        30 => (1, 2),
        _ => return None,
    };
    Some(l)
}

struct Reader {
    file: File,
    path: String,
    buf: Vec<u8>,
    pos: usize,
    size: u64,
}

impl Reader {
    fn need(&mut self, n: u64) -> Result<(), String> {
        if n > self.size {
            return Err(format!("{}: truncated or corrupt GGUF header", self.path));
        }
        while (self.buf.len() - self.pos) < n as usize {
            let mut chunk = vec![0u8; 1 << 20];
            let got = match self.file.read(&mut chunk) {
                Ok(g) => g,
                Err(e) => return Err(format!("{}: read failed: {}", self.path, e)),
            };
            if got == 0 {
                return Err(format!("{}: truncated GGUF header", self.path));
            }
            self.buf.extend_from_slice(&chunk[..got]);
        }
        Ok(())
    }

    fn int(&mut self, n: u64) -> Result<u64, String> {
        self.need(n)?;
        let mut v: u64 = 0;
        for i in 0..n as usize {
            v |= (self.buf[self.pos + i] as u64) << (8 * i as u32);
        }
        self.pos += n as usize;
        Ok(v)
    }

    fn text(&mut self) -> Result<String, String> {
        let n = self.int(8)?;
        self.need(n)?;
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + n as usize]).to_string();
        self.pos += n as usize;
        Ok(s)
    }

    /// Count of elements that must still fit in the file (each takes at least `min` bytes).
    fn count(&mut self, min: u64) -> Result<u64, String> {
        let n = self.int(8)?;
        if n > self.size / min {
            return Err(format!("{}: impossible element count {}", self.path, n));
        }
        Ok(n)
    }

    fn signed(&mut self, t: u64) -> Result<i64, String> {
        Ok(match t {
            0 => self.int(1)? as i64,
            1 => {
                let v = self.int(1)? as i64;
                if v > 127 { v - 256 } else { v }
            }
            2 => self.int(2)? as i64,
            3 => {
                let v = self.int(2)? as i64;
                if v > 32767 { v - 65536 } else { v }
            }
            4 => self.int(4)? as i64,
            5 => {
                let v = self.int(4)? as i64;
                if v > 2147483647 { v - 4294967296 } else { v }
            }
            11 => {
                let v = self.int(8)?;
                if v > i64::MAX as u64 {
                    -((u64::MAX - v) as i64) - 1
                } else {
                    v as i64
                }
            }
            _ => return Err(format!("{}: unknown GGUF value type {}", self.path, t)),
        })
    }

    fn float(&mut self, t: u64) -> Result<f64, String> {
        if t == 6 {
            Ok(f32::from_bits(self.int(4)? as u32) as f64)
        } else {
            Ok(f64::from_bits(self.int(8)?))
        }
    }

    fn value(&mut self, t: u64) -> Result<MetaValue, String> {
        Ok(match t {
            6 | 12 => MetaValue::Float(self.float(t)?),
            7 => MetaValue::Bool(self.int(1)? != 0),
            8 => MetaValue::Str(self.text()?),
            10 => MetaValue::U64(self.int(8)?),
            9 => {
                let et = self.int(4)?;
                let n = self.count(1)?;
                match et {
                    6 | 12 => {
                        let mut v: Vec<f64> = Vec::new();
                        for _ in 0..n {
                            v.push(self.float(et)?);
                        }
                        MetaValue::Floats(v)
                    }
                    7 => {
                        let mut v: Vec<bool> = Vec::new();
                        for _ in 0..n {
                            v.push(self.int(1)? != 0);
                        }
                        MetaValue::Bools(v)
                    }
                    8 => {
                        let mut v: Vec<String> = Vec::new();
                        for _ in 0..n {
                            v.push(self.text()?);
                        }
                        MetaValue::Strs(v)
                    }
                    10 => {
                        let mut v: Vec<u64> = Vec::new();
                        for _ in 0..n {
                            v.push(self.int(8)?);
                        }
                        MetaValue::U64s(v)
                    }
                    _ => {
                        let mut v: Vec<i64> = Vec::new();
                        for _ in 0..n {
                            v.push(self.signed(et)?);
                        }
                        MetaValue::Ints(v)
                    }
                }
            }
            _ => MetaValue::Int(self.signed(t)?),
        })
    }
}

fn read_one(cat: &mut TensorCatalog, path: &str, idx: i64) -> Result<(), String> {
    let size = match std::fs::metadata(path) {
        Ok(m) => m.len() as u64,
        Err(e) => return Err(format!("{}: {}", path, e)),
    };
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => return Err(format!("{}: {}", path, e)),
    };
    let mut r = Reader { file: file, path: path.to_string(), buf: Vec::new(), pos: 0, size: size };
    if r.int(4)? != 0x46554747 {
        return Err(format!("{}: not a GGUF file", path));
    }
    let version = r.int(4)?;
    if version != 3 {
        return Err(format!("{}: GGUF version {} is not supported (need 3)", path, version));
    }
    let n_tensors = r.count(24)?;
    let n_kv = r.count(13)?;
    for _ in 0..n_kv {
        let key = r.text()?;
        let t = r.int(4)?;
        let v = r.value(t)?;
        // The first split carries the model's metadata; later splits only add what is missing.
        if !cat.meta.contains_key(&key) {
            cat.meta.insert(key, v);
        }
    }
    let mut infos: Vec<TensorInfo> = Vec::new();
    for _ in 0..n_tensors {
        let name = r.text()?;
        let nd = r.int(4)?;
        if nd > 4 {
            return Err(format!("{}: tensor {} has {} dimensions", path, name, nd));
        }
        let mut dims: Vec<u64> = Vec::new();
        let mut elements: u64 = 1;
        for _ in 0..nd {
            let d = r.int(8)?;
            if d == 0 || d > (1u64 << 40) / elements {
                return Err(format!("{}: tensor {} has an impossible shape", path, name));
            }
            elements *= d;
            dims.push(d);
        }
        let ty = r.int(4)? as u32;
        let offset = r.int(8)?;
        let (block, bytes) = match type_layout(ty) {
            Some(l) => l,
            None => return Err(format!("{}: tensor {} has unsupported ggml type {}", path, name, ty)),
        };
        let byte_size = elements / block * bytes;
        infos.push(TensorInfo { name: name, file_idx: idx, offset: offset, dims: dims, ggml_type: ty, byte_size: byte_size });
    }
    let align: u64 = match cat.meta.get("general.alignment") {
        Some(MetaValue::Int(a)) if *a > 0 => *a as u64,
        _ => 32,
    };
    let consumed = r.pos as u64;
    let data_start = (consumed + align - 1) / align * align;
    for info in infos {
        let mut t = info.clone();
        if t.offset > size || t.byte_size > size || data_start + t.offset + t.byte_size > size {
            return Err(format!("{}: tensor {} runs past the end of the file", path, t.name));
        }
        t.offset += data_start;
        if cat.tensors.contains_key(&t.name) {
            return Err(format!("{}: tensor {} appears twice", path, t.name));
        }
        cat.order.push(t.name.clone());
        cat.tensors.insert(t.name.clone(), t);
    }
    cat.paths.push(path.to_string());
    cat.file_sizes.push(size);
    Ok(())
}

/// Splits `x-00001-of-00002.gguf` into ("x", 2).
fn split_name(path: &str) -> Option<(String, i64)> {
    let stem = path.strip_suffix(".gguf")?;
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (prefix, no) = rest.rsplit_once('-')?;
    if count.len() != 5 || no.len() != 5 {
        return None;
    }
    let n = count.parse::<i64>().ok()?;
    Some((prefix.to_string(), n))
}

/// Opens a model. Any part of a split model finds the others.
pub fn load(path: &str) -> Result<TensorCatalog, String> {
    let mut cat = TensorCatalog {
        paths: Vec::new(),
        file_sizes: Vec::new(),
        tensors: HashMap::new(),
        order: Vec::new(),
        meta: HashMap::new(),
    };
    match split_name(path) {
        Some((prefix, n)) => {
            for i in 0..n {
                let p = format!("{}-{:05}-of-{:05}.gguf", prefix, i + 1, n);
                read_one(&mut cat, &p, i)?;
            }
        }
        None => read_one(&mut cat, path, 0)?,
    }
    let declared = cat.get_int("split.count", 0);
    if declared > 1 && declared != cat.paths.len() as i64 {
        return Err(format!(
            "{}: split.count is {} but {} file(s) were loaded; keep the -NNNNN-of-NNNNN.gguf names",
            path,
            declared,
            cat.paths.len()
        ));
    }
    let total = cat.get_int("split.tensors.count", 0);
    if total > 0 && total != cat.order.len() as i64 {
        return Err(format!("{}: expected {} tensors, found {}", path, total, cat.order.len()));
    }
    Ok(cat)
}

impl TensorCatalog {
    pub fn tensor(&self, name: &str) -> Result<TensorInfo, String> {
        match self.tensors.get(name) {
            Some(t) => Ok(t.clone()),
            None => Err(format!("model has no tensor '{}'", name)),
        }
    }

    pub fn get_int(&self, key: &str, default: i64) -> i64 {
        match self.meta.get(key) {
            Some(MetaValue::Int(v)) => *v,
            Some(MetaValue::U64(v)) => *v as i64,
            Some(MetaValue::Bool(v)) => *v as i64,
            _ => default,
        }
    }

    pub fn get_float(&self, key: &str, default: f64) -> f64 {
        match self.meta.get(key) {
            Some(MetaValue::Float(v)) => *v,
            Some(MetaValue::Int(v)) => *v as f64,
            _ => default,
        }
    }

    pub fn get_str(&self, key: &str) -> String {
        match self.meta.get(key) {
            Some(MetaValue::Str(v)) => v.clone(),
            _ => String::new(),
        }
    }

    /// Integer array (any width that fits i64); empty when absent.
    pub fn get_ints(&self, key: &str) -> Vec<i64> {
        match self.meta.get(key) {
            Some(MetaValue::Ints(v)) => v.clone(),
            Some(MetaValue::U64s(v)) => v.iter().map(|x| *x as i64).collect::<Vec<i64>>(),
            Some(MetaValue::Bools(v)) => v.iter().map(|x| *x as i64).collect::<Vec<i64>>(),
            _ => Vec::new(),
        }
    }

    /// Unsigned 64-bit array, e.g. the PLE layer multipliers and head tables.
    pub fn get_u64s(&self, key: &str) -> Vec<u64> {
        match self.meta.get(key) {
            Some(MetaValue::U64s(v)) => v.clone(),
            Some(MetaValue::Ints(v)) => v.iter().map(|x| *x as u64).collect::<Vec<u64>>(),
            _ => Vec::new(),
        }
    }

    pub fn get_strs(&self, key: &str) -> Vec<String> {
        match self.meta.get(key) {
            Some(MetaValue::Strs(v)) => v.clone(),
            _ => Vec::new(),
        }
    }
}
