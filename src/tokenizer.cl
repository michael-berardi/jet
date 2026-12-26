// SPDX-License-Identifier: Apache-2.0
// Byte-level BPE tokenizer (GPT-2 byte map, Qwen pre-tokenization) and streaming detokenizer.
// Input is not Unicode-normalised: the text is tokenized byte for byte as received.

use std::collections::HashMap;
use crate::gguf::TensorCatalog;

pub const TOKEN_NORMAL: i64 = 1;
pub const TOKEN_CONTROL: i64 = 3;
pub const TOKEN_USER_DEFINED: i64 = 4;

/// A piece of a prompt. `special` text may contain control tokens; other text never becomes one.
#[derive(Clone, Debug)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub eos_id: i64,
    pub pad_id: i64,
    vocab: HashMap<String, i64>,
    ranks: HashMap<String, i64>,
    specials: HashMap<String, i64>,
    special_first: Vec<bool>,
    special_max: usize,
    is_special: Vec<bool>,
    byte_chars: Vec<String>,
    char_bytes: HashMap<u32, u8>,
}

fn byte_map() -> Vec<u32> {
    let mut map: Vec<u32> = Vec::new();
    let mut extra: u32 = 0;
    for b in 0..256u32 {
        let printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if printable {
            map.push(b);
        } else {
            map.push(256 + extra);
            extra += 1;
        }
    }
    map
}

fn build(tokens: Vec<String>, types: Vec<i64>, merges: Vec<String>, eos: i64, pad: i64) -> Result<Tokenizer, String> {
    if tokens.is_empty() || merges.is_empty() {
        return Err("tokenizer: vocabulary or merges are missing".to_string());
    }
    let mut vocab: HashMap<String, i64> = HashMap::new();
    let mut specials: HashMap<String, i64> = HashMap::new();
    let mut special_first = vec![false; 256];
    let mut special_max: usize = 0;
    let mut is_special = vec![false; tokens.len()];
    for (i, t) in tokens.iter().enumerate() {
        let ty = if i < types.len() { types[i] } else { TOKEN_NORMAL };
        if (ty == TOKEN_CONTROL || ty == TOKEN_USER_DEFINED) && !t.is_empty() {
            special_first[t.as_bytes()[0] as usize] = true;
            special_max = std::cmp::max(special_max, t.len());
            specials.insert(t.clone(), i as i64);
            is_special[i] = true;
        } else {
            vocab.insert(t.clone(), i as i64);
        }
    }
    let mut ranks: HashMap<String, i64> = HashMap::new();
    for (i, m) in merges.iter().enumerate() {
        ranks.insert(m.clone(), i as i64);
    }
    let mut byte_chars: Vec<String> = Vec::new();
    let mut char_bytes: HashMap<u32, u8> = HashMap::new();
    for (b, cp) in byte_map().iter().enumerate() {
        let c = char::from_u32(*cp).unwrap_or('?');
        byte_chars.push(c.to_string());
        char_bytes.insert(*cp, b as u8);
    }
    Ok(Tokenizer {
        tokens: tokens,
        eos_id: eos,
        pad_id: pad,
        vocab: vocab,
        ranks: ranks,
        specials: specials,
        special_first: special_first,
        special_max: special_max,
        is_special: is_special,
        byte_chars: byte_chars,
        char_bytes: char_bytes,
    })
}

pub fn from_gguf(cat: &TensorCatalog) -> Result<Tokenizer, String> {
    build(
        cat.get_strs("tokenizer.ggml.tokens"),
        cat.get_ints("tokenizer.ggml.token_type"),
        cat.get_strs("tokenizer.ggml.merges"),
        cat.get_int("tokenizer.ggml.eos_token_id", -1),
        cat.get_int("tokenizer.ggml.padding_token_id", -1),
    )
}

/// Loads a HuggingFace `tokenizer.json` (BPE model).
pub fn from_hf_json(path: &str) -> Result<Tokenizer, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return Err(format!("{}: {}", path, e)),
    };
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => return Err(format!("{}: {}", path, e)),
    };
    let model = &v["model"];
    let map = match model["vocab"].as_object() {
        Some(m) => m,
        None => return Err(format!("{}: model.vocab is missing", path)),
    };
    let mut pairs: Vec<(i64, String, i64)> = Vec::new();
    for (k, id) in map {
        pairs.push((id.as_i64().unwrap_or(-1), k.clone(), TOKEN_NORMAL));
    }
    if let Some(added) = v["added_tokens"].as_array() {
        for a in added {
            let ty = if a["special"].as_bool().unwrap_or(false) { TOKEN_CONTROL } else { TOKEN_USER_DEFINED };
            pairs.push((a["id"].as_i64().unwrap_or(-1), a["content"].as_str().unwrap_or("").to_string(), ty));
        }
    }
    let mut top: i64 = -1;
    for p in pairs.iter() {
        if p.0 < 0 || p.0 > 4000000 {
            return Err(format!("{}: bad token id {}", path, p.0));
        }
        top = std::cmp::max(top, p.0);
    }
    let mut tokens = vec![String::new(); (top + 1) as usize];
    let mut types = vec![TOKEN_NORMAL; (top + 1) as usize];
    for p in pairs.iter() {
        tokens[p.0 as usize] = p.1.clone();
        types[p.0 as usize] = p.2;
    }
    let mut merges: Vec<String> = Vec::new();
    if let Some(list) = model["merges"].as_array() {
        for m in list {
            match m.as_str() {
                Some(s) => merges.push(s.to_string()),
                None => merges.push(format!("{} {}", m[0].as_str().unwrap_or(""), m[1].as_str().unwrap_or(""))),
            }
        }
    }
    let mut eos: i64 = -1;
    let mut pad: i64 = -1;
    for (i, t) in tokens.iter().enumerate() {
        if t == "<|im_end|>" {
            eos = i as i64;
        }
        if t == "<|endoftext|>" {
            pad = i as i64;
        }
    }
    build(tokens, types, merges, eos, pad)
}

fn is_mark(c: char) -> bool {
    let u = c as u32;
    (u >= 0x300 && u <= 0x36F)
        || (u >= 0x483 && u <= 0x489)
        || (u >= 0x591 && u <= 0x5C7)
        || (u >= 0x610 && u <= 0x61A)
        || (u >= 0x64B && u <= 0x65F)
        || (u >= 0x900 && u <= 0x903)
        || (u >= 0x93A && u <= 0x94F && u != 0x93D)
        || (u >= 0x981 && u <= 0x983)
        || (u >= 0x9BC && u <= 0x9D7 && u != 0x9BD)
        || u == 0xE31
        || (u >= 0xE34 && u <= 0xE3A)
        || (u >= 0xE47 && u <= 0xE4E)
        || (u >= 0x1AB0 && u <= 0x1AFF)
        || (u >= 0x1DC0 && u <= 0x1DFF)
        || (u >= 0x20D0 && u <= 0x20FF)
        || (u >= 0x3099 && u <= 0x309A)
        || (u >= 0xFE00 && u <= 0xFE0F)
        || (u >= 0xFE20 && u <= 0xFE2F)
}

// Character classes of the pre-tokenizer.
const LETTER: u8 = 0;
const NUMBER: u8 = 1;
const SPACE: u8 = 2;
const NEWLINE: u8 = 3;
const OTHER: u8 = 4;

fn class_of(c: char) -> u8 {
    if c == '\r' || c == '\n' {
        NEWLINE
    } else if c.is_whitespace() {
        SPACE
    } else if c.is_numeric() {
        NUMBER
    } else if c.is_alphabetic() || is_mark(c) {
        LETTER
    } else {
        OTHER
    }
}

/// Splits like `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
/// ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
pub fn pre_tokenize(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let k: Vec<u8> = cs.iter().map(|c| class_of(*c)).collect::<Vec<u8>>();
    let mut out: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        let mut j = i;
        if cs[i] == '\'' && i + 1 < n {
            let a = cs[i + 1].to_ascii_lowercase();
            let b = if i + 2 < n { cs[i + 2].to_ascii_lowercase() } else { ' ' };
            if a == 's' || a == 't' || a == 'm' || a == 'd' {
                j = i + 2;
            } else if (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') {
                j = i + 3;
            }
        }
        if j == i {
            if k[i] == LETTER {
                j = i;
                while j < n && k[j] == LETTER {
                    j += 1;
                }
            } else if (k[i] == SPACE || k[i] == OTHER) && i + 1 < n && k[i + 1] == LETTER {
                j = i + 1;
                while j < n && k[j] == LETTER {
                    j += 1;
                }
            } else if k[i] == NUMBER {
                j = i + 1;
            } else if k[i] == OTHER || (cs[i] == ' ' && i + 1 < n && k[i + 1] == OTHER) {
                j = i + 1;
                while j < n && k[j] == OTHER {
                    j += 1;
                }
                while j < n && k[j] == NEWLINE {
                    j += 1;
                }
            } else {
                // A run of whitespace.
                let mut end = i;
                let mut last_newline: usize = 0;
                while end < n && (k[end] == SPACE || k[end] == NEWLINE) {
                    if k[end] == NEWLINE {
                        last_newline = end + 1;
                    }
                    end += 1;
                }
                if last_newline > 0 {
                    j = last_newline;
                } else if end < n && end - i > 1 {
                    j = end - 1;
                } else {
                    j = end;
                }
            }
        }
        out.push(cs[i..j].iter().collect::<String>());
        i = j;
    }
    out
}

impl Tokenizer {
    pub fn vocab_size(&self) -> i64 {
        self.tokens.len() as i64
    }

    /// Id of a special or ordinary token by its exact text, or -1.
    pub fn id_of(&self, text: &str) -> i64 {
        match self.specials.get(text) {
            Some(i) => *i,
            None => match self.vocab.get(text) {
                Some(i) => *i,
                None => -1,
            },
        }
    }

    fn bpe(&self, word: &str, out: &mut Vec<i64>) {
        let mut parts: Vec<String> = Vec::new();
        for b in word.as_bytes() {
            parts.push(self.byte_chars[*b as usize].clone());
        }
        let n = parts.len();
        let whole = parts.join("");
        if let Some(id) = self.vocab.get(&whole) {
            out.push(*id);
            return;
        }
        // Linked list over the parts with a min-heap of (rank, left index) candidates.
        let mut next: Vec<i64> = Vec::new();
        let mut prev: Vec<i64> = Vec::new();
        for i in 0..n {
            next.push(if i + 1 < n { i as i64 + 1 } else { -1 });
            prev.push(i as i64 - 1);
        }
        let mut heap: Vec<(i64, i64)> = Vec::new();
        for i in 0..n {
            self.consider(&parts, &next, i as i64, &mut heap);
        }
        while !heap.is_empty() {
            let (rank, i) = heap_pop(&mut heap);
            let a = i as usize;
            let j = next[a];
            if parts[a].is_empty() || j < 0 {
                continue;
            }
            let b = j as usize;
            // Entries go stale when either side has merged since they were pushed.
            let pair = format!("{} {}", parts[a], parts[b]);
            match self.ranks.get(&pair) {
                Some(r) if *r == rank => {}
                _ => continue,
            }
            let joined = format!("{}{}", parts[a], parts[b]);
            parts[a] = joined;
            parts[b] = String::new();
            next[a] = next[b];
            if next[a] >= 0 {
                let after = next[a] as usize;
                prev[after] = i;
            }
            self.consider(&parts, &next, i, &mut heap);
            if prev[a] >= 0 {
                self.consider(&parts, &next, prev[a], &mut heap);
            }
        }
        for p in parts.iter() {
            if p.is_empty() {
                continue;
            }
            match self.vocab.get(p) {
                Some(id) => out.push(*id),
                None => {
                    // Not in the vocabulary as a whole: fall back to single bytes.
                    for c in p.chars() {
                        if let Some(id) = self.vocab.get(&c.to_string()) {
                            out.push(*id);
                        }
                    }
                }
            }
        }
    }

    fn consider(&self, parts: &Vec<String>, next: &Vec<i64>, i: i64, heap: &mut Vec<(i64, i64)>) {
        let j = next[i as usize];
        if j < 0 {
            return;
        }
        let pair = format!("{} {}", parts[i as usize], parts[j as usize]);
        if let Some(r) = self.ranks.get(&pair) {
            heap_push(heap, (*r, i));
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<i64>) {
        for w in pre_tokenize(text) {
            self.bpe(&w, out);
        }
    }

    /// Encodes text. With `allow_special`, control-token text becomes its token.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<i64> {
        let mut out: Vec<i64> = Vec::new();
        if !allow_special {
            self.encode_plain(text, &mut out);
            return out;
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut start: usize = 0;
        let mut i: usize = 0;
        while i < n {
            let mut found: i64 = -1;
            let mut len: usize = 0;
            if self.special_first[bytes[i] as usize] {
                let mut l = std::cmp::min(self.special_max, n - i);
                while l > 0 {
                    if text.is_char_boundary(i) && text.is_char_boundary(i + l) {
                        if let Some(id) = self.specials.get(&text[i..i + l]) {
                            found = *id;
                            len = l;
                            break;
                        }
                    }
                    l -= 1;
                }
            }
            if found >= 0 {
                if i > start {
                    self.encode_plain(&text[start..i], &mut out);
                }
                out.push(found);
                i += len;
                start = i;
            } else {
                i += 1;
            }
        }
        if n > start {
            self.encode_plain(&text[start..n], &mut out);
        }
        out
    }

    pub fn encode_segments(&self, segments: &Vec<Segment>) -> Vec<i64> {
        let mut out: Vec<i64> = Vec::new();
        // Neighbouring pieces of the same kind are one text to the pre-tokenizer.
        let mut run = String::new();
        let mut special = false;
        for s in segments.iter() {
            if s.special != special && !run.is_empty() {
                for id in self.encode(&run, special) {
                    out.push(id);
                }
                run = String::new();
            }
            special = s.special;
            run.push_str(&s.text);
        }
        if !run.is_empty() {
            for id in self.encode(&run, special) {
                out.push(id);
            }
        }
        out
    }

    /// Raw bytes of one token (may be part of a UTF-8 character). Unknown ids give nothing.
    pub fn token_bytes(&self, id: i64) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        if id < 0 || id >= self.tokens.len() as i64 {
            return out;
        }
        let t = &self.tokens[id as usize];
        if self.is_special[id as usize] {
            out.extend_from_slice(t.as_bytes());
            return out;
        }
        for c in t.chars() {
            match self.char_bytes.get(&(c as u32)) {
                Some(b) => out.push(*b),
                None => out.extend_from_slice(c.to_string().as_bytes()),
            }
        }
        out
    }

    pub fn decode(&self, ids: &Vec<i64>) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for id in ids.iter() {
            let b = self.token_bytes(*id);
            bytes.extend_from_slice(&b);
        }
        String::from_utf8_lossy(&bytes).to_string()
    }
}

fn heap_push(h: &mut Vec<(i64, i64)>, v: (i64, i64)) {
    h.push(v);
    let mut i = h.len() - 1;
    while i > 0 {
        let p = (i - 1) / 2;
        if h[p] <= h[i] {
            break;
        }
        h.swap(p, i);
        i = p;
    }
}

fn heap_pop(h: &mut Vec<(i64, i64)>) -> (i64, i64) {
    let last = h.len() - 1;
    h.swap(0, last);
    let top = h.pop().unwrap_or((0, 0));
    let n = h.len();
    let mut i: usize = 0;
    loop {
        let mut m = i;
        let l = 2 * i + 1;
        if l < n && h[l] < h[m] {
            m = l;
        }
        if l + 1 < n && h[l + 1] < h[m] {
            m = l + 1;
        }
        if m == i {
            break;
        }
        h.swap(m, i);
        i = m;
    }
    top
}

/// Length of the longest prefix of `b` that does not end inside a UTF-8 character.
pub fn utf8_complete_len(b: &Vec<u8>) -> usize {
    let n = b.len();
    let mut back: usize = 1;
    while back <= 3 && back <= n {
        let c = b[n - back];
        if c >= 0xC0 {
            let need: usize = if c >= 0xF0 { 4 } else if c >= 0xE0 { 3 } else { 2 };
            return if need > back { n - back } else { n };
        }
        if c < 0x80 {
            return n;
        }
        back += 1;
    }
    n
}

/// Streaming detokenizer: holds back bytes until a whole character is there.
pub struct Detokenizer {
    pending: Vec<u8>,
}

impl Detokenizer {
    pub fn new() -> Detokenizer {
        Detokenizer { pending: Vec::new() }
    }

    pub fn push(&mut self, tok: &Tokenizer, id: i64) -> String {
        let b = tok.token_bytes(id);
        self.pending.extend_from_slice(&b);
        let cut = utf8_complete_len(&self.pending);
        if cut == 0 {
            return String::new();
        }
        let text = String::from_utf8_lossy(&self.pending[..cut]).to_string();
        self.pending = self.pending[cut..].to_vec();
        text
    }

    /// Whatever is left when generation ends.
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending[..]).to_string();
        self.pending.clear();
        text
    }
}
