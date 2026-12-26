// SPDX-License-Identifier: Apache-2.0
// The Qwen4 vision tower (`mmproj-*.gguf`): an image becomes rows of bf16 that take the places of the image tokens in
// the prompt. 16 x 16 patches run through 27 transformer blocks, then each 2 x 2 patches become one row.

use std::collections::HashMap;
use crate::ffi;
use crate::gguf;
use crate::gguf::TensorCatalog;

const PATCH: i64 = 16;
/// A patch as the first layer sees it: 3 colors, 2 frames (the same one twice), 16 x 16 pixels.
const PATCH_INPUTS: i64 = 1536;
const HIDDEN: i64 = 1152;
const HEADS: i64 = 16;
const HEAD: i64 = 72;
/// Queries and keys are padded to this.
const HEAD_PADDED: i64 = 80;
const INTER: i64 = 4304;
/// Linear layers take a multiple of 32 inputs.
const INTER_PADDED: i64 = 4352;
const BLOCKS: usize = 27;
const POSITIONS: i64 = 2304;
const MERGED: i64 = 4608;
/// The side of the square of pixels that becomes one row.
const CELL: i64 = 32;
/// The width of an output row, which is the text model's.
pub const OUTPUT: i64 = 2048;

const MIN_PIXELS: i64 = 65536;
/// Images with more pixels are made smaller: the time for attention grows with the square of the pixels.
const MAX_PIXELS: i64 = 1048576;
/// The most rows an image can take.
pub const MAX_ROWS: i64 = MAX_PIXELS / (CELL * CELL);
/// Blocks of a command buffer: macOS stops one that runs for seconds.
const SPLIT: usize = 4;

const F32: i64 = 0;
const BF16: i64 = 30;

const ACCUMULATE: i64 = 1;
const BIAS: i64 = 2;
const OUT_BF16: i64 = 4;
/// From this many products (rows by outputs) on, the prefill kernels are the faster ones.
const PREFILL_PRODUCTS: i64 = 524288;

/// A place in a GPU buffer.
#[derive(Clone, Copy)]
struct Buf {
    id: i64,
    off: i64,
}

#[derive(Clone, Copy)]
struct Linear {
    weight: Buf,
    bias: Buf,
    /// F32 or BF16.
    ty: i64,
    rows: i64,
    cols: i64,
}

#[derive(Clone, Copy)]
struct Norm {
    weight: Buf,
    bias: Buf,
}

struct Block {
    norm1: Norm,
    qkv: Linear,
    out: Linear,
    norm2: Norm,
    up: Linear,
    down: Linear,
}

struct Pipelines {
    gemm: i64,
    gemm_f32: i64,
    prefill: i64,
    prefill_f32: i64,
    patchify: i64,
    positions: i64,
    norm: i64,
    qkv: i64,
    attention: i64,
    round: i64,
    gelu_tanh: i64,
    gelu_erf: i64,
}

/// What a pass works on, with room for the largest image.
struct Scratch {
    id: i64,
    pixels: Buf,
    inputs: Buf,
    /// f32, which keeps the sum of all blocks exact: the positions, then the hidden rows.
    hidden: Buf,
    cos: Buf,
    sin: Buf,
    /// The hidden rows as bf16.
    rounded: Buf,
    normed: Buf,
    qkv: Buf,
    queries: Buf,
    keys: Buf,
    values: Buf,
    context: Buf,
    /// The padding of its rows stays zero.
    inter: Buf,
}

pub struct VisionEncoder {
    ctx: i64,
    weights: i64,
    patch: Linear,
    positions: Buf,
    blocks: Vec<Block>,
    post_norm: Norm,
    merge1: Linear,
    merge2: Linear,
    pso: Pipelines,
    scratch: Scratch,
}

fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

// ---- Weights ----

/// A tensor and the form it is stored in for the GPU.
struct Want {
    name: String,
    rows: i64,
    cols: i64,
    /// Columns with the zeros that fill up each row.
    padded: i64,
    ty: i64,
}

impl Want {
    fn bytes(&self) -> i64 {
        self.rows * self.padded * (if self.ty == F32 { 4 } else { 2 })
    }
}

/// Every tensor in one shared buffer.
struct Loader {
    wants: Vec<Want>,
    places: HashMap<String, Buf>,
}

impl Loader {
    fn want(&mut self, name: &str, rows: i64, cols: i64, padded: i64, ty: i64) {
        self.wants.push(Want { name: name.to_string(), rows: rows, cols: cols, padded: padded, ty: ty });
    }

    fn want_layer(&mut self, name: &str, rows: i64, cols: i64, padded: i64) {
        self.want(&format!("{}.weight", name), rows, cols, padded, BF16);
        self.want(&format!("{}.bias", name), 1, rows, rows, F32);
    }

    fn want_norm(&mut self, name: &str) {
        self.want(&format!("{}.weight", name), 1, HIDDEN, HIDDEN, F32);
        self.want(&format!("{}.bias", name), 1, HIDDEN, HIDDEN, F32);
    }

    fn load(&mut self, ctx: i64, cat: &TensorCatalog, file: i64) -> Result<i64, String> {
        let mut total: i64 = 0;
        for w in self.wants.iter() {
            total += ceil_div(w.bytes(), 256) * 256;
        }
        let id = ffi::m4_alloc_shared(ctx, total as u64);
        if id <= 0 {
            return Err(format!("cannot allocate {} MiB for the vision model", total >> 20));
        }
        let mut off: i64 = 0;
        for w in self.wants.iter() {
            let to = Buf { id: id, off: off };
            if let Err(e) = copy_tensor(ctx, cat, file, w, to) {
                ffi::m4_free_buffer(ctx, id);
                return Err(e);
            }
            self.places.insert(w.name.clone(), to);
            off += ceil_div(w.bytes(), 256) * 256;
        }
        Ok(id)
    }

    fn at(&self, name: &str) -> Buf {
        self.places[name]
    }

    fn norm(&self, name: &str) -> Norm {
        Norm { weight: self.at(&format!("{}.weight", name)), bias: self.at(&format!("{}.bias", name)) }
    }

    fn layer(&self, name: &str, rows: i64, cols: i64) -> Linear {
        let n = self.norm(name);
        Linear { weight: n.weight, bias: n.bias, ty: BF16, rows: rows, cols: cols }
    }
}

/// The place in the file of a tensor of `count` values, and its type.
fn find(cat: &TensorCatalog, name: &str, count: i64) -> Result<(i64, i64), String> {
    let t = cat.tensor(name)?;
    let mut elements: i64 = 1;
    for d in t.dims.iter() {
        elements *= *d as i64;
    }
    if elements != count {
        return Err(format!("vision tensor '{}' is {:?}, expected {} values", name, t.dims, count));
    }
    Ok((t.offset as i64, t.ggml_type as i64))
}

fn convert(
    ctx: i64, name: &str, file: i64, from: i64, ty: i64, count: i64, to: Buf, off: i64, to_ty: i64,
) -> Result<(), String> {
    if ffi::m4_convert(ctx, file, from, ty, count, to.id, to.off + off, to_ty) != 0 {
        return Err(format!("cannot use vision tensor '{}' of ggml type {}", name, ty));
    }
    Ok(())
}

fn copy_tensor(ctx: i64, cat: &TensorCatalog, file: i64, w: &Want, to: Buf) -> Result<(), String> {
    let size: i64 = if w.ty == F32 { 4 } else { 2 };
    if w.name == "v.patch_embd.weight" {
        // A tensor for each of the two frames, [1152][3][256]; the kernel wants [1152][3][2][256].
        for (frame, name) in ["v.patch_embd.weight", "v.patch_embd.weight.1"].iter().enumerate() {
            let (from, ty) = find(cat, name, w.rows * w.cols / 2)?;
            let bytes: i64 = if ty == F32 { 4 } else { 2 };
            for i in 0..w.rows * 3 {
                let off = (i * 2 + frame as i64) * 256 * size;
                convert(ctx, name, file, from + i * 256 * bytes, ty, 256, to, off, w.ty)?;
            }
        }
        return Ok(());
    }
    let (from, ty) = find(cat, &w.name, w.rows * w.cols)?;
    if w.padded == w.cols {
        return convert(ctx, &w.name, file, from, ty, w.rows * w.cols, to, 0, w.ty);
    }
    let bytes: i64 = if ty == F32 { 4 } else { 2 };
    for r in 0..w.rows {
        convert(ctx, &w.name, file, from + r * w.cols * bytes, ty, w.cols, to, r * w.padded * size, w.ty)?;
    }
    Ok(())
}

fn check(cat: &TensorCatalog, path: &str) -> Result<(), String> {
    let kind = cat.get_str("clip.projector_type");
    if kind != "qwen3vl_merger" {
        return Err(format!("{}: projector type '{}' is not supported (need qwen3vl_merger)", path, kind));
    }
    for (key, value) in [
        ("clip.vision.embedding_length", HIDDEN),
        ("clip.vision.block_count", BLOCKS as i64),
        ("clip.vision.attention.head_count", HEADS),
        ("clip.vision.feed_forward_length", INTER),
        ("clip.vision.patch_size", PATCH),
        ("clip.vision.projection_dim", OUTPUT),
    ] {
        let found = cat.get_int(key, -1);
        if found != value {
            return Err(format!("{}: {} is {}, expected {}", path, key, found, value));
        }
    }
    if cat.get_ints("clip.vision.is_deepstack_layers").iter().any(|x| *x != 0) {
        return Err(format!("{}: deepstack layers are not supported", path));
    }
    Ok(())
}

fn pipeline(ctx: i64, name: &str) -> Result<i64, String> {
    let id = ffi::m4_get_pipeline(ctx, name);
    if id <= 0 {
        return Err(format!("kernel '{}' is missing from jet.metallib", name));
    }
    Ok(id)
}

impl Scratch {
    fn new(ctx: i64) -> Result<Scratch, String> {
        // Bytes for a patch, in the order of the fields.
        let sizes: [i64; 13] = [
            PATCH * PATCH * 3, PATCH_INPUTS * 2, HIDDEN * 4, HEAD * 4, HEAD * 4, HIDDEN * 2, HIDDEN * 2, HIDDEN * 6,
            HEADS * HEAD_PADDED * 2, HEADS * HEAD_PADDED * 2, HIDDEN * 2, HIDDEN * 2, INTER_PADDED * 2,
        ];
        let mut at: Vec<i64> = Vec::new();
        let mut total: i64 = 0;
        for s in sizes.iter() {
            at.push(total);
            total += *s * (MAX_ROWS * 4);
        }
        let id = ffi::m4_alloc_shared(ctx, total as u64);
        if id <= 0 {
            return Err(format!("cannot allocate {} MiB for images", total >> 20));
        }
        let b = |i: usize| Buf { id: id, off: at[i] };
        Ok(Scratch {
            id: id,
            pixels: b(0),
            inputs: b(1),
            hidden: b(2),
            cos: b(3),
            sin: b(4),
            rounded: b(5),
            normed: b(6),
            qkv: b(7),
            queries: b(8),
            keys: b(9),
            values: b(10),
            context: b(11),
            inter: b(12),
        })
    }
}

impl VisionEncoder {
    /// Loads the vision tower of a `mmproj` GGUF file into the GPU context `ctx`.
    pub fn load(ctx: i64, path: &str) -> Result<VisionEncoder, String> {
        let cat = gguf::load(path)?;
        check(&cat, path)?;
        let pso = Pipelines {
            gemm: pipeline(ctx, "jet_gemm_mpp_bf16")?,
            gemm_f32: pipeline(ctx, "jet_gemm_mpp_f32")?,
            prefill: pipeline(ctx, "jet_prefill_mpp_bf16")?,
            prefill_f32: pipeline(ctx, "jet_prefill_mpp_f32")?,
            patchify: pipeline(ctx, "jet_vision_patchify")?,
            positions: pipeline(ctx, "jet_vision_prepare_positions")?,
            norm: pipeline(ctx, "jet_vision_layernorm")?,
            qkv: pipeline(ctx, "jet_vision_qkv_prepare")?,
            attention: pipeline(ctx, "jet_vision_attention")?,
            round: pipeline(ctx, "jet_f32_to_bf16")?,
            gelu_tanh: pipeline(ctx, "jet_vision_gelu_tanh")?,
            gelu_erf: pipeline(ctx, "jet_vision_gelu_erf")?,
        };

        let mut l = Loader { wants: Vec::new(), places: HashMap::new() };
        l.want("v.patch_embd.weight", HIDDEN, PATCH_INPUTS, PATCH_INPUTS, F32);
        l.want("v.patch_embd.bias", 1, HIDDEN, HIDDEN, F32);
        l.want("v.position_embd.weight", POSITIONS, HIDDEN, HIDDEN, BF16);
        for i in 0..BLOCKS {
            l.want_norm(&format!("v.blk.{}.ln1", i));
            l.want_layer(&format!("v.blk.{}.attn_qkv", i), 3 * HIDDEN, HIDDEN, HIDDEN);
            l.want_layer(&format!("v.blk.{}.attn_out", i), HIDDEN, HIDDEN, HIDDEN);
            l.want_norm(&format!("v.blk.{}.ln2", i));
            l.want_layer(&format!("v.blk.{}.ffn_up", i), INTER, HIDDEN, HIDDEN);
            l.want_layer(&format!("v.blk.{}.ffn_down", i), HIDDEN, INTER, INTER_PADDED);
        }
        l.want_norm("v.post_ln");
        l.want_layer("mm.0", MERGED, MERGED, MERGED);
        l.want_layer("mm.2", OUTPUT, MERGED, MERGED);

        let file = ffi::m4_mmap_file(ctx, path);
        if file <= 0 {
            return Err(format!("cannot open {}", path));
        }
        let loaded = l.load(ctx, &cat, file);
        ffi::m4_free_buffer(ctx, file);
        let weights = loaded?;

        let mut patch = l.layer("v.patch_embd", HIDDEN, PATCH_INPUTS);
        patch.ty = F32;
        let mut blocks: Vec<Block> = Vec::new();
        for i in 0..BLOCKS {
            blocks.push(Block {
                norm1: l.norm(&format!("v.blk.{}.ln1", i)),
                qkv: l.layer(&format!("v.blk.{}.attn_qkv", i), 3 * HIDDEN, HIDDEN),
                out: l.layer(&format!("v.blk.{}.attn_out", i), HIDDEN, HIDDEN),
                norm2: l.norm(&format!("v.blk.{}.ln2", i)),
                up: l.layer(&format!("v.blk.{}.ffn_up", i), INTER, HIDDEN),
                down: l.layer(&format!("v.blk.{}.ffn_down", i), HIDDEN, INTER_PADDED),
            });
        }
        let scratch = match Scratch::new(ctx) {
            Ok(s) => s,
            Err(e) => {
                ffi::m4_free_buffer(ctx, weights);
                return Err(e);
            }
        };
        ffi::m4_commit_residency(ctx);
        Ok(VisionEncoder {
            ctx: ctx,
            weights: weights,
            patch: patch,
            positions: l.at("v.position_embd.weight"),
            blocks: blocks,
            post_norm: l.norm("v.post_ln"),
            merge1: l.layer("mm.0", MERGED, MERGED),
            merge2: l.layer("mm.2", OUTPUT, MERGED),
            pso: pso,
            scratch: scratch,
        })
    }

    /// Frees the GPU memory. The encoder must not be used after it.
    pub fn release(&mut self) {
        ffi::m4_free_buffer(self.ctx, self.scratch.id);
        ffi::m4_free_buffer(self.ctx, self.weights);
    }

    fn bind(&self, index: u32, b: Buf) {
        ffi::m4_cmd_set_buffer(self.ctx, index, b.id, b.off as u64);
    }

    fn barrier(&self) {
        ffi::m4_cmd_barrier(self.ctx);
    }

    fn groups(&self, x: i64, y: i64, threads: i64) {
        ffi::m4_cmd_dispatch(self.ctx, x as u32, y as u32, 1, threads as u32, 1, 1);
    }

    fn threads(&self, x: i64, y: i64) {
        let w: i64 = if x < 256 { x } else { 256 };
        ffi::m4_cmd_dispatch_threads(self.ctx, x as u32, y as u32, 1, w as u32, 1, 1);
    }

    /// y[rows, l.rows] = x[rows, l.cols] l^T + bias, added to y with ACCUMULATE. Strides are in elements.
    fn linear(&self, l: &Linear, x: Buf, y: Buf, stride: i64, rows: i64, flags: i64) {
        let few = rows * l.rows < PREFILL_PRODUCTS;
        ffi::m4_cmd_set_pipeline(self.ctx, match (few, l.ty == F32) {
            (true, true) => self.pso.gemm_f32,
            (true, false) => self.pso.gemm,
            (false, true) => self.pso.prefill_f32,
            (false, false) => self.pso.prefill,
        });
        ffi::m4_cmd_set_u32x8(self.ctx, 0, rows, l.rows, l.cols, stride, l.cols, l.ty, flags | BIAS, 0);
        self.bind(1, x);
        self.bind(2, l.weight);
        self.bind(3, y);
        self.bind(4, l.bias);
        if few {
            self.groups(ceil_div(l.rows, 32), ceil_div(rows, 16), 128);
        } else {
            self.groups(ceil_div(l.rows, 128), ceil_div(rows, 32), 128);
        }
        self.barrier();
    }

    /// The hidden rows, normalized, into `normed`.
    fn normalize(&self, n: &Norm, rows: i64) {
        ffi::m4_cmd_set_pipeline(self.ctx, self.pso.round);
        self.bind(0, self.scratch.hidden);
        self.bind(1, self.scratch.rounded);
        self.threads(rows * HIDDEN, 1);
        self.barrier();
        ffi::m4_cmd_set_pipeline(self.ctx, self.pso.norm);
        self.bind(0, self.scratch.rounded);
        self.bind(1, n.weight);
        self.bind(2, n.bias);
        self.bind(3, self.scratch.normed);
        ffi::m4_cmd_set_u32x8(self.ctx, 4, rows, 0, HIDDEN, HIDDEN, HIDDEN, 0, 0, 0);
        self.groups(rows, 1, 128);
        self.barrier();
    }

    fn activate(&self, pso: i64, b: Buf, count: i64) {
        ffi::m4_cmd_set_pipeline(self.ctx, pso);
        self.bind(0, b);
        self.bind(1, b);
        self.threads(count, 1);
        self.barrier();
    }

    fn vision_params(&self, index: i64, grid_w: i64, grid_h: i64) {
        let patches = grid_w * grid_h;
        ffi::m4_cmd_set_u32x8(self.ctx, index, grid_w, grid_h, patches, patches, 0, 0, 0, 0);
    }

    /// The pixels as the first hidden rows.
    fn encode_patches(&self, grid_w: i64, grid_h: i64) {
        let s = &self.scratch;
        let patches = grid_w * grid_h;
        ffi::m4_cmd_set_pipeline(self.ctx, self.pso.patchify);
        self.bind(0, s.pixels);
        self.bind(1, s.inputs);
        self.vision_params(2, grid_w, grid_h);
        self.threads(PATCH_INPUTS, patches);
        ffi::m4_cmd_set_pipeline(self.ctx, self.pso.positions);
        self.bind(0, self.positions);
        self.bind(1, s.hidden);
        self.bind(2, s.cos);
        self.bind(3, s.sin);
        self.vision_params(4, grid_w, grid_h);
        self.threads(HIDDEN, patches);
        self.barrier();
        self.linear(&self.patch, s.inputs, s.hidden, HIDDEN, patches, ACCUMULATE);
    }

    fn encode_block(&self, b: &Block, grid_w: i64, grid_h: i64) {
        let s = &self.scratch;
        let patches = grid_w * grid_h;
        self.normalize(&b.norm1, patches);
        self.linear(&b.qkv, s.normed, s.qkv, 3 * HIDDEN, patches, OUT_BF16);
        ffi::m4_cmd_set_pipeline(self.ctx, self.pso.qkv);
        self.bind(0, s.qkv);
        self.bind(1, s.cos);
        self.bind(2, s.sin);
        self.bind(3, s.queries);
        self.bind(4, s.keys);
        self.bind(5, s.values);
        self.vision_params(6, grid_w, grid_h);
        self.threads(HEADS * HEAD_PADDED, patches);
        self.barrier();
        ffi::m4_cmd_set_pipeline(self.ctx, self.pso.attention);
        self.bind(0, s.queries);
        self.bind(1, s.keys);
        self.bind(2, s.values);
        self.bind(3, s.context);
        self.vision_params(4, grid_w, grid_h);
        self.groups(HEADS, patches, 256);
        self.barrier();
        self.linear(&b.out, s.context, s.hidden, HIDDEN, patches, ACCUMULATE);

        self.normalize(&b.norm2, patches);
        self.linear(&b.up, s.normed, s.inter, INTER_PADDED, patches, OUT_BF16);
        self.activate(self.pso.gelu_tanh, s.inter, patches * INTER_PADDED);
        self.linear(&b.down, s.inter, s.hidden, HIDDEN, patches, ACCUMULATE);
    }

    /// Encodes an image file (PNG, JPEG, WebP, ...) and writes its rows, 2048 bf16 each, to `out_buf` from byte
    /// `out_offset` on, which needs room for `MAX_ROWS` of them. Returns the number of rows, (h / 32) (w / 32) at the
    /// size the image is encoded at. Call it between passes.
    pub fn encode_image(&mut self, img_bytes: &Vec<u8>, out_buf: i64, out_offset: i64) -> Result<i64, String> {
        let size = ffi::vision_decode(self.ctx, img_bytes, CELL, MIN_PIXELS, MAX_PIXELS, self.scratch.pixels.id);
        if size == -2 {
            return Err("the image is too large or too narrow".to_string());
        }
        if size <= 0 {
            return Err("the image cannot be decoded".to_string());
        }
        let grid_w = (size >> 32) / PATCH;
        let grid_h = (size & 0xFFFFFFFF) / PATCH;
        let patches = grid_w * grid_h;
        let rows = patches / 4;
        let s = &self.scratch;

        if ffi::m4_cmd_begin(self.ctx) != 0 {
            return Err("the GPU cannot take more work".to_string());
        }
        self.encode_patches(grid_w, grid_h);
        for (i, b) in self.blocks.iter().enumerate() {
            if i > 0 && i % SPLIT == 0 && ffi::m4_cmd_flush_continue(self.ctx) != 0 {
                return Err("the GPU did not finish an image".to_string());
            }
            self.encode_block(b, grid_w, grid_h);
        }
        self.normalize(&self.post_norm, patches);
        // Four patches in a row make one input. The attention's buffers are free by now.
        self.linear(&self.merge1, s.normed, s.context, MERGED, rows, OUT_BF16);
        self.activate(self.pso.gelu_erf, s.context, rows * MERGED);
        let out = Buf { id: out_buf, off: out_offset };
        self.linear(&self.merge2, s.context, out, OUTPUT, rows, OUT_BF16);
        if ffi::m4_cmd_commit_and_wait(self.ctx) < 0 {
            return Err("the GPU did not finish an image".to_string());
        }
        Ok(rows)
    }
}

// ---- Images in requests ----

fn base64_value(c: u8) -> i64 {
    match c {
        b'A'..=b'Z' => c as i64 - 65,
        b'a'..=b'z' => c as i64 - 71,
        b'0'..=b'9' => c as i64 + 4,
        b'+' => 62,
        b'/' => 63,
        _ => -1,
    }
}

/// The bytes of standard base64 text; line breaks and missing padding are fine.
pub fn decode_base64(text: &str) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let mut bits: i64 = 0;
    let mut chars: i64 = 0;
    let mut padding: i64 = 0;
    for c in text.as_bytes() {
        if matches!(*c, b' ' | b'\n' | b'\r' | b'\t') {
            continue;
        }
        if *c == b'=' {
            padding += 1;
            continue;
        }
        let v = base64_value(*c);
        if v < 0 || padding > 0 {
            return Err("the image is not valid base64".to_string());
        }
        bits = (bits << 6 | v) & 0xFFFFFF;
        chars += 1;
        if chars % 4 == 0 {
            out.push((bits >> 16) as u8);
            out.push((bits >> 8 & 0xFF) as u8);
            out.push((bits & 0xFF) as u8);
        }
    }
    let rest = chars % 4;
    if rest == 1 || padding > 2 || (padding > 0 && (rest + padding) != 4) {
        return Err("the image is not valid base64".to_string());
    }
    if rest == 2 {
        out.push((bits >> 4 & 0xFF) as u8);
    }
    if rest == 3 {
        out.push((bits >> 10 & 0xFF) as u8);
        out.push((bits >> 2 & 0xFF) as u8);
    }
    Ok(out)
}

/// The bytes of an image given as `data:image/<type>;base64,<data>`.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, String> {
    let (head, data) = match url.split_once(',') {
        Some(parts) => parts,
        None => return Err("an image must be a data:image/...;base64,... URL".to_string()),
    };
    let head = head.to_ascii_lowercase();
    if !head.starts_with("data:image/") || !head.ends_with(";base64") {
        return Err("an image must be a data:image/...;base64,... URL".to_string());
    }
    let bytes = decode_base64(data)?;
    if bytes.is_empty() {
        return Err("the image is empty".to_string());
    }
    Ok(bytes)
}
