// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (`qwen4exp`) on Metal 4, with DFlash2 speculative decoding.
//
// One forward pass takes rows of any number of sequences. Linear layers, Hyper-Connections and the MoE run over all
// rows at once; recurrent state, attention and the n-gram convolution run per sequence. A pass leaves the state it
// read untouched, so a sequence may keep any prefix of its rows: `Pending` finishes that at the next pass.

use std::collections::HashMap;
use crate::config::{JetConfig, KvFormat, StateFormat};
use crate::ffi;
use crate::gguf;
use crate::gguf::TensorCatalog;
use crate::lookup;
use crate::lookup::LookupIndex;
use crate::sampler::{Sampler, SamplingParams};
use crate::vision;
use crate::vision::VisionEncoder;

const HIDDEN: i64 = 2048;
const WIDTH: i64 = 8192;
const RANK: i64 = 256;
const LAYERS: usize = 40;
const EXPERTS: i64 = 256;
const TOP_K: i64 = 8;
const INTER: i64 = 512;
const PLE_LAYER: usize = 1;
/// The GPU gets a pass in parts, so that it need not wait for all of it to be recorded: a part ends before the n-gram
/// layer, by when the rows of the table must have been read, and before each of these.
const SPLITS: [usize; 2] = [6, 20];
const TOP_BLOCKS: i64 = 512;
const VERIFY_ROWS: i64 = 16;
/// Initial per-slot KV capacity; grows dynamically up to `kv_ctx` when a slot needs longer context.
const INITIAL_KV_CAP: i64 = 4096;
/// The most rows of all sequences of a decode pass together, and those each may always have.
const BATCH_ROWS: i64 = 64;
const BATCH_BLOCK: i64 = 8;
/// What a decode pass costs before its first drafted row, in rows: by itself, and for each sequence. Measured on prose,
/// code and technical text; less than the time says, as unlikely drafts are accepted less often than they claim.
const PASS_ROWS: f64 = 6.0;
const LANE_ROWS: f64 = 3.0;
/// The most rows of a pass over prompts: long passes are faster, but hold up the answers that are being written.
const CHUNK_ROWS: i64 = 1024;
const BUSY_CHUNK_ROWS: i64 = 512;
/// 16 rows of the n-gram table for each token.
const PLE_ROW_BYTES: i64 = 16 * 72;
const SHARDS: i64 = 256;
const CANDIDATE_BYTES: i64 = 512;
const GDN_STATE_ELEMENTS: i64 = 524288;
const TAPS: [usize; 5] = [20, 24, 28, 32, 36];
const TAP_WIDTH: i64 = 10240;
const DRAFT_LAYERS: usize = 5;
const DRAFT_INTER: i64 = 6144;
const DRAFT_WINDOW: i64 = 2048;
const DRAFT_QKV: i64 = 2560;
/// From this many tokens on, the draft's attention runs faster on the neural accelerators.
const DRAFT_LONG: i64 = 1000;
const MASK_TOKEN: i64 = 248077;
/// Tokens, parents, depths, ancestors and probabilities.
const TREE_FIELDS: i64 = 5;
/// The most rows of a draft tree that may stand beside a likelier one.
const TREE_BRANCHES: i64 = 16;
/// The most tokens of an earlier occurrence of a sequence's tail that join its draft tree.
const LOOKUP_ROWS: usize = 8;
const LOOKUP_STRONG_ROWS: usize = 15;
const MAX_PENALTY_UNIQUE: usize = 512;
/// The token that stands for each row of an image, and the side of the square of pixels that becomes a row.
const IMAGE_TOKEN: i64 = 248056;
const IMAGE_CELL: i64 = 32;
const IMAGE_MIN_PIXELS: i64 = 65536;
const IMAGE_MAX_PIXELS: i64 = vision::MAX_ROWS * IMAGE_CELL * IMAGE_CELL;
/// The shortest prompt whose state is kept for the next turn.
const SAVED_PROMPT: usize = 128;

/// From this many tokens on, attention over a few rows is faster with the pages of each row shared out among
/// QSA_SPLITS threadgroups, each of which leaves QSA_PART_BYTES of partial sums per head.
const QSA_SPLIT_TOKENS: i64 = 512;
const QSA_SPLITS: i64 = 8;
const QSA_PART_BYTES: i64 = 1040;

const F32: i64 = 0;
const Q4_0: i64 = 2;
const Q8_0: i64 = 8;
const Q6_K: i64 = 14;
const IQ4_XS: i64 = 23;
const BF16: i64 = 30;

const OUT_BF16: i64 = 4;
const IN_F32: i64 = 8;
const BY_ROW: i64 = 16;

/// Matrices of up to this many outputs have kernels of their own for few rows.
const NARROW_ROWS: i64 = 512;
/// From this many products (rows by outputs) on, the prefill kernels are the faster ones.
const PREFILL_PRODUCTS: i64 = 524288;
/// From this many rows on, quantized matrices take their inputs rounded to int8, which is faster.
const INT8_ROWS: i64 = 128;
/// The same for the experts.
const INT8_MOE_ROWS: i64 = 256;

/// JetMoeParams.flags: shared expert, renormalized weights, routes read straight from the hidden states.
const MOE_FLAGS: i64 = 11;
/// fp32 sums, so that a row's result does not depend on the number of rows (up to VERIFY_ROWS). Plain experts only.
const MOE_EXACT: i64 = 16;
const MOE_INT8: i64 = 32;
const MOE_FUSED: i64 = 64;
/// Up to this many rows, fused MoE replaces gate_up_split + shared_down + down_split + combine with one dispatch.
const FUSED_MOE_ROWS: i64 = 10;
/// Up to this many rows are routed to their experts in a single dispatch.
const ROUTE_ROWS: i64 = 64;
/// Up to this many, that dispatch also multiplies by the router.
const ROUTER_ROWS: i64 = 64;

/// Up to this many rows take the Hyper-Connection path that projects the streams in slices.
const HYPER_ROWS: i64 = 64;
const HC_SLICES: i64 = 32;

/// q, k, v and z of a GDN layer side by side, and its raw betas and alphas.
const GDN_WIDTH: i64 = 12288;
const GATES: i64 = 64;

const SLAB_BYTES: i64 = 4 << 30;
/// Half of the buffer that tensors pass through on their way to being repacked.
const STAGE_BYTES: i64 = 256 << 20;
const READ_BYTES: i64 = 8 << 20;
const READERS: usize = 8;

/// For text that stays within them, the draft proposes from [0, 95744) and [248000, 248320) only, with the logits of
/// both side by side. That reads 2.6 times less of the output matrix, but would miss most tokens of, say, Chinese.
const VOCAB: i64 = 248320;
const NARROW_HEAD: i64 = 95744;
const NARROW_TAIL: i64 = 248000;
const NARROW_VOCAB: i64 = 96064;
/// A sequence with this many other tokens among its last NARROW_WINDOW gets proposals from the whole vocabulary.
const NARROW_MISSES: usize = 2;
const NARROW_WINDOW: usize = 64;
/// Up to this many rows get their logits and candidates in a single dispatch, if the output matrix is packed q6_k.
/// Candidates per shard of the draft's logits.
const DRAFT_TOP_K: i64 = 16;

// Phases of a pass, for JET_PROFILE.
const PHASES: [&str; 9] = ["n-grams", "replay", "hyper", "gdn", "qsa", "moe", "head", "draft context", "draft"];
const NGRAMS: i64 = 0;
const HYPER: i64 = 2;
const GDN: i64 = 3;
const QSA: i64 = 4;
const MOE: i64 = 5;
const HEAD: i64 = 6;
const CONTEXT: i64 = 7;
const DRAFT: i64 = 8;

/// Bytes of one row of `cols` values. IQ1_S and IQ3_S blocks are 50 and 110 bytes.
fn row_bytes(ty: i64, cols: i64) -> i64 {
    let (block, bytes) = match ty {
        19 => (256, 50),
        21 => (256, 110),
        _ => match gguf::type_layout(ty as u32) {
            Some((n, b)) => (n as i64, b as i64),
            None => (1, 0),
        },
    };
    cols / block * bytes
}

fn format_name(ty: i64) -> &'static str {
    match ty {
        0 => "f32",
        1 => "f16",
        2 => "q4_0",
        8 => "q8_0",
        12 => "q4_k",
        13 => "q5_k",
        14 => "q6_k",
        16 => "iq2_xxs",
        17 => "iq2_xs",
        18 => "iq3_xxs",
        20 => "iq4_nl",
        21 => "iq3_s",
        22 => "iq2_s",
        23 => "iq4_xs",
        29 => "iq1_m",
        30 => "bf16",
        _ => "unsupported",
    }
}

fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// A place in a GPU buffer.
#[derive(Clone, Copy, Debug)]
struct Buf {
    id: i64,
    off: i64,
}

impl Buf {
    fn at(&self, bytes: i64) -> Buf {
        Buf { id: self.id, off: self.off + bytes }
    }
}

/// Whether a matrix of this format can be repacked for the GPU (jet_repack_<fmt>): 32 rows side by side, in the same
/// number of bytes. IQ1_S and IQ4_NL have no packed kernels.
fn packs(ty: i64, cols: i64) -> bool {
    cols % 256 == 0 && [Q8_0, 12, 13, 14, 16, 17, 18, 21, 22, IQ4_XS, 29].contains(&ty)
}

#[derive(Clone, Copy, Debug)]
struct Weight {
    buf: Buf,
    ty: i64,
    rows: i64,
    cols: i64,
    packed: bool,
}

impl Weight {
    /// Rows from `first` on, which must be a multiple of 32 in a packed matrix.
    fn slice(&self, first: i64, rows: i64) -> Weight {
        let at = self.buf.at(first * row_bytes(self.ty, self.cols));
        Weight { buf: at, ty: self.ty, rows: rows, cols: self.cols, packed: self.packed }
    }

    /// Index of the kernels that read it.
    fn kind(&self) -> usize {
        self.ty as usize + (if self.packed { 32 } else { 0 })
    }
}

/// Matrices of the same inputs whose outputs lie side by side, each with its first output. Those of one format are
/// stored, and multiplied, as one matrix.
#[derive(Clone)]
struct Joined {
    parts: Vec<(i64, Weight)>,
}

// ---- GPU access ----

struct Pipelines {
    embed: i64,
    row_copy: i64,
    rmsnorm: i64,
    argmax: i64,
    head_argmax_partial: i64,
    head_argmax_partial_batch: i64,
    argmax_partials: i64,
    penalties: i64,
    shard_topk: i64,
    shard_topk_full: i64,
    shard_topk_narrow: i64,
    topkp_full: i64,
    hc_norm: i64,
    hc_low: i64,
    hc_mix: i64,
    hc_final: i64,
    hc_combine: i64,
    hc_down: i64,
    hc_reduce: i64,
    hc_up: i64,
    hc_up_wide: i64,
    hc_factors_int8: i64,
    hc_down_int8: i64,
    hc_down_int8_split: i64,
    hc_up_int8: i64,
    ple_dequant: i64,
    ple_gate: i64,
    ple_inject: i64,
    ple_inject_tree: i64,
    conv_prefill: i64,
    gdn_lanes: i64,
    gdn_tree: i64,
    gdn_solve: i64,
    gdn_scan: i64,
    qkv_lanes: i64,
    indexer_lanes: i64,
    select_lanes: i64,
    select_tree: i64,
    attn_lanes: i64,
    attn_tree: i64,
    attn_split: i64,
    attn_split_tree: i64,
    attn_merge: i64,
    compact_rows: i64,
    compact_kv: i64,
    attn_prefill: i64,
    route: i64,
    router: i64,
    topk: i64,
    topk_wide: i64,
    group: i64,
    combine: i64,
}

struct DraftPipelines {
    advance: i64,
    advance_tree: i64,
    embed: i64,
    ctx_kv: i64,
    ctx_kv_tree: i64,
    conv_prep: i64,
    conv_resid: i64,
    conv_resid_norm: i64,
    swiglu: i64,
    gate_up_q4: i64,
    qk_rope: i64,
    attn: i64,
    /// `attn` for long contexts, 0 if there is none.
    attn_heads: i64,
    select: i64,
}

struct Gpu {
    ctx: i64,
    /// Pipeline per `Weight::kind`, 0 when the model does not use it.
    gemv: Vec<i64>,
    gemm: Vec<i64>,
    /// `gemm` for up to NARROW_ROWS outputs, where there is one.
    narrow: Vec<i64>,
    prefill: Vec<i64>,
    shared_gate_up: Vec<i64>,
    shared_down: Vec<i64>,
    shared_gate_up_batch: Vec<i64>,
    shared_down_batch: Vec<i64>,
    gate_up: Vec<i64>,
    down: Vec<i64>,
    /// The same for up to VERIFY_ROWS rows, packed experts only.
    gate_up_split: Vec<i64>,
    down_split: Vec<i64>,
    fused_moe: HashMap<(i64, i64), i64>,
    /// The same for inputs rounded to int8.
    int8: Vec<i64>,
    int8_shared_gate_up: i64,
    int8_shared_down: i64,
    int8_gate_up: Vec<i64>,
    int8_down: Vec<i64>,
    round: i64,
    /// The rounded inputs of the matrices that run next, and their scales.
    codes: Buf,
    scales: Buf,

    eps: i64,
    theta: i64,
    profile: bool,
}

impl Gpu {
    fn pipeline(&self, name: &str) -> Result<i64, String> {
        let id = ffi::m4_get_pipeline(self.ctx, name);
        if id <= 0 {
            return Err(format!("kernel '{}' is missing from jet.metallib", name));
        }
        Ok(id)
    }

    fn use_linear(&mut self, w: &Weight) -> Result<(), String> {
        let k = w.kind();
        if self.gemv[k] == 0 {
            let f = format_name(w.ty);
            let (gemv, gemm, prefill) = if w.packed {
                ("jet_tgemv", "jet_tgemm", "jet_tprefill")
            } else {
                ("jet_gemv", "jet_gemm_mpp", "jet_prefill_mpp")
            };
            self.gemv[k] = self.pipeline(&format!("{}_{}", gemv, f))?;
            self.gemm[k] = self.pipeline(&format!("{}_{}", gemm, f))?;
            self.prefill[k] = self.pipeline(&format!("{}_{}", prefill, f))?;
            if w.packed && [Q4_0, Q8_0].contains(&w.ty) {
                self.narrow[k] = self.pipeline(&format!("jet_tgemm_narrow_{}", f))?;
            } else if !w.packed && [BF16, Q8_0].contains(&w.ty) {
                self.narrow[k] = self.pipeline(&format!("jet_gemm_narrow_{}", f))?;
            }
            if w.packed && [Q4_0, Q8_0, 12, 13, 16, 18, 21, IQ4_XS].contains(&w.ty) {
                self.int8[k] = self.pipeline(&format!("jet_tprefill_int8_{}", f))?;
            }
        }
        Ok(())
    }

    fn use_experts(&mut self, gate: &Weight, down: &Weight, shared: &Weight) -> Result<(), String> {
        let g = gate.kind();
        if self.gate_up[g] == 0 {
            let stem = if gate.packed { "jet_tmoe_gate_up_batched" } else { "jet_moe_expert_gate_up_batched" };
            self.gate_up[g] = self.pipeline(&format!("{}_{}", stem, format_name(gate.ty)))?;
            if gate.packed {
                self.int8_gate_up[g] = self.pipeline(&format!("jet_tmoe_gate_up_int8_{}", format_name(gate.ty)))?;
                self.gate_up_split[g] = self.pipeline(&format!("jet_tmoe_gate_up_split_{}", format_name(gate.ty)))?;
            }
        }
        let d = down.kind();
        if self.down[d] == 0 {
            let stem = if down.packed { "jet_tmoe_down_batched" } else { "jet_moe_expert_down_batched" };
            self.down[d] = self.pipeline(&format!("{}_{}", stem, format_name(down.ty)))?;
            if down.packed {
                self.down_split[d] = self.pipeline(&format!("jet_tmoe_down_split_{}", format_name(down.ty)))?;
            }
            // With a scale for each 16 inputs, rounded ones save nothing.
            if down.packed && down.ty != 17 && down.ty != 22 {
                self.int8_down[d] = self.pipeline(&format!("jet_tmoe_down_int8_{}", format_name(down.ty)))?;
            }
        }
        if gate.packed && down.packed && shared.packed && shared.ty == Q8_0 {
            let key = (gate.ty, down.ty);
            if !self.fused_moe.contains_key(&key) {
                let name = format!("jet_tmoe_fused_{}_{}", format_name(gate.ty), format_name(down.ty));
                let id = ffi::m4_get_pipeline(self.ctx, &name);
                self.fused_moe.insert(key, if id > 0 { id } else { 0 });
            }
        }
        let s = shared.kind();
        if self.shared_down[s] == 0 {
            let stem = if shared.packed { "jet_tmoe_shared" } else { "jet_moe_shared" };
            self.shared_gate_up[s] = self.pipeline(&format!("{}_gate_up_{}", stem, format_name(shared.ty)))?;
            self.shared_down[s] = self.pipeline(&format!("{}_down_{}", stem, format_name(shared.ty)))?;
            if shared.packed {
                self.shared_gate_up_batch[s] = self.pipeline(&format!("jet_tmoe_shared_gate_up_batch_{}", format_name(shared.ty)))?;
                self.shared_down_batch[s] = self.pipeline(&format!("jet_tmoe_shared_down_batch_{}", format_name(shared.ty)))?;
            }
        }
        Ok(())
    }

    fn alloc(&self, bytes: i64, private: bool) -> Result<Buf, String> {
        let id = if private {
            ffi::m4_alloc_private(self.ctx, bytes as u64)
        } else {
            ffi::m4_alloc_shared(self.ctx, bytes as u64)
        };
        if id <= 0 {
            return Err(format!("cannot allocate {} MiB of GPU memory", bytes >> 20));
        }
        Ok(Buf { id: id, off: 0 })
    }

    fn write(&self, at: Buf, values: &Vec<u32>) {
        let bytes = ffi::pack_u32_slice(values);
        ffi::m4_write_bytes(self.ctx, at.id, at.off, &bytes);
    }

    fn set(&self, pso: i64) {
        ffi::m4_cmd_set_pipeline(self.ctx, pso);
    }

    fn bind(&self, index: i64, b: Buf) {
        ffi::m4_cmd_set_buffer(self.ctx, index as u32, b.id, b.off as u64);
    }

    fn barrier(&self) {
        ffi::m4_cmd_barrier(self.ctx);
    }

    /// Ends a phase: the GPU time since the last mark is its. Marks wait, so passes run a little slower with them.
    fn mark(&self, phase: i64) {
        if self.profile {
            ffi::m4_profile_mark(self.ctx, phase);
        }
    }

    fn groups(&self, x: i64, y: i64, threads: i64) {
        ffi::m4_cmd_dispatch(self.ctx, x as u32, y as u32, 1, threads as u32, 1, 1);
    }

    fn threads(&self, x: i64, y: i64) {
        let w: u32 = if x < 256 { x as u32 } else { 256 };
        ffi::m4_cmd_dispatch_threads(self.ctx, x as u32, y as u32, 1, w, 1, 1);
    }

    fn hc_params(&self, index: i64, rows: i64, has_prev: bool, is_final: bool) {
        ffi::m4_cmd_set_u32x8(self.ctx, index, rows, HIDDEN, 4, RANK, self.eps, has_prev as i64, is_final as i64, 0);
    }

    /// y[rows, w.rows] = x[rows, w.cols] w^T. Strides are in elements.
    fn linear(&self, w: &Weight, x: Buf, in_stride: i64, y: Buf, out_stride: i64, rows: i64, flags: i64) {
        let k = w.kind();
        // The matrix kernels need more rows, or outputs, to pay off.
        let few = rows <= (if w.packed { 2 } else { 4 });
        let (gemm, threads) = self.gemm_for(w, rows);
        if !few && rows * w.rows < PREFILL_PRODUCTS {
            self.set(gemm);
        } else {
            self.set(if few { self.gemv[k] } else { self.prefill[k] });
        }
        self.bind_linear(w, x, in_stride, y, out_stride, rows, flags);
        if few {
            self.groups(ceil_div(w.rows, 32), 1, 128);
        } else if rows * w.rows < PREFILL_PRODUCTS {
            self.groups(ceil_div(w.rows, 32), ceil_div(rows, 16), threads);
        } else {
            self.groups(ceil_div(w.rows, 128), ceil_div(rows, 32), 128);
        }
    }

    /// The matrix kernel for so many rows and the threads of its threadgroups. Up to VERIFY_ROWS rows, both depend on
    /// the matrix alone: a row's last bits do on the threads.
    fn gemm_for(&self, w: &Weight, rows: i64) -> (i64, i64) {
        let k = w.kind();
        if rows > VERIFY_ROWS {
            (self.gemm[k], 128)
        } else if w.rows <= NARROW_ROWS {
            if self.narrow[k] != 0 { (self.narrow[k], 512) } else { (self.gemm[k], 256) }
        } else if w.rows <= 1024 || (w.rows <= 2048 && w.cols >= 4096) {
            (self.gemm[k], 256)
        } else {
            (self.gemm[k], 128)
        }
    }

    fn bind_linear(&self, w: &Weight, x: Buf, in_stride: i64, y: Buf, out_stride: i64, rows: i64, flags: i64) {
        ffi::m4_cmd_set_u32x8(self.ctx, 0, rows, w.rows, w.cols, out_stride, in_stride, w.ty, flags, 0);
        self.bind(1, x);
        self.bind(2, w.buf);
        self.bind(3, y);
        self.bind(4, w.buf);
    }

    /// The same with a result per row that does not depend on the number of rows, for up to 16.
    fn linear_exact(&self, w: &Weight, x: Buf, in_stride: i64, y: Buf, out_stride: i64, rows: i64, flags: i64) {
        if rows > VERIFY_ROWS {
            return self.linear(w, x, in_stride, y, out_stride, rows, flags);
        }
        let (gemm, threads) = self.gemm_for(w, rows);
        self.set(gemm);
        self.bind_linear(w, x, in_stride, y, out_stride, rows, flags);
        self.groups(ceil_div(w.rows, 32), ceil_div(rows, 16), threads);
    }

    /// Whether a pass of so many rows reads the matrix with rounded inputs.
    fn rounds(&self, w: &Weight, rows: i64) -> bool {
        rows >= INT8_ROWS && self.int8[w.kind()] != 0
    }

    /// Rounds the inputs of the matrices that run next.
    fn round_inputs(&self, x: Buf, cols: i64, rows: i64, flags: i64) {
        self.set(self.round);
        ffi::m4_cmd_set_u32x8(self.ctx, 0, rows, 0, cols, 0, cols, 0, flags, 0);
        self.bind(1, x);
        self.bind(2, self.codes);
        self.bind(3, self.scales);
        self.groups(ceil_div(cols, 128), ceil_div(rows, 32), 128);
    }

    /// `linear_exact` to bf16, with the inputs of `round_inputs` if `rounded`. Inputs lie side by side.
    fn project(&self, w: &Weight, x: Buf, y: Buf, out_stride: i64, rows: i64, rounded: bool) {
        if !rounded {
            return self.linear_exact(w, x, w.cols, y, out_stride, rows, OUT_BF16);
        }
        self.set(self.int8[w.kind()]);
        self.bind_linear(w, self.codes, w.cols, y, out_stride, rows, OUT_BF16);
        self.bind(5, self.scales);
        self.groups(ceil_div(w.rows, 32), ceil_div(rows, 128), 128);
    }

    /// `project` for a matrix whose inputs nothing else needs.
    fn project_alone(&self, w: &Weight, x: Buf, y: Buf, out_stride: i64, rows: i64) {
        let rounded = self.rounds(w, rows);
        if rounded {
            self.round_inputs(x, w.cols, rows, 0);
            self.barrier();
        }
        self.project(w, x, y, out_stride, rows, rounded);
    }

    fn rmsnorm(&self, pso: i64, x: Buf, weight: Buf, y: Buf, rows: i64) {
        self.set(pso);
        self.bind(0, x);
        self.bind(1, weight);
        self.bind(2, y);
        ffi::m4_cmd_set_u32x8(self.ctx, 3, rows, 0, HIDDEN, HIDDEN, HIDDEN, 0, 0, 0);
        self.groups(rows, 1, 256);
    }

    /// Copies rows of `cols` bf16 values. A source stride of 0 repeats one row.
    fn copy_rows(&self, pso: i64, src: Buf, src_stride: i64, dst: Buf, dst_stride: i64, rows: i64, cols: i64) {
        self.set(pso);
        self.bind(0, src);
        self.bind(1, dst);
        ffi::m4_cmd_set_u32x8(self.ctx, 2, rows, cols, src_stride, dst_stride, 0, 0, 0, 0);
        self.threads(cols / 4, rows);
    }

    fn begin(&self) -> Result<(), String> {
        if ffi::m4_cmd_begin(self.ctx) != 0 {
            return Err("the GPU cannot take more work".to_string());
        }
        Ok(())
    }

    /// Lets the GPU start on what is recorded so far while the rest of the pass is.
    fn submit(&self) -> Result<(), String> {
        if ffi::m4_cmd_flush_continue(self.ctx) != 0 {
            return Err("the GPU cannot take more work".to_string());
        }
        Ok(())
    }

    fn finish(&self) -> Result<(), String> {
        if ffi::m4_cmd_commit_and_wait(self.ctx) < 0 {
            return Err("the GPU did not finish".to_string());
        }
        Ok(())
    }
}

// ---- Weights ----

/// Weights of one storage mode, laid out one after the other in buffers of at most SLAB_BYTES.
struct Arena {
    private: bool,
    sizes: Vec<i64>,
    /// Empty while the sizes are being measured.
    ids: Vec<i64>,
}

impl Arena {
    fn new(private: bool) -> Arena {
        Arena { private: private, sizes: Vec::new(), ids: Vec::new() }
    }

    fn place(&mut self, bytes: i64) -> Buf {
        let n = ceil_div(bytes, 256) * 256;
        if self.sizes.is_empty() || self.sizes[self.sizes.len() - 1] + n > SLAB_BYTES {
            self.sizes.push(0);
        }
        let last = self.sizes.len() - 1;
        let off = self.sizes[last];
        self.sizes[last] = off + n;
        Buf { id: if self.ids.is_empty() { 0 } else { self.ids[last] }, off: off }
    }

    /// Gets the memory for what was placed so far, which must then be placed again in the same order.
    fn allocate(&mut self, gpu: &Gpu) -> Result<(), String> {
        for bytes in self.sizes.iter() {
            self.ids.push(gpu.alloc(*bytes, self.private)?.id);
        }
        self.sizes.clear();
        Ok(())
    }
}

/// A piece of a file and the place in a shared buffer it goes to.
#[derive(Clone, Copy)]
struct Piece {
    from: i64,
    bytes: i64,
    to: Buf,
}

#[derive(Clone, Copy, PartialEq)]
enum Change {
    /// 32 rows side by side.
    Pack,
    /// The same, and q8_0 to q4_0.
    PackNarrow,
    /// f32 to bf16.
    Round,
    /// q8_0 with the scales after the codes, for the Hyper-Connection kernels.
    Align,
}

/// A tensor that changes on its way to the GPU: where it lies in the file, its format there, and its place.
#[derive(Clone, Copy)]
struct Repack {
    from: i64,
    ty: i64,
    to: Weight,
    change: Change,
}

/// Loads the tensors of a GGUF file. Loading runs twice: the first time only measures, then `allocate` gets exactly
/// the memory needed. Quantized matrices are repacked on the GPU; everything else is kept as it is in the file.
struct Source {
    cat: TensorCatalog,
    fd: i64,
    measuring: bool,
    plain: Arena,
    packed: Arena,
    repacks: Vec<Repack>,
}

/// Also closes the file when loading stops at an error.
impl Drop for Source {
    fn drop(&mut self) {
        ffi::file_close(self.fd);
    }
}

impl Source {
    fn open(cat: TensorCatalog) -> Result<Source, String> {
        // A name like `x-00001-of-00000.gguf` stands for no files at all.
        let path = match cat.paths.first() {
            Some(p) => p.clone(),
            None => return Err("the model has no files: its name says it was split into 0 parts".to_string()),
        };
        let fd = ffi::file_open_ro(&path);
        if fd < 0 {
            return Err(format!("cannot open {}", path));
        }
        Ok(Source {
            cat: cat,
            fd: fd,
            measuring: true,
            plain: Arena::new(false),
            packed: Arena::new(true),
            repacks: Vec::new(),
        })
    }

    fn allocate(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.plain.allocate(gpu)?;
        self.packed.allocate(gpu)?;
        self.repacks.clear();
        self.measuring = false;
        Ok(())
    }

    /// A matrix for `linear`, repacked when its format allows.
    fn weight(&mut self, gpu: &mut Gpu, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let pack = packs(self.find(name, rows, cols)?.ty, cols);
        let w = if pack { self.repack(name, rows, cols)? } else { self.raw(gpu, name, rows, cols)? };
        gpu.use_linear(&w)?;
        Ok(w)
    }

    /// A matrix for `linear` in the layout of the file.
    fn plain_weight(&mut self, gpu: &mut Gpu, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let w = self.raw(gpu, name, rows, cols)?;
        gpu.use_linear(&w)?;
        Ok(w)
    }

    fn raw(&mut self, gpu: &Gpu, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        self.raw_rows(gpu, name, rows, cols, 0, rows)
    }

    /// `count` of a matrix's rows from `first` on, in the layout of the file.
    fn raw_rows(
        &mut self, gpu: &Gpu, name: &str, rows: i64, cols: i64, first: i64, count: i64,
    ) -> Result<Weight, String> {
        let mut w = self.find(name, rows, cols)?.slice(first, count);
        let bytes = count * row_bytes(w.ty, cols);
        let from = w.buf.off;
        w.buf = self.plain.place(bytes);
        if !self.measuring {
            self.read(gpu, vec![Piece { from: from, bytes: bytes, to: w.buf }])?;
        }
        Ok(w)
    }

    fn repack(&mut self, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let mut w = self.find(name, rows, cols)?;
        let from = w.buf.off;
        w.buf = self.packed.place(ceil_div(rows, 32) * 32 * row_bytes(w.ty, cols));
        w.packed = true;
        self.repacks.push(Repack { from: from, ty: w.ty, to: w, change: Change::Pack });
        Ok(w)
    }

    /// A q8_0 matrix as packed q4_0; one of any other format as `weight` loads it.
    fn narrowed(&mut self, gpu: &mut Gpu, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let mut w = self.find(name, rows, cols)?;
        if w.ty != Q8_0 || !packs(w.ty, cols) {
            return self.weight(gpu, name, rows, cols);
        }
        let from = w.buf.off;
        w.ty = Q4_0;
        w.packed = true;
        w.buf = self.packed.place(ceil_div(rows, 32) * 32 * row_bytes(Q4_0, cols));
        self.repacks.push(Repack { from: from, ty: Q8_0, to: w, change: Change::PackNarrow });
        gpu.use_linear(&w)?;
        Ok(w)
    }

    /// An f32 matrix as bf16; one of any other format as `weight` loads it.
    fn rounded(&mut self, gpu: &mut Gpu, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let mut w = self.find(name, rows, cols)?;
        if w.ty != F32 {
            return self.weight(gpu, name, rows, cols);
        }
        let from = w.buf.off;
        w.ty = BF16;
        w.buf = self.packed.place(rows * cols * 2);
        self.repacks.push(Repack { from: from, ty: F32, to: w, change: Change::Round });
        gpu.use_linear(&w)?;
        Ok(w)
    }

    /// A q8_0 matrix with its scales after its codes. `slice` does not work on it.
    fn aligned(&mut self, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let mut w = self.find(name, rows, cols)?;
        let from = w.buf.off;
        w.buf = self.packed.place(rows * row_bytes(w.ty, cols));
        self.repacks.push(Repack { from: from, ty: w.ty, to: w, change: Change::Align });
        Ok(w)
    }

    /// Matrices of `cols` inputs, given by name and rows, with their outputs side by side.
    fn joined(&mut self, gpu: &mut Gpu, names: &Vec<(String, i64)>, cols: i64) -> Result<Joined, String> {
        let mut found: Vec<Weight> = Vec::new();
        let mut rows: i64 = 0;
        for (name, n) in names.iter() {
            found.push(self.find(name, *n, cols)?);
            rows += *n;
        }
        let ty = found[0].ty;
        let mut parts: Vec<(i64, Weight)> = Vec::new();
        let mut first: i64 = 0;
        if !found.iter().all(|w| w.ty == ty && w.rows % 32 == 0) {
            for (name, n) in names.iter() {
                parts.push((first, self.weight(gpu, name, *n, cols)?));
                first += *n;
            }
            return Ok(Joined { parts: parts });
        }
        let packed = packs(ty, cols);
        let bytes = rows * row_bytes(ty, cols);
        let to = if packed { self.packed.place(bytes) } else { self.plain.place(bytes) };
        let all = Weight { buf: to, ty: ty, rows: rows, cols: cols, packed: packed };
        for w in found.iter() {
            let part = all.slice(first, w.rows);
            if packed {
                self.repacks.push(Repack { from: w.buf.off, ty: ty, to: part, change: Change::Pack });
            } else if !self.measuring {
                self.read(gpu, vec![Piece { from: w.buf.off, bytes: w.rows * row_bytes(ty, cols), to: part.buf }])?;
            }
            first += w.rows;
        }
        gpu.use_linear(&all)?;
        parts.push((0, all));
        Ok(Joined { parts: parts })
    }

    /// The tensor's shape and format; `buf.off` is its place in the file.
    fn find(&self, name: &str, rows: i64, cols: i64) -> Result<Weight, String> {
        let t = self.cat.tensor(name)?;
        let mut elements: u64 = 1;
        for d in t.dims.iter() {
            elements *= *d;
        }
        if t.dims.is_empty() || t.dims[0] as i64 != cols || elements as i64 != rows * cols {
            return Err(format!("tensor '{}' is {:?}, expected {} rows of {}", name, t.dims, rows, cols));
        }
        if t.file_idx != 0 {
            return Err(format!("tensor '{}' is not in the first file of the model", name));
        }
        if format_name(t.ggml_type as i64) == "unsupported" {
            return Err(format!("tensor '{}' has unsupported type {}", name, t.ggml_type));
        }
        Ok(Weight {
            buf: Buf { id: 0, off: t.offset as i64 },
            ty: t.ggml_type as i64,
            rows: rows,
            cols: cols,
            packed: false,
        })
    }

    /// The tensor as `ty` (F32 or BF16): itself when it is stored so, else a converted copy.
    fn values(&mut self, gpu: &Gpu, w: &Weight, ty: i64) -> Result<Buf, String> {
        if w.ty == ty {
            return Ok(w.buf);
        }
        let count = w.rows * w.cols;
        let out = self.plain.place(count * row_bytes(ty, 1));
        if !self.measuring && ffi::m4_convert(gpu.ctx, w.buf.id, w.buf.off, w.ty, count, out.id, out.off, ty) != 0 {
            return Err(format!("cannot convert a {} tensor to {}", format_name(w.ty), format_name(ty)));
        }
        Ok(out)
    }

    fn vector(&mut self, gpu: &Gpu, name: &str, count: i64, ty: i64) -> Result<Buf, String> {
        let first = match self.cat.tensor(name)?.dims.first() {
            Some(d) => *d as i64,
            None => return Err(format!("tensor '{}' has no dimensions", name)),
        };
        let w = self.raw(gpu, name, count / first, first)?;
        self.values(gpu, &w, ty)
    }

    /// Reads parts of the file into shared buffers, large ones on several threads.
    fn read(&self, gpu: &Gpu, parts: Vec<Piece>) -> Result<(), String> {
        let mut pieces: Vec<Piece> = Vec::new();
        for p in parts.iter() {
            let mut at: i64 = 0;
            while at < p.bytes {
                let n = std::cmp::min(READ_BYTES, p.bytes - at);
                pieces.push(Piece { from: p.from + at, bytes: n, to: p.to.at(at) });
                at += n;
            }
        }
        let mut recs: Vec<u64> = Vec::with_capacity(pieces.len() * 4);
        for p in pieces.iter() {
            recs.push(p.from as u64);
            recs.push(p.to.id as u64);
            recs.push(p.to.off as u64);
            recs.push(p.bytes as u64);
        }
        let packed = ffi::pack_u64_slice(&recs);
        if ffi::m4_file_pread_batch(gpu.ctx, self.fd, &packed) == 0 {
            Ok(())
        } else {
            Err(format!("cannot read {}", self.cat.paths[0]))
        }
    }

    /// Repacks the matrices found while loading. They pass through a buffer of two halves: the GPU works on one
    /// while the next matrices are read into the other.
    fn finish(self, gpu: &Gpu) -> Result<(), String> {
        let stage = gpu.alloc(2 * STAGE_BYTES, false)?;
        let mut busy: [i64; 2] = [0, 0];
        let mut half: usize = 0;
        let mut batch: Vec<Repack> = Vec::new();
        let mut used: i64 = 0;
        for r in self.repacks.iter() {
            let row = row_bytes(r.ty, r.to.cols);
            let mut first: i64 = 0;
            while first < r.to.rows {
                let room = (STAGE_BYTES - used) / row / 32 * 32;
                if room == 0 || (r.change == Change::Align && room < r.to.rows) {
                    self.repack_batch(gpu, &batch, stage.at(half as i64 * STAGE_BYTES), &mut busy, half)?;
                    batch.clear();
                    used = 0;
                    half = 1 - half;
                    continue;
                }
                let n = std::cmp::min(room, r.to.rows - first);
                batch.push(Repack { from: r.from + first * row, ty: r.ty, to: r.to.slice(first, n), change: r.change });
                used += ceil_div(n * row, 256) * 256;
                first += n;
            }
        }
        if !batch.is_empty() {
            self.repack_batch(gpu, &batch, stage.at(half as i64 * STAGE_BYTES), &mut busy, half)?;
        }
        for token in busy.iter() {
            if *token > 0 && ffi::m4_cmd_wait_token(gpu.ctx, *token) != 0 {
                return Err("the GPU did not finish repacking the weights".to_string());
            }
        }
        ffi::m4_free_buffer(gpu.ctx, stage.id);
        Ok(())
    }

    fn repack_batch(
        &self, gpu: &Gpu, batch: &Vec<Repack>, stage: Buf, busy: &mut [i64; 2], half: usize,
    ) -> Result<(), String> {
        if busy[half] > 0 && ffi::m4_cmd_wait_token(gpu.ctx, busy[half]) != 0 {
            return Err("the GPU did not finish repacking the weights".to_string());
        }
        let mut pieces: Vec<Piece> = Vec::new();
        let mut used: i64 = 0;
        for r in batch.iter() {
            let bytes = r.to.rows * row_bytes(r.ty, r.to.cols);
            pieces.push(Piece { from: r.from, bytes: bytes, to: stage.at(used) });
            used += ceil_div(bytes, 256) * 256;
        }
        self.read(gpu, pieces.clone())?;
        gpu.begin()?;
        for (i, r) in batch.iter().enumerate() {
            let w = &r.to;
            let (from, to, params) = if r.change == Change::Align { (0, 1, 2) } else { (1, 2, 0) };
            let (kernel, x, y) = match r.change {
                Change::Pack => {
                    (format!("jet_repack_{}", format_name(w.ty)), 32, ceil_div(w.rows, 32) * (w.cols / 256))
                }
                Change::PackNarrow => {
                    ("jet_repack_q8_to_q4_0".to_string(), 32, ceil_div(w.rows, 32) * (w.cols / 256))
                }
                Change::Round => ("jet_repack_f32_to_bf16".to_string(), w.cols / 4, w.rows),
                Change::Align => ("jet_hc_repack_q8_0".to_string(), w.cols / 32, w.rows),
            };
            gpu.set(gpu.pipeline(&kernel)?);
            ffi::m4_cmd_set_u32x8(gpu.ctx, params, 0, w.rows, w.cols, 0, 0, w.ty, 0, 0);
            gpu.bind(from, pieces[i].to);
            gpu.bind(to, w.buf);
            ffi::m4_cmd_dispatch_threads(gpu.ctx, x as u32, y as u32, 1, std::cmp::min(x, 32) as u32, 8, 1);
        }
        busy[half] = ffi::m4_cmd_commit_async(gpu.ctx);
        if busy[half] <= 0 {
            return Err("the GPU cannot repack the weights".to_string());
        }
        Ok(())
    }
}

struct Hyper {
    norm: Buf,
    inject: Buf,
    down: Weight,
    up: Weight,
    /// For the kernels that take both projections as aligned q8_0, with the inject rows after the down rows.
    fused: bool,
}

struct Gdn {
    qkvz: Weight,
    /// Beta, then alpha.
    gates: Weight,
    conv: Buf,
    decay: Buf,
    bias: Buf,
    norm: Buf,
    out: Weight,
}

struct Qsa {
    q: Weight,
    kv: Joined,
    q_norm: Buf,
    k_norm: Buf,
    out: Weight,
    index_q: Weight,
    index_k: Weight,
    index_q_norm: Buf,
    index_k_norm: Buf,
}

struct Moe {
    router: Weight,
    shared_scalar: Weight,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    gate: Weight,
    up: Weight,
    down: Weight,
}

struct Ple {
    key: Weight,
    value: Weight,
    key_norm: Buf,
    query_norm: Buf,
    conv_norm: Buf,
    conv: Buf,
}

struct DraftLayer {
    attn_norm: Buf,
    attn_dynamic: Weight,
    attn_base: Buf,
    qkv: Joined,
    /// The k and v rows of `qkv`, for the context.
    kv: Joined,
    q_norm: Buf,
    k_norm: Buf,
    out: Weight,
    ffn_norm: Buf,
    ffn_dynamic: Weight,
    ffn_base: Buf,
    gate: Weight,
    up: Weight,
    down: Weight,
}

struct Draft {
    pso: DraftPipelines,
    context: Weight,
    context_norm: Buf,
    norm: Buf,
    selector: Weight,
    predecessors: Buf,
    successors: Buf,
    layers: Vec<DraftLayer>,
    /// The most rows per block: the anchor and block - 1 proposals.
    block: i64,
    taps: Buf,
    ctx: Buf,
    ctx_normed: Buf,
    ctx_kv: Buf,
    x: Buf,
    normed: Buf,
    dynamic: Buf,
    conv: Buf,
    qkv: Buf,
    queries: Buf,
    keys: Buf,
    values: Buf,
    attn: Buf,
    mid: Buf,
    residual: Buf,
    gate: Buf,
    up: Buf,
    swiglu: Buf,
    down: Buf,
    hidden: Buf,
    selected: Buf,
    positions: Buf,
    anchors: Buf,
    /// How many rows of the pass each lane keeps.
    kept: Buf,
    /// Which ones, as a mask, for lanes whose rows are drafted.
    paths: Buf,
    logits: Buf,
    /// The proposed trees of all lanes: for each of TREE_FIELDS, VERIFY_ROWS values a lane, then the sizes.
    trees: Buf,
}

/// Activations, sized for `chunk` rows unless noted.
struct Scratch {
    /// One immutable shared zero layer is the initial state for every fresh sequence.
    zero_state: Buf,
    tokens: Buf,
    /// Of drafted rows, counted from the first row of the sequence: the row before, and the mask of the path to it.
    parents: Buf,
    ancestors: Buf,
    positions: Buf,
    block_positions: Buf,
    ple_raw: Buf,
    /// The rows of a chunk to come: read only for the cache.
    ple_ahead: Buf,
    ple_rows: Buf,
    ple_key: Buf,
    ple_value: Buf,
    ple_gate: Buf,
    streams: Buf,
    /// Streams of the last rows of several prompts.
    last_streams: Buf,
    hc_sums: Buf,
    /// For HYPER_ROWS rows.
    hc_squares: Buf,
    hc_factors: Buf,
    normalized: Buf,
    low: Buf,
    low_act: Buf,
    gate: Buf,
    hidden: Buf,
    branch: Buf,
    alpha: Buf,
    /// Queries and gates of attention, or q, k, v and z of GDN.
    qkv: Buf,
    /// Convolved q, k and v of a prompt chunk.
    y: Buf,
    /// Raw betas and alphas (double-buffered so replay overlaps w.gates + w.qkvz).
    gates: [Buf; 2],
    /// Unit keys and queries, and the solved updates, of every 16 rows of a prompt chunk.
    gdn_keys: Buf,
    gdn_solutions: Buf,
    mixed: Buf,
    kv: Buf,
    queries: Buf,
    index_q: Buf,
    index_k: Buf,
    index_queries: Buf,
    scores: Buf,
    lists: Buf,
    /// Partial sums of attention with split pages, for `batch` rows.
    qsa_split_partials: Buf,
    ids: Buf,
    weights: Buf,
    counts: Buf,
    router: Buf,
    shared_logit: Buf,
    shared_weight: Buf,
    shared_mid: Buf,
    shared: Buf,
    mid: Buf,
    /// Scales of `shared_mid` and `mid` when those are rounded.
    shared_mid_scales: Buf,
    mid_scales: Buf,
    /// Counts the threadgroups of the router; zero between passes.
    arrived: Buf,
    grouped: Buf,
    route_pos: Buf,
    tiles: Buf,
    args: Buf,
    expert_out: Buf,
    /// For `batch` rows.
    logits: Buf,
    selected: Buf,
    candidates: Buf,
    shard_z: Buf,
    penalty_meta: Buf,
    penalty_entries: Buf,
}

// ---- Sequences ----

struct SlotBuffers {
    kv_cap: i64,
    kv: Buf,
    kv_scale: Buf,
    kv_block_scale: Buf,
    index_tail: [Buf; 2],
    index_blocks: Buf,
    state: [Buf; 2],
    conv: [Buf; 2],
    ple: [Buf; 2],
    draft_keys: Buf,
    draft_values: Buf,
    /// N-gram rows of the next step, read while the last tokens go out.
    ple_next: Buf,
    /// The state at the end of the last prompt.
    saved_state: Buf,
    saved_conv: Buf,
    saved_ple: Buf,
    saved_index_tail: Buf,
    saved_draft_keys: Buf,
    saved_draft_values: Buf,
}

/// An image of a prompt: `cols` x `lines` rows, which take the places of as many image tokens.
pub struct Picture {
    file: Vec<u8>,
    hash: u64,
    cols: i64,
    lines: i64,
    /// Its first token in the prompt.
    at: i64,
    /// Its rows, bf16 [rows][HIDDEN], while the prompt is being read.
    embedding: Option<Buf>,
}

impl Picture {
    fn rows(&self) -> i64 {
        self.cols * self.lines
    }

    fn is(&self, other: &Picture) -> bool {
        self.hash == other.hash && self.cols == other.cols && self.lines == other.lines && self.at == other.at
            && self.file.len() == other.file.len()
    }
}

/// The prompt with an image token for each row of its pictures, given one for each picture.
pub fn with_pictures(prompt: &Vec<i64>, pictures: &mut Vec<Picture>) -> Result<Vec<i64>, String> {
    let found = prompt.iter().filter(|t| **t == IMAGE_TOKEN).count();
    if found != pictures.len() {
        return Err(format!("the prompt has {} images and places for {}", pictures.len(), found));
    }
    let mut out: Vec<i64> = Vec::new();
    let mut next: usize = 0;
    for t in prompt.iter() {
        let mut n: i64 = 1;
        if *t == IMAGE_TOKEN {
            pictures[next].at = out.len() as i64;
            n = pictures[next].rows();
            next += 1;
        }
        for _ in 0..n {
            out.push(*t);
        }
    }
    Ok(out)
}

struct Slot {
    bufs: Option<SlotBuffers>,
    /// Tokens the state and the KV cache hold.
    tokens: Vec<i64>,
    /// The same tokens, indexed to find what followed their tail before.
    lookup: LookupIndex,
    /// The token that comes after them, sampled but not yet run.
    next: i64,
    /// Proposed tokens after `next`, by the draft, then by `lookup`. They form a tree: `parents` has the row that each one
    /// follows, 0 for `next` and r + 1 for proposal r.
    proposals: Vec<i64>,
    parents: Vec<i64>,
    proposal_odds: Vec<f64>,
    /// The tokens whose rows `ple_next` holds or is about to.
    fetched: Vec<i64>,

    prompt: Vec<i64>,
    /// The images among `tokens` and in the rest of the prompt.
    pictures: Vec<Picture>,
    generated: Vec<i64>,
    sampler: Sampler,
    state_at: usize,
    conv_at: usize,
    /// First row of the convolution histories.
    conv_row: i64,
    /// First row of the QSA indexer tail history.
    index_row: i64,
    /// Length of the prompt that `saved_*` belongs to, 0 for none.
    saved: usize,
    /// Whether QSA sparse indexer keys are maintained for this slot.
    indexed: bool,
    /// Exponential moving average of kept tokens per decode pass.
    ema_kept: f64,
}

/// A sequence kept only the first `kept` rows of the last pass: its recurrent state must advance again over those.
#[derive(Clone, Copy)]
struct Pending {
    slot: usize,
    row: i64,
    kept: i64,
}

#[derive(Clone, Copy, PartialEq)]
enum PendingBlit {
    Clear(usize),
    Restore(usize),
}

#[derive(Clone, Copy, PartialEq)]
enum Output {
    None,
    Last,
    All,
}

struct Segment {
    slot: usize,
    tokens: Vec<i64>,
    /// The row before each one in the sequence, counted from the segment's first row, whose entry is 0. Empty for the
    /// rows of a prompt, which follow one another.
    parents: Vec<i64>,
    row: i64,
    pos: i64,
    /// Its first entry among the block positions of the pass.
    block: i64,
    output: Output,
}

impl Segment {
    fn rows(&self) -> i64 {
        self.tokens.len() as i64
    }

    /// Blocks of tokens that end in it, if it is a chain.
    fn blocks(&self) -> i64 {
        (self.pos + self.rows()) / 4 - self.pos / 4
    }

    /// Whether some row has two after it.
    fn branches(&self) -> bool {
        self.parents.iter().enumerate().any(|x| *x.1 + 1 < x.0 as i64)
    }

    fn outputs(&self) -> i64 {
        match self.output {
            Output::None => 0,
            Output::Last => 1,
            Output::All => self.rows(),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Choice {
    Greedy,
    Gpu,
    Cpu,
}

fn choice(p: &SamplingParams, generated_len: usize) -> Choice {
    if p.has_penalties() {
        let within_gpu = (p.repeat_last_n >= 0 && p.repeat_last_n as usize <= MAX_PENALTY_UNIQUE)
            || (generated_len + VERIFY_ROWS as usize <= MAX_PENALTY_UNIQUE);
        if !within_gpu {
            return Choice::Cpu;
        }
    }
    if p.temperature <= 0.0 {
        Choice::Greedy
    } else if p.top_k >= 1 && p.top_k <= 64 {
        Choice::Gpu
    } else if p.top_k == 0 && (p.top_p < 1.0 || p.min_p > 0.0) {
        Choice::Gpu
    } else {
        Choice::Cpu
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub passes: i64,
    pub proposed: i64,
    pub accepted: i64,
}

/// Times of all passes of one shape, in nanoseconds.
struct PassTimes {
    shape: String,
    passes: i64,
    gpu: Vec<i64>,
    table: i64,
    encode: i64,
    wait: i64,
}

pub struct Engine {
    gpu: Gpu,
    pso: Pipelines,
    embedding: Weight,
    head: Weight,
    final_hyper: Hyper,
    mixer_hyper: Vec<Hyper>,
    ffn_hyper: Vec<Hyper>,
    gdn: Vec<Gdn>,
    qsa: Vec<Qsa>,
    moe: Vec<Moe>,
    ple: Ple,
    ple_table: i64,
    ple_multipliers: Vec<u8>,
    ple_offsets: Vec<u8>,
    ple_vocabs: Vec<u8>,
    ple_eos: i64,
    draft: Option<Draft>,
    vision: Option<VisionEncoder>,
    /// Where images are decoded to learn their size.
    pixels: Buf,
    s: Scratch,
    slots: Vec<Slot>,
    pending: Vec<Pending>,
    gates_at: usize,
    pending_blits: Vec<PendingBlit>,
    zero_state_ready: bool,
    /// Tokens of the prompt chunk that follows the next pass, and the two before them.
    ahead: Option<(Vec<i64>, i64, i64)>,
    vocab: i64,
    max_ctx: i64,
    kv_ctx: i64,
    chunk: i64,
    sparse_chunk: i64,
    batch: i64,
    moe_packed: bool,
    kv_format: i64,
    half_state: bool,
    /// The most rows of a sequence in a decode pass, and the least probability of a drafted one.
    nodes: i64,
    min_prob: f64,
    times: Vec<PassTimes>,

    pub stats: Stats,
}

fn is_qsa(layer: usize) -> bool {
    (layer + 1) % 4 == 0
}

/// The compiled kernels: next to the program, in its install tree, or in ./build.
fn metallib_path() -> Result<String, String> {
    let mut places: Vec<String> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let real = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = real.parent() {
            places.push(dir.join("jet.metallib").to_string_lossy().to_string());
            places.push(dir.join("../lib/jet/jet.metallib").to_string_lossy().to_string());
        }
    }
    places.push("build/jet.metallib".to_string());
    for p in places.iter() {
        if std::fs::metadata(p).is_ok() {
            return Ok(p.clone());
        }
    }
    Err(format!("jet.metallib not found; looked in {}", places.join(", ")))
}

fn load_hyper(src: &mut Source, gpu: &mut Gpu, stem: &str, inject: bool) -> Result<Hyper, String> {
    let norm = src.vector(gpu, &format!("{}_norm.weight", stem), WIDTH, F32)?;
    let up_name = format!("{}_up.weight", stem);
    if !inject {
        let down_name = format!("{}_down.weight", stem);
        if src.find(&down_name, RANK, WIDTH)?.ty == Q8_0 && src.find(&up_name, WIDTH, RANK)?.ty == Q8_0 {
            let down = src.aligned(&down_name, RANK, WIDTH)?;
            let up = src.aligned(&up_name, WIDTH, RANK)?;
            return Ok(Hyper { norm: norm, inject: norm, down: down, up: up, fused: true });
        }
        let up = src.plain_weight(gpu, &up_name, WIDTH, RANK)?;
        let down = src.plain_weight(gpu, &down_name, RANK, WIDTH)?;
        return Ok(Hyper { norm: norm, inject: norm, down: down, up: up, fused: false });
    }
    let down_name = format!("{}_down_inject.weight", stem);
    if src.find(&down_name, RANK + 4, WIDTH)?.ty == Q8_0 && src.find(&up_name, WIDTH, RANK)?.ty == Q8_0 {
        let last = src.raw_rows(gpu, &down_name, RANK + 4, WIDTH, RANK, 4)?;
        let weights = src.values(gpu, &last, F32)?;
        let down = src.aligned(&down_name, RANK + 4, WIDTH)?;
        let up = src.aligned(&up_name, WIDTH, RANK)?;
        return Ok(Hyper { norm: norm, inject: weights, down: down, up: up, fused: true });
    }
    let up = src.plain_weight(gpu, &up_name, WIDTH, RANK)?;
    let both = src.plain_weight(gpu, &down_name, RANK + 4, WIDTH)?;
    let weights = src.values(gpu, &both.slice(RANK, 4), F32)?;
    Ok(Hyper { norm: norm, inject: weights, down: both.slice(0, RANK), up: up, fused: false })
}

fn load_gdn(src: &mut Source, gpu: &mut Gpu, l: usize) -> Result<Gdn, String> {
    let n = |s: &str| format!("blk.{}.{}", l, s);
    // Value heads are in GGUF's tiled order everywhere: value head h belongs to key head h % 16.
    Ok(Gdn {
        qkvz: src.weight(gpu, &n("attn_qkv_gate.weight"), GDN_WIDTH, HIDDEN)?,
        gates: src.weight(gpu, &n("ssm_beta_alpha.weight"), GATES, HIDDEN)?,
        conv: src.vector(gpu, &n("ssm_conv1d.weight"), WIDTH * 4, BF16)?,
        decay: src.vector(gpu, &n("ssm_a"), 32, F32)?,
        bias: src.vector(gpu, &n("ssm_dt.bias"), 32, BF16)?,
        norm: src.vector(gpu, &n("ssm_norm.weight"), 128, F32)?,
        out: src.weight(gpu, &n("ssm_out.weight"), HIDDEN, 4096)?,
    })
}

fn load_qsa(src: &mut Source, gpu: &mut Gpu, l: usize) -> Result<Qsa, String> {
    let n = |s: &str| format!("blk.{}.{}", l, s);
    Ok(Qsa {
        q: src.weight(gpu, &n("attn_q.weight"), WIDTH, HIDDEN)?,
        kv: src.joined(gpu, &vec![(n("attn_k.weight"), 512), (n("attn_v.weight"), 512)], HIDDEN)?,
        q_norm: src.vector(gpu, &n("attn_q_norm.weight"), 256, F32)?,
        k_norm: src.vector(gpu, &n("attn_k_norm.weight"), 256, F32)?,
        out: src.weight(gpu, &n("attn_output.weight"), HIDDEN, 4096)?,
        index_q: src.weight(gpu, &n("indexer.q_proj.weight"), 512, HIDDEN)?,
        index_k: src.weight(gpu, &n("indexer.k_proj.weight"), 128, HIDDEN)?,
        index_q_norm: src.vector(gpu, &n("indexer.q_norm.weight"), 128, F32)?,
        index_k_norm: src.vector(gpu, &n("indexer.k_norm.weight"), 128, F32)?,
    })
}

fn load_moe(src: &mut Source, gpu: &mut Gpu, l: usize) -> Result<Moe, String> {
    let n = |s: &str| format!("blk.{}.{}", l, s);
    let sizes = [
        ("ffn_gate_exps.weight", INTER, HIDDEN),
        ("ffn_up_exps.weight", INTER, HIDDEN),
        ("ffn_down_exps.weight", HIDDEN, INTER),
    ];
    // The three share their dispatches, so either all are repacked or none is. IQ4_XS experts have no packed kernels.
    let mut pack = true;
    for (name, rows, cols) in sizes.iter() {
        let ty = src.find(&n(name), EXPERTS * *rows, *cols)?.ty;
        pack = pack && packs(ty, *cols) && ty != IQ4_XS;
    }
    let mut experts: Vec<Weight> = Vec::new();
    for (name, rows, cols) in sizes.iter() {
        let count = EXPERTS * *rows;
        experts.push(if pack { src.repack(&n(name), count, *cols)? } else { src.raw(gpu, &n(name), count, *cols)? });
    }
    let m = Moe {
        router: src.rounded(gpu, &n("ffn_gate_inp.weight"), EXPERTS, HIDDEN)?,
        shared_scalar: src.rounded(gpu, &n("ffn_gate_inp_shexp.weight"), 1, HIDDEN)?,
        shared_gate: src.weight(gpu, &n("ffn_gate_shexp.weight"), INTER, HIDDEN)?,
        shared_up: src.weight(gpu, &n("ffn_up_shexp.weight"), INTER, HIDDEN)?,
        shared_down: src.weight(gpu, &n("ffn_down_shexp.weight"), HIDDEN, INTER)?,
        gate: experts[0],
        up: experts[1],
        down: experts[2],
    };
    if m.gate.ty != m.up.ty || m.shared_gate.ty != m.shared_up.ty || m.shared_gate.ty != m.shared_down.ty {
        return Err(format!("layer {} mixes expert formats that must match", l));
    }
    gpu.use_experts(&m.gate, &m.down, &m.shared_gate)?;
    Ok(m)
}

struct ModelWeights {
    embedding: Weight,
    head: Weight,
    final_hyper: Hyper,
    mixer_hyper: Vec<Hyper>,
    ffn_hyper: Vec<Hyper>,
    gdn: Vec<Gdn>,
    qsa: Vec<Qsa>,
    moe: Vec<Moe>,
    ple: Ple,
}

fn load_model(src: &mut Source, gpu: &mut Gpu, vocab: i64) -> Result<ModelWeights, String> {
    let embedding = src.raw(gpu, "token_embd.weight", vocab, HIDDEN)?;
    if embedding.ty != BF16 {
        return Err("token_embd.weight must be BF16".to_string());
    }
    let head = src.weight(gpu, "output.weight", vocab, HIDDEN)?;
    let final_hyper = load_hyper(src, gpu, "output_hc", false)?;
    let mut mixer_hyper: Vec<Hyper> = Vec::new();
    let mut ffn_hyper: Vec<Hyper> = Vec::new();
    let mut gdn: Vec<Gdn> = Vec::new();
    let mut qsa: Vec<Qsa> = Vec::new();
    let mut moe: Vec<Moe> = Vec::new();
    for l in 0..LAYERS {
        mixer_hyper.push(load_hyper(src, gpu, &format!("blk.{}.hc_attn", l), true)?);
        ffn_hyper.push(load_hyper(src, gpu, &format!("blk.{}.hc_ffn", l), true)?);
        if is_qsa(l) {
            qsa.push(load_qsa(src, gpu, l)?);
        } else {
            gdn.push(load_gdn(src, gpu, l)?);
        }
        moe.push(load_moe(src, gpu, l)?);
    }
    let ple = Ple {
        key: src.weight(gpu, "blk.1.ple_key.weight", WIDTH, HIDDEN)?,
        value: src.weight(gpu, "blk.1.ple_value.weight", HIDDEN, HIDDEN)?,
        key_norm: src.vector(gpu, "blk.1.ple_norm_key.weight", WIDTH, F32)?,
        query_norm: src.vector(gpu, "blk.1.ple_norm_query.weight", WIDTH, F32)?,
        conv_norm: src.vector(gpu, "blk.1.ple_norm_conv.weight", WIDTH, F32)?,
        conv: src.vector(gpu, "blk.1.ple_conv1d.weight", WIDTH * 4, F32)?,
    };
    Ok(ModelWeights {
        embedding: embedding,
        head: head,
        final_hyper: final_hyper,
        mixer_hyper: mixer_hyper,
        ffn_hyper: ffn_hyper,
        gdn: gdn,
        qsa: qsa,
        moe: moe,
        ple: ple,
    })
}

struct DraftWeights {
    context: Weight,
    context_norm: Buf,
    norm: Buf,
    selector: Weight,
    predecessors: Buf,
    successors: Buf,
    layers: Vec<DraftLayer>,
}

fn load_draft_weights(src: &mut Source, gpu: &mut Gpu, vocab: i64) -> Result<DraftWeights, String> {
    let predecessors = src.raw(gpu, "selector_predecessor.weight", vocab, 256)?;
    let successors = src.raw(gpu, "selector_successor.weight", vocab, 256)?;
    if predecessors.ty != Q8_0 || successors.ty != Q8_0 {
        return Err("the draft's selector codebooks must be Q8_0".to_string());
    }
    let mut layers: Vec<DraftLayer> = Vec::new();
    for l in 0..DRAFT_LAYERS {
        let n = |s: &str| format!("blk.{}.{}", l, s);
        let names = vec![(n("attn_q.weight"), HIDDEN), (n("attn_k.weight"), 256), (n("attn_v.weight"), 256)];
        let qkv = src.joined(gpu, &names, HIDDEN)?;
        let kv = if qkv.parts.len() == 1 {
            vec![(0, qkv.parts[0].1.slice(HIDDEN, 512))]
        } else {
            vec![(0, qkv.parts[1].1), (256, qkv.parts[2].1)]
        };

        layers.push(DraftLayer {
            attn_norm: src.vector(gpu, &n("attn_norm.weight"), HIDDEN, F32)?,
            attn_dynamic: src.weight(gpu, &n("attn_conv_proj.weight"), 512, HIDDEN)?,
            attn_base: src.vector(gpu, &n("attn_conv_base"), 4 * HIDDEN, BF16)?,
            qkv: qkv,
            kv: Joined { parts: kv },
            q_norm: src.vector(gpu, &n("attn_q_norm.weight"), 128, F32)?,
            k_norm: src.vector(gpu, &n("attn_k_norm.weight"), 128, F32)?,
            out: src.weight(gpu, &n("attn_output.weight"), HIDDEN, HIDDEN)?,
            ffn_norm: src.vector(gpu, &n("ffn_norm.weight"), HIDDEN, F32)?,
            ffn_dynamic: src.weight(gpu, &n("ffn_conv_proj.weight"), 512, HIDDEN)?,
            ffn_base: src.vector(gpu, &n("ffn_conv_base"), 4 * HIDDEN, BF16)?,
            // Drafts with a q4_0 feed-forward half are accepted as often, and faster.
            gate: src.narrowed(gpu, &n("ffn_gate.weight"), DRAFT_INTER, HIDDEN)?,
            up: src.narrowed(gpu, &n("ffn_up.weight"), DRAFT_INTER, HIDDEN)?,
            down: src.narrowed(gpu, &n("ffn_down.weight"), HIDDEN, DRAFT_INTER)?,
        });
    }
    Ok(DraftWeights {
        context: src.weight(gpu, "fc.weight", HIDDEN, TAP_WIDTH)?,
        context_norm: src.vector(gpu, "enc.output_norm.weight", HIDDEN, F32)?,
        norm: src.vector(gpu, "output_norm.weight", HIDDEN, F32)?,
        selector: src.weight(gpu, "selector_hidden.weight", 256, HIDDEN)?,
        predecessors: predecessors.buf,
        successors: successors.buf,
        layers: layers,
    })
}

fn load_draft(
    gpu: &mut Gpu, path: &str, block: i64, vocab: i64, chunk: i64, lanes: i64, rows: i64,
) -> Result<Draft, String> {
    let cat = gguf::load(path)?;
    if cat.get_str("general.architecture") != "dflash" {
        return Err(format!("{} is not a DFlash2 draft model", path));
    }
    let taps = cat.get_ints("dflash.target_layers");
    let mut known = taps.len() == TAPS.len();
    for (i, t) in taps.iter().enumerate() {
        known = known && i < TAPS.len() && *t == TAPS[i] as i64;
    }
    if !known || cat.get_int("dflash.block_count", 0) != DRAFT_LAYERS as i64 {
        return Err(format!("{} does not fit this model (target layers {:?})", path, taps));
    }
    let causal = cat.get_int("dflash.attention.causal", 0) != 0;
    let mut src = Source::open(cat)?;
    load_draft_weights(&mut src, gpu, vocab)?;
    src.allocate(gpu)?;
    let w = load_draft_weights(&mut src, gpu, vocab)?;
    src.finish(gpu)?;
    Ok(Draft {
        pso: DraftPipelines {
            advance: gpu.pipeline("jet_dflash_advance")?,
            advance_tree: gpu.pipeline("jet_dflash_advance_tree")?,
            embed: gpu.pipeline("jet_dflash_embed")?,
            ctx_kv: gpu.pipeline("jet_dflash_ctx_kv_store")?,
            ctx_kv_tree: gpu.pipeline("jet_dflash_ctx_kv_store_tree")?,
            conv_prep: gpu.pipeline("jet_dflash_dyn_conv_prep")?,
            conv_resid: gpu.pipeline("jet_dflash_dyn_conv_resid")?,
            conv_resid_norm: gpu.pipeline("jet_dflash_conv_resid_rmsnorm")?,

            swiglu: gpu.pipeline("jet_dflash_swiglu")?,
            gate_up_q4: gpu.pipeline("jet_dflash_tgate_up_swiglu_q4_0")?,
            qk_rope: gpu.pipeline("jet_dflash_qk_rope")?,
            attn: gpu.pipeline(
                if causal { "jet_dflash_sliding_attn_lanes_causal" } else { "jet_dflash_sliding_attn_lanes" },
            )?,
            attn_heads: if causal { 0 } else { gpu.pipeline("jet_dflash_sliding_attn_heads")? },
            select: gpu.pipeline("jet_dflash_select_tree")?,
        },
        context: w.context,
        context_norm: w.context_norm,
        norm: w.norm,
        selector: w.selector,
        predecessors: w.predecessors,
        successors: w.successors,
        layers: w.layers,
        block: block,
        taps: gpu.alloc(chunk * TAP_WIDTH * 2, true)?,
        ctx: gpu.alloc(chunk * HIDDEN * 2, true)?,
        ctx_normed: gpu.alloc(chunk * HIDDEN * 2, true)?,
        ctx_kv: gpu.alloc(DRAFT_LAYERS as i64 * chunk * 512 * 2, true)?,
        x: gpu.alloc(rows * HIDDEN * 2, true)?,
        normed: gpu.alloc(rows * HIDDEN * 2, true)?,
        dynamic: gpu.alloc(rows * 512 * 2, true)?,
        conv: gpu.alloc(rows * HIDDEN * 2, true)?,
        qkv: gpu.alloc(rows * DRAFT_QKV * 2, true)?,
        queries: gpu.alloc(rows * HIDDEN * 2, true)?,
        keys: gpu.alloc(rows * 256 * 2, true)?,
        values: gpu.alloc(rows * 256 * 2, true)?,
        attn: gpu.alloc(rows * HIDDEN * 2, true)?,
        mid: gpu.alloc(rows * HIDDEN * 2, true)?,
        residual: gpu.alloc(rows * HIDDEN * 2, true)?,
        gate: gpu.alloc(rows * DRAFT_INTER * 2, true)?,
        up: gpu.alloc(rows * DRAFT_INTER * 2, true)?,
        swiglu: gpu.alloc(rows * DRAFT_INTER * 2, true)?,
        down: gpu.alloc(rows * HIDDEN * 2, true)?,
        hidden: gpu.alloc(rows * HIDDEN * 2, true)?,
        selected: gpu.alloc(rows * 256 * 4, true)?,
        positions: gpu.alloc(lanes * 4, true)?,
        anchors: gpu.alloc(lanes * 4, true)?,
        kept: gpu.alloc(lanes * 4, true)?,
        paths: gpu.alloc(lanes * 4, true)?,
        logits: gpu.alloc(rows * vocab * 4, true)?,
        trees: gpu.alloc(lanes * (TREE_FIELDS * VERIFY_ROWS + 1) * 4, false)?,
    })
}

fn allocate_scratch(gpu: &Gpu, chunk: i64, batch: i64, vocab: i64, kv_ctx: i64) -> Result<Scratch, String> {
    let stash = std::cmp::max(LAYERS as i64 * batch, chunk);
    let routes = chunk * TOP_K;
    // Each sequence of a pass starts a block of its own; with more than 16 rows a sequence, that is at most twice as many.
    let blocks = ceil_div(chunk, 8);
    let srows = |bytes: i64| gpu.alloc(chunk * bytes, false);
    let prows = |bytes: i64| gpu.alloc(chunk * bytes, true);
    let tiles = EXPERTS + routes / 32 + 1;
    let arrived = gpu.alloc(256, false)?;
    ffi::m4_zero(gpu.ctx, arrived.id, 0, 256);
    let zero_state = gpu.alloc(GDN_STATE_ELEMENTS * 4, true)?;
    Ok(Scratch {
        zero_state: zero_state,
        tokens: srows(4)?,
        parents: srows(4)?,
        ancestors: srows(4)?,
        positions: srows(12)?,
        block_positions: srows(12)?,
        ple_raw: srows(16 * 72)?,
        ple_ahead: srows(16 * 72)?,
        ple_rows: prows(HIDDEN * 2)?,
        ple_key: prows(WIDTH * 2)?,
        ple_value: prows(HIDDEN * 2)?,
        ple_gate: prows(32)?,
        streams: prows(WIDTH * 2)?,
        last_streams: gpu.alloc(batch * WIDTH * 2, true)?,
        hc_sums: gpu.alloc(std::cmp::max(HYPER_ROWS * HC_SLICES * (RANK + 8), chunk * 16 * RANK) * 4, true)?,
        hc_squares: gpu.alloc(HYPER_ROWS * HC_SLICES * 4, true)?,
        hc_factors: gpu.alloc(std::cmp::max(HYPER_ROWS, chunk) * 16, true)?,
        normalized: prows(WIDTH * 2)?,
        low: prows(RANK * 4)?,
        low_act: prows(RANK * 2)?,
        gate: prows(WIDTH * 2)?,
        hidden: prows(HIDDEN * 2)?,
        branch: prows(HIDDEN * 2)?,
        alpha: prows(16)?,
        qkv: prows(GDN_WIDTH * 2)?,
        y: prows(WIDTH * 2)?,
        gates: [gpu.alloc(stash * GATES * 2, true)?, gpu.alloc(stash * GATES * 2, true)?],
        gdn_keys: gpu.alloc(blocks * 131072, true)?,
        gdn_solutions: gpu.alloc(blocks * 67584, true)?,
        mixed: prows(4096 * 2)?,
        kv: prows(2048)?,
        queries: prows(4096 * 2)?,
        index_q: prows(1024)?,
        index_k: prows(256)?,
        index_queries: prows(1024)?,
        scores: gpu.alloc(std::cmp::min(chunk * kv_ctx, 128 << 20), true)?,
        lists: prows((TOP_BLOCKS + 2) * 4)?,
        qsa_split_partials: gpu.alloc(batch * 16 * QSA_SPLITS * QSA_PART_BYTES, true)?,
        ids: prows(TOP_K * 4)?,
        weights: prows(TOP_K * 4)?,
        counts: gpu.alloc(LAYERS as i64 * EXPERTS * 4, false)?,
        router: prows(EXPERTS * 4)?,
        shared_logit: prows(4)?,
        shared_weight: prows(4)?,
        shared_mid: prows(INTER * 2)?,
        shared: prows(HIDDEN * 4)?,
        mid: gpu.alloc(std::cmp::max(routes * INTER * 2, tiles * 16384), true)?,
        shared_mid_scales: gpu.alloc(ceil_div(chunk, 32) * 4096, true)?,
        mid_scales: gpu.alloc(tiles * 4096, true)?,
        arrived: arrived,
        grouped: prows(TOP_K * 4)?,
        route_pos: prows(TOP_K * 4)?,
        tiles: gpu.alloc(tiles * 16, true)?,
        args: gpu.alloc(24, true)?,
        // bf16, or f32 for the few rows of an exact pass.
        expert_out: gpu.alloc(std::cmp::max(chunk * 2, VERIFY_ROWS * 4) * TOP_K * HIDDEN, true)?,
        logits: gpu.alloc(batch * vocab * 4, false)?,
        selected: gpu.alloc(batch * 4, false)?,
        candidates: gpu.alloc(batch * SHARDS * CANDIDATE_BYTES, true)?,
        shard_z: gpu.alloc(batch * SHARDS * 4, true)?,
        penalty_meta: gpu.alloc(batch * 32, false)?,
        penalty_entries: gpu.alloc(batch * MAX_PENALTY_UNIQUE as i64 * 8, false)?,
    })
}

impl Engine {
    pub fn load(cfg: &JetConfig) -> Result<Engine, String> {
        let cat = gguf::load(&cfg.model_path)?;
        if cat.paths.is_empty() {
            return Err(format!("{}: the name says the model was split into 0 parts", cfg.model_path));
        }
        let arch = cat.get_str("general.architecture");
        if arch != "qwen4exp" || cat.get_int("qwen4exp.embedding_length", 0) != HIDDEN {
            return Err(format!("{}: unsupported model (architecture '{}')", cfg.model_path, arch));
        }
        let ctx = ffi::m4_init(&metallib_path()?);
        if ctx <= 0 {
            return Err("cannot start Metal 4; it needs an M5 or later and macOS 26.4 or later".to_string());
        }
        let mut ple_table: i64 = 0;
        match Engine::build(cfg, cat, ctx, &mut ple_table) {
            Ok(e) => Ok(e),
            Err(e) => {
                if ple_table > 0 {
                    ffi::ple_close(ple_table);
                }
                ffi::m4_shutdown(ctx);
                Err(e)
            }
        }
    }

    /// `opened` gets the n-gram table's handle as soon as it is open, so that the caller can close it after an error.
    fn build(cfg: &JetConfig, cat: TensorCatalog, ctx: i64, opened: &mut i64) -> Result<Engine, String> {
        let none = vec![0i64; 64];
        let mut gpu = Gpu {
            ctx: ctx,
            gemv: none.clone(),
            gemm: none.clone(),
            narrow: none.clone(),
            prefill: none.clone(),
            shared_gate_up: none.clone(),
            shared_down: none.clone(),
            shared_gate_up_batch: none.clone(),
            shared_down_batch: none.clone(),
            gate_up: none.clone(),
            down: none.clone(),
            gate_up_split: none.clone(),
            down_split: none.clone(),
            fused_moe: HashMap::new(),
            int8: none.clone(),
            int8_shared_gate_up: 0,
            int8_shared_down: 0,
            int8_gate_up: none.clone(),
            int8_down: none,
            round: 0,
            codes: Buf { id: 0, off: 0 },
            scales: Buf { id: 0, off: 0 },

            eps: ffi::f32_bits(0.000001),
            theta: ffi::f32_bits(10000000.0),
            profile: std::env::var("JET_PROFILE").unwrap_or(String::new()) == "1",
        };
        if gpu.profile && ffi::m4_profile_start(ctx) != 0 {
            return Err("JET_PROFILE: this GPU gives no timestamps".to_string());
        }
        let t_build0 = ffi::now_ns();
        let _ = ffi::m4_precompile_pipelines(ctx, concat!(
            "jet_quant_act_int8,jet_tmoe_shared_gate_up_int8_q8_0,jet_tmoe_shared_down_int8_q8_0,",
            "jet_embed_gather_hc_init,jet_row_copy_vec4,jet_rmsnorm_bf16,jet_argmax_vocab,jet_apply_penalties,",
            "jet_sample_shard_topk,jet_sample_shard_topk_full,jet_sample_shard_topk_narrow,",
            "jet_sample_topkp_full,jet_hc_norm_combine,jet_hc_low_silu,jet_hc_mix_apply_bf16,jet_hc_final_collapse_bf16,",
            "jet_hc_combine,jet_hc_down_aligned_q8_0,jet_hc_down_reduce_silu,jet_hc_up_mix_aligned_q8_0,jet_hc_up_mix_wide_q8_0,",
            "jet_hc_norm_factors_int8,jet_hc_down_int8_q8_0,jet_hc_down_int8_split_q8_0,jet_hc_up_mix_int8_q8_0,",
            "jet_ple_dequant_rows,jet_ple_gate,jet_ple_gate_conv_inject,jet_ple_gate_conv_inject_tree,",
            "jet_gdn_conv_silu_prefill,jet_gdn_conv_decode_lanes,jet_gdn_conv_decode_tree_lanes,jet_gdn_conv_decode_lanes_bf16,jet_gdn_conv_decode_tree_lanes_bf16,jet_gdn_prefill_solve,",
            "jet_gdn_prefill_scan,jet_qsa_qkv_prep_lanes_fused,jet_qsa_indexer_prep_lanes,jet_qsa_indexer_select_lanes,",
            "jet_qsa_indexer_select_tree_lanes,jet_qsa_decode_attn_lanes,jet_qsa_decode_attn_tree_lanes,",
            "jet_qsa_decode_attn_splitk_lanes,jet_qsa_decode_attn_tree_splitk_lanes,jet_qsa_decode_splitk_merge_lanes,",
            "jet_tree_compact_rows,jet_qsa_tree_compact_kv,jet_qsa_prefill_attn,jet_tmoe_route,",
            "jet_tmoe_router_and_route,jet_moe_topk,jet_tmoe_topk,jet_moe_group,jet_moe_combine,",
            "jet_repack_q8_0,jet_repack_q4_0,jet_repack_q6_k,jet_repack_iq4_xs,jet_repack_iq3_xxs,",
            "jet_repack_q8_to_q4_0,jet_repack_f32_to_bf16,jet_hc_repack_q8_0,",
            "jet_tgemm_q6_k_argmax_partial,jet_tgemm_q6_k_argmax_partial_batch,jet_argmax_partials,jet_dflash_tgate_up_swiglu_q4_0,jet_tmoe_shared_gate_up_batch_q8_0,jet_tmoe_shared_down_batch_q8_0,",
            "jet_tgemv_q8_0,jet_tgemm_q8_0,jet_tgemm_narrow_q8_0,jet_tprefill_q8_0,jet_tprefill_int8_q8_0,",
            "jet_tgemv_q4_0,jet_tgemm_q4_0,jet_tgemm_narrow_q4_0,jet_tprefill_q4_0,jet_tprefill_int8_q4_0,",
            "jet_tgemv_q6_k,jet_tgemm_q6_k,jet_tprefill_q6_k,",
            "jet_tgemv_iq4_xs,jet_tgemm_iq4_xs,jet_tprefill_iq4_xs,jet_tprefill_int8_iq4_xs,",
            "jet_tgemv_iq3_xxs,jet_tgemm_iq3_xxs,jet_tprefill_iq3_xxs,jet_tprefill_int8_iq3_xxs,",
            "jet_gemv_bf16,jet_gemm_mpp_bf16,jet_gemm_narrow_bf16,jet_prefill_mpp_bf16,",
            "jet_tmoe_shared_gate_up_q8_0,jet_tmoe_shared_down_q8_0,",
            "jet_tmoe_gate_up_batched_iq3_xxs,jet_tmoe_down_batched_iq3_xxs,jet_tmoe_gate_up_split_iq3_xxs,jet_tmoe_down_split_iq3_xxs,",
            "jet_tmoe_gate_up_int8_iq3_xxs,jet_tmoe_down_int8_iq3_xxs,",
            "jet_tmoe_gate_up_batched_iq4_xs,jet_tmoe_down_batched_iq4_xs,jet_tmoe_gate_up_split_iq4_xs,jet_tmoe_down_split_iq4_xs,",
            "jet_dflash_advance,jet_dflash_advance_tree,jet_dflash_embed,jet_dflash_ctx_kv_store,",
            "jet_dflash_ctx_kv_store_tree,jet_dflash_dyn_conv_prep,jet_dflash_dyn_conv_resid,",
            "jet_dflash_conv_resid_rmsnorm,jet_dflash_swiglu,jet_dflash_qk_rope,",
            "jet_dflash_sliding_attn_lanes,jet_dflash_sliding_attn_heads,jet_dflash_select_tree"
        ));
        gpu.round = gpu.pipeline("jet_quant_act_int8")?;
        gpu.int8_shared_gate_up = gpu.pipeline("jet_tmoe_shared_gate_up_int8_q8_0")?;
        gpu.int8_shared_down = gpu.pipeline("jet_tmoe_shared_down_int8_q8_0")?;
        let pso = Pipelines {
            embed: gpu.pipeline("jet_embed_gather_hc_init")?,
            row_copy: gpu.pipeline("jet_row_copy_vec4")?,
            rmsnorm: gpu.pipeline("jet_rmsnorm_bf16")?,
            argmax: gpu.pipeline("jet_argmax_vocab")?,
            head_argmax_partial: gpu.pipeline("jet_tgemm_q6_k_argmax_partial")?,
            head_argmax_partial_batch: gpu.pipeline("jet_tgemm_q6_k_argmax_partial_batch")?,
            argmax_partials: gpu.pipeline("jet_argmax_partials")?,
            penalties: gpu.pipeline("jet_apply_penalties")?,
            shard_topk: gpu.pipeline("jet_sample_shard_topk")?,
            shard_topk_full: gpu.pipeline("jet_sample_shard_topk_full")?,
            shard_topk_narrow: gpu.pipeline("jet_sample_shard_topk_narrow")?,
            topkp_full: gpu.pipeline("jet_sample_topkp_full")?,
            hc_norm: gpu.pipeline("jet_hc_norm_combine")?,
            hc_low: gpu.pipeline("jet_hc_low_silu")?,
            hc_mix: gpu.pipeline("jet_hc_mix_apply_bf16")?,
            hc_final: gpu.pipeline("jet_hc_final_collapse_bf16")?,
            hc_combine: gpu.pipeline("jet_hc_combine")?,
            hc_down: gpu.pipeline("jet_hc_down_aligned_q8_0")?,
            hc_reduce: gpu.pipeline("jet_hc_down_reduce_silu")?,
            hc_up: gpu.pipeline("jet_hc_up_mix_aligned_q8_0")?,
            hc_up_wide: gpu.pipeline("jet_hc_up_mix_wide_q8_0")?,
            hc_factors_int8: gpu.pipeline("jet_hc_norm_factors_int8")?,
            hc_down_int8: gpu.pipeline("jet_hc_down_int8_q8_0")?,
            hc_down_int8_split: gpu.pipeline("jet_hc_down_int8_split_q8_0")?,
            hc_up_int8: gpu.pipeline("jet_hc_up_mix_int8_q8_0")?,
            ple_dequant: gpu.pipeline("jet_ple_dequant_rows")?,
            ple_gate: gpu.pipeline("jet_ple_gate")?,
            ple_inject: gpu.pipeline("jet_ple_gate_conv_inject")?,
            ple_inject_tree: gpu.pipeline("jet_ple_gate_conv_inject_tree")?,
            conv_prefill: gpu.pipeline("jet_gdn_conv_silu_prefill")?,
            gdn_lanes: gpu.pipeline(if cfg.state_format == StateFormat::Bf16 { "jet_gdn_conv_decode_lanes_bf16" } else { "jet_gdn_conv_decode_lanes" })?,
            gdn_tree: gpu.pipeline(if cfg.state_format == StateFormat::Bf16 { "jet_gdn_conv_decode_tree_lanes_bf16" } else { "jet_gdn_conv_decode_tree_lanes" })?,
            gdn_solve: gpu.pipeline("jet_gdn_prefill_solve")?,
            gdn_scan: gpu.pipeline("jet_gdn_prefill_scan")?,
            qkv_lanes: gpu.pipeline("jet_qsa_qkv_prep_lanes_fused")?,
            indexer_lanes: gpu.pipeline("jet_qsa_indexer_prep_lanes")?,
            select_lanes: gpu.pipeline("jet_qsa_indexer_select_lanes")?,
            select_tree: gpu.pipeline("jet_qsa_indexer_select_tree_lanes")?,
            attn_lanes: gpu.pipeline("jet_qsa_decode_attn_lanes")?,
            attn_tree: gpu.pipeline("jet_qsa_decode_attn_tree_lanes")?,
            attn_split: gpu.pipeline("jet_qsa_decode_attn_splitk_lanes")?,
            attn_split_tree: gpu.pipeline("jet_qsa_decode_attn_tree_splitk_lanes")?,
            attn_merge: gpu.pipeline("jet_qsa_decode_splitk_merge_lanes")?,
            compact_rows: gpu.pipeline("jet_tree_compact_rows")?,
            compact_kv: gpu.pipeline("jet_qsa_tree_compact_kv")?,
            attn_prefill: gpu.pipeline("jet_qsa_prefill_attn")?,
            route: gpu.pipeline("jet_tmoe_route")?,
            router: gpu.pipeline("jet_tmoe_router_and_route")?,
            topk: gpu.pipeline("jet_moe_topk")?,
            topk_wide: gpu.pipeline("jet_tmoe_topk")?,
            group: gpu.pipeline("jet_moe_group")?,
            combine: gpu.pipeline("jet_moe_combine")?,
        };
        let t_pso = ffi::now_ns();
        if gpu.profile { eprintln!("jet: startup: pso {:.0} ms", (t_pso - t_build0) as f64 / 1e6); }
        // The n-gram table stays on disk; its rows are read on demand and cached.
        let table = cat.tensor("per_layer_token_embd.weight")?;
        if table.ggml_type != 20 || table.dims.len() < 2 || table.dims[0] != 128 {
            return Err("the n-gram table must be IQ4_NL with 128 columns".to_string());
        }
        let ple_table = ffi::ple_open(
            &cat.paths[table.file_idx as usize], table.offset as i64, table.dims[1] as i64, 72, cfg.ple_cache_mb << 20,
        );
        if ple_table <= 0 {
            return Err(format!("cannot open {}", cat.paths[table.file_idx as usize]));
        }
        *opened = ple_table;
        let multipliers = cat.get_u64s("qwen4exp.ple.layer_multipliers");
        let offsets = cat.get_u64s("qwen4exp.ple.head_offsets");
        let vocabs = cat.get_u64s("qwen4exp.ple.head_vocab_sizes");
        if multipliers.len() != 3 || offsets.len() != 16 || vocabs.len() != 16 {
            return Err("the model has no usable n-gram hash tables".to_string());
        }
        let ple_eos = cat.get_int("qwen4exp.ple.eos_token_id", 248044);
        let native_ctx = cat.get_int("qwen4exp.context_length", 1048576);
        let vocab = match cat.tensor("token_embd.weight")?.dims.get(1) {
            Some(d) => *d as i64,
            None => return Err("tensor 'token_embd.weight' must have 2 dimensions".to_string()),
        };

        let mut src = Source::open(cat)?;
        load_model(&mut src, &mut gpu, vocab)?;
        src.allocate(&gpu)?;
        let w = load_model(&mut src, &mut gpu, vocab)?;
        src.finish(&gpu)?;

        let max_ctx = std::cmp::min(cfg.max_ctx, native_ctx);
        let kv_ctx = ceil_div(max_ctx + VERIFY_ROWS, 64) * 64;
        // Keep full 1024-row prefill chunks for dense prompts; only cap chunk size when sparse block scoring runs.
        let chunk = CHUNK_ROWS;
        let sparse_chunk = std::cmp::max(64, std::cmp::min(CHUNK_ROWS, (128 << 20) / kv_ctx / 64 * 64));
        let block = std::cmp::max(2, std::cmp::min(cfg.draft_block_size, VERIFY_ROWS));
        let lanes = std::cmp::min(cfg.max_concurrent, BATCH_ROWS / std::cmp::min(block, BATCH_BLOCK));
        let batch = std::cmp::min(lanes * std::cmp::max(block, 16), BATCH_ROWS);
        let s = allocate_scratch(&gpu, chunk, batch, vocab, kv_ctx)?;
        // The widest inputs are those of the draft's context.
        gpu.codes = gpu.alloc(chunk * TAP_WIDTH, true)?;
        gpu.scales = gpu.alloc(chunk * TAP_WIDTH / 4, true)?;
        let t_model = ffi::now_ns();
        if gpu.profile { eprintln!("jet: startup: model+scratch {:.0} ms", (t_model - t_pso) as f64 / 1e6); }
        let draft = if cfg.use_draft && !cfg.draft_path.is_empty() {
            Some(load_draft(&mut gpu, &cfg.draft_path, block, vocab, chunk, lanes, batch)?)
        } else {
            None
        };
        let mut slots: Vec<Slot> = Vec::new();
        for _ in 0..cfg.max_concurrent {
            slots.push(Slot {
                bufs: None,
                tokens: Vec::new(),
                lookup: LookupIndex::new(),
                next: -1,
                proposals: Vec::new(),
                parents: Vec::new(),
                proposal_odds: Vec::new(),
                fetched: Vec::new(),

                prompt: Vec::new(),
                pictures: Vec::new(),
                generated: Vec::new(),
                sampler: Sampler::new(SamplingParams::default()),
                state_at: 0,
                conv_at: 0,
                conv_row: 0,
                index_row: 0,
                saved: 0,
                indexed: false,
                ema_kept: 16.0,
            });
        }
        let eyes = if cfg.mmproj_path.is_empty() { None } else { Some(VisionEncoder::load(ctx, &cfg.mmproj_path)?) };
        let pixels = gpu.alloc(if eyes.is_some() { IMAGE_MAX_PIXELS * 3 } else { 256 }, false)?;
        let mut engine = Engine {
            gpu: gpu,
            pso: pso,
            embedding: w.embedding,
            head: w.head,
            final_hyper: w.final_hyper,
            mixer_hyper: w.mixer_hyper,
            ffn_hyper: w.ffn_hyper,
            gdn: w.gdn,
            qsa: w.qsa,
            moe: w.moe,
            ple: w.ple,
            ple_table: ple_table,
            ple_multipliers: ffi::pack_u64_slice(&multipliers),
            ple_offsets: ffi::pack_u64_slice(&offsets),
            ple_vocabs: ffi::pack_u64_slice(&vocabs),
            ple_eos: ple_eos,
            draft: draft,
            vision: eyes,
            pixels: pixels,
            s: s,
            slots: slots,
            pending: Vec::new(),
            gates_at: 0,
            pending_blits: Vec::new(),
            zero_state_ready: false,
            ahead: None,
            vocab: vocab,
            max_ctx: max_ctx,
            kv_ctx: kv_ctx,
            chunk: chunk,
            sparse_chunk: sparse_chunk,
            batch: batch,
            moe_packed: w.moe.iter().all(|m| m.gate.packed),
            kv_format: match cfg.kv_format {
                KvFormat::Bf16 => 0,
                KvFormat::Int8 => 1,
                KvFormat::Nvfp4 => 2,
            },
            half_state: cfg.state_format == StateFormat::Bf16,
            nodes: cfg.draft_nodes,
            min_prob: cfg.draft_min_prob,
            times: Vec::new(),

            stats: Stats::default(),
        };
        let ws = ffi::m4_working_set_bytes(ctx);
        if ws > 0 {
            let open_n = std::cmp::min(cfg.max_concurrent, 8);
            let slot_est = engine.estimate_slot_bytes();
            let model_est = std::fs::metadata(&cfg.model_path).map(|m| m.len() as i64).unwrap_or(0);
            let full_est = model_est + slot_est * open_n;
            if full_est > ws {
                eprintln!(
                    "jet: note: model + {} slots at ctx {} needs ~{:.1} GiB (GPU working set {:.1} GiB); lower --ctx-size or --parallel if memory is tight",
                    open_n,
                    max_ctx,
                    full_est as f64 / 1073741824.0,
                    ws as f64 / 1073741824.0
                );
            }
        }
        let t_draft = ffi::now_ns();
        if engine.gpu.profile { eprintln!("jet: startup: draft {:.0} ms", (t_draft - t_model) as f64 / 1e6); }
        // Opened up front: getting this memory takes long enough to stall the running answers.
        for slot in 0..std::cmp::min(cfg.max_concurrent, 8) as usize {
            engine.open_slot(slot)?;
        }
        ffi::m4_commit_residency(ctx);
        if engine.gpu.profile { eprintln!("jet: startup: slots+residency {:.0} ms", (ffi::now_ns() - t_draft) as f64 / 1e6); }
        Ok(engine)
    }

    pub fn close(self) {
        for t in self.times.iter() {
            let ms = |ns: i64| ns as f64 / t.passes as f64 / 1000000.0;
            let mut total: i64 = 0;
            for ns in t.gpu.iter() {
                total += *ns;
            }
            eprintln!(
                "jet: profile: {}: {} passes; ms per pass: table {:.2}, encode {:.2}, wait {:.2}; GPU {:.2}",
                t.shape, t.passes, ms(t.table), ms(t.encode), ms(t.wait), ms(total)
            );
            for (i, ns) in t.gpu.iter().enumerate() {
                eprintln!("jet: profile:   {:<14} {:>8.3} ms {:>5.1}%", PHASES[i], ms(*ns), *ns as f64 * 100.0 / total as f64);
            }
        }
        ffi::ple_close(self.ple_table);
        ffi::m4_shutdown(self.gpu.ctx);
    }

    /// Adds the times of the pass that just ran to those of its shape.
    fn record_times(&mut self, shape: String, table: i64) {
        let ctx = self.gpu.ctx;
        let mut i: usize = 0;
        while i < self.times.len() && self.times[i].shape != shape {
            i += 1;
        }
        if i == self.times.len() {
            let gpu = vec![0i64; PHASES.len()];
            self.times.push(PassTimes { shape: shape, passes: 0, gpu: gpu, table: 0, encode: 0, wait: 0 });
        }
        let t = &mut self.times[i];
        t.passes += 1;
        t.table += table;
        t.encode += ffi::m4_profile_encode_ns(ctx);
        t.wait += ffi::m4_profile_wait_ns(ctx);
        for p in 0..PHASES.len() {
            t.gpu[p] += ffi::m4_profile_phase_ns(ctx, p as i64);
        }
    }

    pub fn max_ctx(&self) -> i64 {
        self.max_ctx
    }

    pub fn drafting(&self) -> bool {
        self.draft.is_some()
    }

    /// Sequences that one `step` can take.
    pub fn lanes(&self) -> usize {
        match &self.draft {
            Some(d) => (self.batch / std::cmp::min(d.block, BATCH_BLOCK)) as usize,
            None => self.batch as usize,
        }
    }

    // ---- Sequence state ----

    fn state_bytes(&self) -> i64 {
        GDN_STATE_ELEMENTS * (if self.half_state { 2 } else { 4 })
    }

    fn kv_entry_bytes(&self) -> i64 {
        match self.kv_format {
            0 => 512,
            1 => 256,
            _ => 128,
        }
    }

    fn open_slot(&mut self, slot: usize) -> Result<(), String> {
        if self.slots[slot].bufs.is_some() {
            return Ok(());
        }
        let g = &self.gpu;
        let kv_cap = std::cmp::min(self.kv_ctx, INITIAL_KV_CAP);
        let entries = self.qsa.len() as i64 * 2 * kv_cap * 2;
        let gdn = self.gdn.len() as i64;
        let state = gdn * self.state_bytes();
        let conv = gdn * (3 + VERIFY_ROWS) * WIDTH * 2;
        let ple = (9 + VERIFY_ROWS) * WIDTH * 2;
        let ring = if self.draft.is_some() { DRAFT_LAYERS as i64 * 2 * DRAFT_WINDOW * 128 * 2 } else { 256 };
        let qsa = self.qsa.len() as i64;
        let index_tail = qsa * (3 + VERIFY_ROWS) * 256;
        let index_blocks = qsa * (kv_cap / 4) * 256;
        let bufs = SlotBuffers {
            kv_cap: kv_cap,
            kv: g.alloc(entries * self.kv_entry_bytes(), true)?,
            kv_scale: g.alloc(if self.kv_format == 0 { 256 } else { entries * 4 }, true)?,
            kv_block_scale: g.alloc(if self.kv_format == 2 { entries * 16 } else { 256 }, true)?,
            index_tail: [g.alloc(index_tail, true)?, g.alloc(index_tail, true)?],
            index_blocks: g.alloc(index_blocks, true)?,
            state: [g.alloc(state, true)?, g.alloc(state, true)?],
            conv: [g.alloc(conv, true)?, g.alloc(conv, true)?],
            ple: [g.alloc(ple, true)?, g.alloc(ple, true)?],
            draft_keys: g.alloc(ring, true)?,
            draft_values: g.alloc(ring, true)?,
            ple_next: g.alloc(VERIFY_ROWS * PLE_ROW_BYTES, false)?,
            saved_state: g.alloc(state, true)?,
            saved_conv: g.alloc(gdn * 3 * WIDTH * 2, true)?,
            saved_ple: g.alloc(9 * WIDTH * 2, true)?,
            saved_index_tail: g.alloc(qsa * 3 * 256, true)?,
            saved_draft_keys: g.alloc(ring, true)?,
            saved_draft_values: g.alloc(ring, true)?,
        };
        self.slots[slot].bufs = Some(bufs);
        Ok(())
    }

    fn bufs(&self, slot: usize) -> &SlotBuffers {
        self.slots[slot].bufs.as_ref().expect("the sequence is open")
    }

    /// Grows a slot's QSA KV cache and sparse indexer blocks on demand up to `self.kv_ctx`.
    fn ensure_kv_cap(&mut self, slot: usize, needed: i64) -> Result<(), String> {
        let old_cap = self.bufs(slot).kv_cap;
        if needed <= old_cap || old_cap >= self.kv_ctx {
            return Ok(());
        }
        let new_cap = std::cmp::min(self.kv_ctx, std::cmp::max(old_cap * 2, ceil_div(needed, 64) * 64));
        let qsa = self.qsa.len() as i64;
        let new_entries = qsa * 2 * new_cap * 2;
        let entry = self.kv_entry_bytes();
        let new_kv = self.gpu.alloc(new_entries * entry, true)?;
        let new_kv_scale = self.gpu.alloc(if self.kv_format == 0 { 256 } else { new_entries * 4 }, true)?;
        let new_kv_block_scale = self.gpu.alloc(if self.kv_format == 2 { new_entries * 16 } else { 256 }, true)?;
        let new_index_blocks = self.gpu.alloc(qsa * (new_cap / 4) * 256, true)?;
        let used = std::cmp::max(self.slots[slot].tokens.len(), self.slots[slot].saved) as i64;
        let old_kv = self.bufs(slot).kv;
        let old_kv_scale = self.bufs(slot).kv_scale;
        let old_kv_block_scale = self.bufs(slot).kv_block_scale;
        let old_index_blocks = self.bufs(slot).index_blocks;
        let ctx = self.gpu.ctx;
        if used > 0 {
            ffi::m4_commit_residency(ctx);
            if ffi::m4_cmd_begin(ctx) != 0 {
                return Err("cannot start KV growth copy".to_string());
            }
            for q in 0..qsa {
                for kv_kind in 0..2 {
                    for h in 0..2 {
                        let old_e = ((q * 2 + kv_kind) * 2 + h) * old_cap;
                        let new_e = ((q * 2 + kv_kind) * 2 + h) * new_cap;
                        if ffi::m4_cmd_copy(ctx, old_kv.id, old_e * entry, new_kv.id, new_e * entry, used * entry) != 0 {
                            return Err("cannot copy KV cache during growth".to_string());
                        }
                        if self.kv_format != 0 {
                            if ffi::m4_cmd_copy(ctx, old_kv_scale.id, old_e * 4, new_kv_scale.id, new_e * 4, used * 4) != 0 {
                                return Err("cannot copy KV scales during growth".to_string());
                            }
                        }
                        if self.kv_format == 2 {
                            if ffi::m4_cmd_copy(ctx, old_kv_block_scale.id, old_e * 16, new_kv_block_scale.id, new_e * 16, used * 16) != 0 {
                                return Err("cannot copy KV block scales during growth".to_string());
                            }
                        }
                    }
                }
                let used_blocks = used / 4;
                if used_blocks > 0 {
                    if ffi::m4_cmd_copy(ctx, old_index_blocks.id, q * (old_cap / 4) * 256, new_index_blocks.id, q * (new_cap / 4) * 256, used_blocks * 256) != 0 {
                        return Err("cannot copy QSA index blocks during growth".to_string());
                    }
                }
            }
            if ffi::m4_cmd_commit_and_wait(ctx) < 0 {
                return Err("KV growth copy failed".to_string());
            }
        }
        {
            let b = self.slots[slot].bufs.as_mut().expect("the sequence is open");
            b.kv_cap = new_cap;
            b.kv = new_kv;
            b.kv_scale = new_kv_scale;
            b.kv_block_scale = new_kv_block_scale;
            b.index_blocks = new_index_blocks;
        }
        ffi::m4_free_buffer(ctx, old_kv.id);
        ffi::m4_free_buffer(ctx, old_kv_scale.id);
        ffi::m4_free_buffer(ctx, old_kv_block_scale.id);
        ffi::m4_free_buffer(ctx, old_index_blocks.id);
        ffi::m4_commit_residency(ctx);
        Ok(())
    }

    /// An image file as part of a prompt.
    pub fn look(&self, file: Vec<u8>) -> Result<Picture, String> {
        if self.vision.is_none() {
            return Err("image input needs a vision projector (--mmproj)".to_string());
        }
        let size = ffi::vision_decode(
            self.gpu.ctx, &file, IMAGE_CELL, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, self.pixels.id,
        );
        if size == -2 {
            return Err("the image is too large or too narrow".to_string());
        }
        if size <= 0 {
            return Err("the image cannot be decoded".to_string());
        }
        let mut hash: u64 = 14695981039346656037;
        for b in file.iter() {
            hash = (hash ^ *b as u64).wrapping_mul(1099511628211);
        }
        let (cols, lines) = ((size >> 32) / IMAGE_CELL, (size & 0xFFFFFFFF) / IMAGE_CELL);
        Ok(Picture { file: file, hash: hash, cols: cols, lines: lines, at: 0, embedding: None })
    }

    /// Runs the vision model over the pictures that have tokens after the first `keep` of the prompt.
    fn encode_pictures(&mut self, pictures: &mut Vec<Picture>, keep: i64) -> Result<(), String> {
        for p in pictures.iter_mut() {
            if p.at + p.rows() <= keep {
                continue;
            }
            let to = self.gpu.alloc(p.rows() * HIDDEN * 2, false)?;
            p.embedding = Some(to);
            let rows = match self.vision.as_mut() {
                Some(v) => v.encode_image(&p.file, to.id, to.off)?,
                None => return Err("the vision projector is not loaded".to_string()),
            };
            if rows != p.rows() {
                return Err(format!("an image has {} rows, expected {} x {}", rows, p.cols, p.lines));
            }
        }
        Ok(())
    }

    /// Frees what the vision model made of a slot's pictures.
    fn forget_pictures(&mut self, slot: usize) {
        for p in self.slots[slot].pictures.iter_mut() {
            if let Some(b) = p.embedding.take() {
                ffi::m4_free_buffer(self.gpu.ctx, b.id);
            }
        }
    }

    /// The rotary position (time, height, width) of a slot's token. Text counts all three up together. The tokens of a
    /// picture spread over its lines and columns, and the text after it goes on past the longer side.
    fn rotary(&self, slot: usize, token: i64) -> [i64; 3] {
        let mut skipped: i64 = 0;
        for p in self.slots[slot].pictures.iter() {
            if token < p.at {
                break;
            }
            let start = p.at + skipped;
            if token < p.at + p.rows() {
                return [start, start + (token - p.at) / p.cols, start + (token - p.at) % p.cols];
            }
            skipped += std::cmp::max(p.cols, p.lines) - p.rows();
        }
        [token + skipped, token + skipped, token + skipped]
    }

    /// How many tokens of `prompt` this slot already holds in a state it can continue from.
    pub fn reusable(&self, slot: usize, prompt: &Vec<i64>, pictures: &Vec<Picture>) -> usize {
        let s = &self.slots[slot];
        // All images have the same tokens: those of the first other one are not the same.
        let mut end = prompt.len();
        for i in 0..std::cmp::max(pictures.len(), s.pictures.len()) {
            if i < pictures.len() && i < s.pictures.len() && pictures[i].is(&s.pictures[i]) {
                continue;
            }
            for list in [pictures, &s.pictures] {
                if i < list.len() {
                    end = std::cmp::min(end, list[i].at as usize);
                }
            }
            break;
        }
        let mut same: usize = 0;
        while same < s.tokens.len() && same < end && s.tokens[same] == prompt[same] {
            same += 1;
        }
        // The last prompt token always runs, for its logits.
        if same == s.tokens.len() && same < prompt.len() {
            return same;
        }
        if s.saved > 0 && s.saved <= same && s.saved < prompt.len() { s.saved } else { 0 }
    }

    /// Prepares a slot for a prompt. Returns the number of its tokens that need no work.
    pub fn start(
        &mut self, slot: usize, prompt: Vec<i64>, pictures: Vec<Picture>, params: SamplingParams,
    ) -> Result<i64, String> {
        let limit = self.max_ctx;
        self.start_with_limit(slot, prompt, pictures, params, limit)
    }

    pub fn start_with_limit(
        &mut self, slot: usize, prompt: Vec<i64>, pictures: Vec<Picture>, params: SamplingParams, limit: i64,
    ) -> Result<i64, String> {
        self.open_slot(slot)?;
        let needs_index = (prompt.len() as i64 + limit + VERIFY_ROWS) / 4 > TOP_BLOCKS;
        let mut keep = self.reusable(slot, &prompt, &pictures);
        if keep > 0 && needs_index && !self.slots[slot].indexed {
            keep = 0;
        }
        let mut pictures = pictures;
        self.encode_pictures(&mut pictures, keep as i64)?;
        self.forget_pictures(slot);
        self.slots[slot].pictures = pictures;
        if keep < self.slots[slot].tokens.len() || keep == 0 {
            self.pending.retain(|p| p.slot != slot);
            if keep == 0 { self.clear(slot)?; } else { self.restore(slot)?; }
        }
        let s = &mut self.slots[slot];
        if keep == 0 { s.indexed = needs_index; }
        s.ema_kept = 16.0;
        s.tokens.truncate(keep);
        if keep == 0 { s.lookup.clear() } else { s.lookup.truncate(keep) }
        s.prompt = prompt;
        s.generated.clear();
        s.next = -1;
        s.proposals.clear();
        s.parents.clear();
        s.proposal_odds.clear();
        s.fetched.clear();
        s.sampler = Sampler::new(params);
        Ok(keep as i64)
    }

    fn estimate_slot_bytes(&self) -> i64 {
        let entries = self.qsa.len() as i64 * 2 * self.kv_ctx * 2;
        let gdn = self.gdn.len() as i64;
        let qsa = self.qsa.len() as i64;
        let state = gdn * self.state_bytes();
        let conv = gdn * (3 + VERIFY_ROWS) * WIDTH * 2;
        let ple = (9 + VERIFY_ROWS) * WIDTH * 2;
        let ring = if self.draft.is_some() { DRAFT_LAYERS as i64 * 2 * DRAFT_WINDOW * 128 * 2 } else { 256 };
        let kv_bytes = entries * self.kv_entry_bytes()
            + if self.kv_format == 0 { 256 } else { entries * 4 }
            + if self.kv_format == 2 { entries * 16 } else { 256 };
        let index_bytes = qsa * (3 + VERIFY_ROWS) * 256 * 2 + qsa * (self.kv_ctx / 4) * 256 + qsa * 3 * 256;
        kv_bytes + index_bytes + state * 3 + conv * 2 + gdn * 3 * WIDTH * 2 + ple * 2 + 9 * WIDTH * 2 + ring * 4
    }

    fn clear(&mut self, slot: usize) -> Result<(), String> {
        self.pending_blits.retain(|b| match b { PendingBlit::Clear(s) | PendingBlit::Restore(s) => *s != slot });
        self.pending_blits.push(PendingBlit::Clear(slot));
        let s = &mut self.slots[slot];
        s.state_at = 0;
        s.conv_at = 0;
        s.conv_row = 0;
        s.index_row = 0;
        s.saved = 0;
        Ok(())
    }

    fn restore(&mut self, slot: usize) -> Result<(), String> {
        self.pending_blits.retain(|b| match b { PendingBlit::Clear(s) | PendingBlit::Restore(s) => *s != slot });
        self.pending_blits.push(PendingBlit::Restore(slot));
        let s = &mut self.slots[slot];
        s.state_at = 0;
        s.conv_at = 0;
        s.conv_row = 0;
        s.index_row = 0;
        Ok(())
    }

    /// Encodes queued slot clears/restores (and one-time zero_state fill) inside the current command buffer.
    fn encode_blits(&mut self) -> Result<(), String> {
        let ctx = self.gpu.ctx;
        let mut did = false;
        if !self.zero_state_ready {
            if ffi::m4_cmd_fill(ctx, self.s.zero_state.id, 0, GDN_STATE_ELEMENTS * 4, 0) != 0 {
                return Err("cannot initialize GPU zero state".to_string());
            }
            self.zero_state_ready = true;
            did = true;
        }
        if !self.pending_blits.is_empty() {
            let blits = self.pending_blits.clone();
            self.pending_blits.clear();
            let layers = self.gdn.len() as i64;
            let qsa = self.qsa.len() as i64;
            let ring = if self.draft.is_some() { DRAFT_LAYERS as i64 * 2 * DRAFT_WINDOW * 128 * 2 } else { 0 };
            for op in blits.iter() {
                match op {
                    PendingBlit::Clear(slot) => {
                        let b = self.bufs(*slot);
                        for l in 0..layers {
                            if ffi::m4_cmd_fill(ctx, b.conv[0].id, l * (3 + VERIFY_ROWS) * WIDTH * 2, 3 * WIDTH * 2, 0) != 0 {
                                return Err("cannot zero conv state".to_string());
                            }
                        }
                        if ffi::m4_cmd_fill(ctx, b.ple[0].id, 0, 9 * WIDTH * 2, 0) != 0 {
                            return Err("cannot zero ple state".to_string());
                        }
                        for q in 0..qsa {
                            if ffi::m4_cmd_fill(ctx, b.index_tail[0].id, q * (3 + VERIFY_ROWS) * 256, 3 * 256, 0) != 0 {
                                return Err("cannot zero index tail".to_string());
                            }
                        }
                    }
                    PendingBlit::Restore(slot) => {
                        let b = self.bufs(*slot);
                        if ffi::m4_cmd_copy(ctx, b.saved_state.id, 0, b.state[0].id, 0, layers * self.state_bytes()) != 0 {
                            return Err("cannot restore state snapshot".to_string());
                        }
                        for l in 0..layers {
                            let to = l * (3 + VERIFY_ROWS) * WIDTH * 2;
                            if ffi::m4_cmd_copy(ctx, b.saved_conv.id, l * 3 * WIDTH * 2, b.conv[0].id, to, 3 * WIDTH * 2) != 0 {
                                return Err("cannot restore conv snapshot".to_string());
                            }
                        }
                        if ffi::m4_cmd_copy(ctx, b.saved_ple.id, 0, b.ple[0].id, 0, 9 * WIDTH * 2) != 0 {
                            return Err("cannot restore ple snapshot".to_string());
                        }
                        for q in 0..qsa {
                            let to = q * (3 + VERIFY_ROWS) * 256;
                            if ffi::m4_cmd_copy(ctx, b.saved_index_tail.id, q * 3 * 256, b.index_tail[0].id, to, 3 * 256) != 0 {
                                return Err("cannot restore index tail snapshot".to_string());
                            }
                        }
                        if ring > 0 {
                            if ffi::m4_cmd_copy(ctx, b.saved_draft_keys.id, 0, b.draft_keys.id, 0, ring) != 0
                                || ffi::m4_cmd_copy(ctx, b.saved_draft_values.id, 0, b.draft_values.id, 0, ring) != 0
                            {
                                return Err("cannot restore draft ring snapshot".to_string());
                            }
                        }
                    }
                }
            }
            did = true;
        }
        if did {
            self.gpu.barrier();
        }
        Ok(())
    }

    /// Snapshots prompt state for finishing prompts (>= SAVED_PROMPT) inline inside the same command buffer.
    fn encode_prompt_saves(&self, segs: &Vec<Segment>) -> Result<(), String> {
        let ctx = self.gpu.ctx;
        let layers = self.gdn.len() as i64;
        let qsa = self.qsa.len() as i64;
        let ring = if self.draft.is_some() { DRAFT_LAYERS as i64 * 2 * DRAFT_WINDOW * 128 * 2 } else { 0 };
        let mut barrier_done = false;
        for seg in segs.iter() {
            if seg.output != Output::Last || self.slots[seg.slot].prompt.len() < SAVED_PROMPT {
                continue;
            }
            if !barrier_done {
                self.gpu.barrier();
                barrier_done = true;
            }
            let s = &self.slots[seg.slot];
            let state_at = 1 - s.state_at;
            let conv_at = 1 - s.conv_at;
            let short = seg.rows() <= VERIFY_ROWS;
            let row = (if short { seg.rows() } else { 0 }) * WIDTH * 2;
            let idx_row = (if short { ((seg.pos + seg.rows()) / 4 - seg.pos / 4) * 4 } else { 0 }) * 256;
            let b = self.bufs(seg.slot);
            if ffi::m4_cmd_copy(ctx, b.state[state_at].id, 0, b.saved_state.id, 0, layers * self.state_bytes()) != 0 {
                return Err("cannot copy state snapshot".to_string());
            }
            for l in 0..layers {
                let from = l * (3 + VERIFY_ROWS) * WIDTH * 2 + row;
                if ffi::m4_cmd_copy(ctx, b.conv[conv_at].id, from, b.saved_conv.id, l * 3 * WIDTH * 2, 3 * WIDTH * 2) != 0 {
                    return Err("cannot copy conv snapshot".to_string());
                }
            }
            if ffi::m4_cmd_copy(ctx, b.ple[conv_at].id, row, b.saved_ple.id, 0, 9 * WIDTH * 2) != 0 {
                return Err("cannot copy ple snapshot".to_string());
            }
            for q in 0..qsa {
                let from = q * (3 + VERIFY_ROWS) * 256 + idx_row;
                if ffi::m4_cmd_copy(ctx, b.index_tail[conv_at].id, from, b.saved_index_tail.id, q * 3 * 256, 3 * 256) != 0 {
                    return Err("cannot copy index tail snapshot".to_string());
                }
            }
            if ring > 0 {
                if ffi::m4_cmd_copy(ctx, b.draft_keys.id, 0, b.saved_draft_keys.id, 0, ring) != 0
                    || ffi::m4_cmd_copy(ctx, b.draft_values.id, 0, b.saved_draft_values.id, 0, ring) != 0
                {
                    return Err("cannot copy draft ring snapshot".to_string());
                }
            }
        }
        Ok(())
    }

    // ---- Generation ----

    /// Runs one pass over the prompts of `slots`, the first ones first, up to a chunk in all, or a smaller one if
    /// `busy`: while others wait for their next tokens. Returns the slots that took part, each with its first generated
    /// token once its prompt is done.
    pub fn prefill_batch(&mut self, slots: &Vec<usize>, busy: bool) -> Result<Vec<(usize, Option<i64>)>, String> {
        let any_sparse = slots.iter().any(|slot| {
            let s = &self.slots[*slot];
            (s.tokens.len() as i64 + std::cmp::min(self.chunk, (s.prompt.len() - s.tokens.len()) as i64)) / 4 > TOP_BLOCKS
        });
        let base_chunk = if any_sparse { std::cmp::min(self.chunk, self.sparse_chunk) } else { self.chunk };
        let next_chunk = if busy { std::cmp::min(base_chunk, BUSY_CHUNK_ROWS) } else { base_chunk };
        let mut chunk = next_chunk;
        if !busy && slots.len() == 1 {
            let s = &self.slots[slots[0]];
            if s.tokens.is_empty() && s.prompt.len() as i64 > 1024 {
                chunk = std::cmp::min(chunk, 512);
            }
        }
        let mut segs: Vec<Segment> = Vec::new();
        let mut row: i64 = 0;
        let mut block: i64 = 0;
        for slot in slots.iter() {
            if segs.len() == self.lanes() {
                break;
            }
            let done = self.slots[*slot].tokens.len();
            let left = (self.slots[*slot].prompt.len() - done) as i64;
            let room = chunk - row;
            // A long prompt is cut where GDN blocks end, and not into scraps.
            let n = if left <= room { left } else { room / 16 * 16 };
            if n < left && n < 64 {
                continue;
            }
            segs.push(Segment {
                slot: *slot,
                tokens: self.slots[*slot].prompt[done..done + n as usize].to_vec(),
                parents: Vec::new(),
                row: row,
                pos: done as i64,
                block: block,
                output: if n == left { Output::Last } else { Output::None },
            });
            row += n;
            block += segs[segs.len() - 1].blocks();
        }
        for seg in segs.iter() {
            let from = seg.pos as usize + seg.tokens.len();
            let prompt = &self.slots[seg.slot].prompt;
            if seg.output == Output::None && from >= 2 {
                let to = std::cmp::min(prompt.len(), from + next_chunk as usize);
                self.ahead = Some((prompt[from..to].to_vec(), prompt[from - 2], prompt[from - 1]));
            }
        }
        for seg in segs.iter() {
            let need = std::cmp::max(seg.pos + seg.rows(), self.slots[seg.slot].prompt.len() as i64) + VERIFY_ROWS;
            self.ensure_kv_cap(seg.slot, need)?;
        }
        let modes: Vec<Choice> = segs.iter().map(|seg| self.slot_choice(seg.slot)).collect();
        self.forward(&segs)?;
        let mut out: Vec<(usize, Option<i64>)> = Vec::new();
        let mut at: i64 = 0;
        for (idx, seg) in segs.iter().enumerate() {
            self.keep(seg, &(0..seg.tokens.len()).collect::<Vec<usize>>());
            if seg.output == Output::None {
                out.push((seg.slot, None));
                continue;
            }
            self.forget_pictures(seg.slot);
            let token = self.choose(seg.slot, at, modes[idx])?;
            at += 1;
            // Running a short prompt again is cheaper than keeping its state.
            if self.slots[seg.slot].prompt.len() >= SAVED_PROMPT {
                self.slots[seg.slot].saved = self.slots[seg.slot].tokens.len();
            }
            self.slots[seg.slot].next = token;
            self.slots[seg.slot].generated.push(token);
            self.graft_lookup(seg.slot, &segs);
            self.fetch_next(seg.slot)?;
            out.push((seg.slot, Some(token)));
        }
        Ok(out)
    }

    /// Advances each slot by one token, or by as many drafted ones as the model agrees with.
    pub fn step(&mut self, slots: &Vec<usize>) -> Result<Vec<Vec<i64>>, String> {
        let mut segs: Vec<Segment> = Vec::new();
        let mut row: i64 = 0;
        let mut block: i64 = 0;
        self.fit_batch(slots);
        for slot in slots.iter() {
            let (tokens, parents) = self.drafted(*slot);
            let n = tokens.len() as i64;
            segs.push(Segment {
                slot: *slot,
                tokens: tokens,
                parents: parents,
                row: row,
                pos: self.slots[*slot].tokens.len() as i64,
                block: block,
                output: Output::All,
            });
            row += n;
            block += segs[segs.len() - 1].blocks();
        }
        for seg in segs.iter() {
            self.ensure_kv_cap(seg.slot, seg.pos + seg.rows() + VERIFY_ROWS)?;
        }

        let modes: Vec<Choice> = segs.iter().map(|seg| self.slot_choice(seg.slot)).collect();
        self.forward(&segs)?;
        let mut out: Vec<Vec<i64>> = Vec::new();
        for (idx, seg) in segs.iter().enumerate() {
            let mut fresh: Vec<i64> = Vec::new();
            // The rows whose tokens the model agrees with, each the row before the next one.
            let mut path: Vec<usize> = vec![0];
            loop {
                let at = path[path.len() - 1];
                let token = self.choose(seg.slot, seg.row + at as i64, modes[idx])?;
                self.slots[seg.slot].generated.push(token);
                fresh.push(token);
                match (at + 1..seg.tokens.len()).find(|r| seg.parents[*r] == at as i64 && seg.tokens[*r] == token) {
                    Some(r) => path.push(r),
                    None => break,
                }
            }

            self.keep(seg, &path);
            let s_slot = &mut self.slots[seg.slot];
            s_slot.ema_kept = s_slot.ema_kept * 0.70 + path.len() as f64 * 0.30;
            s_slot.next = fresh[fresh.len() - 1];
            self.graft_lookup(seg.slot, &segs);
            self.fetch_next(seg.slot)?;
            self.stats.passes += 1;
            self.stats.proposed += seg.rows() - 1;
            self.stats.accepted += path.len() as i64 - 1;
            out.push(fresh);
        }
        Ok(out)
    }

    /// Adds what followed an earlier occurrence of the slot's tail, `next` included, to its proposals.
    /// Strong n-gram matches (4+ tokens) can preempt low-probability draft leaves instead of being starved.
    fn graft_lookup(&mut self, slot: usize, segs: &Vec<Segment>) {
        let mut rows = segs.len();
        for seg in segs.iter() {
            rows += self.slots[seg.slot].proposals.len();
        }
        let max_rows = if segs.len() >= 3 { std::cmp::min(self.batch as usize, VERIFY_ROWS as usize) } else { self.batch as usize };
        let room = max_rows.saturating_sub(rows);
        let single = segs.len() == 1;
        let s = &mut self.slots[slot];
        let cap = if single { (VERIFY_ROWS - 1) as usize } else { LOOKUP_ROWS };
        let most = std::cmp::min(s.proposals.len() + room, cap);
        let max_len = if single { LOOKUP_STRONG_ROWS } else { LOOKUP_ROWS };
        let (mut found, match_len) = s.lookup.propose_with_next_match(s.next, max_len);
        if found.is_empty() {
            return;
        }
        if match_len < 5 && found.len() > LOOKUP_ROWS {
            found.truncate(LOOKUP_ROWS);
        }
        if match_len >= 5 || (single && match_len >= 4) {
            let (base_p, decay) = if match_len >= 5 { (0.88, 0.96) } else { (0.65, 0.90) };
            lookup::graft_priority(&mut s.proposals, &mut s.parents, &mut s.proposal_odds, &found, base_p, decay, most);
        } else if single {
            // Require 4+-gram matches on single-stream decode so spurious 3-grams do not bloat prose MoE batches.
        } else if room > 0 {
            let multi_most = std::cmp::min(s.proposals.len() + std::cmp::min(room, 2), cap);
            lookup::graft(&mut s.proposals, &mut s.parents, &found, multi_most);
            while s.proposal_odds.len() < s.proposals.len() {
                s.proposal_odds.push(0.45);
            }
        }
    }

    /// Drops the last proposals of the slots that have most, until a pass over all of them fits: they may come from
    /// different passes. Parents come first, so what stays is a tree.
    fn fit_batch(&mut self, slots: &Vec<usize>) {
        let mut rows = slots.len();
        for slot in slots.iter() {
            let s = &mut self.slots[*slot];
            let first = s.tokens.len() as i64 + 1;
            for boundary in [QSA_SPLIT_TOKENS, (TOP_BLOCKS + 1) * 4] {
                if first < boundary && first + s.proposals.len() as i64 >= boundary {
                    let keep = (boundary - first - 1) as usize;
                    s.proposals.truncate(keep);
                    s.parents.truncate(keep);
                    s.proposal_odds.truncate(keep);
                }
            }
            rows += self.slots[*slot].proposals.len();
        }
        while rows > self.batch as usize {
            let mut longest = slots[0];
            for slot in slots.iter() {
                if self.slots[*slot].proposals.len() > self.slots[longest].proposals.len() {
                    longest = *slot;
                }
            }
            if self.slots[longest].proposals.pop().is_none() {
                break;
            }
            self.slots[longest].parents.pop();
            self.slots[longest].proposal_odds.pop();
            rows -= 1;
        }
    }

    /// Starts reading the n-gram rows of a slot's next step, so that they arrive while its last tokens go out.
    fn fetch_next(&mut self, slot: usize) -> Result<(), String> {
        let (tokens, parents) = self.drafted(slot);
        self.gather(&tokens, &parents, self.before(slot), self.bufs(slot).ple_next)?;
        self.slots[slot].fetched = tokens;
        Ok(())
    }

    /// The tokens of a slot's next step and their parents, as a segment has them.
    fn drafted(&self, slot: usize) -> (Vec<i64>, Vec<i64>) {
        let s = &self.slots[slot];
        let mut tokens = vec![s.next];
        tokens.extend_from_slice(&s.proposals);
        let mut parents = vec![0i64];
        parents.extend_from_slice(&s.parents);
        (tokens, parents)
    }

    /// The last two tokens a slot's state holds, -1 for none.
    fn before(&self, slot: usize) -> (i64, i64) {
        let past = &self.slots[slot].tokens;
        let n = past.len();
        let back = |k: usize| if n >= k { past[n - k] } else { -1 };
        (back(2), back(1))
    }

    fn slot_choice(&self, slot: usize) -> Choice {
        let s = &self.slots[slot];
        choice(&s.sampler.params, s.generated.len())
    }

    /// The token after output row `row`, using the `Choice` snapshotted before `forward()`.
    fn choose(&mut self, slot: usize, row: i64, mode: Choice) -> Result<i64, String> {
        if mode != Choice::Cpu {
            return Ok(ffi::m4_read_u32(self.gpu.ctx, self.s.selected.id, row * 4));
        }
        let mut logits: Vec<f32> = Vec::new();
        let at = row * self.vocab * 4;
        if ffi::m4_read_f32s(self.gpu.ctx, self.s.logits.id, at, &mut logits, self.vocab) != 0 {
            return Err("cannot read the logits".to_string());
        }
        let s = &mut self.slots[slot];
        Ok(s.sampler.sample(&logits, &s.generated))
    }

    /// Records which rows of the pass that just ran a sequence keeps. If the rows are a tree, the pass has made these
    /// the first ones, and has not advanced the state.
    fn keep(&mut self, seg: &Segment, path: &Vec<usize>) {
        let kept = path.len() as i64;
        let all = kept == seg.rows();
        let short = seg.rows() <= VERIFY_ROWS;
        let s = &mut self.slots[seg.slot];
        for r in path.iter() {
            s.tokens.push(seg.tokens[*r]);
            s.lookup.push(seg.tokens[*r]);
        }
        s.conv_at = 1 - s.conv_at;
        s.conv_row = if short { kept } else { 0 };
        s.index_row = if short { ((seg.pos + kept) / 4 - seg.pos / 4) * 4 } else { 0 };
        if all {
            s.state_at = 1 - s.state_at;
        } else {
            self.pending.push(Pending { slot: seg.slot, row: seg.row, kept: kept });
        }
    }

    // ---- Recording ----

    /// Where GDN layer `g` keeps the betas and alphas of a pass's rows.
    fn stash_row(&self, g: usize, row: i64, decode: bool) -> i64 {
        if decode { g as i64 * self.batch + row } else { row }
    }

    /// A JetGdnLane for each (slot, first row of the pass, rows). `again` is for rows of the last pass, which lie at
    /// the start of the history it wrote.
    fn gdn_lane_table(&self, g: usize, lanes: &Vec<(usize, i64, i64)>, again: bool) -> Vec<u8> {
        let ctx = self.gpu.ctx;
        let state = g as i64 * self.state_bytes();
        let conv = g as i64 * (3 + VERIFY_ROWS) * WIDTH * 2;
        let mut table: Vec<u64> = Vec::new();
        for (slot, row, rows) in lanes.iter() {
            let b = self.bufs(*slot);
            let s = &self.slots[*slot];
            let from = if again { 0 } else { s.conv_row };
            table.push((*row | *rows << 32) as u64);
            let st_in = if again { 1 - s.state_at } else { s.state_at };
            let input = if !again && s.tokens.is_empty() { self.s.zero_state } else { b.state[st_in].at(state) };
            table.push(ffi::m4_gpu_address(ctx, input.id, input.off));
            table.push(ffi::m4_gpu_address(ctx, b.state[1 - st_in].id, state));
            table.push(ffi::m4_gpu_address(ctx, b.conv[s.conv_at].id, conv + from * WIDTH * 2));
            table.push(ffi::m4_gpu_address(ctx, b.conv[1 - s.conv_at].id, conv));
        }
        ffi::pack_u64_slice(&table)
    }

    /// The convolution and the recurrence over up to 16 rows of each lane, or only the state after rows that the last
    /// pass already ran. The rows of a `tree` leave the state as it is.
    fn encode_gdn_lanes(&self, g: usize, lanes: &Vec<(usize, i64, i64)>, decode: bool, again: bool, tree: bool) {
        if lanes.is_empty() {
            return;
        }
        let gpu = &self.gpu;
        let w = &self.gdn[g];
        gpu.set(if tree { self.pso.gdn_tree } else { self.pso.gdn_lanes });
        gpu.bind(12, self.s.parents);
        gpu.bind(0, self.s.qkv);
        let gbuf = self.s.gates[if again { 1 - self.gates_at } else { self.gates_at }];
        gpu.bind(1, gbuf.at(self.stash_row(g, 0, decode) * GATES * 2));
        gpu.bind(2, w.conv);
        ffi::m4_cmd_set_bytes(gpu.ctx, 3, &self.gdn_lane_table(g, lanes, again));
        gpu.bind(5, w.decay);
        gpu.bind(6, w.bias);
        gpu.bind(7, w.norm);
        gpu.bind(10, self.s.mixed);
        self.gdn_params(11, 0, again);
        gpu.groups(lanes.len() as i64, 32, 256);
    }

    /// The recurrence over more rows, in blocks of 16: first solves every block, then, once that is done, scans them.
    /// `block` is the first of the sequence's blocks in the scratch buffers.
    fn encode_gdn_blocks(&self, seg: &Segment, g: usize, block: i64, decode: bool, scan: bool) {
        let gpu = &self.gpu;
        let s = &self.s;
        let w = &self.gdn[g];
        let y = s.y.at(seg.row * WIDTH * 2);
        let gates = s.gates[self.gates_at].at(self.stash_row(g, seg.row, decode) * GATES * 2);
        let keys = s.gdn_keys.at(block * 131072);
        let solutions = s.gdn_solutions.at(block * 67584);
        if !scan {
            gpu.set(self.pso.gdn_solve);
            gpu.bind(0, y);
            gpu.bind(1, gates);
            gpu.bind(2, gates.at(GATES));
            gpu.bind(3, w.decay);
            gpu.bind(4, w.bias);
            gpu.bind(5, keys);
            gpu.bind(6, solutions);
            self.gdn_params(7, seg.rows(), false);
            gpu.groups(16, ceil_div(seg.rows(), 16), 128);
            return;
        }
        let b = self.bufs(seg.slot);
        let at = self.slots[seg.slot].state_at;
        let off = g as i64 * self.state_bytes();
        gpu.set(self.pso.gdn_scan);
        gpu.bind(0, y);
        gpu.bind(1, s.qkv.at((seg.row * GDN_WIDTH + WIDTH) * 2));
        gpu.bind(2, keys);
        gpu.bind(3, solutions);
        gpu.bind(4, w.norm);
        gpu.bind(5, if seg.pos == 0 { s.zero_state } else { b.state[at].at(off) });
        gpu.bind(6, b.state[1 - at].at(off));
        gpu.bind(7, s.mixed.at(seg.row * 8192));
        self.gdn_params(8, seg.rows(), false);
        gpu.groups(32, 1, 256);
    }

    fn gdn_params(&self, index: i64, rows: i64, state_only: bool) {
        let flags = self.half_state as i64 + 2 + (if state_only { 4 } else { 0 });
        ffi::m4_cmd_set_u32x16(
            self.gpu.ctx, index, rows, 16, 32, 128, WIDTH, 4, 0, flags, self.gpu.eps, 32, GDN_WIDTH, GATES, 0,
            0, 0, 0,
        );
    }

    /// Mixes the four streams into `hidden`, first adding the last sublayer's branch when there is one.
    /// `streams` holds the rows' streams from row `first` of the pass on.
    fn encode_hyper(&self, h: &Hyper, streams: Buf, first: i64, rows: i64, has_prev: bool, is_final: bool) {
        let gpu = &self.gpu;
        let s = &self.s;
        if h.fused && rows <= HYPER_ROWS {
            let tiles = ceil_div(rows, 16);
            gpu.set(self.pso.hc_down);
            gpu.bind(0, streams);
            gpu.bind(1, s.branch.at(first * HIDDEN * 2));
            gpu.bind(2, s.alpha.at(first * 16));
            gpu.bind(3, h.norm);
            gpu.bind(4, h.down.buf);
            gpu.bind(5, s.hc_sums);
            gpu.bind(6, streams);
            gpu.bind(7, s.hc_squares);
            gpu.hc_params(8, rows, has_prev, is_final);
            gpu.groups(HC_SLICES, tiles, 288);
            gpu.barrier();
            gpu.set(self.pso.hc_reduce);
            gpu.bind(0, s.hc_sums);
            gpu.bind(1, s.hc_squares);
            gpu.bind(2, s.low_act);
            gpu.bind(3, s.hc_factors);
            gpu.bind(4, s.alpha.at(first * 16));
            gpu.hc_params(5, rows, false, is_final);
            gpu.groups(rows, 1, 288);
            gpu.barrier();
            let wide_up = rows > VERIFY_ROWS;
            gpu.set(if wide_up { self.pso.hc_up_wide } else { self.pso.hc_up });
            gpu.bind(0, streams);
            gpu.bind(1, s.low_act);
            gpu.bind(2, s.hc_factors);
            gpu.bind(3, h.norm);
            gpu.bind(4, h.up.buf);
            gpu.bind(5, s.hidden);
            gpu.hc_params(6, rows, false, is_final);
            gpu.groups(HIDDEN / 32, if wide_up { ceil_div(rows, 32) } else { tiles }, if wide_up { 128 } else { 512 });
            gpu.barrier();
            return;
        }
        if h.fused {
            // Native Apple10 INT8xINT8->INT32 MPP prefill for Q8_0 Hyper-Connections.
            let tiles = ceil_div(rows, 32);
            gpu.set(self.pso.hc_factors_int8);
            gpu.bind(0, streams);
            gpu.bind(1, s.branch);
            gpu.bind(2, s.alpha);
            gpu.bind(3, h.norm);
            gpu.bind(4, h.inject);
            gpu.bind(5, s.hc_factors);
            gpu.bind(6, s.alpha);
            gpu.hc_params(7, rows, has_prev, false);
            gpu.bind(8, s.normalized);
            gpu.bind(9, s.hc_sums);
            gpu.groups(rows, 1, 256);
            gpu.barrier();
            let down_split = rows <= 256;
            gpu.set(if down_split { self.pso.hc_down_int8_split } else { self.pso.hc_down_int8 });
            gpu.bind(0, s.normalized);
            gpu.bind(1, s.hc_sums);
            gpu.bind(2, s.hc_factors);
            gpu.bind(3, h.down.buf);
            gpu.bind(4, s.low_act);
            gpu.bind(5, s.low);
            gpu.hc_params(6, rows, false, false);
            gpu.groups(8, tiles, if down_split { 256 } else { 128 });
            gpu.barrier();
            gpu.set(self.pso.hc_up_int8);
            gpu.bind(0, streams);
            gpu.bind(1, s.low_act);
            gpu.bind(2, s.hc_factors);
            gpu.bind(3, h.norm);
            gpu.bind(4, h.up.buf);
            gpu.bind(5, s.hidden);
            gpu.hc_params(6, rows, false, false);
            gpu.bind(7, s.low);
            gpu.groups(HIDDEN / 32, tiles, 128);
            gpu.barrier();
            return;
        }
        gpu.set(self.pso.hc_norm);
        gpu.bind(0, streams);
        gpu.bind(1, s.branch.at(first * HIDDEN * 2));
        gpu.bind(2, s.alpha.at(first * 16));
        gpu.bind(3, h.norm);
        gpu.bind(4, h.inject);
        gpu.bind(5, s.normalized);
        gpu.bind(6, s.alpha.at(first * 16));
        gpu.hc_params(7, rows, has_prev, is_final);
        gpu.groups(rows, 1, 256);
        gpu.barrier();
        gpu.linear_exact(&h.down, s.normalized, WIDTH, s.low, RANK, rows, 0);
        gpu.barrier();
        gpu.set(self.pso.hc_low);
        gpu.bind(0, s.low);
        gpu.bind(1, s.low_act);
        gpu.threads(rows * RANK, 1);
        gpu.barrier();
        gpu.linear_exact(&h.up, s.low_act, RANK, s.gate, WIDTH, rows, OUT_BF16);
        gpu.barrier();
        gpu.set(if is_final { self.pso.hc_final } else { self.pso.hc_mix });
        gpu.bind(0, s.normalized);
        gpu.bind(1, s.gate);
        gpu.bind(2, s.hidden);
        gpu.hc_params(3, rows, false, is_final);
        gpu.threads(HIDDEN / 4, rows);
        gpu.barrier();
    }

    fn encode_gdn(&self, g: usize, segs: &Vec<Segment>, rows: i64, decode: bool, pending: &Vec<(usize, i64, i64)>) {
        let gpu = &self.gpu;
        let s = &self.s;
        let w = &self.gdn[g];
        let base = self.stash_row(g, 0, decode);
        if !pending.is_empty() {
            self.encode_gdn_lanes(g, pending, true, true, false);
        }
        gpu.project(&w.gates, s.hidden, s.gates[self.gates_at].at(base * GATES * 2), GATES, rows, false);
        gpu.project_alone(&w.qkvz, s.hidden, s.qkv, GDN_WIDTH, rows);
        gpu.barrier();
        // Sequences of up to 16 rows share their dispatches.
        let mut lanes: Vec<(usize, i64, i64)> = Vec::new();
        let mut trees: Vec<(usize, i64, i64)> = Vec::new();
        for seg in segs.iter() {
            let n = seg.rows();
            if n <= VERIFY_ROWS {
                if seg.branches() { trees.push((seg.slot, seg.row, n)) } else { lanes.push((seg.slot, seg.row, n)) }
                continue;
            }
            let b = self.bufs(seg.slot);
            let slot = &self.slots[seg.slot];
            let layer = g as i64 * (3 + VERIFY_ROWS) * WIDTH * 2;
            gpu.set(self.pso.conv_prefill);
            gpu.bind(0, s.qkv.at(seg.row * GDN_WIDTH * 2));
            gpu.bind(1, w.conv);
            gpu.bind(2, b.conv[slot.conv_at].at(layer + slot.conv_row * WIDTH * 2));
            gpu.bind(3, b.conv[1 - slot.conv_at].at(layer));
            gpu.bind(4, s.y.at(seg.row * WIDTH * 2));
            self.gdn_params(5, n, false);
            gpu.threads(WIDTH / 4, n);
        }
        self.encode_gdn_lanes(g, &lanes, decode, false, false);
        self.encode_gdn_lanes(g, &trees, decode, false, true);
        if lanes.len() + trees.len() < segs.len() {
            gpu.barrier();
        }
        let mut block: i64 = 0;
        for seg in segs.iter() {
            if seg.rows() > VERIFY_ROWS {
                self.encode_gdn_blocks(seg, g, block, decode, false);
                block += ceil_div(seg.rows(), 16);
            }
        }
        gpu.barrier();
        if block > 0 {
            block = 0;
            for seg in segs.iter() {
                if seg.rows() > VERIFY_ROWS {
                    self.encode_gdn_blocks(seg, g, block, decode, true);
                    block += ceil_div(seg.rows(), 16);
                }
            }
            gpu.barrier();
        }
        gpu.project_alone(&w.out, s.mixed, s.branch, HIDDEN, rows);
    }

    fn qsa_params(&self, index: i64, rows: i64, pos: i64, sparse: bool) {
        self.qsa_params_cap(index, rows, pos, sparse, self.kv_ctx);
    }

    fn qsa_params_cap(&self, index: i64, rows: i64, pos: i64, sparse: bool, kv_cap: i64) {
        let g = &self.gpu;
        ffi::m4_cmd_set_u32x16(
            g.ctx, index, rows, pos, pos + rows, 16, 2, 256, 32, 4, 128, TOP_BLOCKS, kv_cap, 0, g.theta, g.eps,
            self.kv_format, sparse as i64,
        );
    }

    /// A JetQsaLane for each of the segments: its rows and its caches for QSA layer `q`.
    fn qsa_lane_table(&self, q: usize, segs: &Vec<&Segment>) -> Vec<u8> {
        let entry = self.kv_entry_bytes();
        let mut table: Vec<u64> = Vec::new();
        for seg in segs.iter() {
            let b = self.bufs(seg.slot);
            let half = b.kv_cap * 2;
            let layer = q as i64 * half * 2;
            let end = seg.pos + seg.rows();
            table.push((seg.row | seg.rows() << 32) as u64);
            table.push((seg.pos | end << 32) as u64);
            table.push((self.sparse(seg) as i64 | seg.block << 32) as u64);
            table.push(b.kv_cap as u64);
            for (buf, bytes, used) in [
                (b.kv, entry, true), (b.kv_scale, 4, self.kv_format != 0), (b.kv_block_scale, 16, self.kv_format == 2),
            ] {
                for at in [layer, layer + half] {
                    table.push(ffi::m4_gpu_address(self.gpu.ctx, buf.id, if used { at * bytes } else { 0 }));
                }
            }
            let slot = &self.slots[seg.slot];
            let tail_layer = q as i64 * (3 + VERIFY_ROWS) * 256;
            table.push(ffi::m4_gpu_address(self.gpu.ctx, b.index_tail[slot.conv_at].id, tail_layer + slot.index_row * 256));
            table.push(ffi::m4_gpu_address(self.gpu.ctx, b.index_tail[1 - slot.conv_at].id, tail_layer));
            table.push(ffi::m4_gpu_address(self.gpu.ctx, b.index_blocks.id, q as i64 * (b.kv_cap / 4) * 256));
        }
        ffi::pack_u64_slice(&table)
    }

    /// Up to 512 complete blocks are all selected, which is dense attention.
    fn sparse(&self, seg: &Segment) -> bool {
        (seg.pos + seg.rows()) / 4 > TOP_BLOCKS
    }

    fn encode_qsa(&self, q: usize, segs: &Vec<Segment>, rows: i64, cache_only: bool) {
        let gpu = &self.gpu;
        let s = &self.s;
        let w = &self.qsa[q];
        let any_sparse = segs.iter().any(|x| self.sparse(x));
        let tree = segs.iter().any(|x| x.branches());
        let indexed = self.max_ctx / 4 > TOP_BLOCKS && (any_sparse || segs.iter().any(|x| self.slots[x.slot].indexed));
        // Matrices that take the inputs as they are run beside the rounding for the others.
        let mut wanted: Vec<(Weight, Buf, i64)> = Vec::new();
        for (first, m) in w.kv.parts.iter() {
            wanted.push((*m, s.kv.at(*first * 2), 1024));
        }
        if indexed {
            wanted.push((w.index_k, s.index_k, 128));
        }
        if any_sparse {
            wanted.push((w.index_q, s.index_q, 512));
        }
        wanted.push((w.q, s.qkv, WIDTH));
        let any_rounded = wanted.iter().any(|m| gpu.rounds(&m.0, rows));
        for (m, y, stride) in wanted.iter() {
            if !gpu.rounds(m, rows) {
                gpu.project(m, s.hidden, *y, *stride, rows, false);
            }
        }
        if any_rounded {
            gpu.round_inputs(s.hidden, HIDDEN, rows, 0);
            gpu.barrier();
            for (m, y, stride) in wanted.iter() {
                if gpu.rounds(m, rows) {
                    gpu.project(m, s.hidden, *y, *stride, rows, true);
                }
            }
        }
        gpu.barrier();
        let all: Vec<&Segment> = segs.iter().collect::<Vec<&Segment>>();
        let lanes = self.qsa_lane_table(q, &all);
        gpu.set(self.pso.qkv_lanes);
        gpu.bind(0, s.qkv);
        gpu.bind(1, s.kv);
        gpu.bind(2, s.kv);
        gpu.bind(3, w.q_norm);
        gpu.bind(4, w.k_norm);
        gpu.bind(5, s.positions);
        gpu.bind(6, s.queries);
        ffi::m4_cmd_set_bytes(gpu.ctx, 7, &lanes);
        self.qsa_params(13, 0, 0, false);
        gpu.groups(rows, 1, 256);
        if indexed {
            let mut entries = rows;
            for seg in segs.iter() {
                entries += seg.blocks();
            }
            gpu.set(self.pso.indexer_lanes);
            gpu.bind(0, s.index_q);
            gpu.bind(1, s.index_k);
            gpu.bind(2, w.index_q_norm);
            gpu.bind(3, w.index_k_norm);
            gpu.bind(4, s.positions);
            gpu.bind(5, s.block_positions);
            gpu.bind(6, s.index_queries);
            self.qsa_params(9, 0, 0, false);
            gpu.groups(entries, 1, 128);
        }
        gpu.barrier();
        if cache_only { return; }
        if any_sparse {
            gpu.set(if tree { self.pso.select_tree } else { self.pso.select_lanes });
            gpu.bind(0, s.index_queries);
            ffi::m4_cmd_set_bytes(gpu.ctx, 1, &lanes);
            gpu.bind(2, s.scores);
            gpu.bind(3, s.lists);
            self.qsa_params(4, 0, 0, true);
            gpu.bind(5, s.ancestors);
            gpu.bind(6, w.index_k_norm);
            gpu.bind(7, s.positions);
            gpu.bind(8, s.block_positions);
            gpu.groups(rows, 1, 256);
            gpu.barrier();
        }
        let short: Vec<&Segment> = segs.iter().filter(|x| x.rows() <= VERIFY_ROWS).collect::<Vec<&Segment>>();
        if !short.is_empty() {
            let mut count: i64 = 0;
            let mut max_kv_len: i64 = 0;
            let mut end: i64 = 0;
            for seg in short.iter() {
                count += seg.rows();
                max_kv_len = std::cmp::max(max_kv_len, seg.pos + seg.rows());
                end = std::cmp::max(end, seg.row + seg.rows());
            }
            // The partial sums lie by row of the pass: a short prompt after a long one may be past their buffer.
            let split = max_kv_len >= QSA_SPLIT_TOKENS && end <= self.batch;
            gpu.set(match (split, tree) {
                (true, true) => self.pso.attn_split_tree,
                (true, false) => self.pso.attn_split,
                (false, true) => self.pso.attn_tree,
                (false, false) => self.pso.attn_lanes,
            });
            gpu.bind(0, s.queries);
            gpu.bind(1, s.qkv);
            let table = if short.len() == segs.len() { lanes } else { self.qsa_lane_table(q, &short) };
            ffi::m4_cmd_set_bytes(gpu.ctx, 2, &table);
            gpu.bind(8, s.lists);
            gpu.bind(9, if split { s.qsa_split_partials } else { s.mixed });
            self.qsa_params(10, 0, 0, false);
            gpu.bind(11, s.ancestors);
            if split {
                ffi::m4_cmd_set_u32x8(gpu.ctx, 12, QSA_SPLITS, 0, 0, 0, 0, 0, 0, 0);
                gpu.groups(2 * QSA_SPLITS, count, 256);
                gpu.barrier();
                // The gates, lanes, params and splits stay bound.
                gpu.set(self.pso.attn_merge);
                gpu.bind(0, s.qsa_split_partials);
                gpu.bind(9, s.mixed);
                gpu.groups(16, count, 64);
            } else {
                gpu.groups(2, count, 256);
            }
        }
        let entry = self.kv_entry_bytes();
        let scale = |b: Buf, bytes: i64, on: bool| if on { b.at(bytes) } else { b };
        for seg in segs.iter() {
            if seg.rows() <= VERIFY_ROWS {
                continue;
            }
            let b = self.bufs(seg.slot);
            let half = b.kv_cap * 2;
            let layer = q as i64 * half * 2;
            gpu.set(self.pso.attn_prefill);
            gpu.bind(0, s.queries.at(seg.row * 8192));
            gpu.bind(1, s.qkv.at(seg.row * WIDTH * 2));
            gpu.bind(2, b.kv.at(layer * entry));
            gpu.bind(3, b.kv.at((layer + half) * entry));
            gpu.bind(4, scale(b.kv_scale, layer * 4, self.kv_format != 0));
            gpu.bind(5, scale(b.kv_scale, (layer + half) * 4, self.kv_format != 0));
            gpu.bind(6, scale(b.kv_block_scale, layer * 16, self.kv_format == 2));
            gpu.bind(7, scale(b.kv_block_scale, (layer + half) * 16, self.kv_format == 2));
            gpu.bind(8, s.lists.at(seg.row * (TOP_BLOCKS + 2) * 4));
            gpu.bind(9, s.mixed.at(seg.row * 8192));
            self.qsa_params_cap(10, seg.rows(), seg.pos, self.sparse(seg), b.kv_cap);
            gpu.groups(4, ceil_div(seg.rows(), 8), 256);
        }
        gpu.barrier();
        gpu.project_alone(&w.out, s.mixed, s.branch, HIDDEN, rows);
    }

    fn encode_moe(&self, l: usize, rows: i64) {
        let gpu = &self.gpu;
        let s = &self.s;
        let w = &self.moe[l];
        let counts = s.counts.at(l as i64 * EXPERTS * 4);
        let short = rows <= VERIFY_ROWS;
        // Packed experts give a row the same result in any pass, so only plain ones need the exact path.
        let int8 = rows >= INT8_MOE_ROWS && gpu.int8_gate_up[w.gate.kind()] != 0 && gpu.int8_down[w.down.kind()] != 0
            && w.shared_gate.packed && w.shared_gate.ty == Q8_0;
        let exact = short && !w.gate.packed;
        let flags = MOE_FLAGS + (if exact { MOE_EXACT } else { 0 }) + (if int8 { MOE_INT8 } else { 0 });
        let params = |index: i64| self.moe_params(w, index, rows, flags);
        let shared = w.shared_gate.kind();
        let dots = short && !w.shared_gate.packed;
        let shared_batch = !int8 && !dots && rows > VERIFY_ROWS && rows <= BATCH_ROWS && gpu.shared_gate_up_batch[shared] != 0;
        let shared_gate_up = || {
            gpu.set(if int8 { gpu.int8_shared_gate_up } else if shared_batch { gpu.shared_gate_up_batch[shared] } else { gpu.shared_gate_up[shared] });
            gpu.bind(1, if int8 { gpu.codes } else { s.hidden });
            gpu.bind(2, w.shared_gate.buf);
            gpu.bind(3, w.shared_up.buf);
            gpu.bind(4, s.shared_mid);
            if int8 {
                gpu.bind(5, gpu.scales);
                gpu.bind(6, s.shared_mid_scales);
                gpu.groups(INTER / 32, ceil_div(rows, 32), 128);
            } else if dots {
                gpu.groups(INTER / 16, ceil_div(rows, 4), 128);
            } else if shared_batch {
                gpu.groups(INTER / 32, ceil_div(rows, 32), 128);
            } else {
                gpu.groups(INTER / 32, ceil_div(rows, 16), 128);
            }
        };
        let shared_down = || {
            gpu.set(if int8 { gpu.int8_shared_down } else if shared_batch { gpu.shared_down_batch[shared] } else { gpu.shared_down[shared] });
            gpu.bind(1, s.shared_mid);
            gpu.bind(2, w.shared_down.buf);
            gpu.bind(3, s.shared);
            if int8 {
                gpu.bind(4, s.shared_mid_scales);
                gpu.groups(HIDDEN / 128, ceil_div(rows, 32), 128);
            } else if dots {
                gpu.groups(HIDDEN / 32, ceil_div(rows, 4), 128);
            } else if shared_batch {
                gpu.groups(HIDDEN / 128, ceil_div(rows, 32), 128);
            } else {
                gpu.groups(HIDDEN / 128, ceil_div(rows, 16), 128);
            }
        };
        let split = short && w.gate.packed;
        let gate_up = || {
            gpu.set(if int8 {
                gpu.int8_gate_up[w.gate.kind()]
            } else if split {
                gpu.gate_up_split[w.gate.kind()]
            } else {
                gpu.gate_up[w.gate.kind()]
            });
            gpu.bind(1, if int8 { gpu.codes } else { s.hidden });
            gpu.bind(2, s.tiles);
            gpu.bind(3, w.gate.buf);
            gpu.bind(4, w.up.buf);
            gpu.bind(5, s.mid);
            gpu.bind(6, s.grouped);
            if int8 {
                gpu.bind(7, gpu.scales);
                gpu.bind(8, s.mid_scales);
                gpu.bind(9, s.hidden);
            }
            ffi::m4_cmd_dispatch_indirect(gpu.ctx, s.args.id, 0, if split { 256 } else { 128 }, 1, 1);
        };
        if int8 {
            gpu.round_inputs(s.hidden, HIDDEN, rows, BY_ROW);
        }
        let routed = w.gate.packed && rows <= ROUTE_ROWS;
        if routed && w.router.ty == BF16 && w.shared_scalar.ty == BF16 && rows <= ROUTER_ROWS {
            let fused_pso = if !int8 && rows <= FUSED_MOE_ROWS && w.shared_down.packed && w.shared_down.ty == Q8_0 {
                *gpu.fused_moe.get(&(w.gate.ty, w.down.ty)).unwrap_or(&0)
            } else {
                0
            };
            let rflags = flags + (if fused_pso != 0 { MOE_FUSED } else { 0 });
            // Routes, and beside them the shared expert: its second half beside the first of the others.
            gpu.set(self.pso.router);
            self.moe_params(w, 0, rows, rflags);
            gpu.bind(1, s.hidden);
            gpu.bind(2, w.router.buf);
            gpu.bind(3, w.shared_scalar.buf);
            gpu.bind(4, s.ids);
            gpu.bind(5, s.weights);
            gpu.bind(6, s.shared_weight);
            gpu.bind(7, s.grouped);
            gpu.bind(8, s.route_pos);
            gpu.bind(9, s.tiles);
            gpu.bind(10, s.args);
            gpu.bind(11, s.router);
            gpu.bind(12, s.arrived);
            gpu.groups(EXPERTS / 32, ceil_div(rows, 16), 256);
            shared_gate_up();
            gpu.barrier();
            if fused_pso != 0 {
                gpu.set(fused_pso);
                self.moe_params(w, 0, rows, rflags);
                gpu.bind(1, s.hidden);
                gpu.bind(2, s.tiles);
                gpu.bind(3, w.gate.buf);
                gpu.bind(4, w.up.buf);
                gpu.bind(5, s.mid);
                gpu.bind(6, s.grouped);
                gpu.bind(7, w.down.buf);
                gpu.bind(8, s.expert_out);
                gpu.bind(9, s.shared_mid);
                gpu.bind(10, w.shared_down.buf);
                gpu.bind(11, s.shared);
                gpu.bind(12, s.route_pos);
                gpu.bind(13, s.weights);
                gpu.bind(14, s.branch);
                gpu.bind(15, s.shared_weight);
                gpu.bind(16, s.arrived.at(64));
                ffi::m4_cmd_dispatch_indirect(gpu.ctx, s.args.id, 0, 256, 1, 1);
                return;
            }
            gate_up();
            shared_down();
            gpu.barrier();
            return self.encode_experts_down(w, rows, int8);
        }
        gpu.linear_exact(&w.router, s.hidden, HIDDEN, s.router, EXPERTS, rows, 0);
        gpu.linear_exact(&w.shared_scalar, s.hidden, HIDDEN, s.shared_logit, 1, rows, 0);
        if int8 {
            gpu.barrier();
        }
        params(0);
        shared_gate_up();
        gpu.barrier();
        gpu.bind(1, s.router);
        gpu.bind(2, s.shared_logit);
        gpu.bind(3, s.ids);
        gpu.bind(4, s.weights);
        if routed {
            gpu.set(self.pso.route);
            gpu.bind(5, s.shared_weight);
            gpu.bind(6, s.grouped);
            gpu.bind(7, s.route_pos);
            gpu.bind(8, s.tiles);
            gpu.bind(9, s.args);
            gpu.groups(1, 1, 256);
        } else {
            gpu.bind(5, counts);
            gpu.bind(6, s.shared_weight);
            if w.gate.packed {
                gpu.set(self.pso.topk_wide);
                gpu.groups(ceil_div(rows, 4), 1, 128);
            } else {
                gpu.set(self.pso.topk);
                gpu.threads(rows, 1);
            }
        }
        shared_down();
        gpu.barrier();
        if !routed {
            gpu.set(self.pso.group);
            gpu.bind(1, s.ids);
            gpu.bind(2, counts);
            gpu.bind(3, s.grouped);
            gpu.bind(4, s.route_pos);
            gpu.bind(5, s.tiles);
            gpu.bind(6, s.args);
            gpu.groups(1, 1, 256);
            gpu.barrier();
        }
        gate_up();
        gpu.barrier();
        self.encode_experts_down(w, rows, int8);
    }

    fn moe_params(&self, w: &Moe, index: i64, rows: i64, flags: i64) {
        ffi::m4_cmd_set_u32x16(
            self.gpu.ctx, index, rows, HIDDEN, INTER, EXPERTS, TOP_K, w.gate.ty, w.up.ty, w.down.ty,
            INTER * row_bytes(w.gate.ty, HIDDEN), INTER * row_bytes(w.up.ty, HIDDEN),
            HIDDEN * row_bytes(w.down.ty, INTER), flags, 0, 0, 0, 0,
        );
    }

    /// The second half of the experts, and the sum of what all of them give.
    fn encode_experts_down(&self, w: &Moe, rows: i64, int8: bool) {
        let gpu = &self.gpu;
        let s = &self.s;
        // The dispatch that routes up to VERIFY_ROWS rows writes the grid for the split kernel.
        let split = rows <= VERIFY_ROWS && w.down.packed;
        gpu.set(if int8 {
            gpu.int8_down[w.down.kind()]
        } else if split {
            gpu.down_split[w.down.kind()]
        } else {
            gpu.down[w.down.kind()]
        });
        gpu.bind(1, s.mid);
        gpu.bind(2, s.tiles);
        gpu.bind(3, w.down.buf);
        gpu.bind(4, s.expert_out);
        if int8 {
            gpu.bind(5, s.mid_scales);
        }
        ffi::m4_cmd_dispatch_indirect(gpu.ctx, s.args.id, 12, if split { 64 } else { 128 }, 1, 1);
        gpu.barrier();
        gpu.set(self.pso.combine);
        gpu.bind(1, s.expert_out);
        gpu.bind(2, s.route_pos);
        gpu.bind(3, s.weights);
        gpu.bind(4, s.shared);
        gpu.bind(5, s.branch);
        gpu.bind(6, s.shared_weight);
        gpu.threads(HIDDEN / 4, rows);
    }

    fn ple_params(&self, index: i64, rows: i64) {
        ffi::m4_cmd_set_u32x8(self.gpu.ctx, index, rows, 0, self.ple_eos, 0, self.gpu.eps, 16, 128, 4);
    }

    /// Adds the n-gram embeddings to the streams. `sources` hold each segment's rows of the table.
    fn encode_ple(&self, segs: &Vec<Segment>, sources: &Vec<Buf>, rows: i64) {
        let gpu = &self.gpu;
        let s = &self.s;
        for (i, seg) in segs.iter().enumerate() {
            gpu.set(self.pso.ple_dequant);
            gpu.bind(0, sources[i]);
            gpu.bind(1, s.ple_rows.at(seg.row * HIDDEN * 2));
            self.ple_params(2, seg.rows());
            gpu.threads(HIDDEN, seg.rows());
        }
        gpu.barrier();
        gpu.linear_exact(&self.ple.key, s.ple_rows, HIDDEN, s.ple_key, WIDTH, rows, OUT_BF16);
        gpu.linear_exact(&self.ple.value, s.ple_rows, HIDDEN, s.ple_value, HIDDEN, rows, OUT_BF16);
        gpu.set(self.pso.hc_combine);
        gpu.bind(0, s.streams);
        gpu.bind(1, s.branch);
        gpu.bind(2, s.alpha);
        gpu.hc_params(3, rows, true, false);
        gpu.threads(HIDDEN / 4, rows);
        gpu.barrier();
        gpu.set(self.pso.ple_gate);
        gpu.bind(0, s.ple_key);
        gpu.bind(1, s.streams);
        gpu.bind(2, s.ple_value);
        gpu.bind(3, self.ple.key_norm);
        gpu.bind(4, self.ple.query_norm);
        gpu.bind(5, s.ple_gate);
        self.ple_params(6, rows);
        gpu.groups(rows, 1, 256);
        gpu.barrier();
        for seg in segs.iter() {
            let b = self.bufs(seg.slot);
            let slot = &self.slots[seg.slot];
            gpu.set(if seg.branches() { self.pso.ple_inject_tree } else { self.pso.ple_inject });
            gpu.bind(0, s.streams.at(seg.row * WIDTH * 2));
            gpu.bind(1, s.ple_value.at(seg.row * HIDDEN * 2));
            gpu.bind(2, s.ple_gate.at(seg.row * 32));
            gpu.bind(3, self.ple.conv_norm);
            gpu.bind(4, self.ple.conv);
            gpu.bind(5, b.ple[slot.conv_at].at(slot.conv_row * WIDTH * 2));
            gpu.bind(6, b.ple[1 - slot.conv_at]);
            self.ple_params(7, seg.rows());
            gpu.bind(8, s.parents.at(seg.row * 4));
            gpu.threads(WIDTH, 1);
        }
        gpu.barrier();
    }

    /// Starts reading the n-gram rows of tokens that follow `before` (the last two, -1 for none), one after the other
    /// if there are no `parents`.
    fn gather(
        &self, tokens: &Vec<i64>, parents: &Vec<i64>, before: (i64, i64), to: Buf,
    ) -> Result<(), String> {
        let ids: Vec<u32> = tokens.iter().map(|t| *t as u32).collect::<Vec<u32>>();
        let rows: Vec<u32> = parents.iter().map(|t| *t as u32).collect::<Vec<u32>>();
        let rc = if parents.is_empty() {
            ffi::ple_hash_and_gather_async(
                self.gpu.ctx, self.ple_table, &ffi::pack_u32_slice(&ids), before.0, before.1, self.ple_eos,
                &self.ple_multipliers, &self.ple_offsets, &self.ple_vocabs, to.id, to.off,
            )
        } else {
            ffi::ple_hash_tree_and_gather_async(
                self.gpu.ctx, self.ple_table, &ffi::pack_u32_slice(&ids), &ffi::pack_u32_slice(&rows), before.0,
                before.1, self.ple_eos, &self.ple_multipliers, &self.ple_offsets, &self.ple_vocabs, to.id, to.off,
            )
        };
        if rc != 0 { Err("cannot read the n-gram table".to_string()) } else { Ok(()) }
    }

    /// Puts the rows of pictures into the four streams in place of the embeddings of their tokens.
    fn encode_embeddings(&self, segs: &Vec<Segment>) {
        let gpu = &self.gpu;
        for seg in segs.iter() {
            for p in self.slots[seg.slot].pictures.iter() {
                let first = std::cmp::max(seg.pos, p.at);
                let count = std::cmp::min(seg.pos + seg.rows(), p.at + p.rows()) - first;
                if let (Some(from), true) = (p.embedding, count > 0) {
                    for stream in 0..4 {
                        let to = self.s.streams.at(((seg.row + first - seg.pos) * WIDTH + stream * HIDDEN) * 2);
                        let from = from.at((first - p.at) * HIDDEN * 2);
                        gpu.copy_rows(self.pso.row_copy, from, HIDDEN, to, WIDTH, count, HIDDEN);
                    }
                }
            }
        }
        gpu.barrier();
    }

    /// Runs the model over the segments' rows and selects a token for each output row.
    fn forward(&mut self, segs: &Vec<Segment>) -> Result<(), String> {
        let mut rows: i64 = 0;
        let mut tokens: Vec<u32> = Vec::new();
        let mut positions: Vec<u32> = Vec::new();
        let mut blocks: Vec<u32> = Vec::new();
        let mut parents: Vec<u32> = Vec::new();
        let mut ancestors: Vec<u32> = Vec::new();
        let ctx = self.gpu.ctx;
        let started = ffi::now_ns();
        // The disk reads run while the pass is recorded.
        let mut sources: Vec<Buf> = Vec::new();
        for seg in segs.iter() {
            if seg.output == Output::All && self.slots[seg.slot].fetched.starts_with(&seg.tokens) {
                sources.push(self.bufs(seg.slot).ple_next);
                continue;
            }
            let to = self.s.ple_raw.at(seg.row * PLE_ROW_BYTES);
            self.gather(&seg.tokens, &seg.parents, self.before(seg.slot), to)?;
            sources.push(to);
        }
        let mut table = ffi::now_ns() - started;
        let ahead = self.ahead.take();
        for seg in segs.iter() {
            for (i, t) in seg.tokens.iter().enumerate() {
                tokens.push(*t as u32);
                let mut depth = i as i64;
                if !seg.parents.is_empty() {
                    let from = seg.parents[i] as u32;
                    let before = if i == 0 { 0 } else { ancestors[seg.row as usize + from as usize] };
                    parents.push(from);
                    ancestors.push(before | 1 << i as u32);
                    depth = before.count_ones() as i64;
                }
                for p in self.rotary(seg.slot, seg.pos + depth) {
                    positions.push(p as u32);
                }
            }
            for b in seg.pos / 4..(seg.pos + seg.rows()) / 4 {
                for p in self.rotary(seg.slot, b * 4) {
                    blocks.push(p as u32);
                }
            }
            rows += seg.rows();
        }
        let decode = rows <= self.batch;
        self.gpu.write(self.s.tokens, &tokens);
        self.gpu.write(self.s.positions, &positions);
        if !parents.is_empty() {
            self.gpu.write(self.s.parents, &parents);
            self.gpu.write(self.s.ancestors, &ancestors);
        }
        if !blocks.is_empty() {
            self.gpu.write(self.s.block_positions, &blocks);
        }
        if rows > ROUTE_ROWS || !self.moe_packed {
            ffi::m4_zero(ctx, self.s.counts.id, 0, LAYERS as i64 * EXPERTS * 4);
        }
        let has_gpu_penalties = self.prepare_penalties(segs);

        let mut pending_lanes: Vec<(usize, i64, i64)> = Vec::new();
        for p in self.pending.drain(..) {
            self.slots[p.slot].state_at = 1 - self.slots[p.slot].state_at;
            pending_lanes.push((p.slot, p.row, p.kept));
        }
        self.gates_at = 1 - self.gates_at;
        self.gpu.begin()?;
        self.encode_blits()?;
        let gpu = &self.gpu;
        let s = &self.s;
        gpu.set(self.pso.embed);
        gpu.bind(0, self.embedding.buf);
        gpu.bind(1, s.tokens);
        gpu.bind(2, s.streams);
        gpu.hc_params(3, rows, false, false);
        gpu.threads(HIDDEN / 4, rows);
        gpu.barrier();
        if self.vision.is_some() {
            self.encode_embeddings(segs);
        }
        gpu.mark(HYPER);

        let cache_only = segs.iter().all(|seg| seg.output == Output::None);
        let mut tap: usize = 0;
        for l in 0..LAYERS {
            if l == PLE_LAYER {
                // The GPU runs what comes before while the last rows of the table are read.
                let waiting = ffi::now_ns();
                if ffi::m4_cmd_flush_after_ple(ctx) != 0 {
                    return Err("cannot read the n-gram table".to_string());
                }
                table += ffi::now_ns() - waiting;
                // The rows of a long prompt's next chunk come into the cache while the GPU works on this one.
                if let Some((next, m2, m1)) = &ahead {
                    self.gather(next, &Vec::new(), (*m2, *m1), s.ple_ahead)?;
                }
                self.encode_ple(segs, &sources, rows);
                gpu.mark(NGRAMS);
            } else if SPLITS.contains(&l) {
                gpu.submit()?;
            }
            self.encode_hyper(&self.mixer_hyper[l], s.streams, 0, rows, l > 0 && l != PLE_LAYER, false);
            if let Some(d) = &self.draft {
                if TAPS.contains(&l) {
                    let to = d.taps.at(tap as i64 * HIDDEN * 2);
                    gpu.copy_rows(self.pso.row_copy, s.hidden, HIDDEN, to, TAP_WIDTH, rows, HIDDEN);
                    tap += 1;
                }
            }
            gpu.mark(HYPER);
            if is_qsa(l) {
                let last_cache = cache_only && l + 1 == LAYERS;
                self.encode_qsa(l / 4, segs, rows, last_cache);
                if last_cache { break; }
            } else {
                self.encode_gdn(l - l / 4, segs, rows, decode, &pending_lanes);
            }
            gpu.barrier();
            gpu.mark(if is_qsa(l) { QSA } else { GDN });
            self.encode_hyper(&self.ffn_hyper[l], s.streams, 0, rows, true, false);
            gpu.mark(HYPER);
            self.encode_moe(l, rows);
            gpu.barrier();
            gpu.mark(MOE);
        }

        let mut wanted: Vec<i64> = Vec::new();
        for seg in segs.iter() {
            let end = seg.row + seg.rows();
            for r in end - seg.outputs()..end {
                wanted.push(r);
            }
        }
        let outputs = wanted.len() as i64;
        if outputs > 0 {
            if wanted[0] == rows - outputs {
                let first = rows - outputs;
                self.encode_hyper(&self.final_hyper, s.streams.at(first * WIDTH * 2), first, outputs, true, true);
            } else {
                // The last rows of several prompts: finish their streams and put them side by side.
                gpu.set(self.pso.hc_combine);
                for r in wanted.iter() {
                    gpu.bind(0, s.streams.at(*r * WIDTH * 2));
                    gpu.bind(1, s.branch.at(*r * HIDDEN * 2));
                    gpu.bind(2, s.alpha.at(*r * 16));
                    gpu.hc_params(3, 1, true, false);
                    gpu.threads(HIDDEN / 4, 1);
                }
                gpu.barrier();
                for (i, r) in wanted.iter().enumerate() {
                    let to = s.last_streams.at(i as i64 * WIDTH * 2);
                    gpu.copy_rows(self.pso.row_copy, s.streams.at(*r * WIDTH * 2), WIDTH, to, WIDTH, 1, WIDTH);
                }
                gpu.barrier();
                self.encode_hyper(&self.final_hyper, s.last_streams, 0, outputs, false, true);
            }
            let fused_greedy = !has_gpu_penalties
                && self.head.packed
                && self.head.ty == Q6_K
                && outputs <= self.batch
                && ceil_div(self.vocab, 32) * 8 <= SHARDS * CANDIDATE_BYTES
                && segs.iter().all(|seg| seg.outputs() == 0 || self.slot_choice(seg.slot) == Choice::Greedy);
            let pre_ctx = match &self.draft {
                Some(d) => !gpu.rounds(&d.context, rows),
                None => false,
            };
            if fused_greedy {
                let groups = ceil_div(self.vocab, 32);
                let use_batch = outputs > VERIFY_ROWS;
                gpu.set(if use_batch { self.pso.head_argmax_partial_batch } else { self.pso.head_argmax_partial });
                ffi::m4_cmd_set_u32x8(gpu.ctx, 0, outputs, self.vocab, HIDDEN, 0, HIDDEN, Q6_K, 0, 0);
                gpu.bind(1, s.hidden);
                gpu.bind(2, self.head.buf);
                gpu.bind(3, s.candidates);
                gpu.groups(groups, ceil_div(outputs, if use_batch { 32 } else { 16 }), 64);
                if pre_ctx {
                    if let Some(d) = &self.draft {
                        gpu.linear(&d.context, d.taps, TAP_WIDTH, d.ctx, HIDDEN, rows, OUT_BF16);
                    }
                }
                gpu.barrier();
                gpu.set(self.pso.argmax_partials);
                gpu.bind(0, s.candidates);
                gpu.bind(1, s.selected);
                ffi::m4_cmd_set_u32x8(gpu.ctx, 2, outputs, groups, 0, 0, 1, 0, 0, 0);
                gpu.groups(outputs, 1, 512);
                if pre_ctx {
                    if let Some(d) = &self.draft {
                        gpu.rmsnorm(self.pso.rmsnorm, d.ctx, d.context_norm, d.ctx_normed, rows);
                    }
                }
            } else {
                gpu.linear_exact(&self.head, s.hidden, HIDDEN, s.logits, self.vocab, outputs, 0);
                if pre_ctx {
                    if let Some(d) = &self.draft {
                        gpu.linear(&d.context, d.taps, TAP_WIDTH, d.ctx, HIDDEN, rows, OUT_BF16);
                    }
                }
                gpu.barrier();
                self.encode_selection(segs, has_gpu_penalties);
                if pre_ctx {
                    if let Some(d) = &self.draft {
                        gpu.rmsnorm(self.pso.rmsnorm, d.ctx, d.context_norm, d.ctx_normed, rows);
                    }
                }
            }
            gpu.mark(HEAD);
        }
        // Drafting belongs to the same submission: after one that is only a few milliseconds long, macOS may unwire
        // the weights, and the next pass then waits hundreds of milliseconds for them.
        let lanes = self.draft_lanes(segs);
        if let Some(d) = &self.draft {
            let pre_ctx = outputs > 0 && !gpu.rounds(&d.context, rows);
            gpu.barrier();
            self.encode_context(d, segs, &lanes, rows, pre_ctx);
            gpu.mark(CONTEXT);
            if !lanes.is_empty() {
                gpu.barrier();
                if segs.iter().any(|x| x.branches()) {
                    let mut order = lanes.clone();
                    for i in 0..segs.len() {
                        if !order.contains(&i) { order.push(i); }
                    }
                    let kept: Vec<&Segment> = order[0..lanes.len()].iter().map(|i| &segs[*i]).collect();
                    self.encode_compaction(d, &kept);
                }
                self.encode_draft(d, segs, &lanes);
                gpu.mark(DRAFT);
            }
        }
        self.encode_prompt_saves(segs)?;
        self.gpu.finish()?;
        if self.gpu.profile {
            self.record_times(format!("{} rows of {} sequences, {} drafts", rows, segs.len(), lanes.len()), table);
        }
        self.read_proposals(segs, &lanes);
        Ok(())
    }

    /// Stages per-row repetition/frequency/presence penalty lists into GPU buffers before command encoding.
    fn prepare_penalties(&self, segs: &Vec<Segment>) -> bool {
        let mut needed = false;
        for seg in segs.iter() {
            if seg.outputs() > 0 && self.slot_choice(seg.slot) != Choice::Cpu && self.slots[seg.slot].sampler.params.has_penalties() {
                needed = true;
                break;
            }
        }
        if !needed {
            return false;
        }
        let mut meta: Vec<u32> = Vec::new();
        let mut entries: Vec<u32> = Vec::new();
        for seg in segs.iter() {
            let n = seg.outputs() as usize;
            if n == 0 {
                continue;
            }
            let slot = &self.slots[seg.slot];
            let p = &slot.sampler.params;
            let active = self.slot_choice(seg.slot) != Choice::Cpu && p.has_penalties();
            let rp_bits = (p.repeat_penalty as f32).to_bits();
            let fp_bits = (p.frequency_penalty as f32).to_bits();
            let pp_bits = (p.presence_penalty as f32).to_bits();
            for r in 0..n {
                if !active {
                    for _ in 0..8 { meta.push(0); }
                    continue;
                }
                let mut extra: Vec<i64> = Vec::new();
                if seg.output == Output::All && r > 0 {
                    let mut cur = r;
                    while cur > 0 {
                        extra.push(seg.tokens[cur]);
                        cur = seg.parents[cur] as usize;
                    }
                    extra.reverse();
                }
                let base_len = slot.generated.len();
                let total = base_len + extra.len();
                let window = if p.repeat_last_n < 0 { total } else { std::cmp::min(total, p.repeat_last_n as usize) };
                let from = total - window;
                let mut counts: std::collections::HashMap<i64, u32> = std::collections::HashMap::new();
                for idx in from..total {
                    let tok = if idx < base_len { slot.generated[idx] } else { extra[idx - base_len] };
                    let c = counts.get(&tok).copied().unwrap_or(0);
                    counts.insert(tok, c + 1);
                }
                let offset = (entries.len() / 2) as u32;
                let count = counts.len() as u32;
                for (tok, cnt) in counts.iter() {
                    entries.push(*tok as u32);
                    entries.push(*cnt);
                }
                meta.push(offset);
                meta.push(count);
                meta.push(rp_bits);
                meta.push(fp_bits);
                meta.push(pp_bits);
                meta.push(self.vocab as u32);
                meta.push(0);
                meta.push(0);
            }
        }
        self.gpu.write(self.s.penalty_meta, &meta);
        if !entries.is_empty() {
            self.gpu.write(self.s.penalty_entries, &entries);
        }
        true
    }

    /// Picks tokens on the GPU for the sequences whose settings allow it.
    fn encode_selection(&self, segs: &Vec<Segment>, has_penalties: bool) {
        let gpu = &self.gpu;
        let s = &self.s;
        let outputs: i64 = segs.iter().map(|seg| seg.outputs()).sum();
        if has_penalties && outputs > 0 {
            gpu.set(self.pso.penalties);
            gpu.bind(0, s.logits);
            gpu.bind(1, s.penalty_meta);
            gpu.bind(2, s.penalty_entries);
            gpu.groups(outputs, 1, 64);
            gpu.barrier();
        }
        if segs.len() > 1 && outputs > 0 && segs.iter().all(|seg| seg.outputs() == 0 || self.slot_choice(seg.slot) == Choice::Greedy) {
            gpu.set(self.pso.argmax);
            gpu.bind(0, s.logits);
            gpu.bind(1, s.selected);
            ffi::m4_cmd_set_u32x8(gpu.ctx, 2, outputs, self.vocab, 0, 0, 1, 0, 0, 0);
            gpu.groups(outputs, 1, 1024);
            return;
        }
        let mut row: i64 = 0;
        let mut gpu_picks: Vec<(i64, i64, i64, i64, i64, i64, i64)> = Vec::new();
        for seg in segs.iter() {
            let n = seg.outputs();
            let p = &self.slots[seg.slot].sampler.params;
            let logits = s.logits.at(row * self.vocab * 4);
            let selected = s.selected.at(row * 4);
            match self.slot_choice(seg.slot) {
                Choice::Greedy => {
                    gpu.set(self.pso.argmax);
                    gpu.bind(0, logits);
                    gpu.bind(1, selected);
                    ffi::m4_cmd_set_u32x8(gpu.ctx, 2, n, self.vocab, 0, 0, 1, 0, 0, 0);
                    gpu.groups(n, 1, 1024);
                }
                Choice::Gpu => {
                    let candidates = s.candidates.at(row * SHARDS * CANDIDATE_BYTES);
                    let shard_z = s.shard_z.at(row * SHARDS * 4);
                    let temperature = ffi::f32_bits(p.temperature);
                    let top_p = ffi::f32_bits(p.top_p);
                    let min_p = ffi::f32_bits(p.min_p);
                    let seed = (p.seed as i64 & 0x7FFFFFFF) ^ (seg.pos * 40503 & 0x7FFFFFFF);
                    gpu.set(self.pso.shard_topk_full);
                    gpu.bind(0, logits);
                    gpu.bind(1, candidates);
                    ffi::m4_cmd_set_u32x8(gpu.ctx, 2, n, self.vocab, temperature, top_p, p.top_k, seed, min_p, SHARDS);
                    gpu.bind(3, shard_z);
                    gpu.threads(SHARDS, n);
                    gpu_picks.push((row, n, temperature, top_p, p.top_k, seed, min_p));
                }
                Choice::Cpu => {}
            }
            row += n;
        }
        if !gpu_picks.is_empty() {
            gpu.barrier();
            gpu.set(self.pso.topkp_full);
            for (r, n, temperature, top_p, top_k, seed, min_p) in gpu_picks.iter() {
                let candidates = s.candidates.at(*r * SHARDS * CANDIDATE_BYTES);
                let selected = s.selected.at(*r * 4);
                let shard_z = s.shard_z.at(*r * SHARDS * 4);
                gpu.bind(0, candidates);
                gpu.bind(1, selected);
                ffi::m4_cmd_set_u32x8(gpu.ctx, 2, *n, self.vocab, *temperature, *top_p, *top_k, *seed, *min_p, SHARDS);
                gpu.bind(3, shard_z);
                gpu.threads(*n, 1);
            }
        }
    }

    // ---- DFlash2 ----

    fn draft_params(&self, index: i64, block: i64, pos: i64) {
        let g = &self.gpu;
        ffi::m4_cmd_set_u32x16(
            g.ctx, index, block, HIDDEN, DRAFT_INTER, 16, 2, 128, DRAFT_WINDOW, 0, pos, 2, 16, 256, 16, self.vocab,
            g.theta, g.eps,
        );
    }

    /// Rows per block for the active drafting lanes.
    fn draft_block(&self, d: &Draft, segs: &Vec<Segment>, slots: &Vec<usize>) -> i64 {
        let lanes = slots.len();
        let max_b = if lanes >= 6 {
            3
        } else if lanes >= 3 {
            4
        } else if lanes == 1 {
            let ema = self.slots[segs[slots[0]].slot].ema_kept;
            if ema < 4.0 { 8 } else if ema < 6.0 { 12 } else { d.block }
        } else {
            d.block
        };
        std::cmp::min(std::cmp::min(d.block, max_b), self.batch / std::cmp::max(lanes, 1) as i64)
    }

    /// The sequences of a pass to draft for: those whose next token the GPU picks.
    fn draft_lanes(&self, segs: &Vec<Segment>) -> Vec<usize> {
        let mut lanes: Vec<usize> = Vec::new();
        if self.draft.is_some() {
            for (i, seg) in segs.iter().enumerate() {
                if seg.output != Output::None && self.slot_choice(seg.slot) != Choice::Cpu {
                    lanes.push(i);
                }
            }
        }
        lanes
    }

    /// Finds the rows each sequence keeps, and turns their tapped hidden states into the draft's context.
    fn encode_context(&self, d: &Draft, segs: &Vec<Segment>, lanes: &Vec<usize>, rows: i64, pre_normed: bool) {
        let gpu = &self.gpu;
        let mut order = lanes.clone();
        for i in 0..segs.len() {
            if !order.contains(&i) {
                order.push(i);
            }
        }
        let kept: Vec<&Segment> = order.iter().map(|i| &segs[*i]).collect::<Vec<&Segment>>();
        // Only drafted rows can be rejected.
        let drafted = |lane: usize| lane < lanes.len() && kept[lane].output == Output::All;
        for (lane, p) in kept.iter().enumerate() {
            let verify = drafted(lane) as i64;
            gpu.set(if verify == 1 { d.pso.advance_tree } else { d.pso.advance });
            gpu.bind(1, self.s.tokens);
            gpu.bind(2, d.anchors);
            gpu.bind(3, d.positions);
            gpu.bind(4, d.kept);
            gpu.bind(6, self.s.parents);
            gpu.bind(7, d.paths);
            // Selected tokens lie by output row, which is the row of the pass when every row has one.
            let mut output: i64 = 0;
            for seg in segs.iter() {
                if verify == 0 && seg.row < p.row {
                    output += seg.outputs();
                }
            }
            gpu.bind(0, self.s.selected.at(output * 4));
            ffi::m4_cmd_set_u32x8(gpu.ctx, 5, lane as i64, p.row, p.rows(), p.pos, verify, 0, 0, 0);
            gpu.threads(1, 1);
        }
        if !pre_normed {
            let rounded = gpu.rounds(&d.context, rows);
            if rounded {
                gpu.round_inputs(d.taps, TAP_WIDTH, rows, 0);
                gpu.barrier();
                gpu.project(&d.context, d.taps, d.ctx, HIDDEN, rows, true);
            } else {
                gpu.linear(&d.context, d.taps, TAP_WIDTH, d.ctx, HIDDEN, rows, OUT_BF16);
            }
            gpu.barrier();
            gpu.rmsnorm(self.pso.rmsnorm, d.ctx, d.context_norm, d.ctx_normed, rows);
            gpu.barrier();
        }
        for (l, w) in d.layers.iter().enumerate() {
            let kv = d.ctx_kv.at(l as i64 * self.chunk * 1024);
            for (first, m) in w.kv.parts.iter() {
                gpu.linear(m, d.ctx_normed, HIDDEN, kv.at(*first * 2), 512, rows, OUT_BF16);
            }
        }
        gpu.barrier();
        for (l, w) in d.layers.iter().enumerate() {
            for (lane, p) in kept.iter().enumerate() {
                let b = self.bufs(p.slot);
                let ring = l as i64 * 2 * DRAFT_WINDOW * 256;
                gpu.set(if drafted(lane) { d.pso.ctx_kv_tree } else { d.pso.ctx_kv });
                gpu.bind(0, d.ctx_kv.at((l as i64 * self.chunk + p.row) * 1024));
                gpu.bind(1, w.k_norm);
                gpu.bind(2, b.draft_keys.at(ring));
                gpu.bind(3, b.draft_values.at(ring));
                ffi::m4_cmd_set_u32x8(gpu.ctx, 4, 0, 0, 0, 0, 0, 0, 0, 0);
                self.draft_params(5, d.block, p.pos);
                gpu.bind(6, if drafted(lane) { d.paths } else { d.kept }.at(lane as i64 * 4));
                gpu.groups(2, p.rows(), 32);
            }
        }
    }

    /// Makes the accepted rows of each lane the first ones in all that the pass kept of them, as if there had been no
    /// others. The recurrent state advances over them at the next pass.
    fn encode_compaction(&self, d: &Draft, segs: &Vec<&Segment>) {
        let gpu = &self.gpu;
        let ctx = gpu.ctx;
        let lanes = segs.len() as i64;
        let row = WIDTH * 2;
        let mut rows: Vec<u64> = Vec::new();
        for g in 0..self.gdn.len() {
            for seg in segs.iter() {
                let conv = self.bufs(seg.slot).conv[1 - self.slots[seg.slot].conv_at];
                rows.push(ffi::m4_gpu_address(ctx, conv.id, (g as i64 * (3 + VERIFY_ROWS) + 3) * row));
                rows.push(row as u64);
            }
            for seg in segs.iter() {
                let gates = self.s.gates[self.gates_at].at(self.stash_row(g, seg.row, true) * GATES * 2);
                rows.push(ffi::m4_gpu_address(ctx, gates.id, gates.off));
                rows.push((GATES * 2) as u64);
            }
        }
        for seg in segs.iter() {
            let ple = self.bufs(seg.slot).ple[1 - self.slots[seg.slot].conv_at];
            rows.push(ffi::m4_gpu_address(ctx, ple.id, 9 * row));
            rows.push(row as u64);
        }
        gpu.set(self.pso.compact_rows);
        ffi::m4_cmd_set_bytes(ctx, 0, &ffi::pack_u64_slice(&rows));
        gpu.bind(1, d.paths);
        ffi::m4_cmd_set_u32x8(ctx, 2, lanes, 0, 0, 0, 0, 0, 0, 0);
        gpu.groups(rows.len() as i64 / 2, 1, 256);

        let mut table: Vec<u8> = Vec::new();
        let mut norms: Vec<u64> = Vec::new();
        for (q, w) in self.qsa.iter().enumerate() {
            table.extend_from_slice(&self.qsa_lane_table(q, segs));
            norms.push(ffi::m4_gpu_address(ctx, w.index_k_norm.id, w.index_k_norm.off));
        }
        gpu.set(self.pso.compact_kv);
        ffi::m4_cmd_set_bytes(ctx, 0, &table);
        gpu.bind(1, d.paths);
        ffi::m4_cmd_set_bytes(ctx, 2, &ffi::pack_u64_slice(&norms));
        gpu.bind(3, self.s.block_positions);
        self.qsa_params(4, lanes, 0, false);
        gpu.groups(5, self.qsa.len() as i64 * lanes, 32);
    }

    fn encode_draft_conv(
        &self, d: &Draft, finish: bool, x: Buf, base: Buf, out: Buf, residual: Buf, rows: i64, block: i64,
    ) {
        let gpu = &self.gpu;
        gpu.set(if finish { d.pso.conv_resid } else { d.pso.conv_prep });
        gpu.bind(0, x);
        gpu.bind(1, d.dynamic);
        gpu.bind(2, base);
        gpu.bind(3, out);
        gpu.bind(4, residual);
        self.draft_params(5, block, 0);
        gpu.threads(HIDDEN / 4, rows);
        gpu.barrier();
    }

    /// Finishes a branch of a draft layer and normalizes the sum for the next one.
    fn encode_draft_sum(
        &self, d: &Draft, x: Buf, base: Buf, out: Buf, residual: Buf, norm: Buf, rows: i64, block: i64,
    ) {
        let gpu = &self.gpu;
        gpu.set(d.pso.conv_resid_norm);
        gpu.bind(0, x);
        gpu.bind(1, d.dynamic);
        gpu.bind(2, base);
        gpu.bind(3, out);
        gpu.bind(4, residual);
        self.draft_params(5, block, 0);
        gpu.bind(6, norm);
        gpu.bind(7, d.normed);
        gpu.groups(rows, 1, 256);
        gpu.barrier();
    }

    /// silu(gate) * up of the draft's feed-forward layers.
    fn encode_draft_gate_up(&self, d: &Draft, w: &DraftLayer, rows: i64) {
        let gpu = &self.gpu;
        if w.gate.packed && w.gate.ty == Q4_0 && w.up.packed && w.up.ty == Q4_0 {
            gpu.set(d.pso.gate_up_q4);
            ffi::m4_cmd_set_u32x8(gpu.ctx, 0, rows, DRAFT_INTER, HIDDEN, DRAFT_INTER, HIDDEN, Q4_0, OUT_BF16, 0);
            gpu.bind(1, d.conv);
            gpu.bind(2, w.gate.buf);
            gpu.bind(3, w.up.buf);
            gpu.bind(4, d.swiglu);
            gpu.groups(ceil_div(DRAFT_INTER, 32), ceil_div(rows, 16), 256);
            gpu.barrier();
            return;
        }
        gpu.linear(&w.gate, d.conv, HIDDEN, d.gate, DRAFT_INTER, rows, OUT_BF16);
        gpu.linear(&w.up, d.conv, HIDDEN, d.up, DRAFT_INTER, rows, OUT_BF16);
        gpu.barrier();
        gpu.set(d.pso.swiglu);
        gpu.bind(0, d.gate);
        gpu.bind(1, d.up);
        gpu.bind(2, d.swiglu);
        gpu.threads(rows * DRAFT_INTER, 1);
        gpu.barrier();
    }

    /// Whether a sequence's latest tokens are nearly all in the narrow draft vocabulary.
    fn stays_narrow(&self, seg: &Segment) -> bool {
        // What the pass itself reads counts only for a prompt: the rest are guesses, but for the first.
        let sure = if seg.output == Output::All { 1 } else { seg.tokens.len() };
        let past = &self.slots[seg.slot].tokens;
        let mut misses: usize = 0;
        for i in 0..NARROW_WINDOW {
            let token = if i < sure {
                seg.tokens[sure - 1 - i]
            } else if i - sure < past.len() {
                past[past.len() - 1 - (i - sure)]
            } else {
                break;
            };
            if token >= NARROW_HEAD && token < NARROW_TAIL {
                misses += 1;
            }
        }
        misses < NARROW_MISSES
    }

    /// Drafts a tree of up to block - 1 tokens in a row after the token each lane's sequence just got.
    fn encode_draft(&self, d: &Draft, segs: &Vec<Segment>, slots: &Vec<usize>) {
        let gpu = &self.gpu;
        let lanes = slots.len() as i64;
        let block = self.draft_block(d, segs, slots);
        let rows = lanes * block;
        let count = block - 1;
        let row_size = HIDDEN * 2;
        gpu.set(d.pso.embed);
        gpu.bind(0, self.embedding.buf);
        gpu.bind(1, d.anchors);
        gpu.bind(2, d.x);
        ffi::m4_cmd_set_u32x8(gpu.ctx, 3, block, HIDDEN, MASK_TOKEN, 0, 0, 0, 0, 0);
        gpu.threads(HIDDEN / 4, rows);
        gpu.barrier();
        gpu.rmsnorm(self.pso.rmsnorm, d.x, d.layers[0].attn_norm, d.normed, rows);
        gpu.barrier();
        let mut context: i64 = 0;
        for i in slots.iter() {
            context += std::cmp::min(segs[*i].pos + segs[*i].rows(), DRAFT_WINDOW);
        }
        let heads = d.pso.attn_heads != 0 && context >= DRAFT_LONG * lanes;
        for (l, w) in d.layers.iter().enumerate() {
            gpu.linear(&w.attn_dynamic, d.normed, HIDDEN, d.dynamic, 512, rows, OUT_BF16);
            gpu.barrier();
            self.encode_draft_conv(d, false, d.normed, w.attn_base, d.conv, d.x, rows, block);
            for (first, m) in w.qkv.parts.iter() {
                gpu.linear(m, d.conv, HIDDEN, d.qkv.at(*first * 2), DRAFT_QKV, rows, OUT_BF16);
            }
            gpu.barrier();
            gpu.set(d.pso.qk_rope);
            gpu.bind(0, d.qkv);
            gpu.bind(1, w.q_norm);
            gpu.bind(2, w.k_norm);
            gpu.bind(3, d.positions);
            gpu.bind(4, d.queries);
            gpu.bind(5, d.keys);
            gpu.bind(6, d.values);
            self.draft_params(7, block, 0);
            gpu.groups(5, rows, 128);
            gpu.barrier();
            let ring = l as i64 * 2 * DRAFT_WINDOW * 256;
            let mut rings: Vec<u64> = Vec::new();
            for seg in slots.iter() {
                let b = self.bufs(segs[*seg].slot);
                rings.push(ffi::m4_gpu_address(gpu.ctx, b.draft_keys.id, ring));
                rings.push(ffi::m4_gpu_address(gpu.ctx, b.draft_values.id, ring));
            }
            gpu.set(if heads { d.pso.attn_heads } else { d.pso.attn });
            gpu.bind(0, d.queries);
            ffi::m4_cmd_set_bytes(gpu.ctx, 1, &ffi::pack_u64_slice(&rings));
            gpu.bind(3, d.keys);
            gpu.bind(4, d.values);
            gpu.bind(5, d.positions);
            gpu.bind(6, d.attn);
            self.draft_params(7, block, 0);
            gpu.groups(16, if heads { lanes * ceil_div(block, 8) } else { rows }, 256);
            gpu.barrier();
            gpu.linear(&w.out, d.attn, HIDDEN, d.mid, HIDDEN, rows, OUT_BF16);
            gpu.barrier();
            self.encode_draft_sum(d, d.mid, w.attn_base, d.residual, d.x, w.ffn_norm, rows, block);
            gpu.linear(&w.ffn_dynamic, d.normed, HIDDEN, d.dynamic, 512, rows, OUT_BF16);
            gpu.barrier();
            self.encode_draft_conv(d, false, d.normed, w.ffn_base, d.conv, d.residual, rows, block);
            self.encode_draft_gate_up(d, w, rows);
            gpu.linear(&w.down, d.swiglu, DRAFT_INTER, d.down, HIDDEN, rows, OUT_BF16);
            gpu.barrier();
            if l + 1 < d.layers.len() {
                self.encode_draft_sum(d, d.down, w.ffn_base, d.x, d.residual, d.layers[l + 1].attn_norm, rows, block);
            } else {
                self.encode_draft_conv(d, true, d.down, w.ffn_base, d.x, d.residual, rows, block);
            }
        }
        // The anchor's row proposes nothing; normalize all proposed rows in one strided dispatch.
        let proposed = lanes * count;
        gpu.set(self.pso.rmsnorm);
        gpu.bind(0, d.x);
        gpu.bind(1, d.norm);
        gpu.bind(2, d.hidden);
        ffi::m4_cmd_set_u32x8(gpu.ctx, 3, proposed, HIDDEN, HIDDEN, HIDDEN, HIDDEN, 0, block, 0);
        gpu.groups(proposed, 1, 256);
        gpu.barrier();
        let narrow = self.vocab == VOCAB && slots.iter().all(|i| self.stays_narrow(&segs[*i]));
        let vocab = if narrow { NARROW_VOCAB } else { self.vocab };
        if narrow {
            let tail = self.head.slice(NARROW_TAIL, VOCAB - NARROW_TAIL);
            gpu.linear(&self.head.slice(0, NARROW_HEAD), d.hidden, HIDDEN, d.logits, vocab, proposed, 0);
            gpu.linear(&tail, d.hidden, HIDDEN, d.logits.at(NARROW_HEAD * 4), vocab, proposed, 0);
        } else {
            gpu.linear(&self.head, d.hidden, HIDDEN, d.logits, vocab, proposed, 0);
        }
        gpu.linear(&d.selector, d.hidden, HIDDEN, d.selected, 256, proposed, 0);
        gpu.barrier();
        gpu.set(if narrow { self.pso.shard_topk_narrow } else { self.pso.shard_topk });
        gpu.bind(0, d.logits);
        gpu.bind(1, self.s.candidates);
        ffi::m4_cmd_set_u32x8(gpu.ctx, 2, proposed, vocab, 0, 0, DRAFT_TOP_K, 0, 0, SHARDS);
        gpu.threads(SHARDS, proposed);
        gpu.barrier();
        let field = |i: i64| d.trees.at(i * lanes * VERIFY_ROWS * 4);
        gpu.set(d.pso.select);
        gpu.bind(0, self.s.candidates);
        gpu.bind(1, d.selected);
        gpu.bind(2, d.predecessors);
        gpu.bind(3, d.successors);
        gpu.bind(4, d.anchors);
        gpu.bind(5, field(0));
        self.draft_params(6, block, 0);
        let min_prob = ffi::f32_bits(self.min_prob);
        ffi::m4_cmd_set_u32x8(gpu.ctx, 7, SHARDS, self.nodes, TREE_BRANCHES, min_prob, 0, 0, 0, 0);
        gpu.bind(8, field(1));
        gpu.bind(9, field(2));
        gpu.bind(10, field(3));
        gpu.bind(11, field(TREE_FIELDS));
        gpu.bind(12, field(4));
        gpu.groups(lanes, 1, 256);
    }

    fn read_proposals(&mut self, segs: &Vec<Segment>, lanes: &Vec<usize>) {
        for seg in segs.iter() {
            self.slots[seg.slot].proposals.clear();
            self.slots[seg.slot].parents.clear();
            self.slots[seg.slot].proposal_odds.clear();
        }
        let from = match &self.draft {
            Some(d) => d.trees,
            None => return,
        };
        if lanes.is_empty() {
            return;
        }
        let field = lanes.len() * VERIFY_ROWS as usize;
        let words = TREE_FIELDS as usize * field + lanes.len();
        let mut bytes: Vec<u8> = Vec::new();
        ffi::m4_read_u32_vec(self.gpu.ctx, from.id, from.off, &mut bytes, words as i64);
        let word = |i: usize| u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
        let mut odds: Vec<Vec<f64>> = Vec::new();
        for lane in 0..lanes.len() {
            let first = 4 * field + lane * VERIFY_ROWS as usize;
            let count = word(TREE_FIELDS as usize * field + lane) as usize;
            odds.push((first + 1..first + count).map(|i| f32::from_bits(word(i)) as f64).collect::<Vec<f64>>());
        }
        let cap_rows = if lanes.len() >= 3 { std::cmp::max(lanes.len(), std::cmp::min(self.batch as usize, VERIFY_ROWS as usize)) } else { self.batch as usize };
        let progress: Vec<usize> = lanes.iter().map(|i| self.slots[segs[*i].slot].generated.len()).collect();
        let worth = worth_verifying(&odds, &progress, cap_rows);
        for (lane, i) in lanes.iter().enumerate() {
            let s = &mut self.slots[segs[*i].slot];
            s.proposal_odds.clear();
            let first = lane * VERIFY_ROWS as usize;
            // Where the rows of the tree went. A row is likelier than those after it, so it stays if one of them does.
            let mut place = vec![0i64; VERIFY_ROWS as usize];
            for (r, keep) in worth[lane].iter().enumerate() {
                if *keep {
                    s.proposals.push(word(first + r + 1) as i64);
                    s.parents.push(place[word(field + first + r + 1) as usize]);
                    s.proposal_odds.push(odds[lane][r]);
                    place[r + 1] = s.proposals.len() as i64;
                }
            }
        }
    }
}

/// Which of each lane's proposals the next pass should verify, given the probability that it gets to each of them:
/// another row must add tokens at a better rate than the whole pass gives them. `most` rows at most.
fn worth_verifying(odds: &Vec<Vec<f64>>, progress: &Vec<usize>, most: usize) -> Vec<Vec<bool>> {
    let mut worth: Vec<Vec<bool>> = Vec::new();
    let mut order: Vec<(f64, f64, usize, usize)> = Vec::new();
    let max_prog = progress.iter().copied().max().unwrap_or(0);
    let min_prog = progress.iter().copied().min().unwrap_or(0);
    let spread = max_prog.saturating_sub(min_prog);
    let balance = odds.len() >= 3 && spread > 0 && spread <= 64;
    for (lane, p) in odds.iter().enumerate() {
        worth.push(vec![false; p.len()]);
        let lag = if balance { max_prog.saturating_sub(progress[lane]) as f64 } else { 0.0 };
        let boost = if balance { 1.0 + 0.16 * lag.min(16.0) } else { 1.0 };
        for (r, chance) in p.iter().enumerate() {
            order.push((*chance * boost, *chance, r, lane));
        }
    }
    // Of equal ones, the earlier rows of a tree go first.
    order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.2.cmp(&b.2)));
    let mut tokens = odds.len() as f64;
    let single = odds.len() == 1;
    let mut rows = odds.len() as i32;
    let mut cost = if single { 11.5 } else { PASS_ROWS + LANE_ROWS * tokens };
    for (prio, chance, r, lane) in order.iter().take(most.saturating_sub(odds.len())) {
        let marginal = if single { 0.25 + 0.75 * (31.0_f64 / 32.0_f64).powi(rows) } else { 1.0 };
        let eff = if balance { *prio } else { *chance };
        if eff * cost <= tokens * marginal {
            break;
        }
        worth[*lane][*r] = true;
        tokens += *chance;
        cost += marginal;
        rows += 1;
    }
    worth
}
