#ifndef JET_ABI_H
#define JET_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint32_t jet_u32;
typedef int32_t  jet_i32;
typedef uint64_t jet_u64;
typedef float    jet_f32;
#else
#include <stdint.h>
typedef uint32_t jet_u32;
typedef int32_t  jet_i32;
typedef uint64_t jet_u64;
typedef float    jet_f32;
#endif

// GGML quantization type IDs (exact GGUF v3 specification)
enum JetGgmlType {
    JET_TYPE_F32     = 0,
    JET_TYPE_F16     = 1,
    JET_TYPE_Q4_0    = 2,
    JET_TYPE_Q4_1    = 3,
    JET_TYPE_Q5_0    = 6,
    JET_TYPE_Q5_1    = 7,
    JET_TYPE_Q8_0    = 8,
    JET_TYPE_Q8_1    = 9,
    JET_TYPE_Q2_K    = 10,
    JET_TYPE_Q3_K    = 11,
    JET_TYPE_Q4_K    = 12,
    JET_TYPE_Q5_K    = 13,
    JET_TYPE_Q6_K    = 14,
    JET_TYPE_Q8_K    = 15,
    JET_TYPE_IQ2_XXS = 16,
    JET_TYPE_IQ2_XS  = 17,
    JET_TYPE_IQ3_XXS = 18,
    JET_TYPE_IQ1_S   = 19,
    JET_TYPE_IQ4_NL  = 20,
    JET_TYPE_IQ3_S   = 21,
    JET_TYPE_IQ2_S   = 22,
    JET_TYPE_IQ4_XS  = 23,
    JET_TYPE_IQ1_M   = 29,
    JET_TYPE_BF16    = 30
};

// Qwen4-35B-A3B constants
#define JET_Q4_HIDDEN         2048u
#define JET_Q4_STREAMS        4u
#define JET_Q4_STREAM_WIDTH   8192u
#define JET_Q4_HC_RANK        256u
#define JET_Q4_LAYERS         40u
#define JET_Q4_VOCAB          248320u
#define JET_Q4_EXPERTS        256u
#define JET_Q4_TOP_K          8u
#define JET_Q4_EXPERT_INTER   512u
#define JET_Q4_GDN_K_HEADS    16u
#define JET_Q4_GDN_V_HEADS    32u
#define JET_Q4_GDN_HEAD_DIM   128u
#define JET_Q4_GDN_CONV_DIM   8192u
#define JET_Q4_GDN_CONV_TAPS  4u
#define JET_Q4_ATTN_Q_HEADS   16u
#define JET_Q4_ATTN_KV_HEADS  2u
#define JET_Q4_ATTN_HEAD_DIM  256u
#define JET_Q4_ROPE_PAIRS     32u
#define JET_Q4_IDX_HEADS      4u
#define JET_Q4_IDX_DIM        128u
#define JET_Q4_IDX_BLOCK_TOKS 4u
#define JET_Q4_IDX_TOP_BLOCKS 512u
#define JET_Q4_PLE_HEADS      16u
#define JET_Q4_PLE_HEAD_DIM   128u
#define JET_Q4_PLE_WIDTH      2048u
#define JET_Q4_RMS_EPS        1e-6f
#define JET_Q4_ROPE_THETA     10000000.0f

// Linear projection parameters (M rows x K cols) * (N rows x K cols)^T -> (M x N)
typedef struct {
    jet_u32 M;          // batch / sequence rows
    jet_u32 N;          // output features
    jet_u32 K;          // input features
    jet_u32 row_stride; // output row stride (elements)
    jet_u32 in_stride;  // input row stride (elements)
    jet_u32 ggml_type;  // JetGgmlType
    jet_u32 flags;      // bit 0: accumulate into dst, bit 1: bias present, bit 2: bf16_out
    jet_u32 pad;
} JetLinearParams;

// Hyper-Connection parameters
typedef struct {
    jet_u32 rows;       // number of tokens M
    jet_u32 hidden;     // D = 2048
    jet_u32 streams;    // S = 4
    jet_u32 rank;       // R = 256
    jet_f32 eps;        // 1e-6f
    jet_u32 has_prev;   // 1 if folding previous branch into streams first
    jet_u32 is_final;   // 1 if final HC (produces single hidden D output)
    jet_u32 pad;
} JetHcParams;

// PLE Layer-1 parameters
typedef struct {
    jet_u32 rows;
    jet_u32 seq_pos;
    jet_u32 eos_token;
    jet_u32 img_token;
    jet_f32 eps;
    jet_u32 n_heads;    // 16
    jet_u32 head_dim;   // 128
    jet_u32 conv_taps;  // 4
} JetPleParams;

// GDN (Gated DeltaNet) parameters
typedef struct {
    jet_u32 rows;       // M tokens (1..16 decode/verify, or chunk size for prefill)
    jet_u32 k_heads;    // 16
    jet_u32 v_heads;    // 32
    jet_u32 head_dim;   // 128
    jet_u32 conv_dim;   // 8192
    jet_u32 conv_taps;  // 4
    jet_u32 slot_id;    // active sequence slot (or indirect via slot_table)
    jet_u32 flags;      // bit 0: state is bf16 (else f32), bit 1: sigmoid_gate (1 for qwen4)
    jet_f32 eps;        // 1e-6f
    jet_u32 chunk_size; // 64 for chunked prefill
    jet_u32 pad0;
    jet_u32 pad1;
} JetGdnParams;

// QSA Full Attention + Block Indexer parameters
typedef struct {
    jet_u32 rows;       // M query tokens
    jet_u32 pos_start;  // starting sequence position
    jet_u32 kv_len;     // total KV tokens visible (pos_start + rows)
    jet_u32 q_heads;    // 16
    jet_u32 kv_heads;   // 2
    jet_u32 head_dim;   // 256
    jet_u32 rope_pairs; // 32
    jet_u32 idx_heads;  // 4
    jet_u32 idx_dim;    // 128
    jet_u32 top_blocks; // 512
    jet_u32 max_ctx;    // KV cache max sequence length per slot
    jet_u32 slot_id;    // active slot
    jet_f32 rope_theta; // 1e7
    jet_f32 eps;        // 1e-6f
    jet_u32 kv_format;  // 0=bf16, 1=int8, 2=nvfp4
    jet_u32 sparse_on;  // 1 if kv_len > top_blocks * 4
} JetQsaParams;

// MoE parameters
typedef struct {
    jet_u32 rows;           // M tokens
    jet_u32 hidden;         // 2048
    jet_u32 inter;          // 512
    jet_u32 num_experts;    // 256
    jet_u32 top_k;          // 8
    jet_u32 gate_type;      // JetGgmlType of ffn_gate_exps
    jet_u32 up_type;        // JetGgmlType of ffn_up_exps
    jet_u32 down_type;      // JetGgmlType of ffn_down_exps
    jet_u32 gate_exp_bytes; // bytes per single expert in gate_exps
    jet_u32 up_exp_bytes;   // bytes per single expert in up_exps
    jet_u32 down_exp_bytes; // bytes per single expert in down_exps
    jet_u32 flags;          // bit 0: has_shared_expert, bit 1: renorm_topk
} JetMoeParams;

// DFlash2 Draft parameters
typedef struct {
    jet_u32 block_size;     // 8 or 16
    jet_u32 hidden;         // 2048
    jet_u32 inter;          // 6144
    jet_u32 q_heads;        // 16
    jet_u32 kv_heads;       // 2
    jet_u32 head_dim;       // 128
    jet_u32 window;         // 2048
    jet_u32 ctx_len;        // current valid context tokens in ring
    jet_u32 pos_start;      // current RoPE position
    jet_u32 conv_k;         // 2
    jet_u32 conv_groups;    // 16
    jet_u32 selector_rank;  // 256
    jet_u32 selector_topk;  // 16
    jet_u32 vocab_size;     // 248320
    jet_f32 rope_theta;     // 1e7
    jet_f32 eps;            // 1e-6f
} JetDFlashParams;

// Sampling / Verification parameters
typedef struct {
    jet_u32 rows;
    jet_u32 vocab;
    jet_f32 temperature;
    jet_f32 top_p;
    jet_u32 top_k;
    jet_u32 seed;
    jet_f32 min_p;
    jet_u32 pad;
} JetSampleParams;

typedef struct {
    jet_u32 offset;
    jet_u32 count;
    jet_f32 repeat_penalty;
    jet_f32 freq_penalty;
    jet_f32 pres_penalty;
    jet_u32 vocab;
    jet_u32 pad0;
    jet_u32 pad1;
} JetPenaltyRow;

#endif // JET_ABI_H
