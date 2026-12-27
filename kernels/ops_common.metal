// Shared math helpers and utility kernels.
// Other kernel files define JET_OPS_HELPERS_ONLY before including this file to get the helpers only.
// All reductions assume nothing about threadgroup size unless a kernel says so.
#ifndef JET_OPS_HELPERS
#define JET_OPS_HELPERS
#include "jet_abi.h"

constant float JET_LOG2E = 1.44269504089f;
constant float JET_LN2 = 0.69314718056f;

inline float jet_sigmoid(float x) { return 1.0f / (1.0f + fast::exp2(-x * JET_LOG2E)); }
inline float jet_silu(float x) { return x / (1.0f + fast::exp2(-x * JET_LOG2E)); }
inline float4 jet_sigmoid4(float4 x) { return 1.0f / (1.0f + fast::exp2(-x * JET_LOG2E)); }
inline float4 jet_silu4(float4 x) { return x / (1.0f + fast::exp2(-x * JET_LOG2E)); }
inline float jet_softplus(float x) {
    return max(x, 0.0f) + log2(1.0f + fast::exp2(-fabs(x) * JET_LOG2E)) * JET_LN2;
}
// Verify trees: row 0 of a lane is its anchor, and every other row follows its parent, an earlier one. The path to a row
// is a mask of rows, its own included, so the row at depth j is the j-th set bit.
inline uint jet_path_row(uint path, uint j) {
    for (; j > 0; --j) path &= path - 1;
    return ctz(path);
}
// Sum of each thread's value over the threadgroup. `p` needs one float per simdgroup.
inline float jet_tg_sum(float v, uint lane, uint sg, uint nsg, threadgroup float *p) {
    float s = simd_sum(v);
    if (lane == 0) p[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < nsg; ++i) total += p[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}
inline float4 jet_tg_sum4(float4 v, uint lane, uint sg, uint nsg, threadgroup float4 *p) {
    const float4 s = simd_sum(v);
    if (lane == 0) p[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = 0.0f;
    for (uint i = 0; i < nsg; ++i) total += p[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}
#endif

#ifndef JET_OPS_HELPERS_ONLY

typedef struct { jet_u32 rows, cols, src_stride, dst_stride, src_offset, dst_offset; } JetRowCopyParams;

// ---- embedding gather + Hyper-Connection init ----
// threads = (hidden/4, rows)
template <typename S>
kernel void jet_embed_gather_hc_init_t(
    device const bfloat4 *table [[buffer(0)]],
    device const uint *tokens [[buffer(1)]],
    device vec<S, 4> *streams [[buffer(2)]],
    constant JetHcParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint q = p.hidden / 4;
    const vec<S, 4> v = vec<S, 4>(float4(table[ulong(tokens[gid.y]) * q + gid.x]));
    device vec<S, 4> *row = streams + ulong(gid.y) * p.streams * q;
    for (uint s = 0; s < p.streams; ++s) row[s * q + gid.x] = v;
}
template [[host_name("jet_embed_gather_hc_init")]] kernel decltype(jet_embed_gather_hc_init_t<bfloat>) jet_embed_gather_hc_init_t<bfloat>;
template [[host_name("jet_embed_gather_hc_init_f32")]] kernel decltype(jet_embed_gather_hc_init_t<float>) jet_embed_gather_hc_init_t<float>;

// ---- RMSNorm ----
// JetLinearParams: M rows, K cols (a multiple of 4), in_stride, row_stride. threadgroups = M, any width.
template <typename T>
kernel void jet_rmsnorm_t(
    device const T *src [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device T *dst [[buffer(2)]],
    constant JetLinearParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float partial[64];
    const uint src_row = p.flags > 1u ? (row / (p.flags - 1u)) * p.flags + 1u + (row % (p.flags - 1u)) : row;
    device const packed_vec<T, 4> *in = (device const packed_vec<T, 4> *)(src + ulong(src_row) * p.in_stride);
    device packed_vec<T, 4> *out = (device packed_vec<T, 4> *)(dst + ulong(row) * p.row_stride);
    float sq = 0.0f;
    for (uint d = tid; d < p.K / 4; d += tgs) { const float4 x = float4(vec<T, 4>(in[d])); sq += dot(x, x); }
    const float r = rsqrt(jet_tg_sum(sq, lane, sg, nsg, partial) / float(p.K) + JET_Q4_RMS_EPS);
    for (uint d = tid; d < p.K / 4; d += tgs)
        out[d] = vec<T, 4>(float4(vec<T, 4>(in[d])) * r * float4(((device const packed_float4 *)weight)[d]));
}
template [[host_name("jet_rmsnorm_f32")]] kernel decltype(jet_rmsnorm_t<float>) jet_rmsnorm_t<float>;
template [[host_name("jet_rmsnorm_bf16")]] kernel decltype(jet_rmsnorm_t<bfloat>) jet_rmsnorm_t<bfloat>;

// ---- greedy argmax ----
// JetSampleParams.vocab. threadgroups = rows, use the pipeline's max width (e.g. 1024).
// Ties resolve to the lowest token id.
template <typename T>
kernel void jet_argmax_vocab_t(
    device const T *logits [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant JetSampleParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float values[64];
    threadgroup uint ids[64];
    device const T *in = logits + ulong(row) * p.vocab;
    device const packed_vec<T, 4> *in4 = (device const packed_vec<T, 4> *)in;
    float4 top = -FLT_MAX;
    uint4 at = 0xffffffffu;
    for (uint i = tid; i < p.vocab / 4; i += tgs) {
        const float4 v = float4(vec<T, 4>(in4[i]));
        const bool4 more = v > top;
        top = select(top, v, more);
        at = select(at, i * 4 + uint4(0, 1, 2, 3), more);
    }
    if (tid < p.vocab % 4) {
        const uint i = p.vocab / 4 * 4 + tid;
        const float v = float(in[i]);
        if (v > top.x) { top.x = v; at.x = i; }
    }
    const float best = max(max(top.x, top.y), max(top.z, top.w));
    const uint4 ties = select(uint4(0xffffffffu), at, top == best);
    const uint id = min(min(ties.x, ties.y), min(ties.z, ties.w));
    float m = simd_max(best);
    uint mid = simd_min(best == m ? id : 0xffffffffu);
    if (lane == 0) { values[sg] = m; ids[sg] = mid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = values[0];
        uint w = ids[0];
        for (uint i = 1; i < nsg; ++i)
            if (values[i] > v || (values[i] == v && ids[i] < w)) { v = values[i]; w = ids[i]; }
        tokens[row] = w == 0xffffffffu ? 0u : w;
    }
}
template [[host_name("jet_argmax_vocab")]] kernel decltype(jet_argmax_vocab_t<float>) jet_argmax_vocab_t<float>;
template [[host_name("jet_argmax_vocab_bf16")]] kernel decltype(jet_argmax_vocab_t<bfloat>) jet_argmax_vocab_t<bfloat>;

// ---- repetition / frequency / presence penalties (in place on f32 logits) ----
// 0 logits f32 [rows][vocab], 1 meta JetPenaltyRow [rows], 2 entries uint2 [total] {token_id, count}.
// threadgroups = rows, 64 threads.
kernel void jet_apply_penalties(
    device float *logits [[buffer(0)]],
    device const JetPenaltyRow *meta [[buffer(1)]],
    device const uint2 *entries [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    const JetPenaltyRow m = meta[row];
    if (m.count == 0) return;
    device float *in = logits + ulong(row) * m.vocab;
    const bool has_rp = m.repeat_penalty != 1.0f && m.repeat_penalty > 0.0f;
    const bool has_fp = m.freq_penalty != 0.0f || m.pres_penalty != 0.0f;
    for (uint i = tid; i < m.count; i += tgs) {
        const uint2 e = entries[m.offset + i];
        if (e.x >= m.vocab) continue;
        float v = in[e.x];
        if (has_rp) v = v > 0.0f ? v / m.repeat_penalty : v * m.repeat_penalty;
        if (has_fp) v -= m.freq_penalty * float(e.y) + m.pres_penalty;
        in[e.x] = v;
    }
}

// ---- top-k / top-p / min-p sampling (two dispatches) ----
// JetSampleParams.pad = shard count. top_k is capped at 64; 0 means full-vocab top_p via shard partition sums.
#define JET_SAMPLE_MAX_K 64u
struct JetCandidate { float logit; uint id; };
inline uint jet_sample_k(uint k) { return k == 0 ? JET_SAMPLE_MAX_K : min(k, JET_SAMPLE_MAX_K); }
inline void jet_topk_insert(thread JetCandidate *top, thread uint &count, uint k, float logit, uint id) {
    if (count == k && !(logit > top[k - 1].logit)) return;
    uint i = count < k ? count++ : k - 1;
    for (; i > 0 && top[i - 1].logit < logit; --i) top[i] = top[i - 1];
    top[i] = JetCandidate{logit, id};
}
// threads = (shards, rows) with threadgroups one row high, best 64 wide; out [rows][shards][64], where a list that ends
// before top_k ends with the id 0xffffffff and what follows is not written
// The k-th largest of the threads' own maxima bounds the row's k-th largest logit from below, so a shard lists only
// what reaches it: every candidate for the top k, and hardly any other.
// Narrow: the logits cover a draft vocabulary of [0, 95744) and [248000, 248320) as one run (vocab = 96064), and the
// candidates carry the token ids of the whole one.
#define JET_NARROW_HEAD 95744u
#define JET_NARROW_TAIL 248000u
template <typename T, bool Narrow, bool Stats>
inline void jet_sample_shard_body(
    device const T *logits,
    device JetCandidate *out,
    device float *shard_z,
    threadgroup float *best,
    threadgroup float *lowest,
    JetSampleParams p,
    uint2 gid,
    uint tid,
    uint2 tgs,
    uint lane,
    uint sg,
    uint nsg)
{
    const uint k = jet_sample_k(p.top_k);
    const uint span = (p.vocab + p.pad - 1) / p.pad;
    JetCandidate top[JET_SAMPLE_MAX_K];
    uint count = 0;
    device const T *in = logits + ulong(gid.y) * p.vocab;
    const uint end = min(p.vocab, (gid.x + 1) * span), begin = min(gid.x * span, end);
    float bound = -FLT_MAX, row_max = -FLT_MAX;
    const bool want_z = Stats && p.top_k == 0 && p.temperature > 0.0f;
    if (tgs.x <= 256 && tgs.x >= k && tgs.y == 1) {
        float4 most = -FLT_MAX;
        uint i = begin;
        for (; i + 4 <= end; i += 4) most = max(most, float4(vec<T, 4>(*(device const packed_vec<T, 4> *)(in + i))));
        for (; i < end; ++i) most.x = max(most.x, float(in[i]));
        const float own = max(max(most.x, most.y), max(most.z, most.w));
        best[tid] = own;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint larger = 0;
        for (uint j = 0; j < tgs.x; ++j) {
            larger += best[j] > own;
            if (want_z) row_max = max(row_max, best[j]);
        }
        const float low = simd_min(larger < k ? own : FLT_MAX);
        if (lane == 0) lowest[sg] = low;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bound = FLT_MAX;
        for (uint j = 0; j < nsg; ++j) bound = min(bound, lowest[j]);
    }
    float z = 0.0f;
    const float inv_t = want_z ? (1.0f / p.temperature) : 0.0f;
    uint i = begin;
    for (; i + 4 <= end; i += 4) {
        const float4 v = float4(vec<T, 4>(*(device const packed_vec<T, 4> *)(in + i)));
        if (want_z) {
            const float4 d = (v - row_max) * inv_t;
            const float4 e = select(exp(d), 0.0f, d < -25.0f);
            z += (e.x + e.y) + (e.z + e.w);
        }
        if (!any(v >= bound)) continue;
        for (uint j = 0; j < 4; ++j) if (v[j] >= bound) jet_topk_insert(top, count, k, v[j], i + j);
    }
    for (; i < end; ++i) {
        const float v = float(in[i]);
        if (want_z) {
            const float d = (v - row_max) * inv_t;
            if (d >= -25.0f) z += exp(d);
        }
        if (v >= bound) jet_topk_insert(top, count, k, v, i);
    }
    if (Narrow)
        for (uint j = 0; j < count; ++j)
            if (top[j].id >= JET_NARROW_HEAD) top[j].id += JET_NARROW_TAIL - JET_NARROW_HEAD;
    device JetCandidate *dst = out + (ulong(gid.y) * p.pad + gid.x) * JET_SAMPLE_MAX_K;
    for (uint j = 0; j < min(count + 1, JET_SAMPLE_MAX_K); ++j)
        dst[j] = j < count ? top[j] : JetCandidate{-FLT_MAX, 0xffffffffu};
    if (Stats) shard_z[ulong(gid.y) * p.pad + gid.x] = z;
}

template <typename T, bool Narrow>
kernel void jet_sample_shard_topk_t(
    device const T *logits [[buffer(0)]],
    device JetCandidate *out [[buffer(1)]],
    constant JetSampleParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float best[256], lowest[64];
    jet_sample_shard_body<T, Narrow, false>(logits, out, nullptr, best, lowest, p, gid, tid, tgs, lane, sg, nsg);
}
template [[host_name("jet_sample_shard_topk")]] kernel decltype(jet_sample_shard_topk_t<float, false>) jet_sample_shard_topk_t<float, false>;
template [[host_name("jet_sample_shard_topk_bf16")]] kernel decltype(jet_sample_shard_topk_t<bfloat, false>) jet_sample_shard_topk_t<bfloat, false>;
template [[host_name("jet_sample_shard_topk_narrow")]] kernel decltype(jet_sample_shard_topk_t<float, true>) jet_sample_shard_topk_t<float, true>;
template [[host_name("jet_sample_shard_topk_narrow_bf16")]] kernel decltype(jet_sample_shard_topk_t<bfloat, true>) jet_sample_shard_topk_t<bfloat, true>;

kernel void jet_sample_shard_topk_full(
    device const float *logits [[buffer(0)]],
    device JetCandidate *out [[buffer(1)]],
    constant JetSampleParams &p [[buffer(2)]],
    device float *shard_z [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float best[256], lowest[64];
    jet_sample_shard_body<float, false, true>(logits, out, shard_z, best, lowest, p, gid, tid, tgs, lane, sg, nsg);
}

// threads = rows. The draw for row r is a hash of (seed, r); vary seed per step.
template <bool Full>
inline void jet_sample_topkp_body(
    device const JetCandidate *shards,
    device uint *tokens,
    device const float *shard_z,
    JetSampleParams p,
    uint row)
{
    const uint k = jet_sample_k(p.top_k);
    JetCandidate top[JET_SAMPLE_MAX_K];
    uint count = 0;
    device const JetCandidate *in = shards + ulong(row) * p.pad * JET_SAMPLE_MAX_K;
    for (uint s = 0; s < p.pad; ++s) {
        for (uint i = 0; i < k; ++i) {  // a shard's candidates are sorted
            const JetCandidate c = in[s * JET_SAMPLE_MAX_K + i];
            if (c.id == 0xffffffffu || (count == k && !(c.logit > top[k - 1].logit))) break;
            jet_topk_insert(top, count, k, c.logit, c.id);
        }
    }
    if (count == 0) { tokens[row] = 0; return; }
    if (!(p.temperature > 0.0f)) { tokens[row] = top[0].id; return; }
    float prob[JET_SAMPLE_MAX_K];
    float sum = 0.0f;
    for (uint i = 0; i < count; ++i) { prob[i] = exp((top[i].logit - top[0].logit) / p.temperature); sum += prob[i]; }
    float denom = sum;
    if (Full && p.top_k == 0) {
        float total_z = 0.0f;
        for (uint s = 0; s < p.pad; ++s) total_z += shard_z[ulong(row) * p.pad + s];
        denom = max(sum, total_z);
    }
    uint keep = count;
    if (p.top_p < 1.0f) {
        float acc = 0.0f;
        for (uint i = 0; i < count; ++i) {
            acc += prob[i];
            if (acc >= p.top_p * denom) { keep = i + 1; break; }
        }
    }
    if (p.min_p > 0.0f) {
        while (keep > 1 && prob[keep - 1] < p.min_p) --keep;
    }
    float mass = 0.0f;
    for (uint i = 0; i < keep; ++i) mass += prob[i];
    uint state = (p.seed ^ (row * 0x9E3779B9u)) * 747796405u + 2891336453u;
    state = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
    state = (state >> 22) ^ state;
    const float target = float(state >> 8) * 0x1p-24f * mass;
    float acc = 0.0f;
    uint pick = keep - 1;
    for (uint i = 0; i < keep; ++i) { acc += prob[i]; if (target < acc) { pick = i; break; } }
    tokens[row] = top[pick].id;
}

kernel void jet_sample_topkp(
    device const JetCandidate *shards [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant JetSampleParams &p [[buffer(2)]],
    uint row [[thread_position_in_grid]])
{
    jet_sample_topkp_body<false>(shards, tokens, nullptr, p, row);
}

kernel void jet_sample_topkp_full(
    device const JetCandidate *shards [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant JetSampleParams &p [[buffer(2)]],
    device const float *shard_z [[buffer(3)]],
    uint row [[thread_position_in_grid]])
{
    jet_sample_topkp_body<true>(shards, tokens, shard_z, p, row);
}

// ---- conversions and row copy ----
// threads = element count
kernel void jet_bf16_to_f32(device const bfloat *src [[buffer(0)]], device float *dst [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) { dst[i] = float(src[i]); }
kernel void jet_f32_to_bf16(device const float *src [[buffer(0)]], device bfloat *dst [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) { dst[i] = bfloat(src[i]); }
// bf16 rows; cols, strides and offsets in elements (cols a multiple of 4, packed, 2-byte aligned).
// threads = (cols/4, rows)
kernel void jet_row_copy_vec4(
    device const bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant JetRowCopyParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    device const packed_bfloat4 *in = (device const packed_bfloat4 *)(src + p.src_offset + ulong(gid.y) * p.src_stride);
    device packed_bfloat4 *out = (device packed_bfloat4 *)(dst + p.dst_offset + ulong(gid.y) * p.dst_stride);
    out[gid.x] = in[gid.x];
}

// Makes the rows of an accepted path the first ones of a lane's rows, in place, as if the pass had been that chain.
// 0 stores [entries], 1 paths uint [lanes] (a mask, see jet_path_row), 2 lanes (uint); entry e is of lane e % lanes.
// Entries may differ in width, so that one dispatch covers what every layer keeps of a pass: GDN convolution histories
// (first row 3 of [3 + rows][8192]) and gates ([rows][64]), and the PLE history (first row 9 of [9 + rows][8192]).
// threadgroups = entries, 256 threads.
struct JetRowStore {
    device uint2 *rows;  // the first row
    ulong width;         // of a row in bytes, a multiple of 8
};
kernel void jet_tree_compact_rows(
    constant JetRowStore *stores [[buffer(0)]],
    device const uint *paths [[buffer(1)]],
    constant uint &lanes [[buffer(2)]],
    uint entry [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    const uint path = paths[entry % lanes], width = uint(stores[entry].width / 8);
    if ((path & (path + 1)) == 0) return;  // the first rows already
    device uint2 *rows = stores[entry].rows;
    // A thread moves its columns in ascending rows, and a row never moves up: nothing is lost.
    uint to = 0;
    for (uint left = path; left; left &= left - 1, ++to)
        for (uint c = tid; ctz(left) != to && c < width; c += tgs) rows[to * width + c] = rows[ctz(left) * width + c];
}

// Final argmax reduction over partial {logit, id} tiles from jet_tgemm_q6_k_argmax_partial.
// 0 partials JetCandidate[rows][p.vocab], 1 tokens uint[rows], 2 JetSampleParams (p.vocab = partial count).
// threadgroups = rows, 256 threads.
kernel void jet_argmax_partials(
    device const JetCandidate *partials [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant JetSampleParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float values[32];
    threadgroup uint ids[32];
    device const JetCandidate *in = partials + ulong(row) * p.vocab;
    float best = -FLT_MAX;
    uint id = 0xffffffffu;
    for (uint i = tid; i < p.vocab; i += tgs) {
        const JetCandidate c = in[i];
        if (c.logit > best || (c.logit == best && c.id < id)) { best = c.logit; id = c.id; }
    }
    const float m = simd_max(best);
    const uint mid = simd_min(best == m ? id : 0xffffffffu);
    if (lane == 0) { values[sg] = m; ids[sg] = mid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = values[0];
        uint w = ids[0];
        for (uint i = 1; i < nsg; ++i)
            if (values[i] > v || (values[i] == v && ids[i] < w)) { v = values[i]; w = ids[i]; }
        tokens[row] = w == 0xffffffffu ? 0u : w;
    }
}

#endif
