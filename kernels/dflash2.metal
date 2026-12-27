// DFlash2 draft kernels. Draft rows are grouped per lane: row r = lane * block_size + i.
// Attention kernels assume SIMD width 32.
#define JET_OPS_HELPERS_ONLY
#include "ops_common.metal"
#include "quant_gguf.h"

#define JET_DFLASH_GROUP 64u

// hidden_norm on the projected tap concat, then keep it as ctx bf16 and as the 4-bit window.
// 0 fc out bf16 [rows][2048], 1 weight f32 [2048], 2 ctx out bf16 [rows][2048],
// 3 codes uchar [window][1024], 4 scales half2 [window][32] {scale, min}, 5 params.
// slot = (pos_start + row) % window. threadgroups = rows (rows <= window).
kernel void jet_dflash_ctx_norm_store(
    device const bfloat *src [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device bfloat *ctx [[buffer(2)]],
    device uchar *codes [[buffer(3)]],
    device half2 *scales [[buffer(4)]],
    constant JetDFlashParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float partial[64];
    const uint H = p.hidden, slot = (p.pos_start + row) % p.window;
    device const bfloat *in = src + ulong(row) * H;
    device bfloat *out = ctx + ulong(row) * H;
    float sq = 0.0f;
    for (uint d = tid; d < H; d += tgs) { float x = float(in[d]); sq += x * x; }
    const float r = rsqrt(jet_tg_sum(sq, lane, sg, nsg, partial) / float(H) + p.eps);
    for (uint d = tid; d < H; d += tgs) out[d] = bfloat(float(in[d]) * r * weight[d]);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint g = tid; g < H / JET_DFLASH_GROUP; g += tgs) {
        float low = FLT_MAX, high = -FLT_MAX;
        for (uint j = 0; j < JET_DFLASH_GROUP; ++j) {
            const float x = float(out[g * JET_DFLASH_GROUP + j]);
            low = min(low, x);
            high = max(high, x);
        }
        const half scale = half((high - low) / 15.0f), floor_value = half(low);
        scales[ulong(slot) * (H / JET_DFLASH_GROUP) + g] = half2(scale, floor_value);
        for (uint j = 0; j < JET_DFLASH_GROUP; j += 2) {
            uint byte = 0;
            for (uint n = 0; n < 2; ++n) {
                const float x = float(out[g * JET_DFLASH_GROUP + j + n]);
                const float q = scale > 0.0h ? rint((x - float(floor_value)) / float(scale)) : 0.0f;
                byte |= uint(clamp(q, 0.0f, 15.0f)) << (4 * n);
            }
            codes[ulong(slot) * (H / 2) + (g * JET_DFLASH_GROUP + j) / 2] = uchar(byte);
        }
    }
}

// Rebuild ctx rows from the window. 0 codes, 1 scales, 2 out [rows][2048], 3 params.
// Row r reads slot (pos_start + r) % window. threads = (2048, rows).
kernel void jet_dflash_ctx_load(
    device const uchar *codes [[buffer(0)]],
    device const half2 *scales [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant JetDFlashParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint H = p.hidden, slot = (p.pos_start + gid.y) % p.window;
    const uint q = (codes[ulong(slot) * (H / 2) + gid.x / 2] >> (4 * (gid.x & 1))) & 15u;
    const half2 s = scales[ulong(slot) * (H / JET_DFLASH_GROUP) + gid.x / JET_DFLASH_GROUP];
    out[ulong(gid.y) * H + gid.x] = bfloat(fma(float(q), float(s.x), float(s.y)));
}

// Where a lane stands after a pass: the rows it keeps, its next token and that token's position.
// 0 selected uint, the target's token per row (a single one unless verify), 1 inputs uint [rows of the pass],
// 2 anchors uint [lanes], 3 positions uint [lanes], 4 kept uint [lanes], 5 params. threads = 1.
struct JetAdvanceParams { uint lane, first, rows, pos, verify; };
kernel void jet_dflash_advance(
    device const uint *selected [[buffer(0)]],
    device const uint *inputs [[buffer(1)]],
    device uint *anchors [[buffer(2)]],
    device uint *positions [[buffer(3)]],
    device uint *kept_rows [[buffer(4)]],
    constant JetAdvanceParams &p [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    uint kept = p.verify ? 1 : p.rows;
    if (p.verify) while (kept < p.rows && selected[p.first + kept - 1] == inputs[p.first + kept]) ++kept;
    anchors[p.lane] = selected[p.verify ? p.first + kept - 1 : 0];
    positions[p.lane] = p.pos + kept;
    kept_rows[p.lane] = kept;
}

// jet_dflash_advance for a lane whose rows are a verify tree: 0 to 5 as there (verify unused), 6 parents uint [rows of
// the pass], counted from the lane's first row, 7 paths out uint [lanes]: the kept rows as a mask, see jet_path_row.
kernel void jet_dflash_advance_tree(
    device const uint *selected [[buffer(0)]],
    device const uint *inputs [[buffer(1)]],
    device uint *anchors [[buffer(2)]],
    device uint *positions [[buffer(3)]],
    device uint *kept_rows [[buffer(4)]],
    constant JetAdvanceParams &p [[buffer(5)]],
    device const uint *parents [[buffer(6)]],
    device uint *paths [[buffer(7)]],
    uint i [[thread_position_in_grid]])
{
    uint path = 1, at = 0;
    for (uint r = 1; r < min(p.rows, 32u); ++r) {
        if (parents[p.first + r] != at || inputs[p.first + r] != selected[p.first + at]) continue;
        path |= 1u << r;
        at = r;
    }
    anchors[p.lane] = selected[p.first + at];
    positions[p.lane] = p.pos + popcount(path);
    kept_rows[p.lane] = popcount(path);
    paths[p.lane] = path;
}

// A draft block's input: the anchor's embedding, then the mask token's.
// 0 table bf16 [vocab][hidden], 1 anchors uint [lanes], 2 x bf16 [rows][hidden], 3 params. threads = (hidden/4, rows).
struct JetDraftEmbedParams { uint block, hidden, mask; };
kernel void jet_dflash_embed(
    device const bfloat4 *table [[buffer(0)]],
    device const uint *anchors [[buffer(1)]],
    device bfloat4 *x [[buffer(2)]],
    constant JetDraftEmbedParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint token = gid.y % p.block == 0 ? anchors[gid.y / p.block] : p.mask;
    const uint q = p.hidden / 4;
    x[ulong(gid.y) * q + gid.x] = table[ulong(token) * q + gid.x];
}

// Half-split rotation of a normalized head of 128 dims, four a lane of one simdgroup (dim d pairs with d + 64).
inline float4 jet_dflash_rope(float4 x, uint lane, uint position, float theta) {
    const float4 pair = float4(lane % 16 * 4 + uint4(0, 1, 2, 3));
    const float4 phi = float(position) * pow(float4(theta), -pair / 64.0f);
    const float4 other = simd_shuffle_xor(x, 16);
    return x * cos(phi) + (lane < 16 ? -other : other) * sin(phi);
}

// Append context K/V to the ring of one lane.
// 0 context_kv bf16 [rows][2][2][128] (all K heads, then all V heads), 1 knorm f32 [128],
// 2 keys and 3 values [lane][2][window][128], 4 lane (uint), 5 params,
// 6 rows to store (uint); later ones would overwrite the oldest entries of a full ring.
// position = pos_start + row. threadgroups = (kv_heads, rows), 32 threads or more.
// Tree (jet_dflash_ctx_kv_store_tree): 6 is the path of rows to store (a mask, see jet_path_row) instead, at positions
// from pos_start on.
template <bool Tree>
kernel void jet_dflash_ctx_kv_store_t(
    device const bfloat *kv [[buffer(0)]],
    device const float *knorm [[buffer(1)]],
    device bfloat *keys [[buffer(2)]],
    device bfloat *values [[buffer(3)]],
    constant uint &ring_lane [[buffer(4)]],
    constant JetDFlashParams &p [[buffer(5)]],
    device const uint &kept [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = group.x, row = group.y;
    if (sg != 0 || (Tree ? row >= 32 || !(kept >> row & 1) : row >= kept)) return;
    const uint position = p.pos_start + (Tree ? popcount(kept & ((1u << row) - 1)) : row), slot = position % p.window;
    device const bfloat4 *in = (device const bfloat4 *)kv + (ulong(row) * 2 * p.kv_heads + h) * 32 + lane;
    const float4 raw = float4(in[0]);
    const float4 x = raw * rsqrt(simd_sum(dot(raw, raw)) / 128.0f + p.eps) * ((device const float4 *)knorm)[lane];
    const ulong at = ((ulong(ring_lane) * p.kv_heads + h) * p.window + slot) * 32 + lane;
    ((device bfloat4 *)keys)[at] = bfloat4(jet_dflash_rope(x, lane, position, p.rope_theta));
    ((device bfloat4 *)values)[at] = in[p.kv_heads * 32];
}
template [[host_name("jet_dflash_ctx_kv_store")]] kernel decltype(jet_dflash_ctx_kv_store_t<false>) jet_dflash_ctx_kv_store_t<false>;
template [[host_name("jet_dflash_ctx_kv_store_tree")]] kernel decltype(jet_dflash_ctx_kv_store_t<true>) jet_dflash_ctx_kv_store_t<true>;

// Dynamic depthwise conv over (row-1, row) within a lane.
// 0 x bf16 [rows][2048] (normalized input, or the branch output), 1 dyn bf16 [rows][512],
// 2 base bf16 [2][2][2048], 3 out (must differ from x), 4 residual (resid only), 5 params.
// threads = (512, rows); those of a wider grid return at once. prep = kind 0, no residual; resid = kind 1, adds residual.
// Four channels, all of one group (conv_groups channels, a multiple of 4).
template <bool Finish>
inline float4 jet_dflash_conv4(device const bfloat4 *x, device const bfloat *dyn, device const bfloat4 *base,
                               JetDFlashParams p, uint r, uint c) {
    const uint Q = p.hidden / 4, G = p.hidden / p.conv_groups, kind = Finish ? 1 : 0, g = c * 4 / p.conv_groups;
    const ulong at = ulong(r) * Q + c, d = ulong(r) * 4 * G + g;
    float4 y = float4(x[at]) * (float4(base[kind * 2 * Q + c]) + float(dyn[d + kind * 2 * G]));
    if (r % p.block_size != 0)
        y += float4(x[at - Q]) * (float4(base[(kind * 2 + 1) * Q + c]) + float(dyn[d + (kind * 2 + 1) * G]));
    return y;
}
template <bool Finish>
kernel void jet_dflash_dyn_conv_t(
    device const bfloat4 *x [[buffer(0)]],
    device const bfloat *dyn [[buffer(1)]],
    device const bfloat4 *base [[buffer(2)]],
    device bfloat4 *out [[buffer(3)]],
    device const bfloat4 *residual [[buffer(4)]],
    constant JetDFlashParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint Q = p.hidden / 4;
    if (gid.x >= Q) return;
    const ulong at = ulong(gid.y) * Q + gid.x;
    float4 y = jet_dflash_conv4<Finish>(x, dyn, base, p, gid.y, gid.x);
    if (Finish) y += float4(residual[at]);
    out[at] = bfloat4(y);
}
template [[host_name("jet_dflash_dyn_conv_prep")]] kernel decltype(jet_dflash_dyn_conv_t<false>) jet_dflash_dyn_conv_t<false>;
template [[host_name("jet_dflash_dyn_conv_resid")]] kernel decltype(jet_dflash_dyn_conv_t<true>) jet_dflash_dyn_conv_t<true>;

// jet_dflash_dyn_conv_resid and the RMSNorm that follows it, with the same bits as the two kernels.
// 0 to 5 as above, 6 norm weight f32 [2048], 7 normalized out bf16 [rows][2048]. threadgroups = rows, 256 threads.
kernel void jet_dflash_conv_resid_rmsnorm(
    device const bfloat4 *x [[buffer(0)]],
    device const bfloat *dyn [[buffer(1)]],
    device const bfloat4 *base [[buffer(2)]],
    device bfloat4 *out [[buffer(3)]],
    device const bfloat4 *residual [[buffer(4)]],
    constant JetDFlashParams &p [[buffer(5)]],
    device const float4 *weight [[buffer(6)]],
    device bfloat4 *normed [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float partial[8];
    const uint Q = p.hidden / 4;
    const ulong at = ulong(row) * Q;
    bfloat4 kept[2];
    float sq = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const uint c = tid + i * 256;
        kept[i] = bfloat4(jet_dflash_conv4<true>(x, dyn, base, p, row, c) + float4(residual[at + c]));
        out[at + c] = kept[i];
        sq += dot(float4(kept[i]), float4(kept[i]));
    }
    const float r = rsqrt(jet_tg_sum(sq, lane, sg, nsg, partial) / float(p.hidden) + JET_Q4_RMS_EPS);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) normed[at + tid + i * 256] = bfloat4(float4(kept[i]) * r * weight[tid + i * 256]);
}

// Gate and up projections (q8_0) with silu(gate) * up, with the bits of jet_gemm_mpp_q8_0 twice and jet_dflash_swiglu.
// 0 params (M rows, N = intermediate, K = hidden, strides), 1 x bf16 [M][K], 2 gate, 3 up, 4 out bf16 [M][N].
// threadgroups = (ceil(N / 32), ceil(M / 16)), 256 threads: a quarter of K a simdgroup, for each of the two.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_dflash_gate_up_swiglu_q8_0(
    constant JetLinearParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const uchar *gate [[buffer(2)]],
    device const uchar *up [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup JetSums<16> part[8][32];
    const uint n0 = group.x * JET_TILE_N, m0 = group.y * 16;
    if (n0 >= p.N || m0 >= p.M) return;
    const uint cols = min(JET_TILE_N, p.N - n0), rows = min(16u, p.M - m0), row_bytes = JetQ8_0::row_bytes(p.K);
    const ulong stride = p.in_stride;
    device const bfloat *first = x + m0 * stride;
    JetSums<16> sums;
    jet_tile_sums<JetQ8_0, 16, bfloat>([=](uint m) { return first + m * stride; }, rows,
                                       (sg < 4 ? gate : up) + ulong(n0) * row_bytes, row_bytes, cols,
                                       jet_span(p.K / 32, sg % 4, 4), lane, sums);
    part[sg][lane] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const JetLane at(lane);
#pragma clang loop unroll(full)
    for (uint q = 0; q < 4; ++q) {
        const uint m = at.y + 8 * (q % 2), n = at.x + 16 * (q / 2);
        if (m >= rows || n >= cols) continue;
        float4 v[2];
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            v[i] = float4(bfloat4(part[4 * i][lane].v[q] + part[4 * i + 1][lane].v[q] + part[4 * i + 2][lane].v[q] +
                                  part[4 * i + 3][lane].v[q]));
        *(device packed_bfloat4 *)(out + ulong(m0 + m) * p.row_stride + n0 + n) = bfloat4(jet_silu4(v[0]) * v[1]);
    }
}

// Fused q/k RMSNorm + RoPE + layout split.
// 0 qkv bf16 [rows][2560], as one projection gives it: q 0 .. 2047, k 2048 .. 2303, v 2304 .. 2559,
// 1 qnorm f32 [128], 2 knorm f32 [128],
// 3 lane positions uint [lanes] (position of each lane's first row),
// 4 queries [lane][16][block][128], 5 keys and 6 values [lane][2][block][128],
// 7 params. threadgroups = (5, rows), 128 threads, a head a simdgroup; those of a wider grid return at once.
kernel void jet_dflash_qk_rope(
    device const bfloat *qkv [[buffer(0)]],
    device const float *qnorm [[buffer(1)]],
    device const float *knorm [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    device bfloat *queries [[buffer(4)]],
    device bfloat *keys [[buffer(5)]],
    device bfloat *values [[buffer(6)]],
    constant JetDFlashParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint h = group.x * nsg + sg, row = group.y;
    if (h >= p.q_heads + p.kv_heads) return;
    const uint b = row / p.block_size, r = row % p.block_size;
    const bool query = h < p.q_heads;
    device const bfloat4 *in = (device const bfloat4 *)qkv + (ulong(row) * (p.q_heads + 2 * p.kv_heads) + h) * 32 + lane;
    const float4 raw = float4(in[0]);
    const float4 x = raw * rsqrt(simd_sum(dot(raw, raw)) / 128.0f + p.eps) *
        ((device const float4 *)(query ? qnorm : knorm))[lane];
    const bfloat4 value = bfloat4(jet_dflash_rope(x, lane, positions[b] + r, p.rope_theta));
    if (query) {
        ((device bfloat4 *)queries)[((ulong(b) * p.q_heads + h) * p.block_size + r) * 32 + lane] = value;
    } else {
        const ulong at = ((ulong(b) * p.kv_heads + h - p.q_heads) * p.block_size + r) * 32 + lane;
        ((device bfloat4 *)keys)[at] = value;
        ((device bfloat4 *)values)[at] = in[p.kv_heads * 32];
    }
}

// Sliding-window GQA attention over the context ring plus the current block.
// 0 queries, 1 ring keys, 2 ring values, 3 block keys, 4 block values (layouts as above),
// 5 cache_len uint [lanes], 6 out bf16 [rows][16][128], 7 params.
// threadgroups = (16, rows), 256 threads. With rings of their own per lane, jet_dflash_sliding_attn_lanes takes them
// as gpu addresses instead of buffer 1, {keys, values} a lane, so that one dispatch covers all lanes.
struct JetDraftRing { device const bfloat4 *keys, *values; };
struct JetDraftSums { float4 parts[8][32]; float tops[8], sums[8]; };
template <bool Causal>
inline void jet_dflash_attend(
    device const bfloat4 *queries, JetDraftRing ring, JetDraftRing block, uint len, device bfloat4 *out,
    constant JetDFlashParams &p, threadgroup JetDraftSums &t, uint2 group, uint lane, uint sg, uint nsg)
{
    const uint h = group.x, row = group.y, b = row / p.block_size, r = row % p.block_size;
    const uint W = p.window, B = p.block_size, kv_head = h / (p.q_heads / p.kv_heads), position = len + r;
    const uint first = position > W - 1 ? position - (W - 1) : 0;
    const uint history = len > first ? len - first : 0;
    const uint count = history + (Causal ? r + 1 : B);
    const float4 q = float4(queries[((ulong(b) * p.q_heads + h) * B + r) * 32 + lane]);
    ring.keys += ulong(kv_head) * W * 32 + lane;
    ring.values += ulong(kv_head) * W * 32 + lane;
    block.keys += (ulong(b) * p.kv_heads + kv_head) * B * 32 + lane;
    block.values += (ulong(b) * p.kv_heads + kv_head) * B * 32 + lane;
    float4 acc = 0.0f;
    float top = -FLT_MAX, sum = 0.0f;
    // Each simdgroup takes runs of four entries.
    for (uint i = sg * 4; i < count; i += nsg * 4) {
        float4 score, v[4];
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(i + j, count - 1);
            const bool old = n < history;
            const uint at = (old ? (first + n) % W : n - history) * 32;
            score[j] = dot(q, float4(*((old ? ring.keys : block.keys) + at)));
            v[j] = float4(*((old ? ring.values : block.values) + at));
        }
        score = select(simd_sum(score) * 0.08838834765f, -FLT_MAX, i + uint4(0, 1, 2, 3) >= count);
        const float next = max(top, max(max(score.x, score.y), max(score.z, score.w))), keep = exp(top - next);
        const float4 w = exp(score - next);
        acc = acc * keep + (w.x * v[0] + w.y * v[1] + w.z * v[2] + w.w * v[3]);
        sum = sum * keep + (w.x + w.y + w.z + w.w);
        top = next;
    }
    t.parts[sg][lane] = acc;
    if (lane == 0) { t.tops[sg] = top; t.sums[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float best = -FLT_MAX;
    for (uint i = 0; i < nsg; ++i) best = max(best, t.tops[i]);
    float4 total = 0.0f;
    float mass = 0.0f;
    for (uint i = 0; i < nsg; ++i) {
        if (t.sums[i] == 0.0f) continue;
        const float w = exp(t.tops[i] - best);
        total += w * t.parts[i][lane];
        mass += w * t.sums[i];
    }
    out[(ulong(row) * p.q_heads + h) * 32 + lane] = bfloat4(total / mass);
}
template <bool Causal>
kernel void jet_dflash_attn_t(
    device const bfloat4 *queries [[buffer(0)]],
    device const bfloat4 *ring_keys [[buffer(1)]],
    device const bfloat4 *ring_values [[buffer(2)]],
    device const bfloat4 *block_keys [[buffer(3)]],
    device const bfloat4 *block_values [[buffer(4)]],
    device const uint *cache_len [[buffer(5)]],
    device bfloat4 *out [[buffer(6)]],
    constant JetDFlashParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup JetDraftSums sums;
    const uint b = group.y / p.block_size;
    const ulong at = ulong(b) * p.kv_heads * p.window * 32;
    jet_dflash_attend<Causal>(queries, {ring_keys + at, ring_values + at}, {block_keys, block_values}, cache_len[b], out,
                              p, sums, group, lane, sg, nsg);
}
template [[host_name("jet_dflash_sliding_attn")]] kernel decltype(jet_dflash_attn_t<false>) jet_dflash_attn_t<false>;
template [[host_name("jet_dflash_sliding_attn_causal")]] kernel decltype(jet_dflash_attn_t<true>) jet_dflash_attn_t<true>;
template <bool Causal>
kernel void jet_dflash_attn_lanes_t(
    device const bfloat4 *queries [[buffer(0)]],
    constant JetDraftRing *rings [[buffer(1)]],
    device const bfloat4 *block_keys [[buffer(3)]],
    device const bfloat4 *block_values [[buffer(4)]],
    device const uint *cache_len [[buffer(5)]],
    device bfloat4 *out [[buffer(6)]],
    constant JetDFlashParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup JetDraftSums sums;
    const uint b = group.y / p.block_size;
    jet_dflash_attend<Causal>(queries, rings[b], {block_keys, block_values}, cache_len[b], out, p, sums, group, lane, sg,
                              nsg);
}
template [[host_name("jet_dflash_sliding_attn_lanes")]] kernel decltype(jet_dflash_attn_lanes_t<false>) jet_dflash_attn_lanes_t<false>;
template [[host_name("jet_dflash_sliding_attn_lanes_causal")]] kernel decltype(jet_dflash_attn_lanes_t<true>) jet_dflash_attn_lanes_t<true>;

// The same attention (not causal) on the neural accelerators: a threadgroup takes the rows of one query head, eight at
// most, and each of its simdgroups pages of 32 slots of the ring by itself; the first page is the block's own entries.
// Buffers as for jet_dflash_sliding_attn_lanes, a window of whole pages. A sum adds in another order than there.
// threadgroups = (16, lanes * ceil(block_size / 8)), 256 threads.
union JetDraftPage {
    alignas(16) bfloat own[2][32][128];  // keys, then values
    alignas(16) half means[8][8][128];   // what each simdgroup saw, by row
};
[[max_total_threads_per_threadgroup(256)]] kernel void jet_dflash_sliding_attn_heads(
    device const bfloat4 *queries [[buffer(0)]],
    constant JetDraftRing *rings [[buffer(1)]],
    device const bfloat4 *block_keys [[buffer(3)]],
    device const bfloat4 *block_values [[buffer(4)]],
    device const uint *cache_len [[buffer(5)]],
    device bfloat4 *out [[buffer(6)]],
    constant JetDFlashParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup JetDraftPage page;
    alignas(16) threadgroup half weights[8][8][32];
    alignas(16) threadgroup bfloat4 q[8][32];
    threadgroup float tops[8][8], sums[8][8];
    const uint B = p.block_size, W = p.window, tiles = (B + 7) / 8, b = group.y / tiles, r0 = group.y % tiles * 8;
    const uint h = group.x, kv_head = h / (p.q_heads / p.kv_heads), len = cache_len[b], rows = min(B - r0, 8u);
    const ulong own = (ulong(b) * p.kv_heads + kv_head) * B;
    if (h >= p.q_heads) return;
    q[tid / 32][tid % 32] = queries[((ulong(b) * p.q_heads + h) * B + r0 + min(tid / 32, rows - 1)) * 32 + tid % 32];
    for (uint i = tid; i < 32 * 32; i += 256) {
        const ulong from = (own + min(i / 32, B - 1)) * 32 + i % 32;
        *(threadgroup bfloat4 *)&page.own[0][i / 32][i % 32 * 4] = block_keys[from];
        *(threadgroup bfloat4 *)&page.own[1][i / 32][i % 32 * 4] = block_values[from];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using Queries = tensor<threadgroup bfloat, extents<int, 128, 8>, tensor_inline>;
    using Entries = tensor<device bfloat, extents<int, 128, 32>, tensor_inline>;
    using Own = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>;
    using Weights = tensor<threadgroup half, extents<int, 32, 8>, tensor_inline>;
    constexpr auto score_desc = matmul2d_descriptor(8, 32, 128, false, true, false);
    constexpr auto sum_desc = matmul2d_descriptor(8, 128, 32, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> scoring;
    matmul2d<sum_desc, execution_simdgroup> summing;
    const array<int, 2> packed{1, 128};
    Queries left((threadgroup bfloat *)q, extents<int, 128, 8>(), packed);
    Weights shares((threadgroup half *)weights[sg], extents<int, 32, 8>(), array<int, 2>{1, 32});
    auto scores = scoring.template get_destination_cooperative_tensor<Queries, Entries, float>();
    auto running = summing.template get_destination_cooperative_tensor<Weights, Entries, float>();
#pragma clang loop unroll(full)
    for (ushort e = 0; e < running.get_capacity(); ++e) running[e] = 0.0f;
    // A lane holds row y of eight, and columns x + 16 j + i as element 8 j + i, of both. Four lanes share a row.
    const JetLane at(lane);
    float top = -FLT_MAX, sum = 0.0f;
    // sees(n): whether the row sees each of the columns n. Sets the weights of a page relative to the largest score yet.
    const auto weigh = [&](auto sees) __attribute__((always_inline)) {
        float4 s[2];
        float next = top;
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; ++j) {
            s[j] = float4(scores[8 * j], scores[8 * j + 1], scores[8 * j + 2], scores[8 * j + 3]) * 0.08838834765f;
            s[j] = select(-FLT_MAX, s[j], sees(at.x + 16 * j + uint4(0, 1, 2, 3)));
            next = max(next, max(max(s[j].x, s[j].y), max(s[j].z, s[j].w)));
        }
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        float more = 0.0f;
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; ++j) {
            const float4 w = select(exp(s[j] - next), 0.0f, s[j] == -FLT_MAX);
            *(threadgroup half4 *)&weights[sg][at.y][at.x + 16 * j] = half4(w);
            more += w.x + w.y + w.z + w.w;
        }
        more += simd_shuffle_xor(more, 1);
        more += simd_shuffle_xor(more, 8);
        const float keep = exp(top - next);
        sum = sum * keep + more;
        top = next;
#pragma clang loop unroll(full)
        for (ushort e = 0; e < 64; e += 8)
#pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) running[e + i] *= keep;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    };
    for (uint i = sg; i <= (min(len, W) + 31) / 32; i += nsg) {
        if (i == 0) {
            Own keys((threadgroup bfloat *)page.own[0], extents<int, 128, 32>(), packed);
            Own values((threadgroup bfloat *)page.own[1], extents<int, 128, 32>(), packed);
            scoring.run(left, keys, scores);
            weigh([&](uint4 n) { return n < B; });
            summing.run(shares, values, running);
            continue;
        }
        const uint first = (i - 1) * 32;
        const ulong from = (ulong(kv_head) * W + first) * 128;
        Entries keys((device bfloat *)rings[b].keys + from, extents<int, 128, 32>(), packed);
        Entries values((device bfloat *)rings[b].values + from, extents<int, 128, 32>(), packed);
        scoring.run(left, keys, scores);
        // The entry of a slot is (len - 1 - slot) % W older than the newest one, and row r sees W - 1 positions back.
        weigh([&](uint4 n) { return first + n < len && (len - 1 - first - n) % W + r0 + at.y + 1 < W; });
        summing.run(shares, values, running);
    }
    if (at.x == 0) { tops[sg][at.y] = top; sums[sg][at.y] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma clang loop unroll(full)
    for (ushort j = 0; j < 8; ++j)
        *(threadgroup half4 *)&page.means[sg][at.y][at.x + 16 * j] =
            half4(float4(running[8 * j], running[8 * j + 1], running[8 * j + 2], running[8 * j + 3]) * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tid / 32;
    if (r >= rows) return;
    float best = -FLT_MAX, mass = 0.0f;
    for (uint i = 0; i < nsg; ++i) best = max(best, tops[i][r]);
    float4 total = 0.0f;
    for (uint i = 0; i < nsg; ++i) {
        const float w = sums[i][r] > 0.0f ? sums[i][r] * exp(tops[i][r] - best) : 0.0f;
        total += w * float4(*(threadgroup const half4 *)&page.means[i][r][tid % 32 * 4]);
        mass += w;
    }
    out[((ulong(b) * B + r0 + r) * p.q_heads + h) * 32 + tid % 32] = bfloat4(total / mass);
}

// out = silu(gate) * up. threads = rows * intermediate, of which a quarter work, on four values each.
kernel void jet_dflash_swiglu(device const bfloat4 *gate [[buffer(0)]], device const bfloat4 *up [[buffer(1)]],
                              device bfloat4 *out [[buffer(2)]], uint i [[thread_position_in_grid]],
                              uint n [[threads_per_grid]])
{
    if (i < n / 4) out[i] = bfloat4(jet_silu4(float4(gate[i])) * float4(up[i]));
}

// Tree (or chain) acceptance against the target's own greedy/sampled token per verify row.
// 0 selected uint [rows] (compacted in place to the kept tokens), 1 inputs uint [rows],
// 2 parent int [rows], 3 ancestors uint [rows], 4 lanes uint2 [lanes] {first, rows},
// 5 remaining uint [lanes], 6 stops uint [4] (pad with 0xffffffff), 7 accepted uint [lanes],
// 8 retained uint [lanes], 9 retained_rows uint [lanes], 10 bonus uint [lanes]. threads = lanes.
kernel void jet_dflash_verify_accept(
    device uint *selected [[buffer(0)]],
    device const uint *inputs [[buffer(1)]],
    device const int *parent [[buffer(2)]],
    device const uint *ancestors [[buffer(3)]],
    device const uint2 *lanes [[buffer(4)]],
    device const uint *remaining [[buffer(5)]],
    constant uint4 &stops [[buffer(6)]],
    device uint *accepted_out [[buffer(7)]],
    device uint *retained [[buffer(8)]],
    device uint *retained_rows [[buffer(9)]],
    device uint *bonus [[buffer(10)]],
    uint batch [[thread_position_in_grid]])
{
    const uint first = lanes[batch].x, rows = lanes[batch].y;
    uint path[32];
    path[0] = 0;
    uint accepted = 0, row = 0;
    while (accepted < 31) {
        const uint token = selected[first + row];
        uint next = 0;
        for (uint child = row + 1; child < rows; ++child) {
            if (parent[first + child] == int(row) && inputs[first + child] == token) { next = child; break; }
        }
        if (next == 0) break;
        path[++accepted] = next;
        row = next;
    }
    uint kept = min(accepted + 1, remaining[batch]);
    for (uint i = 0; i < kept; ++i) {
        const uint token = selected[first + path[i]];
        selected[first + i] = token;
        if (any(uint4(token) == stops)) { kept = i + 1; break; }
    }
    accepted_out[batch] = min(accepted, kept);
    retained[batch] = kept;
    retained_rows[batch] = kept ? ancestors[first + path[kept - 1]] : 0;
    bonus[batch] = kept ? selected[first + kept - 1] : 0xffffffffu;
}

struct JetShardCandidate { float logit; uint id; };
// The best K (up to 16) of every row, a row a simdgroup. A lane merges its run of shards, then the lanes give up their
// best in turn. Of equal logits the first shard's goes first.
inline void jet_dflash_candidates(device const JetShardCandidate *shard, uint rows, uint shards, uint K,
                                  threadgroup JetShardCandidate (&top)[15][16], uint lane, uint sg, uint nsg)
{
    for (uint r = sg; r < rows; r += nsg) {
        device const JetShardCandidate *in = shard + ulong(r) * shards * 64;
        JetShardCandidate own[17];
        for (uint i = 0; i <= K; ++i) own[i] = JetShardCandidate{-FLT_MAX, 0xffffffffu};
        for (uint s = shards * lane / 32; s < shards * (lane + 1) / 32; ++s) {
            for (uint i = 0; i < K; ++i) {
                const JetShardCandidate c = in[s * 64 + i];
                if (c.id == 0xffffffffu || !(c.logit > own[K - 1].logit)) break;
                uint to = K - 1;
                for (; to > 0 && c.logit > own[to - 1].logit; --to) own[to] = own[to - 1];
                own[to] = c;
            }
        }
        uint next = 0;
        for (uint i = 0; i < K; ++i) {
            const JetShardCandidate mine = own[next];
            const bool live = mine.id != 0xffffffffu;
            const float best = simd_max(live ? mine.logit : -FLT_MAX);
            const uint from = simd_min(live && mine.logit == best ? lane : 32u);
            if (from == lane) { top[r][i] = mine; ++next; }
            if (from == 32 && lane == 0) top[r][i] = JetShardCandidate{-FLT_MAX, 0xffffffffu};
        }
    }
}
// Logit plus edge of each of a row's K candidates after the token `previous`. s: the row's selector hidden.
inline void jet_dflash_scores(threadgroup const JetShardCandidate *candidates, uint previous, device const float *hidden,
                              device const uchar *predecessors, device const uchar *successors, uint R, uint K,
                              threadgroup float *score, uint lane, uint sg, uint nsg)
{
    const uint row_bytes = R / 32 * 34;
    for (uint i = sg; i < K; i += nsg) {
        const JetShardCandidate c = candidates[i];
        float edge = 0.0f;
        if (c.id != 0xffffffffu) {
            // Eight dims a lane.
            for (uint d = lane * 8; d < R; d += 256) {
                device const uchar *a = predecessors + ulong(previous) * row_bytes + d / 32 * 34;
                device const uchar *b = successors + ulong(c.id) * row_bytes + d / 32 * 34;
                device const packed_float4 *s = (device const packed_float4 *)(hidden + d);
                float sum = 0.0f;
#pragma clang loop unroll(full)
                for (uint h = 0; h < 2; ++h) {
                    const uint from = 2 + d % 32 + 4 * h;
                    sum += dot(float4(char4(*(device const packed_char4 *)(a + from))) * float4(s[h]),
                               float4(char4(*(device const packed_char4 *)(b + from))));
                }
                edge += sum * (float(*(device const half *)a) * float(*(device const half *)b));
            }
        }
        const float total = c.logit + simd_sum(edge);
        if (lane == 0) score[i] = total;
    }
}

// Proposal chain: per row the 16 best tokens by logit, plus the selector's edge from the token chosen before.
// edge(p, c) = sum_d pred[p, d] * s[d] * succ[c, d]. The next row's predecessor is the winner of this one.
// 0 shard candidates {logit, id} [lanes * rows][shards][64] (jet_sample_shard_topk, top_k = 16),
// 1 selector hidden f32 [lanes * rows][256], 2 predecessor codebook q8_0 [vocab][256], 3 successor codebook q8_0,
// 4 anchors uint [lanes], 5 out uint [lanes][rows], 6 params (block_size = rows + 1), 7 JetChainParams, 8 confidence
// out f32 [lanes][rows], written only if the params ask for it: the softmax over the row's candidates at the winner,
// exp(score[best]) / sum_k exp(score[k]), given the tokens chosen before (0 for a row without candidates).
// threadgroups = lanes, 32 to 256 threads (block_size <= 16).
struct JetChainParams { uint shards, confidence; };
kernel void jet_dflash_select_chain(
    device const JetShardCandidate *shard [[buffer(0)]],
    device const float *selector [[buffer(1)]],
    device const uchar *predecessors [[buffer(2)]],
    device const uchar *successors [[buffer(3)]],
    device const uint *anchors [[buffer(4)]],
    device uint *out [[buffer(5)]],
    constant JetDFlashParams &p [[buffer(6)]],
    constant JetChainParams &chain [[buffer(7)]],
    device float *confidence [[buffer(8)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup JetShardCandidate top[15][16];
    threadgroup float score[16];
    const uint rows = min(p.block_size - 1, 15u), R = p.selector_rank, K = min(p.selector_topk, 16u);
    jet_dflash_candidates(shard + ulong(batch * rows) * chain.shards * 64, rows, chain.shards, K, top, lane, sg, nsg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint previous = anchors[batch];
    for (uint r = 0; r < rows; ++r) {
        const uint at = batch * rows + r;
        jet_dflash_scores(top[r], previous, selector + ulong(at) * R, predecessors, successors, R, K, score, lane, sg, nsg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best = 0;
        for (uint i = 1; i < K; ++i) if (score[i] > score[best]) best = i;
        previous = top[r][best].id;
        if (sg == 0 && lane == 0) {
            out[at] = previous;
            if (chain.confidence) {
                float mass = 0.0f;
                for (uint i = 0; i < K; ++i)
                    if (top[r][i].id != 0xffffffffu) mass += exp(score[i] - score[best]);
                confidence[at] = mass > 0.0f ? min(1.0f / mass, 1.0f) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Verify tree: the same candidates and edges as the chain, but every token that joins the tree gets the probabilities of
// its successors, softmax(logit + edge) over the 16, and the next to join is always the one of the largest product of
// probabilities from the anchor on (the earliest parent's of equal ones). A sure draft so becomes one long chain, an
// unsure one branches. It ends with `nodes` rows (up to 16, the anchor's included), or once the largest product is below
// min_prob; at most `branches` rows may join beside a likelier child of their parent (0: a chain).
// 0 to 4 and 6 as in jet_dflash_select_chain, 5 tokens, 8 parents, 9 depths, 10 ancestors (a mask of the path, the row's
// own bit included), all uint out [lanes][16], 11 counts uint out [lanes], 12 products f32 out [lanes][16], 7 params.
// Rows lie depth first, the likeliest child of a row right after it: row 0 is the anchor (parent 0), a row that never
// branches is followed by its child, and the rows whose product reaches any threshold are a tree of the same order.
// What lies past the count is zero. threadgroups = lanes, 32 to 256 threads (block_size <= 16).
struct JetTreeParams { uint shards, nodes, branches; float min_prob; };
struct JetTreeRow { uint token, parent, depth, children; float product; };  // children: a mask
kernel void jet_dflash_select_tree(
    device const JetShardCandidate *shard [[buffer(0)]],
    device const float *selector [[buffer(1)]],
    device const uchar *predecessors [[buffer(2)]],
    device const uchar *successors [[buffer(3)]],
    device const uint *anchors [[buffer(4)]],
    device uint *tokens [[buffer(5)]],
    constant JetDFlashParams &p [[buffer(6)]],
    constant JetTreeParams &tree [[buffer(7)]],
    device uint *parents [[buffer(8)]],
    device uint *depths [[buffer(9)]],
    device uint *ancestors [[buffer(10)]],
    device uint *counts [[buffer(11)]],
    device float *products [[buffer(12)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup JetShardCandidate top[15][16];
    threadgroup float odds[15][16][16];  // [position][candidate before it][from the likeliest on]
    threadgroup uchar likely[15][16][16];  // and which candidate that is
    threadgroup JetTreeRow grown[16];
    const uint rows = min(p.block_size - 1, 15u), R = p.selector_rank, K = min(p.selector_topk, 16u);
    const uint most = clamp(tree.nodes, 1u, 16u), first = batch * rows, row_bytes = R / 32 * 34;
    jet_dflash_candidates(shard + ulong(first) * tree.shards * 64, rows, tree.shards, K, top, lane, sg, nsg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Every edge at once, a position a simdgroup, eight dims a lane: from the anchor for the first position, and from
    // each candidate before for the others.
    for (uint at = sg; at < rows; at += nsg) {
        const uint d = lane * 8, block = d / 32 * 34, codes = block + 2 + d % 32;
        device const packed_float4 *s = (device const packed_float4 *)(selector + ulong(first + at) * R + d);
        char4 after[16][2];
        half scales[16];
#pragma clang loop unroll(full)
        for (uint c = 0; c < 16; ++c) {
            const uint id = c < K ? top[at][c].id : 0xffffffffu;
            device const uchar *b = successors + ulong(id == 0xffffffffu ? 0 : id) * row_bytes;
            after[c][0] = char4(((device const packed_char4 *)(b + codes))[0]);
            after[c][1] = char4(((device const packed_char4 *)(b + codes))[1]);
            scales[c] = *(device const half *)(b + block);
        }
        for (uint from = 0; from < (at ? K : 1); ++from) {
            const uint previous = at ? top[at - 1][from].id : anchors[batch];
            if (previous == 0xffffffffu) continue;
            device const uchar *a = predecessors + ulong(previous) * row_bytes;
            const float scale = float(*(device const half *)(a + block));
            const float4 x[2] = {float4(char4(((device const packed_char4 *)(a + codes))[0])) * float4(s[0]) * scale,
                                 float4(char4(((device const packed_char4 *)(a + codes))[1])) * float4(s[1]) * scale};
            float4 score[4];
#pragma clang loop unroll(full)
            for (uint c = 0; c < 16; ++c)
                score[c / 4][c % 4] = (dot(x[0], float4(after[c][0])) + dot(x[1], float4(after[c][1]))) * float(scales[c]);
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4; ++c) score[c] = simd_sum(score[c]);
#pragma clang loop unroll(full)
            for (uint c = 0; c < 16; ++c) {
                const bool live = c < K && top[at][c].id != 0xffffffffu;
                score[c / 4][c % 4] = live ? score[c / 4][c % 4] + top[at][c].logit : -FLT_MAX;
            }
            if (lane >= 16) continue;
            const float mine = score[lane / 4][lane % 4];
            float mass = 0.0f;
            uint rank = 0;  // of equal ones the first goes first
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4; ++c) {
                const float4 weight = select(exp(score[c] - mine), 0.0f, score[c] == -FLT_MAX);
                mass += weight.x + weight.y + weight.z + weight.w;
                const uint4 ahead = uint4(score[c] > mine || (score[c] == mine && c * 4 + uint4(0, 1, 2, 3) < lane));
                rank += ahead.x + ahead.y + ahead.z + ahead.w;
            }
            odds[at][from][rank] = mine > -FLT_MAX ? 1.0f / mass : 0.0f;
            likely[at][from][rank] = lane;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

    // Lane r keeps row r, and knows the likeliest of its candidates that are left.
    uint parent_row = 0, at = 0, own = 0, children = 0, count = 1, branches = 0;
    float product = 1.0f, next = 0.0f;
    bool changed = lane == 0;
    for (;; ++count) {
        const uint used = popcount(children);
        if (changed) next = at < rows && used < 16 ? product * odds[at][own][used] : 0.0f;
        if (count == most) break;
        const float offer = lane < count && (children == 0 || branches < tree.branches) ? next : 0.0f;
        const float best = simd_max(offer);
        if (!(best > 0.0f && best >= tree.min_prob)) break;
        const uint from = simd_min(offer == best ? lane : 32u), pick = simd_shuffle(lane < count ? uint(likely[min(at, 14u)][own][min(used, 15u)]) : 0, from);
        const uint below = simd_shuffle(at, from) + 1;
        branches += simd_shuffle(children, from) != 0;
        changed = lane == from || lane == count;
        if (lane == from) children |= 1u << count;
        if (lane == count) { parent_row = from; at = below; own = pick; product = best; }
    }
    if (lane < count)
        grown[lane] = {at ? top[at - 1][own].id : anchors[batch], parent_row, at, children, product};
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0) return;

    // A row's children joined in the order of their products, so depth first is lowest bit first.
    device uint *token = tokens + batch * 16, *parent = parents + batch * 16, *depth = depths + batch * 16;
    device uint *mask = ancestors + batch * 16;
    uint place[16], path = 0;
    for (uint r = 0, now = 0; r < 16; ++r) {
        if (r >= count) { token[r] = parent[r] = depth[r] = mask[r] = 0; products[batch * 16 + r] = 0.0f; continue; }
        const JetTreeRow row = grown[now];
        place[now] = r;
        path = (r ? path & ((2u << place[row.parent]) - 1) : 0) | 1u << r;
        token[r] = row.token;
        parent[r] = place[row.parent];
        depth[r] = row.depth;
        mask[r] = path;
        products[batch * 16 + r] = row.product;
        while (now && !grown[now].children) now = grown[now].parent;
        const uint left = grown[now].children;
        grown[now].children = left & (left - 1);
        now = min(ctz(left), 15u);
    }
    counts[batch] = count;
}

// Fused packed Q4_0 gate and up projections with silu(gate) * up for DFlash2 FFN.
// 0 params (M rows, N = intermediate, K = hidden, in_stride, row_stride), 1 x bf16 [M][K],
// 2 packed q4_0 gate, 3 packed q4_0 up, 4 out bf16 [M][N].
// threadgroups = (ceil(N / 32), ceil(M / 16)), 256 threads (sg 0..3 gate, sg 4..7 up).
[[max_total_threads_per_threadgroup(256)]] kernel void jet_dflash_tgate_up_swiglu_q4_0(
    constant JetLinearParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const uchar *gate [[buffer(2)]],
    device const uchar *up [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup JetSums<16> part[8][32];
    const uint n0 = group.x * JET_TILE_N, m0 = group.y * 16;
    if (n0 >= p.N || m0 >= p.M) return;
    const uint cols = min(JET_TILE_N, p.N - n0), rows = min(16u, p.M - m0);
    const ulong stride = p.in_stride, record = ulong(p.K / 256) * JetPQ4_0::RECORD;
    device const bfloat *first = x + m0 * stride;
    JetSums<16> sums;
    jet_packed_sums<JetPQ4_0, 16, bfloat>([=](uint m) { return first + m * stride; }, rows,
                                          (sg < 4 ? gate : up) + ulong(group.x) * record,
                                          jet_span(p.K / 64, sg % 4, 4) * 2, lane, sums);
    part[sg][lane] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const JetLane at(lane);
#pragma clang loop unroll(full)
    for (uint q = 0; q < 4; ++q) {
        const uint m = at.y + 8 * (q % 2), n = at.x + 16 * (q / 2);
        if (m >= rows || n >= cols) continue;
        float4 v[2];
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            v[i] = float4(bfloat4(part[4 * i][lane].v[q] + part[4 * i + 1][lane].v[q] + part[4 * i + 2][lane].v[q] +
                                  part[4 * i + 3][lane].v[q]));
        *(device packed_bfloat4 *)(out + ulong(m0 + m) * p.row_stride + n0 + n) = bfloat4(jet_silu4(v[0]) * v[1]);
    }
}
