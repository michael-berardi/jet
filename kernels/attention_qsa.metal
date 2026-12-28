// QSA full attention + block indexer.
// KV cache entry index e = (slot * kv_heads + kv_head) * max_ctx + position. Per entry:
//   kv_format 0 (bf16):  data 256 bf16;               scales unused (bind dummies)
//   kv_format 1 (int8):  data 256 int8;               hscale f32
//   kv_format 2 (nvfp4): data 128 bytes (low nibble = even element, sign<<3 | E2M1 index);
//                        bscale 16 E4M3 bytes (one per 16 elements); hscale f32
// Thread-group kernels here assume SIMD width 32.
#define JET_OPS_HELPERS_ONLY
#include "ops_common.metal"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant float JET_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float jet_e4m3_decode(uint code) {
    const uint e = (code >> 3) & 15u, m = code & 7u;
    return e == 0 ? float(m) * 0x1p-9f : as_type<float>((code & 127u) << 20) * 0x1p120f;
}
// Smallest E4M3 value >= x, so the block maximum never clips.
inline uint jet_e4m3_ceil(float x) {
    if (!(x > 0.0f)) return 0;
    if (x <= 7.0f * 0x1p-9f) return uint(ceil(x * 512.0f));
    int e = clamp(int(floor(log2(x))), -6, 8);
    int m = int(ceil((x * exp2(float(-e)) - 1.0f) * 8.0f));
    if (m >= 8) { e += 1; m = 0; }
    return uint((e + 7) << 3) | uint(max(m, 0));
}
// (cos, sin) of four rotary pairs from `pair` on, position axis = pair % 3 (interleaved M-RoPE), 32 pairs in all.
inline void jet_qsa_rotary(uint pair, int3 pos, float theta, thread float4 &c, thread float4 &s) {
    const uint4 at = pair + uint4(0, 1, 2, 3);
    const float4 position = float4(pos[at.x % 3], pos[at.y % 3], pos[at.z % 3], pos[at.w % 3]);
    const float4 phi = position * pow(float4(theta), -float4(at) / 32.0f);
    c = cos(phi);
    s = sin(phi);
}
inline int3 jet_pos3(device const int *positions, ulong i) {
    return int3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
}

// 0 qg bf16 [rows][8192] (per head: 256 q, 256 gate), 1 k [rows][512], 2 v [rows][512],
// or, for the *_fused kernels, 1 kv bf16 [rows][1024] (k, then v, from one projection) and buffer 2 unused,
// 3 qnorm f32 [256], 4 knorm f32 [256], 5 positions int [rows][3], 6 q out bf16 [2 kv heads][rows][8][256],
// 7 key data, 8 value data, 9 key hscale, 10 value hscale, 11 key bscale, 12 value bscale, 13 params.
// Gates stay in buffer 0, where the attention kernels read them. threadgroups = rows, 256 threads.
// A simdgroup takes a whole head, eight dims a lane, so nothing crosses simdgroups.
inline void jet_qsa_qkv_row(
    device const bfloat *qg,
    device const bfloat *k,
    device const bfloat *v,
    ulong kv_stride,
    device const float *qnorm,
    device const float *knorm,
    device const int *positions,
    device bfloat *queries,
    device void *key_data,
    device void *val_data,
    device float *key_hs,
    device float *val_hs,
    device uchar *key_bs,
    device uchar *val_bs,
    JetQsaParams p,
    uint row,
    uint lane,
    uint sg,
    uint nsg)
{
    const int3 pos = jet_pos3(positions, row);
    const uint per = p.q_heads / p.kv_heads;
    float4 c[2], s[2];
    for (uint i = 0; i < 2; ++i) jet_qsa_rotary((lane & 3) * 8 + 4 * i, pos, p.rope_theta, c[i], s[i]);

    for (uint n = sg; n < p.q_heads + 2 * p.kv_heads; n += nsg) {
        const bool query = n < p.q_heads, is_value = n >= p.q_heads + p.kv_heads;
        const uint h = query ? n : (n - p.q_heads) % p.kv_heads;
        device const bfloat *src = query ? qg + (ulong(row) * p.q_heads + h) * 512
                                         : (is_value ? v : k) + row * kv_stride + h * 256;
        float4 x[2];
        for (uint i = 0; i < 2; ++i) x[i] = float4(((device const bfloat4 *)src)[lane * 2 + i]);
        if (!is_value) {
            const float r = rsqrt(simd_sum(dot(x[0], x[0]) + dot(x[1], x[1])) / 256.0f + p.eps);
            device const float4 *weight = (device const float4 *)(query ? qnorm : knorm) + lane * 2;
            for (uint i = 0; i < 2; ++i) {
                x[i] = float4(bfloat4(x[i] * r * weight[i]));
                const float4 other = simd_shuffle_xor(x[i], 4);  // 32 dims away
                if (lane < 8) x[i] = float4(bfloat4(x[i] * c[i] + (lane < 4 ? -other : other) * s[i]));
            }
        }
        if (query) {
            device bfloat4 *to = (device bfloat4 *)(queries + ((h / per * p.rows + row) * per + h % per) * 256) + lane * 2;
            for (uint i = 0; i < 2; ++i) to[i] = bfloat4(x[i]);
            continue;
        }
        const ulong e = (ulong(p.slot_id) * p.kv_heads + h) * p.max_ctx + p.pos_start + row;
        device void *data = is_value ? val_data : key_data;
        device float *hs = is_value ? val_hs : key_hs;
        if (p.kv_format == 0) {
            for (uint i = 0; i < 2; ++i) ((device bfloat4 *)data)[e * 64 + lane * 2 + i] = bfloat4(x[i]);
            continue;
        }
        const float4 m = max(fabs(x[0]), fabs(x[1]));
        const float lane_max = max(max(m.x, m.y), max(m.z, m.w)), head_max = simd_max(lane_max);
        if (p.kv_format == 1) {
            const float scale = head_max > 0.0f ? head_max / 127.0f : 1.0f;
            for (uint i = 0; i < 2; ++i)
                ((device char4 *)data)[e * 64 + lane * 2 + i] = char4(clamp(rint(x[i] / scale), -127.0f, 127.0f));
            if (lane == 0) hs[e] = scale;
        } else {
            // head scale puts the largest block scale at the top of the E4M3 range; two lanes share a block of 16
            const float scale = head_max > 0.0f ? head_max / (6.0f * 448.0f) : 1.0f;
            if (lane == 0) hs[e] = scale;
            const uint code = jet_e4m3_ceil(max(lane_max, simd_shuffle_xor(lane_max, 1)) / (6.0f * scale));
            if ((lane & 1) == 0) (is_value ? val_bs : key_bs)[e * 16 + lane / 2] = uchar(code);
            const float step = jet_e4m3_decode(code) * scale;
            uint word = 0;
            for (uint i = 0; i < 8; ++i) {
                const float q = step > 0.0f ? x[i / 4][i % 4] / step : 0.0f;
                uint best = 0;
                for (uint t = 1; t < 8; ++t)
                    if (fabs(fabs(q) - JET_E2M1[t]) < fabs(fabs(q) - JET_E2M1[best])) best = t;
                word |= (best | (q < 0.0f ? 8u : 0u)) << (4 * i);
            }
            ((device uint *)data)[e * 32 + lane] = word;
        }
    }
}
template <bool Fused>
kernel void jet_qsa_qkv_prep_t(
    device const bfloat *qg [[buffer(0)]],
    device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]],
    device const float *qnorm [[buffer(3)]],
    device const float *knorm [[buffer(4)]],
    device const int *positions [[buffer(5)]],
    device bfloat *queries [[buffer(6)]],
    device void *key_data [[buffer(7)]],
    device void *val_data [[buffer(8)]],
    device float *key_hs [[buffer(9)]],
    device float *val_hs [[buffer(10)]],
    device uchar *key_bs [[buffer(11)]],
    device uchar *val_bs [[buffer(12)]],
    constant JetQsaParams &p [[buffer(13)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint width = p.kv_heads * 256;
    jet_qsa_qkv_row(qg, k, Fused ? k + width : v, Fused ? 2 * width : width, qnorm, knorm, positions, queries, key_data,
                    val_data, key_hs, val_hs, key_bs, val_bs, p, row, lane, sg, nsg);
}
template [[host_name("jet_qsa_qkv_prep")]] kernel decltype(jet_qsa_qkv_prep_t<false>) jet_qsa_qkv_prep_t<false>;
template [[host_name("jet_qsa_qkv_prep_fused")]] kernel decltype(jet_qsa_qkv_prep_t<true>) jet_qsa_qkv_prep_t<true>;

// ---- Block indexer ----
// Unit norm, weights and rotation of 128 dims, four a lane.
inline float4 jet_qsa_index_unit(float4 x, float4 weight, float4 c, float4 s, float eps, uint lane) {
    x *= rsqrt(simd_sum(dot(x, x)) / 128.0f + eps) * weight;
    const float4 other = simd_shuffle_xor(x, 8);  // 32 dims away
    return lane < 16 ? x * c + (lane < 8 ? -other : other) * s : x;
}
// 0 iq bf16 [rows][4][128] (projection), 1 ik_raw bf16 [rows][128], 2 qnorm f32 [128], 3 knorm f32 [128],
// 4 positions int [rows][3], 5 block positions int [completed][3] (position of each block first token),
// 6 idx_q out bf16 [rows][4][128], 7 raw key history bf16 [slots][max_ctx][128],
// 8 block keys bf16 [slots][max_ctx/4][128], 9 params.
// completed = (pos_start+rows)/4 - pos_start/4. threadgroups = rows + completed, 128 threads: a head a simdgroup.
inline void jet_qsa_indexer_entry(
    device const bfloat *iq,
    device const bfloat *ik,
    device const float *qnorm,
    device const float *knorm,
    device const int *positions,
    device const int *block_positions,
    device bfloat *idx_q,
    device const bfloat *prev_history,
    device bfloat *history,
    device bfloat *block_keys,
    JetQsaParams p,
    uint group,
    uint lane,
    uint sg,
    uint nsg)
{
    const bool query = group < p.rows;
    const uint own = p.pos_start / 4, base = own * 4, tail = p.pos_start & 3u;
    const uint block = own + (query ? 0 : group - p.rows);
    device const bfloat4 *raw = (device const bfloat4 *)ik + lane;
    device const bfloat4 *prev = (device const bfloat4 *)prev_history + lane;
    device bfloat4 *past = (device bfloat4 *)history + lane;
    if (query && sg == 0) {
        if (p.rows <= 16u) {
            if (group == 0) {
                for (uint k = 0; k < tail; ++k) past[ulong(k) * 32] = prev[ulong(k) * 32];
            }
            past[ulong(tail + group) * 32] = raw[ulong(group) * 32];
        } else if (group == 0) {
            const uint end_pos = p.pos_start + p.rows, new_own = end_pos & ~3u, new_tail = end_pos & 3u;
            for (uint k = 0; k < new_tail; ++k) past[ulong(k) * 32] = raw[ulong(new_own + k - p.pos_start) * 32];
        }
    }
    if (query && !p.sparse_on) return;
    const int3 pos = query ? jet_pos3(positions, group) : jet_pos3(block_positions, group - p.rows);
    float4 c, s;
    jet_qsa_rotary((lane & 7) * 4, pos, p.rope_theta, c, s);
    for (uint h = sg; h < (query ? p.idx_heads : 1); h += nsg) {
        float4 x = 0.0f;
        if (query) {
            x = float4(((device const bfloat4 *)iq)[(ulong(group) * p.idx_heads + h) * 32 + lane]);
        } else {
            for (uint t = 0; t < 4; ++t) {
                const uint at = block * 4 + t;
                x += float4(at < p.pos_start ? prev[ulong(at - base) * 32] : raw[ulong(at - p.pos_start) * 32]);
            }
            x *= 0.25f;
        }
        x = jet_qsa_index_unit(x, ((device const float4 *)(query ? qnorm : knorm))[lane], c, s, p.eps, lane);
        if (query) ((device bfloat4 *)idx_q)[(ulong(group) * p.idx_heads + h) * 32 + lane] = bfloat4(x);
        else ((device bfloat4 *)block_keys)[(ulong(p.slot_id) * (p.max_ctx / 4) + block) * 32 + lane] = bfloat4(x);
    }
}
kernel void jet_qsa_indexer_prep_pool(
    device const bfloat *iq [[buffer(0)]],
    device const bfloat *ik [[buffer(1)]],
    device const float *qnorm [[buffer(2)]],
    device const float *knorm [[buffer(3)]],
    device const int *positions [[buffer(4)]],
    device const int *block_positions [[buffer(5)]],
    device bfloat *idx_q [[buffer(6)]],
    device const bfloat *prev_history [[buffer(7)]],
    device bfloat *history [[buffer(8)]],
    device bfloat *block_keys [[buffer(9)]],
    constant JetQsaParams &p [[buffer(10)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    jet_qsa_indexer_entry(iq, ik, qnorm, knorm, positions, block_positions, idx_q, prev_history, history, block_keys, p,
                          group, lane, sg, nsg);
}

// Exclusive prefix sum over the threadgroup, and its total.
inline uint jet_tg_prefix(uint v, uint lane, uint sg, uint nsg, threadgroup uint *parts, thread uint &total) {
    const uint sum = simd_sum(v);
    uint before = simd_prefix_exclusive_sum(v);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0;
    for (uint i = 0; i < nsg; ++i) {
        if (i < sg) before += parts[i];
        total += parts[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before;
}

// What a row of a verify tree sees of it. Such rows lie in the caches in their own order from pos_start on; position
// pos_start + j of a row's path is slot pos_start + (row j of the path).
struct JetQsaPath {
    uint start, rows;  // rows: a mask, see jet_path_row
    // Whether entries from `first` on may lie elsewhere than at their positions.
    bool moves(uint end) const { return end > start && (rows & (rows + 1)) != 0; }
    uint slot(uint position) const {
        const uint j = position - start;  // past the path: any slot that holds something
        return position < start ? position : start + (j < popcount(rows) ? jet_path_row(rows, j) : 0);
    }
};

// Score every complete block and emit the selected ones per row, by pages of 32 tokens.
// 0 idx_q, 1 block keys, 2 scratch f32 [rows][max_ctx/4], 3 list out uint [rows][top_blocks + 2]
// {count, page << 8 | mask of its selected blocks, in ascending order, so that sums over them repeat exactly};
// the tail block is always listed. 4 params.
// threadgroups = rows, 256 threads.
#define JET_QSA_PAGE 32u
template <bool Tree>
inline void jet_qsa_indexer_row(
    device const bfloat *idx_q,
    device const bfloat *block_keys,
    device float *scratch,
    device uint *lists,
    JetQsaParams p,
    uint row,
    uint tid,
    uint tgs,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup atomic_uint (&bins)[256],
    threadgroup uint (&parts)[64],
    threadgroup bfloat4 (&q)[4][32],
    threadgroup uint &shared_prefix,
    threadgroup uint &shared_remaining,
    uint path,
    threadgroup const bfloat4 (*path_keys)[32])
{
    const uint max_blocks = p.max_ctx / 4;
    const uint complete = (p.pos_start + (Tree ? popcount(path) : row + 1)) / 4, own = Tree ? p.pos_start / 4 : complete;
    device float *score = scratch + ulong(row) * max_blocks;
    device uint *list = lists + ulong(row) * (p.top_blocks + 2);
    const uint pages = complete / 8 + 1;
    if (complete <= p.top_blocks) {  // every block; causality skips the tokens past the row
        for (uint i = tid; i < pages; i += tgs)
            list[1 + i] = i << 8 | (i + 1 < pages ? 255u : (2u << (complete % 8)) - 1u);
        if (tid == 0) list[0] = pages;
        return;
    }

    device const bfloat4 *keys = (device const bfloat4 *)(block_keys + ulong(p.slot_id) * max_blocks * p.idx_dim);
    for (uint i = tid; i < 128; i += tgs)
        q[i / 32][i % 32] = ((device const bfloat4 *)(idx_q + ulong(row) * p.idx_heads * p.idx_dim))[i];
    if (tid == 0) { shared_prefix = 0; shared_remaining = p.top_blocks; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < complete; b += tgs) {
        device const bfloat4 *key = keys + ulong(b) * 32;
        float4 dots = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            const float4 k = float4(Tree && b >= own ? path_keys[b - own][i] : key[i]);
            dots += float4(dot(float4(q[0][i]), k), dot(float4(q[1][i]), k), dot(float4(q[2][i]), k), dot(float4(q[3][i]), k));
        }
        dots = max(dots, 0.0f);
        score[b] = (dots.x + dots.y + dots.z + dots.w) * 0.08838834765f;
    }
    // Scores are non-negative, so their bit patterns sort like the values: radix select.
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) atomic_store_explicit(&bins[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const uint prefix = shared_prefix;
        const uint high = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (uint b = tid; b < complete; b += tgs) {
            const uint key = as_type<uint>(score[b]) & 0x7fffffffu;
            if ((key & high) == prefix)
                atomic_fetch_add_explicit(&bins[(key >> shift) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint remaining = shared_remaining, bin = 255;
            for (; bin > 0; --bin) {
                const uint n = atomic_load_explicit(&bins[bin], memory_order_relaxed);
                if (n >= remaining) break;
                remaining -= n;
            }
            shared_prefix = prefix | (bin << shift);
            shared_remaining = remaining;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A thread takes a run of whole pages. Ties go to the lowest blocks.
    const uint cut = shared_prefix, budget = shared_remaining;
    const uint span = (pages + tgs - 1) / tgs, first = min(tid * span, pages), end = min(first + span, pages);
    uint ties = 0, total;
    for (uint b = first * 8; b < min(end * 8, complete); ++b) ties += (as_type<uint>(score[b]) & 0x7fffffffu) == cut;
    const uint tied = jet_tg_prefix(ties, lane, sg, nsg, parts, total);
    for (uint emit = 0, at = 0; emit < 2; ++emit) {
        uint tie = tied, count = 0;
        for (uint page = first; page < end; ++page) {
            uint mask = 0;
            for (uint i = 0; i < 8; ++i) {
                const uint b = page * 8 + i;
                if (b >= complete) { mask |= uint(b == complete) << i; continue; }
                const uint key = as_type<uint>(score[b]) & 0x7fffffffu;
                mask |= uint(key > cut || (key == cut && tie < budget)) << i;
                tie += key == cut;
            }
            if (mask == 0) continue;
            if (emit) list[1 + at + count] = page << 8 | mask;
            ++count;
        }
        if (emit == 0) {
            at = jet_tg_prefix(count, lane, sg, nsg, parts, total);
            if (tid == 0) list[0] = total;
        }
    }
}
kernel void jet_qsa_indexer_select(
    device const bfloat *idx_q [[buffer(0)]],
    device const bfloat *block_keys [[buffer(1)]],
    device float *scratch [[buffer(2)]],
    device uint *lists [[buffer(3)]],
    constant JetQsaParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup atomic_uint bins[256];
    threadgroup uint parts[64];
    threadgroup bfloat4 q[4][32];
    threadgroup uint shared_prefix, shared_remaining;
    jet_qsa_indexer_row<false>(idx_q, block_keys, scratch, lists, p, row, tid, tgs, lane, sg, nsg, bins, parts, q,
                        shared_prefix, shared_remaining, 0, nullptr);
}

// ---- Attention ----

// Dim d of nvfp4 entry e without its head scale, which bf16 holds exactly.
inline float jet_nvfp4_at(device const void *data, device const uchar *bs, ulong e, uint d) {
    const uint code = (((device const uchar *)data)[e * 128 + d / 2] >> (4 * (d & 1))) & 15u;
    const float s = jet_e4m3_decode(bs[e * 16 + d / 16]);
    const uint c = code & 7u;  // JET_E2M1[c]
    const float x = c < 2 ? float(c) * 0.5f : as_type<float>(0x3f000000u + (c << 22));
    return code & 8u ? -s * x : s * x;
}


// Dims d to d + 3 of a cache entry, as a product takes them.
template <uint Format, class KV>
inline vec<KV, 4> jet_qsa_entry4(device const void *data, device const uchar *bs, ulong e, uint d) {
    if constexpr (Format < 2) {
        return *(device const packed_vec<KV, 4> *)((device const KV *)data + e * 256 + d);
    } else {
        return bfloat4(float4(jet_nvfp4_at(data, bs, e, d), jet_nvfp4_at(data, bs, e, d + 1),
                              jet_nvfp4_at(data, bs, e, d + 2), jet_nvfp4_at(data, bs, e, d + 3)));
    }
}

// Buffers for both kernels: 0 q bf16 [2 kv heads][rows][8][256], 1 qg bf16 [rows][8192] (gates), 2 key data,
// 3 value data, 4 key hscale, 5 value hscale, 6 key bscale, 7 value bscale, 8 page lists (dummy when
// sparse_on = 0), 9 out bf16 [rows][16][256], 10 params.
#define JET_QSA_ARGS \
    device const bfloat *queries [[buffer(0)]], device const bfloat *qg [[buffer(1)]], \
    device const void *kd [[buffer(2)]], device const void *vd [[buffer(3)]], \
    device const float *khs [[buffer(4)]], device const float *vhs [[buffer(5)]], \
    device const uchar *kbs [[buffer(6)]], device const uchar *vbs [[buffer(7)]], \
    device const uint *lists [[buffer(8)]], device bfloat *out [[buffer(9)]], \
    constant JetQsaParams &p [[buffer(10)]]

// Attention on the neural accelerators: a threadgroup holds the queries of Rows rows and one K/V head, eight a row. A
// step reads eight pages, those that any of its rows selected: each simdgroup scores one page, the queries agree on a
// new largest score, then each simdgroup adds up 32 of the 256 dims over the eight pages. A weight is a half relative
// to the largest score so far, and the running output stays in the registers of a cooperative tensor.
// Pages are read whole, so max_ctx is a multiple of 32 and unwritten entries are finite (zeroed buffers are).
template <uint F> struct JetQsaTile {
    alignas(16) half weights[8][F][JET_QSA_PAGE];
    float tops[8][F], added[8][F], reference[F], rescale[F], sums[F];
};
// Part of a row's pages, for the *_splitk kernels: `of` threadgroups share the row's steps of eight pages, or fewer if it
// has fewer steps, by the row alone. Each leaves its unnormalized sums, relative to its largest score, for
// jet_qsa_decode_splitk_merge: f32 [rows][16 heads][of][JET_QSA_PART], the 256 dims, then that score and the weights' sum.
#define JET_QSA_PART 260u
struct JetQsaSplit {
    uint index, of;
    device float *parts;
    uint2 pages(uint count) const {
        const uint steps = (count + 7) / 8, n = clamp(steps, 1u, of);
        return index < n ? min(uint2(steps * index / n, steps * (index + 1) / n) * 8, count) : uint2(0);
    }
};
// KV is what the products take: bf16, int8, or bf16 decoded from nvfp4 (short of the head scale).
template <uint Format, class KV, uint Rows, bool Tree, bool Split>
inline void jet_qsa_attend(
    device const bfloat *queries, device const bfloat *qg, device const void *kd, device const void *vd,
    device const float *khs, device const float *vhs, device const uchar *kbs, device const uchar *vbs,
    device const uint *lists, device bfloat *out, JetQsaParams p, threadgroup JetQsaTile<Rows * 8> &tile,
    uint kv_head, uint first_row, uint tid, uint lane, uint sg, JetQsaPath path, JetQsaSplit split)
{
    static_assert(!Split || Rows == 1, "the pages of one row");
    using namespace mpp::tensor_ops;
    constexpr uint F = Rows * 8, Page = JET_QSA_PAGE;
    constexpr float Lift = Format == 0 ? 1.0f : Format == 1 ? 128.0f : 2048.0f;  // keeps weight x scale within half
    constexpr ushort Elements = F > 16 ? 32 : 16;
    threadgroup auto &weights = tile.weights;
    threadgroup auto &tops = tile.tops;
    threadgroup auto &added = tile.added;
    threadgroup float *reference = tile.reference, *rescale = tile.rescale, *sums = tile.sums;
    const uint rows = min(p.rows - first_row, Rows);
    const ulong base = (ulong(p.slot_id) * p.kv_heads + kv_head) * p.max_ctx;
    const auto scales_at = [&](device const float *scales, uint at) {
        if (!Tree || !path.moves(at + 4)) return float4(*(device const packed_float4 *)(scales + base + at));
        float4 v;
        for (uint i = 0; i < 4; ++i) v[i] = scales[base + path.slot(at + i)];
        return v;
    };

    constexpr auto score_desc = matmul2d_descriptor(int(F), int(Page), 256, false, true, false);
    constexpr auto slice_desc = matmul2d_descriptor(int(F), int(Page), 32, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto sum_desc = matmul2d_descriptor(int(F), 32, int(Page), false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> scoring;
    matmul2d<slice_desc, execution_simdgroup> slicing;
    matmul2d<sum_desc, execution_simdgroup> summing;
    device bfloat *q = const_cast<device bfloat *>(queries) + (kv_head * p.rows + first_row) * 8 * 256;
    auto query = tensor(q, extents<int, 256, int(F)>(), array<int, 2>{1, 256});
    using Query = decltype(query);
    using Entries = tensor<device KV, extents<int, 256, int(Page)>, tensor_inline>;
    using Weights = tensor<threadgroup half, extents<int, int(Page), int(F)>, tensor_inline>;
    auto scores = scoring.template get_destination_cooperative_tensor<Query, Entries, float>();
    auto running = summing.template get_destination_cooperative_tensor<Weights, Entries, float>();
#pragma clang loop unroll(full)
    for (ushort e = 0; e < Elements; ++e) running[e] = 0.0f;
    if (tid < F) { reference[tid] = -FLT_MAX; sums[tid] = 0.0f; }
    // Lane l holds, for r in 0..3, h in 0..1 and i in 0..3, row y + 8r and column x + 16h + i as element
    // 16 (r / 2) + 8h + 4 (r % 2) + i. With 8 lines those of r = 1 are padding.
    const uint x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4, y = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
#define JET_ELEMENT(e) const ushort r = (e) / 16 * 2 + (e) / 4 % 2, column = x + (e) / 8 % 2 * 16 + (e) % 4, line = y + 8 * r; \
    if (line >= F) continue

    const auto lines = [&](threadgroup const float *from) {
        float4 v = 0.0f;
        for (uint r = 0; r < Rows; ++r) v[r] = from[y + 8 * r];
        return v;
    };

    // Tree: pages, like the blocks of a list, hold the positions of the path rather than slots.
    const uint last = p.pos_start + (Tree ? popcount(path.rows) : first_row + rows) - 1;
    uint dense_pages = last / Page + 1;
    // Slots of the entries first + y + 8 j, the four of which a lane's part of a right operand holds elements.
    const auto slots_of = [&](uint first) {
        uint4 slots = first + y + uint4(0, 8, 16, 24);
        if (Tree && path.moves(first + Page))
            for (uint j = 0; j < 4; ++j) slots[j] = path.slot(slots[j]);
        return slots;
    };
    uint next_page = 0, cursor = 0;  // of the lane row, lane / 8
    const uint list_row = lane / 8;
    device const uint *list = lists + ulong(first_row + list_row) * (p.top_blocks + 2);
    uint list_count = p.sparse_on && list_row < rows ? list[0] : 0;
    if (Split) {
        const uint2 span = split.pages(p.sparse_on ? list_count : dense_pages);
        if (p.sparse_on) { cursor = span.x; list_count = span.y; }
        else { next_page = span.x; dense_pages = span.y; }
    }
    for (;;) {
        uint page[8], mask[8], pages = 0;  // mask: a byte of blocks for each row
        if (p.sparse_on) {
            // A row adds at most its next eight pages to the next eight of all rows.
            const uint at = cursor + lane % 8, entry = at < list_count ? list[1 + at] : 0xffffffffu;
            uint done = 0;
            for (uint i = 0; i < 8; ++i) {
                page[i] = simd_min(at < list_count && entry >> 8 >= next_page ? entry >> 8 : 0xffffffu);
                if (page[i] == 0xffffffu) break;
                const bool mine = entry >> 8 == page[i] && at < list_count;
                mask[i] = simd_or(mine ? (entry & 255u) << (8 * list_row) : 0u);
                done |= mine;
                next_page = page[i] + 1;
                ++pages;
            }
            const uint4 taken = uint4(simd_sum(uint4(list_row == uint4(0, 1, 2, 3)) * done));
            cursor += taken[list_row];
        } else {
            pages = min(dense_pages - next_page, 8u);
            for (uint i = 0; i < pages; ++i) { page[i] = next_page + i; mask[i] = 0xffffffffu; }
            next_page += pages;
        }
        if (pages == 0) break;

        if (sg < pages) {
            const uint first = page[sg] * Page;
            const ulong entry = base + first;
            float4 factor[2] = {0.0625f, 0.0625f};
            const bool moved = Tree && path.moves(first + Page);
            if constexpr (Format < 2)
                if (!moved) {
                    Entries keys((device KV *)kd + entry * 256, extents<int, 256, int(Page)>(), array<int, 2>{1, 256});
                    scoring.run(query, keys, scores);
                }
            if (Format == 2 || moved) {
                const uint4 slots = slots_of(first);
#pragma clang loop unroll(full)
                for (ushort e = 0; e < Elements; ++e) scores[e] = 0.0f;
                for (uint d = 0; d < 256; d += 32) {
                    auto part = tensor(q + d, extents<int, 32, int(F)>(), array<int, 2>{1, 256});
                    auto keys = slicing.template get_right_input_cooperative_tensor<bfloat, KV, float>();
#pragma clang loop unroll(full)
                    for (ushort e = 0; e < 32; e += 4) {
                        const auto v = jet_qsa_entry4<Format, KV>(kd, kbs, base + slots[e / 4 % 4], d + x + e / 16 * 16);
#pragma clang loop unroll(full)
                        for (ushort i = 0; i < 4; ++i) keys[e + i] = v[i];
                    }
                    slicing.run(part, keys, scores);
                }
            }
            if (Format != 0)
                for (uint h = 0; h < 2; ++h) factor[h] *= scales_at(khs, first + x + 16 * h);
            float4 top = -FLT_MAX;
#pragma clang loop unroll(full)
            for (ushort e = 0; e < Elements; ++e) {
                JET_ELEMENT(e);
                const uint row = line / 8;
                const bool sees = row < rows && first + column <= (Tree ? last : p.pos_start + first_row + row) &&
                    ((mask[sg] >> (8 * row + column / 4)) & 1);
                scores[e] = sees ? scores[e] * factor[e / 8 % 2][e % 4] : -FLT_MAX;
                top[r] = max(top[r], scores[e]);
            }
            top = max(top, simd_shuffle_xor(top, 1));
            top = max(top, simd_shuffle_xor(top, 8));
            if (x == 0) for (uint r = 0; r < Rows; ++r) tops[sg][y + 8 * r] = top[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < F) {
            const float before = reference[tid];
            float top = before;
            for (uint i = 0; i < pages; ++i) top = max(top, tops[i][tid]);
            reference[tid] = top;
            rescale[tid] = exp(before - top);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < pages) {
            const float4 against = lines(reference);
            float4 sum = 0.0f, factor[2] = {1.0f, 1.0f};
            if (Format != 0)  // values are scaled through their weights
                for (uint h = 0; h < 2; ++h)
                    factor[h] = Lift * scales_at(vhs, page[sg] * Page + x + 16 * h);
#pragma clang loop unroll(full)
            for (ushort e = 0; e < Elements; ++e) {
                JET_ELEMENT(e);
                const float w = scores[e] == -FLT_MAX ? 0.0f : exp(scores[e] - against[r]);
                sum[r] += w;
                weights[sg][line][column] = half(w * factor[e / 8 % 2][e % 4]);
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            if (x == 0) for (uint r = 0; r < Rows; ++r) added[sg][y + 8 * r] = sum[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 scale = lines(rescale);
#pragma clang loop unroll(full)
        for (ushort e = 0; e < Elements; ++e) running[e] *= scale[e / 16 * 2 + e / 4 % 2];
        for (uint i = 0; i < pages; ++i) {
            const ulong at = (base + page[i] * Page) * 256 + sg * 32;
            Weights left((threadgroup half *)weights[i], extents<int, int(Page), int(F)>(), array<int, 2>{1, int(Page)});
            const uint first = page[i] * Page;
            const bool moved = Tree && path.moves(first + Page);
            if constexpr (Format < 2)
                if (!moved) {
                    auto values = tensor((device KV *)vd + at, extents<int, 32, int(Page)>(), array<int, 2>{1, 256});
                    summing.run(left, values, running);
                }
            if (Format == 2 || moved) {
                const uint4 slots = slots_of(first);
                auto values = summing.template get_right_input_cooperative_tensor<half, KV, float>();
#pragma clang loop unroll(full)
                for (ushort e = 0; e < 32; e += 4) {
                    const auto v = jet_qsa_entry4<Format, KV>(vd, vbs, base + slots[e / 16 * 2 + e / 4 % 2],
                                                              sg * 32 + x + e / 8 % 2 * 16);
#pragma clang loop unroll(full)
                    for (ushort i = 0; i < 4; ++i) values[e + i] = v[i];
                }
                summing.run(left, values, running);
            }
        }
        if (tid < F) {
            float sum = sums[tid] * rescale[tid];
            for (uint i = 0; i < pages; ++i) sum += added[i][tid];
            sums[tid] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (ushort e = 0; e < Elements; e += 4) {
        JET_ELEMENT(e);
        const uint row = first_row + line / 8, head = kv_head * 8 + line % 8, d = sg * 32 + column;
        if (row >= p.rows) continue;
        const float4 total = float4(running[e], running[e + 1], running[e + 2], running[e + 3]);
        const ulong at = ulong(row) * p.q_heads + head;
        if (Split) {
            device float *part = split.parts + (at * split.of + split.index) * JET_QSA_PART;
            *(device float4 *)(part + d) = total * (1.0f / Lift);
            if (d == 0) *(device float2 *)(part + 256) = float2(reference[line], sums[line]);
            continue;
        }
        const float4 value = total * (1.0f / (Lift * sums[line]));
        const float4 gate = float4(*(device const bfloat4 *)(qg + at * 512 + 256 + d));
        *(device bfloat4 *)(out + at * 256 + d) = bfloat4(float4(bfloat4(value)) * jet_sigmoid4(gate));
    }
#undef JET_ELEMENT
}
#define JET_QSA_ATTENTION(Rows, KvHead, FirstRow, Tree, Path) \
    const JetQsaSplit split = {0, 1, nullptr}; \
    JET_QSA_ATTENTION_OF(Rows, KvHead, FirstRow, Tree, Path, false)
#define JET_QSA_ATTENTION_OF(Rows, KvHead, FirstRow, Tree, Path, Split) \
    threadgroup JetQsaTile<Rows * 8> tile; \
    if ((KvHead) >= p.kv_heads || (FirstRow) >= p.rows) return; \
    const JetQsaPath path = {p.pos_start, Path}; \
    if (p.kv_format == 0) JET_QSA_RUN(0, bfloat, Rows, KvHead, FirstRow, Tree, Split); \
    else if (p.kv_format == 1) JET_QSA_RUN(1, int8_t, Rows, KvHead, FirstRow, Tree, Split); \
    else JET_QSA_RUN(2, bfloat, Rows, KvHead, FirstRow, Tree, Split)
#define JET_QSA_RUN(Format, KV, Rows, KvHead, FirstRow, Tree, Split) \
    jet_qsa_attend<Format, KV, Rows, Tree, Split>(queries, qg, kd, vd, khs, vhs, kbs, vbs, lists, out, p, tile, \
                                                  KvHead, FirstRow, tid, lane, sg, path, split)

// A row a threadgroup, so that what it gets does not depend on the rows beside it.
// threadgroups = (2, rows), 256 threads; those of a wider grid return at once.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_qsa_decode_attn(
    JET_QSA_ARGS,
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    JET_QSA_ATTENTION(1, group.x, group.y, false, 0u);
}
// The rows of a verify tree: 11 ancestors uint [rows], a mask of the path to each row (see jet_path_row). A row gets
// what the last row of its path would get as a chain; its K/V lie at slot pos_start + row, as jet_qsa_qkv_prep writes
// them given positions by depth. Lists are those of jet_qsa_indexer_select_tree_lanes.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_qsa_decode_attn_tree(
    JET_QSA_ARGS,
    device const uint *ancestors [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    JET_QSA_ATTENTION(1, group.x, group.y, true, ancestors[group.y]);
}
// The rows of a verify tree with the pages of each shared out, so that a few rows of a long context keep the whole GPU
// busy: jet_qsa_decode_attn_tree_splitk -> barrier -> jet_qsa_decode_splitk_merge.
// Buffers as in jet_qsa_decode_attn_tree but 9 partial sums out f32 [rows][16][splits][260] (1 unused), 12 splits uint.
// threadgroups = (2 * splits, rows), 256 threads. How a row is split depends on the row and `splits` alone, but its last
// bits do on `splits`: 8 suits any number of rows. Below some 256 tokens the kernels in one pass are faster.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_qsa_decode_attn_tree_splitk(
    device const bfloat *queries [[buffer(0)]],
    device const void *kd [[buffer(2)]],
    device const void *vd [[buffer(3)]],
    device const float *khs [[buffer(4)]],
    device const float *vhs [[buffer(5)]],
    device const uchar *kbs [[buffer(6)]],
    device const uchar *vbs [[buffer(7)]],
    device const uint *lists [[buffer(8)]],
    device float *parts [[buffer(9)]],
    constant JetQsaParams &p [[buffer(10)]],
    device const uint *ancestors [[buffer(11)]],
    constant uint &splits [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    device const bfloat *qg = nullptr;
    device bfloat *out = nullptr;
    const JetQsaSplit split = {group.x / 2, splits, parts};
    if (split.index >= splits) return;
    JET_QSA_ATTENTION_OF(1, group.x % 2, group.y, true, ancestors[group.y], true);
}
// Joins the parts of one head of a row and applies the output gate; a part that saw nothing has no weight.
inline void jet_qsa_merge_head(device const float *parts, device const bfloat *qg, device bfloat *out, uint splits,
                               ulong at, uint tid)
{
    device const float *first = parts + at * splits * JET_QSA_PART;
    float top = -FLT_MAX, weight = 0.0f;
    for (uint i = 0; i < splits; ++i) {
        const float2 end = *(device const float2 *)(first + i * JET_QSA_PART + 256);
        if (end.y > 0.0f) top = max(top, end.x);
    }
    float4 sum = 0.0f;
    for (uint i = 0; i < splits; ++i) {
        device const float *part = first + i * JET_QSA_PART;
        const float2 end = *(device const float2 *)(part + 256);
        if (!(end.y > 0.0f)) continue;
        const float scale = exp(end.x - top);
        sum += *(device const float4 *)(part + tid * 4) * scale;
        weight += end.y * scale;
    }
    const float4 gate = float4(((device const bfloat4 *)(qg + at * 512 + 256))[tid]);
    ((device bfloat4 *)(out + at * 256))[tid] = bfloat4(float4(bfloat4(sum / weight)) * jet_sigmoid4(gate));
}
// 0 partial sums, 1 qg (gates), 9 out bf16 [rows][16][256], 10 params, 12 splits uint.
// threadgroups = (16, rows), 64 threads.
[[max_total_threads_per_threadgroup(64)]] kernel void jet_qsa_decode_splitk_merge(
    device const float *parts [[buffer(0)]],
    device const bfloat *qg [[buffer(1)]],
    device bfloat *out [[buffer(9)]],
    constant JetQsaParams &p [[buffer(10)]],
    constant uint &splits [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (group.x >= p.q_heads || group.y >= p.rows) return;
    jet_qsa_merge_head(parts, qg, out, splits, ulong(group.y) * p.q_heads + group.x, tid);
}
// threadgroups = (4, ceil(rows / 8)), 256 threads; those of a wider grid return at once.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_qsa_prefill_attn(
    JET_QSA_ARGS,
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    JET_QSA_ATTENTION(4, group.x < 4 ? group.x & 1 : p.kv_heads, group.y * 8 + (group.x >> 1) * 4, false, 0u);
}

// ---- One dispatch for all sequences of a pass ----
// A lane a sequence: its rows of the pass, and the gpu addresses of its caches for the layer (scales may be null when
// the format has none, the index fields when nothing is indexed). Buffers hold the whole pass; rows, pos_start, kv_len,
// slot_id and sparse_on of the params are unused. A grid counts the rows of the listed lanes one lane after the other.
struct JetQsaLane {
    uint row, rows, pos_start, kv_len, sparse_on;
    uint block_row;  // of its first block position
    uint kv_cap, _pad;
    device void *keys, *values;
    device float *key_scale, *value_scale;
    device uchar *key_block_scale, *value_block_scale;
    device const bfloat *index_prev;
    device bfloat *index_history, *index_blocks;
};
inline JetQsaParams jet_qsa_lane_params(JetQsaParams p, constant JetQsaLane &l) {
    p.rows = l.rows;
    p.pos_start = l.pos_start;
    p.kv_len = l.kv_len;
    p.sparse_on = l.sparse_on;
    p.slot_id = 0;
    p.max_ctx = l.kv_cap;
    return p;
}
// The lane of row `row` of that count, which becomes the row within the lane. Extra(l): what l has beyond its rows.
template <class Extra>
inline constant JetQsaLane &jet_qsa_lane_at(constant JetQsaLane *lanes, thread uint &row, Extra extra) {
    for (;; ++lanes) {
        const uint n = lanes->rows + extra(*lanes);
        if (row < n) return *lanes;
        row -= n;
    }
}
inline constant JetQsaLane &jet_qsa_lane_at(constant JetQsaLane *lanes, thread uint &row) {
    return jet_qsa_lane_at(lanes, row, [](constant JetQsaLane &) { return 0u; });
}

// jet_qsa_qkv_prep: 0 to 6 as there, 7 lanes, 13 params. threadgroups = rows, 256 threads.
template <bool Fused>
kernel void jet_qsa_qkv_prep_lanes_t(
    device const bfloat *qg [[buffer(0)]],
    device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]],
    device const float *qnorm [[buffer(3)]],
    device const float *knorm [[buffer(4)]],
    device const int *positions [[buffer(5)]],
    device bfloat *queries [[buffer(6)]],
    constant JetQsaLane *lanes [[buffer(7)]],
    constant JetQsaParams &params [[buffer(13)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint row = group;
    constant JetQsaLane &l = jet_qsa_lane_at(lanes, row);
    const JetQsaParams p = jet_qsa_lane_params(params, l);
    const uint width = p.kv_heads * 256, kv_stride = Fused ? 2 * width : width;
    const ulong at = l.row;
    device const bfloat *keys = k + at * kv_stride, *values = Fused ? keys + width : v + at * kv_stride;
    jet_qsa_qkv_row(qg + at * p.q_heads * 512, keys, values, kv_stride, qnorm, knorm, positions + at * 3,
                    queries + at * p.q_heads * 256, l.keys, l.values, l.key_scale, l.value_scale, l.key_block_scale,
                    l.value_block_scale, p, row, lane, sg, nsg);
}
template [[host_name("jet_qsa_qkv_prep_lanes")]] kernel decltype(jet_qsa_qkv_prep_lanes_t<false>) jet_qsa_qkv_prep_lanes_t<false>;
template [[host_name("jet_qsa_qkv_prep_lanes_fused")]] kernel decltype(jet_qsa_qkv_prep_lanes_t<true>) jet_qsa_qkv_prep_lanes_t<true>;

// jet_qsa_indexer_prep_pool: 0 to 6 as there, 7 lanes, 9 params.
// threadgroups = rows + completed of all lanes, 128 threads.
kernel void jet_qsa_indexer_prep_lanes(
    device const bfloat *iq [[buffer(0)]],
    device const bfloat *ik [[buffer(1)]],
    device const float *qnorm [[buffer(2)]],
    device const float *knorm [[buffer(3)]],
    device const int *positions [[buffer(4)]],
    device const int *block_positions [[buffer(5)]],
    device bfloat *idx_q [[buffer(6)]],
    constant JetQsaLane *lanes [[buffer(7)]],
    constant JetQsaParams &params [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint row = group;
    constant JetQsaLane &l = jet_qsa_lane_at(lanes, row, [](constant JetQsaLane &l) {
        return (l.pos_start + l.rows) / 4 - l.pos_start / 4;
    });
    const JetQsaParams p = jet_qsa_lane_params(params, l);
    const ulong at = l.row, q = at * p.idx_heads * p.idx_dim;
    jet_qsa_indexer_entry(iq + q, ik + at * p.idx_dim, qnorm, knorm, positions + at * 3,
                          block_positions + ulong(l.block_row) * 3, idx_q + q, l.index_prev, l.index_history,
                          l.index_blocks, p, row, lane, sg, nsg);
}

// jet_qsa_indexer_select for the lanes with sparse_on: 0 and 2 to 4 as there, 1 lanes.
// threadgroups = rows, 256 threads.
// Tree (jet_qsa_indexer_select_tree_lanes): a row chooses among the blocks before the pass and those of its own path,
// whose keys it makes itself from the raw ones that jet_qsa_indexer_prep_lanes left at the slots. The blocks of a list
// hold positions of the path. 5 ancestors uint [rows of the pass], 6 knorm f32 [128], 7 positions int [rows][3],
// 8 block positions int [completed][3], the last three as in jet_qsa_indexer_prep_lanes.
template <bool Tree>
kernel void jet_qsa_indexer_select_lanes_t(
    device const bfloat *idx_q [[buffer(0)]],
    constant JetQsaLane *lanes [[buffer(1)]],
    device float *scratch [[buffer(2)]],
    device uint *lists [[buffer(3)]],
    constant JetQsaParams &params [[buffer(4)]],
    device const uint *ancestors [[buffer(5)]],
    device const float *knorm [[buffer(6)]],
    device const int *positions [[buffer(7)]],
    device const int *block_positions [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup atomic_uint bins[256];
    threadgroup uint parts[64];
    threadgroup bfloat4 q[4][32];
    threadgroup uint shared_prefix, shared_remaining;
    threadgroup bfloat4 path_keys[Tree ? 4 : 1][32];
    uint row = group;
    constant JetQsaLane &l = jet_qsa_lane_at(lanes, row);
    if (!l.sparse_on) return;
    const JetQsaParams p = jet_qsa_lane_params(params, l);
    const ulong at = l.row;
    const JetQsaPath path = {p.pos_start, Tree ? ancestors[at + row] : 0};
    if (Tree) {
        const uint own = p.pos_start / 4, complete = (p.pos_start + popcount(path.rows)) / 4;
        for (uint i = sg; i < min(complete - own, 4u); i += nsg) {
            const uint first = (own + i) * 4;
            float4 sum = 0.0f, c, s;
            const uint base = own * 4;
            for (uint t = 0; t < 4; ++t)
                sum += float4(((device const bfloat4 *)l.index_history)[ulong(path.slot(first + t) - base) * 32 + lane]);
            const int3 pos = first < p.pos_start ? jet_pos3(block_positions, l.block_row)
                                                 : jet_pos3(positions, at + path.slot(first) - p.pos_start);
            jet_qsa_rotary((lane & 7) * 4, pos, p.rope_theta, c, s);
            path_keys[i][lane] =
                bfloat4(jet_qsa_index_unit(sum * 0.25f, ((device const float4 *)knorm)[lane], c, s, p.eps, lane));
        }
    }
    jet_qsa_indexer_row<Tree>(idx_q + at * p.idx_heads * p.idx_dim, l.index_blocks, scratch + at * (params.max_ctx / 4),
                        lists + at * (p.top_blocks + 2), p, row, tid, tgs, lane, sg, nsg, bins, parts, q,
                        shared_prefix, shared_remaining, path.rows, path_keys);
}
template [[host_name("jet_qsa_indexer_select_lanes")]] kernel decltype(jet_qsa_indexer_select_lanes_t<false>) jet_qsa_indexer_select_lanes_t<false>;
template [[host_name("jet_qsa_indexer_select_tree_lanes")]] kernel decltype(jet_qsa_indexer_select_lanes_t<true>) jet_qsa_indexer_select_lanes_t<true>;

// jet_qsa_decode_attn: 0, 1, 8 and 9 as there, 2 lanes, 10 params.
// threadgroups = (2, rows), 256 threads.
// Tree (jet_qsa_decode_attn_tree_lanes): jet_qsa_decode_attn_tree, 11 ancestors uint [rows of the pass], counted from
// the first row of the lane.
template <bool Tree>
[[max_total_threads_per_threadgroup(256)]] kernel void jet_qsa_decode_attn_lanes_t(
    device const bfloat *queries_all [[buffer(0)]],
    device const bfloat *qg_all [[buffer(1)]],
    constant JetQsaLane *lanes [[buffer(2)]],
    device const uint *lists_all [[buffer(8)]],
    device bfloat *out_all [[buffer(9)]],
    constant JetQsaParams &params [[buffer(10)]],
    device const uint *ancestors [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = group.y;
    constant JetQsaLane &l = jet_qsa_lane_at(lanes, row);
    const JetQsaParams p = jet_qsa_lane_params(params, l);
    const ulong at = l.row, values = at * p.q_heads * 256;
    device const bfloat *queries = queries_all + values, *qg = qg_all + 2 * values;
    device const void *kd = l.keys, *vd = l.values;
    device const float *khs = l.key_scale, *vhs = l.value_scale;
    device const uchar *kbs = l.key_block_scale, *vbs = l.value_block_scale;
    device const uint *lists = lists_all + at * (p.top_blocks + 2);
    device bfloat *out = out_all + values;
    JET_QSA_ATTENTION(1, group.x, row, Tree, Tree ? ancestors[at + row] : 0u);
}
template [[host_name("jet_qsa_decode_attn_lanes")]] kernel decltype(jet_qsa_decode_attn_lanes_t<false>) jet_qsa_decode_attn_lanes_t<false>;
template [[host_name("jet_qsa_decode_attn_tree_lanes")]] kernel decltype(jet_qsa_decode_attn_lanes_t<true>) jet_qsa_decode_attn_lanes_t<true>;

// jet_qsa_decode_attn[_tree]_lanes with split pages: 0, 2, 8, 10 and 11 as there, 9 partial sums out f32
// [rows of the pass][16][splits][260], 12 splits uint. threadgroups = (2 * splits, rows), 256 threads.
// Then, after a barrier, jet_qsa_decode_splitk_merge_lanes.
template <bool Tree>
[[max_total_threads_per_threadgroup(256)]] kernel void jet_qsa_decode_attn_splitk_lanes_t(
    device const bfloat *queries_all [[buffer(0)]],
    constant JetQsaLane *lanes [[buffer(2)]],
    device const uint *lists_all [[buffer(8)]],
    device float *parts_all [[buffer(9)]],
    constant JetQsaParams &params [[buffer(10)]],
    device const uint *ancestors [[buffer(11)]],
    constant uint &splits [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = group.y;
    constant JetQsaLane &l = jet_qsa_lane_at(lanes, row);
    const JetQsaParams p = jet_qsa_lane_params(params, l);
    const ulong at = l.row;
    device const bfloat *queries = queries_all + at * p.q_heads * 256, *qg = nullptr;
    device const void *kd = l.keys, *vd = l.values;
    device const float *khs = l.key_scale, *vhs = l.value_scale;
    device const uchar *kbs = l.key_block_scale, *vbs = l.value_block_scale;
    device const uint *lists = lists_all + at * (p.top_blocks + 2);
    device bfloat *out = nullptr;
    const JetQsaSplit split = {group.x / 2, splits, parts_all + at * p.q_heads * splits * JET_QSA_PART};
    if (split.index >= splits) return;
    JET_QSA_ATTENTION_OF(1, group.x % 2, row, Tree, Tree ? ancestors[at + row] : 0u, true);
}
template [[host_name("jet_qsa_decode_attn_splitk_lanes")]] kernel decltype(jet_qsa_decode_attn_splitk_lanes_t<false>) jet_qsa_decode_attn_splitk_lanes_t<false>;
template [[host_name("jet_qsa_decode_attn_tree_splitk_lanes")]] kernel decltype(jet_qsa_decode_attn_splitk_lanes_t<true>) jet_qsa_decode_attn_splitk_lanes_t<true>;

// 0 partial sums, 1 qg (gates), 2 lanes, 9 out bf16 [rows of the pass][16][256], 10 params, 12 splits uint.
// threadgroups = (16, rows), 64 threads.
[[max_total_threads_per_threadgroup(64)]] kernel void jet_qsa_decode_splitk_merge_lanes(
    device const float *parts [[buffer(0)]],
    device const bfloat *qg [[buffer(1)]],
    constant JetQsaLane *lanes [[buffer(2)]],
    device bfloat *out [[buffer(9)]],
    constant JetQsaParams &p [[buffer(10)]],
    constant uint &splits [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (group.x >= p.q_heads) return;
    uint row = group.y;
    constant JetQsaLane &l = jet_qsa_lane_at(lanes, row);
    jet_qsa_merge_head(parts, qg, out, splits, ulong(l.row + row) * p.q_heads + group.x, tid);
}

// After a verify tree: makes the entries of the accepted path the ones that follow pos_start in the K/V caches and the
// raw index keys, in place, and writes the keys of the blocks they complete, as if the pass had been that chain.
// 0 lanes, of any number of layers: entry e is lane e % rows of layer e / rows, 1 paths uint [rows] (a mask of rows a
// lane, see jet_path_row), 2 gpu address of the knorm f32 [128] of each layer, 3 block positions int [completed][3] as
// in jet_qsa_indexer_prep_lanes, 4 params, whose rows are the number of lanes here.
// threadgroups = (5, entries), 32 threads: the keys and the values of each K/V head, then the index.
struct JetIndexNorm { device const float4 *weights; };
[[max_total_threads_per_threadgroup(32)]] kernel void jet_qsa_tree_compact_kv(
    constant JetQsaLane *lanes [[buffer(0)]],
    device const uint *paths [[buffer(1)]],
    constant JetIndexNorm *knorms [[buffer(2)]],
    device const int *block_positions [[buffer(3)]],
    constant JetQsaParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constant JetQsaLane &l = lanes[group.y];
    const uint rows = paths[group.y % p.rows], n = popcount(rows), start = l.pos_start;
    if (n == 0 || group.x >= 2 * p.kv_heads + 1) return;
    const bool moves = (rows & (rows + 1)) != 0;
    // Entries of `width` elements, one a lane. Rows ascend and never move up, so nothing is lost.
    const auto compact = [&](auto entries, uint width) {
        for (uint c = lane; moves && c < width; c += 32) {
            uint left = rows;
            for (uint i = 0; i < n; ++i, left &= left - 1)
                entries[ulong(start + i) * width + c] = entries[ulong(start + ctz(left)) * width + c];
        }
    };
    if (group.x == 2 * p.kv_heads) {
        if (!l.index_history) return;
        device bfloat4 *raw = (device bfloat4 *)l.index_history + lane;
        const JetQsaPath path = {start, rows};
        // Read before anything moves; index_history holds [own*4 .. start+rows-1] in 19 slots.
        float4 sums[4];
        const uint own = start / 4, base = own * 4, tail = start & 3u, blocks = (start + n) / 4 - own;
        for (uint b = 0; b < blocks; ++b) {
            sums[b] = 0.0f;
            for (uint t = 0; t < 4; ++t) sums[b] += float4(raw[ulong(path.slot((own + b) * 4 + t) - base) * 32]);
        }
        if (moves) {
            uint left = rows;
            for (uint i = 0; i < n; ++i, left &= left - 1)
                raw[ulong(tail + i) * 32] = raw[ulong(tail + ctz(left)) * 32];
        }
        device const float4 *weight = knorms[group.y / p.rows].weights;
        for (uint b = 0; b < blocks; ++b) {
            float4 c, s;
            jet_qsa_rotary((lane & 7) * 4, jet_pos3(block_positions, l.block_row + b), p.rope_theta, c, s);
            ((device bfloat4 *)l.index_blocks)[ulong(own + b) * 32 + lane] =
                bfloat4(jet_qsa_index_unit(sums[b] * 0.25f, weight[lane], c, s, p.eps, lane));
        }
        return;
    }
    const bool value = group.x >= p.kv_heads;
    const ulong head = ulong(group.x % p.kv_heads) * l.kv_cap;
    device uint *data = (device uint *)(value ? l.values : l.keys);
    device float *scale = (value ? l.value_scale : l.key_scale) + head;
    if (p.kv_format == 0) compact((device uint4 *)data + head * 32, 32);
    if (p.kv_format == 1) compact((device uint2 *)data + head * 32, 32);
    if (p.kv_format == 2) {
        compact(data + head * 32, 32);
        compact((device uint *)(value ? l.value_block_scale : l.key_block_scale) + head * 4, 4);
    }
    if (p.kv_format != 0) compact(scale, 1);
}
