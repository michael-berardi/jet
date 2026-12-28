// Gated DeltaNet: (linear: qkv, z, alpha, beta) -> jet_gdn_conv_silu_* -> jet_gdn_decode_rows (up to 16 rows) or
// jet_gdn_prefill_solve and _scan -> (linear: out).
// One sequence per dispatch; params.slot_id selects its state.
// The passes over many rows take fused projections: params.pad0 is the row stride of qkv and of z, pad1 that of beta and
// alpha, in elements (0: rows of their own, packed). With [rows][12288] q, k, v, z and [rows][64] beta, alpha, bind
// the second part of either at its byte offset (16384 and 64) and set the strides to 12288 and 64.
inline ulong jet_gdn_stride(uint stride, uint packed) { return stride ? stride : packed; }
#define JET_OPS_HELPERS_ONLY
#include "ops_common.metal"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// 0 qkv bf16 [rows][8192], 1 conv bf16 [8192][4] (oldest tap first), 2 state in bf16 [slots][3][8192],
// 3 state out, 4 y bf16 [rows][8192] (must differ from qkv), 5 params. A thread takes four channels, so
// 2048 threads across are enough; any beyond that return at once.
inline float4x4 jet_gdn_taps(device const bfloat *conv, uint c) {
    device const bfloat4 *w = (device const bfloat4 *)conv + c;
    return transpose(float4x4(float4(w[0]), float4(w[1]), float4(w[2]), float4(w[3])));
}
inline bfloat4 jet_gdn_conv4(float4x4 w, float4 h0, float4 h1, float4 h2, float4 x) {
    const float4 v = float4(bfloat4(h0 * w[0] + h1 * w[1] + h2 * w[2] + x * w[3]));
    return bfloat4(v / (1.0f + fast::exp2(-v * JET_LOG2E)));
}
// decode (rows <= 16): threads = 2048; rows run in order. State out is the whole history [3 + rows][8192], so a
// sequence that keeps only n of the rows continues from row n of it. State in and out must differ.
inline void jet_gdn_conv_rows(
    device const bfloat *qkv,
    device const bfloat *conv,
    device const bfloat *state_in,
    device bfloat *state_out,
    device bfloat *out,
    JetGdnParams p,
    uint gid)
{
    const uint n = p.conv_dim / 4;
    if (gid >= n) return;
    const ulong base = ulong(p.slot_id) * 3 * n + gid;
    device const bfloat4 *in = (device const bfloat4 *)state_in + base;
    device bfloat4 *keep = (device bfloat4 *)state_out + base;
    device const bfloat4 *x4 = (device const bfloat4 *)qkv + gid;
    device bfloat4 *y4 = (device bfloat4 *)out + gid;
    const float4x4 w = jet_gdn_taps(conv, gid * 4);
    float4 h[3];
    for (uint i = 0; i < 3; ++i) {
        const bfloat4 v = in[i * n];
        keep[i * n] = v;
        h[i] = float4(v);
    }
    for (uint t = 0; t < p.rows; ++t) {
        const bfloat4 raw = x4[ulong(t) * n];
        const float4 x = float4(raw);
        y4[ulong(t) * n] = jet_gdn_conv4(w, h[0], h[1], h[2], x);
        h[0] = h[1]; h[1] = h[2]; h[2] = x;
        keep[ulong(t + 3) * n] = raw;
    }
}
kernel void jet_gdn_conv_silu_decode(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv [[buffer(1)]],
    device const bfloat *state_in [[buffer(2)]],
    device bfloat *state_out [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant JetGdnParams &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    jet_gdn_conv_rows(qkv, conv, state_in, state_out, out, p, gid);
}

// One lane a sequence, for passes of several: its rows of the pass (up to 16) and the gpu addresses of its states.
struct JetGdnLane {
    uint row, rows;
    device const void *state_in;
    device void *state_out;
    device const bfloat *conv_in;
    device bfloat *conv_out;
};
// jet_gdn_conv_silu_decode for all lanes at once. 0 qkv and 4 y of the whole pass, 1 conv, 3 lanes, 5 params (rows and
// slot_id unused). threadgroups = (lanes, 8), 256 threads: neighbours in
// the grid are of different lanes, which spreads lanes of unequal rows evenly.
kernel void jet_gdn_conv_silu_lanes(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv [[buffer(1)]],
    constant JetGdnLane *lanes [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant JetGdnParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constant JetGdnLane &l = lanes[group.x];
    JetGdnParams p = params;
    p.rows = l.rows;
    p.slot_id = 0;
    const ulong at = ulong(l.row) * p.conv_dim;
    jet_gdn_conv_rows(qkv + at, conv, l.conv_in, l.conv_out, out + at, p, group.y * 256 + tid);
}
// prefill: threads = (2048, max(rows, 3)); every row in parallel; state in and out must differ.
kernel void jet_gdn_conv_silu_prefill(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *conv [[buffer(1)]],
    device const bfloat *state_in [[buffer(2)]],
    device bfloat *state_out [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant JetGdnParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n = p.conv_dim / 4, t = gid.y;
    if (gid.x >= n) return;
    device const bfloat4 *before = (device const bfloat4 *)state_in + ulong(p.slot_id) * 3 * n + gid.x;
    device const bfloat4 *rows = (device const bfloat4 *)qkv + gid.x;
    const ulong step = jet_gdn_stride(p.pad0, p.conv_dim) / 4;
    // Row `at` of [history (3) | rows].
    const auto row = [&](uint at) { return at < 3 ? before[ulong(at) * n] : rows[(at - 3) * step]; };
    if (t < p.rows)
        ((device bfloat4 *)out)[ulong(t) * n + gid.x] = jet_gdn_conv4(
            jet_gdn_taps(conv, gid.x * 4), float4(row(t)), float4(row(t + 1)), float4(row(t + 2)), float4(row(t + 3)));
    if (t < 3) ((device bfloat4 *)state_out)[(ulong(p.slot_id) * 3 + t) * n + gid.x] = row(p.rows + t);
}

#define JET_GDN_CHUNK 32u
// Recurrence + gated RMSNorm, one threadgroup of exactly 128 threads per value head.
// 0 y (conv output) bf16 [rows][8192], 1 z bf16 [rows][4096], 2 beta raw bf16 [rows][32],
// 3 alpha raw bf16 [rows][32], 4 a_scale f32 [32] (already negative), 5 dt_bias bf16 [32],
// 6 norm weight f32 [128], 7 state in, 8 state out (may equal 7), 9 out bf16 [rows][4096], 10 params.
// State: [slots][32][value 128][key 128], f32, or bf16 when flags bit 0. flags bit 1 = sigmoid gate,
// bit 2 = update the state only (out is not written).
// threadgroups = 32. Rows run in chunks of min(chunk_size, 32).
template <int N>
kernel void jet_gdn_recurrence(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *beta_raw [[buffer(2)]],
    device const bfloat *alpha_raw [[buffer(3)]],
    device const float *a_scale [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const float *norm_w [[buffer(6)]],
    device const void *state_in [[buffer(7)]],
    device void *state_out [[buffer(8)]],
    device bfloat *out [[buffer(9)]],
    constant JetGdnParams &p [[buffer(10)]],
    uint head [[threadgroup_position_in_grid]],
    uint vd [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup bfloat kt[JET_GDN_CHUNK][128];
    threadgroup bfloat qt[JET_GDN_CHUNK][128];
    threadgroup float kpart[8][JET_GDN_CHUNK], qpart[8][JET_GDN_CHUNK];
    const uint key_head = head % p.k_heads;  // GGUF order: value head j of every key head lies together
    const uint kw = p.k_heads * 128;
    const bool half_state = (p.flags & 1u) != 0;
    const ulong at = (ulong(p.slot_id) * p.v_heads + head) * 128 * 128 + ulong(vd) * 128;

    float4 S[32];
    for (uint i = 0; i < 32; ++i)
        S[i] = half_state ? float4(((device const bfloat4 *)state_in)[at / 4 + i])
                          : ((device const float4 *)state_in)[at / 4 + i];

    const uint chunk = clamp(p.chunk_size, 1u, JET_GDN_CHUNK);
    for (uint start = 0; start < p.rows; start += chunk) {
        const uint n = min(chunk, p.rows - start);
        float qraw[JET_GDN_CHUNK], kraw[JET_GDN_CHUNK], o[JET_GDN_CHUNK];
        for (uint r = 0; r < n; ++r) {
            const ulong row = ulong(start + r) * p.conv_dim;
            qraw[r] = float(y[row + key_head * 128 + vd]);
            kraw[r] = float(y[row + kw + key_head * 128 + vd]);
            const float qs = simd_sum(qraw[r] * qraw[r]), ks = simd_sum(kraw[r] * kraw[r]);
            if (lane == 0) { qpart[sg][r] = qs; kpart[sg][r] = ks; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < n; ++r) {
            float qs = 0.0f, ks = 0.0f;
            for (uint i = 0; i < nsg; ++i) { qs += qpart[i][r]; ks += kpart[i][r]; }
            const float sq = rsqrt(qs / 128.0f + p.eps), sk = rsqrt(ks / 128.0f + p.eps);
            qt[r][vd] = bfloat(float(bfloat(qraw[r] * sq)) * 0.0078125f);
            kt[r][vd] = bfloat(float(bfloat(kraw[r] * sk)) * 0.08838834765f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < n; ++r) {
            const uint t = start + r;
            const float beta = float(bfloat(jet_sigmoid(float(beta_raw[ulong(t) * p.v_heads + head]))));
            const float a = float(bfloat(float(alpha_raw[ulong(t) * p.v_heads + head]) + float(dt_bias[head])));
            const float decay = exp(a_scale[head] * float(bfloat(jet_softplus(a))));
            const float v = float(y[ulong(t) * p.conv_dim + 2 * kw + head * 128 + vd]);
            float4 k[32];
            float4 sk = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                k[i] = float4(*(threadgroup const bfloat4 *)(&kt[r][i * 4]));
                sk += S[i] * k[i];
            }
            float4 ov = 0.0f;
            {
#pragma clang fp reassociate(off)
                const float delta = fma(-decay, sk.x + sk.y + sk.z + sk.w, v) * beta;
                for (uint i = 0; i < 32; ++i) {
                    S[i] = fma(S[i], float4(decay), k[i] * delta);
                    ov += S[i] * float4(*(threadgroup const bfloat4 *)(&qt[r][i * 4]));
                }
            }
            o[r] = ov.x + ov.y + ov.z + ov.w;
            // Rounded after every row, so that the result does not depend on how rows are split into passes.
            if (half_state) for (uint i = 0; i < 32; ++i) S[i] = float4(bfloat4(S[i]));
        }

        if (p.flags & 4u) continue;
        for (uint r = 0; r < n; ++r) {
            const float s = simd_sum(o[r] * o[r]);
            if (lane == 0) qpart[sg][r] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < n; ++r) {
            float s = 0.0f;
            for (uint i = 0; i < nsg; ++i) s += qpart[i][r];
            const ulong i = ulong(start + r) * p.v_heads * 128 + head * 128 + vd;
            const float normed = float(bfloat(o[r] * rsqrt(s / 128.0f + p.eps) * norm_w[vd]));
            const float gate = float(z[i]);
            out[i] = bfloat(normed * ((p.flags & 2u) ? jet_sigmoid(gate) : jet_silu(gate)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 32; ++i) {
        if (half_state) ((device bfloat4 *)state_out)[at / 4 + i] = bfloat4(S[i]);
        else ((device float4 *)state_out)[at / 4 + i] = S[i];
    }
}
template [[host_name("jet_gdn_decode")]] kernel decltype(jet_gdn_recurrence<0>) jet_gdn_recurrence<0>;
template [[host_name("jet_gdn_prefill_chunk")]] kernel decltype(jet_gdn_recurrence<1>) jet_gdn_recurrence<1>;
// The same recurrence for up to 16 rows: buffers and result as jet_gdn_decode, whose row sums it splits over four lanes
// instead of one, so that a lane keeps a quarter of the registers. A row does not depend on how many follow it.
// threadgroups = 32 (one a value head), 256 threads: a simdgroup holds 16 state rows, a lane 32 columns of two.
// kq holds the unit keys and queries; value(t) gives rows r0 and r0 + 8 of the values of token t.
// Tree: the rows form a tree instead, and a row starts from the state of its parent. order then holds the steps (see
// jet_gdn_tree_order), and the state goes nowhere: which path continues is not known yet.
template <bool Tree, bool HalfState = false, class Value>
inline void jet_gdn_rows(
    Value value,
    device const bfloat *z,
    ulong z_stride,
    device const bfloat *beta_raw,
    device const bfloat *alpha_raw,
    ulong gate_stride,
    device const float *a_scale,
    device const bfloat *dt_bias,
    device const float *norm_w,
    device const void *state_in,
    device void *state_out,
    device bfloat *out,
    JetGdnParams p,
    uint head,
    uint lane,
    uint sg,
    threadgroup const bfloat4 (*kq)[16][32],
    threadgroup float (&squares)[8][16],
    threadgroup const uchar4 *order)
{
    const uint n = min(p.rows, 16u);
    const uint column = lane % 4, r0 = sg * 16 + lane / 4;
    const bool half_state = HalfState || ((p.flags & 1u) != 0);
    const ulong at = ((ulong(p.slot_id) * p.v_heads + head) * 128 + r0) * 32 + column * 8;  // in float4; row 8 on: + 256

    float4 S[2][8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i)
#pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r)
            S[r][i] = half_state ? float4(((device const bfloat4 *)state_in)[at + 256 * r + i])
                                 : ((device const float4 *)state_in)[at + 256 * r + i];

    float2 o[16];
    using Saved4 = conditional_t<HalfState, bfloat4, float4>;
    Saved4 saved[Tree ? 3 : 1][2][8];
    for (uint step = 0; step < n; ++step) {
        const uint t = Tree ? order[step].x : step;
        if (Tree && order[step].y) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) { S[0][i] = float4(saved[order[step].y - 1][0][i]); S[1][i] = float4(saved[order[step].y - 1][1][i]); }
        }
        const ulong gate = t * gate_stride + head;
        const float beta = float(bfloat(jet_sigmoid(float(beta_raw[gate]))));
        const float a = float(bfloat(float(alpha_raw[gate]) + float(dt_bias[head])));
        const float decay = exp(a_scale[head] * float(bfloat(jet_softplus(a))));
        const float2 v = value(t);
        float4 k[8];
        float2 sk = 0.0f, ov = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            k[i] = float4(kq[0][t][column * 8 + i]);
            sk += float2(dot(S[0][i], k[i]), dot(S[1][i], k[i]));
        }
        {
#pragma clang fp reassociate(off)
            const float2 delta = fma(float2(-decay), quad_sum(sk), v) * beta;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                const float4 q = float4(kq[1][t][column * 8 + i]);
                S[0][i] = fma(S[0][i], float4(decay), k[i] * delta.x);
                S[1][i] = fma(S[1][i], float4(decay), k[i] * delta.y);
                ov += float2(dot(S[0][i], q), dot(S[1][i], q));
            }
        }
        o[t] = quad_sum(ov);
        // Rounded after every row, so that the result does not depend on how rows are split into passes.
        if (half_state) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) { S[0][i] = float4(bfloat4(S[0][i])); S[1][i] = float4(bfloat4(S[1][i])); }
        }
        if (Tree && order[step].z) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) { saved[order[step].z - 1][0][i] = Saved4(S[0][i]); saved[order[step].z - 1][1][i] = Saved4(S[1][i]); }
        }
    }
    if (!Tree) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i)
#pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                if (half_state) ((device bfloat4 *)state_out)[at + 256 * r + i] = bfloat4(S[r][i]);
                else ((device float4 *)state_out)[at + 256 * r + i] = S[r][i];
            }
    }
    if (p.flags & 4u) return;

    for (uint t = 0; t < n; ++t) {
        const float s = simd_sum(column == 0 ? dot(o[t], o[t]) : 0.0f);
        if (lane == 0) squares[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = column; t < n; t += 4) {
        float s = 0.0f;
        for (uint i = 0; i < 8; ++i) s += squares[i][t];
        const float inverse = rsqrt(s / 128.0f + p.eps);
        for (uint r = 0; r < 2; ++r) {
            const uint row = r0 + 8 * r;
            const uint column_row = head * 128 + row;
            const float normed = float(bfloat(o[t][r] * inverse * norm_w[row]));
            const float gate = float(z[t * z_stride + column_row]);
            out[ulong(t) * p.v_heads * 128 + column_row] = bfloat(normed * ((p.flags & 2u) ? jet_sigmoid(gate) : jet_silu(gate)));
        }
    }
}
// The unit keys and queries of the convolved rows y, then the recurrence.
inline void jet_gdn_split_rows(
    device const bfloat *y,
    device const bfloat *z,
    device const bfloat *beta_raw,
    device const bfloat *alpha_raw,
    device const float *a_scale,
    device const bfloat *dt_bias,
    device const float *norm_w,
    device const void *state_in,
    device void *state_out,
    device bfloat *out,
    JetGdnParams p,
    uint head,
    uint lane,
    uint sg,
    threadgroup bfloat4 (&kq)[2][16][32],
    threadgroup float (&squares)[8][16])
{
    const uint key_head = head % p.k_heads, kw = p.k_heads * 128, n = min(p.rows, 16u);
    for (uint i = sg; i < 2 * n; i += 8) {
        const uint part = i & 1, t = i / 2;
        const float4 x = float4(((device const bfloat4 *)(y + ulong(t) * p.conv_dim + (part ? 0 : kw) + key_head * 128))[lane]);
        const float r = rsqrt(simd_sum(dot(x, x)) / 128.0f + p.eps);
        kq[part][t][lane] = bfloat4(float4(bfloat4(x * r)) * (part ? 0.0078125f : 0.08838834765f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const bfloat *values = y + 2 * kw + head * 128 + sg * 16 + lane / 4;
    jet_gdn_rows<false>(
        [=](uint t) { return float2(float(values[ulong(t) * p.conv_dim]), float(values[ulong(t) * p.conv_dim + 8])); }, z,
        p.v_heads * 128, beta_raw, alpha_raw, p.v_heads, a_scale, dt_bias, norm_w, state_in, state_out, out, p, head,
        lane, sg, kq, squares, nullptr);
}
[[max_total_threads_per_threadgroup(256)]] kernel void jet_gdn_decode_rows(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *beta_raw [[buffer(2)]],
    device const bfloat *alpha_raw [[buffer(3)]],
    device const float *a_scale [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const float *norm_w [[buffer(6)]],
    device const void *state_in [[buffer(7)]],
    device void *state_out [[buffer(8)]],
    device bfloat *out [[buffer(9)]],
    constant JetGdnParams &p [[buffer(10)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat4 kq[2][16][32];
    threadgroup float squares[8][16];
    jet_gdn_split_rows(y, z, beta_raw, alpha_raw, a_scale, dt_bias, norm_w, state_in, state_out, out, p, head, lane, sg,
                 kq, squares);
}

// jet_gdn_decode_rows for all lanes at once. Buffers as there, of the whole pass, but for 7 lanes and 8 unused; rows and
// slot_id of the params are unused. threadgroups = (lanes, 32), 256 threads.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_gdn_decode_lanes(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device const bfloat *beta_raw [[buffer(2)]],
    device const bfloat *alpha_raw [[buffer(3)]],
    device const float *a_scale [[buffer(4)]],
    device const bfloat *dt_bias [[buffer(5)]],
    device const float *norm_w [[buffer(6)]],
    constant JetGdnLane *lanes [[buffer(7)]],
    device bfloat *out [[buffer(9)]],
    constant JetGdnParams &params [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat4 kq[2][16][32];
    threadgroup float squares[8][16];
    constant JetGdnLane &l = lanes[group.x];
    JetGdnParams p = params;
    p.rows = l.rows;
    p.slot_id = 0;
    const ulong row = l.row, gates = row * p.v_heads, values = gates * 128;
    jet_gdn_split_rows(y + row * p.conv_dim, z + values, beta_raw + gates, alpha_raw + gates, a_scale, dt_bias, norm_w,
                 l.state_in, l.state_out, out + values, p, group.y, lane, sg, kq, squares);
}

// ---- Convolution and recurrence in one pass, up to 16 rows ----
// The work of jet_gdn_conv_silu_decode and jet_gdn_decode_rows without the barrier between them, and without the
// convolved rows in memory. The projections come fused: qkvz bf16 [rows][12288] (q, k, v as before, then z) and gates
// bf16 [rows][64] (32 raw betas, then 32 raw alphas).
// With flags bit 2 (update the state only) the rows come from conv_in instead, which then is the history that the pass
// over them wrote, [3 + rows][8192]: running an accepted part of them again needs their gates, but no qkvz. Then
// neither conv_out nor out is written.
// Tree: row r > 0 follows row parent[r] < r, and row 0 the sequence. Every row gets the bits that its path from row 0
// would get as a chain. state_out is not written: jet_tree_compact_rows makes the accepted path the first rows of
// conv_out and of the gates, and running those again as above gives the state.

// The steps {row, slot to start from, slot to leave the state in} that visit a tree of up to 16 rows, slots counted from
// 1 and 0 for none: depth first, the smallest subtree of a row first, so that three slots are always enough.
inline void jet_gdn_tree_order(device const uint *parent, uint n, threadgroup uchar4 *order) {
    uint children[16], size[16];
    for (uint t = 0; t < n; ++t) { children[t] = 0; size[t] = 1; }
    for (uint t = n - 1; t > 0; --t) { children[parent[t]] |= 1u << t; size[parent[t]] += size[t]; }
    uint waiting[3], depth = 0, at = 0, from = 0;
    for (uint step = 0; step < n; ++step) {
        const uint slot = from;
        const bool branches = popcount(children[at]) > 1;
        if (branches) waiting[depth++] = at;
        order[step] = uchar4(at, slot, branches ? depth : 0, 0);
        from = 0;
        if (children[at] == 0) {
            if (depth == 0) return;
            at = waiting[depth - 1];
            from = depth;
            if (popcount(children[at]) == 1) --depth;
        }
        uint next = ctz(children[at]);
        for (uint left = children[at] & (children[at] - 1); left; left &= left - 1)
            if (size[ctz(left)] < size[next]) next = ctz(left);
        children[at] &= ~(1u << next);
        at = next;
    }
}
template <bool Tree, bool HalfState = false>
inline void jet_gdn_fused_rows(
    device const bfloat *qkvz,
    device const bfloat *gates,
    device const bfloat *conv,
    device const bfloat *conv_in,
    device bfloat *conv_out,
    device const float *a_scale,
    device const bfloat *dt_bias,
    device const float *norm_w,
    device const void *state_in,
    device void *state_out,
    device bfloat *out,
    JetGdnParams p,
    uint head,
    uint lane,
    uint sg,
    threadgroup bfloat4 (&kqv)[3][16][32],
    threadgroup float (&squares)[8][16],
    device const uint *parent,
    threadgroup uchar4 *order)
{
    const uint key_head = head % p.k_heads, kw = p.k_heads * 128, n = min(p.rows, 16u), Q = p.conv_dim / 4;
    const bool state_only = (p.flags & 4u) != 0;
    const uint wide = p.conv_dim + p.v_heads * 128;
    if (Tree && sg == 0 && lane == 0) jet_gdn_tree_order(parent, n, order);
    // A simdgroup convolves the 128 channels of a key, query or value of one token, a lane four of them.
    for (uint i = sg; i < 3 * n; i += 8) {
        const uint part = i % 3, t = i / 3;
        const uint channel = (part == 0 ? kw + key_head * 128 : part == 1 ? key_head * 128 : 2 * kw + head * 128) + lane * 4;
        device const bfloat4 *past = (device const bfloat4 *)(conv_in + channel);
        device const bfloat4 *fresh = state_only ? past + 3 * Q : (device const bfloat4 *)(qkvz + channel);
        const ulong step = state_only ? Q : wide / 4;
        const auto row = [&](uint at) { return at < 3 ? past[at * Q] : fresh[(at - 3) * step]; };
        const auto before = [&](uint at) { return Tree && at > 3 ? parent[at - 3] + 3 : at - 1; };
        const uint one = before(t + 3), two = before(one), three = before(two);
        const bfloat4 raw = row(t + 3);
        const bfloat4 y = jet_gdn_conv4(jet_gdn_taps(conv, channel), float4(row(three)), float4(row(two)),
                                        float4(row(one)), float4(raw));
        if (part == 2) {
            kqv[2][t][lane] = y;
        } else {
            const float4 x = float4(y);
            const float r = rsqrt(simd_sum(dot(x, x)) / 128.0f + p.eps);
            kqv[part][t][lane] = bfloat4(float4(bfloat4(x * r)) * (part ? 0.0078125f : 0.08838834765f));
        }
        // Two value heads share a key head; the first one keeps its history.
        if (state_only || (part != 2 && head >= p.k_heads)) continue;
        device bfloat4 *keep = (device bfloat4 *)(conv_out + channel);
        keep[(t + 3) * Q] = raw;
        if (t == 0)
            for (uint h = 0; h < 3; ++h) keep[h * Q] = past[h * Q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = sg * 16 + lane / 4;
    threadgroup const bfloat4 (*values)[32] = kqv[2];
    jet_gdn_rows<Tree, HalfState>([=](uint t) { return float2(float(values[t][r0 / 4][r0 % 4]), float(values[t][r0 / 4 + 2][r0 % 4])); },
                 qkvz + p.conv_dim, wide, gates, gates + p.v_heads, 2 * p.v_heads, a_scale, dt_bias, norm_w, state_in,
                 state_out, out, p, head, lane, sg, kqv, squares, order);
}

// 0 qkvz, 1 gates, 2 conv bf16 [8192][4], 3 conv_in bf16 [slots][3][8192], 4 conv_out bf16 [3 + rows][8192] (from the
// same offset, slot 3 [8192]; not buffer 3), 5 a_scale, 6 dt_bias, 7 norm weight, 8 state in, 9 state out (may equal
// 8), 10 out bf16 [rows][4096], 11 params. threadgroups = 32, 256 threads.
template <bool Tree>
[[max_total_threads_per_threadgroup(256)]] kernel void jet_gdn_conv_decode_t(
    device const bfloat *qkvz [[buffer(0)]],
    device const bfloat *gates [[buffer(1)]],
    device const bfloat *conv [[buffer(2)]],
    device const bfloat *conv_in [[buffer(3)]],
    device bfloat *conv_out [[buffer(4)]],
    device const float *a_scale [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device const float *norm_w [[buffer(7)]],
    device const void *state_in [[buffer(8)]],
    device void *state_out [[buffer(9)]],
    device bfloat *out [[buffer(10)]],
    constant JetGdnParams &p [[buffer(11)]],
    device const uint *parent [[buffer(12)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat4 kqv[3][16][32];
    threadgroup float squares[8][16];
    threadgroup uchar4 order[16];
    const ulong history = ulong(p.slot_id) * 3 * p.conv_dim;
    jet_gdn_fused_rows<Tree>(qkvz, gates, conv, conv_in + history, conv_out + history, a_scale, dt_bias, norm_w, state_in,
                       state_out, out, p, head, lane, sg, kqv, squares, parent, order);
}
template [[host_name("jet_gdn_conv_decode_fused")]] kernel decltype(jet_gdn_conv_decode_t<false>) jet_gdn_conv_decode_t<false>;
// 9 unused, 12 parent uint [rows].
template [[host_name("jet_gdn_conv_decode_tree")]] kernel decltype(jet_gdn_conv_decode_t<true>) jet_gdn_conv_decode_t<true>;

// jet_gdn_conv_decode_fused for all lanes at once: 0 to 2, 5 to 7, 10 and 11 as there, of the whole pass, 3 lanes; rows
// and slot_id of the params are unused. threadgroups = (lanes, 32), 256 threads.
template <bool Tree, bool HalfState = false>
[[max_total_threads_per_threadgroup(256)]] kernel void jet_gdn_conv_decode_lanes_t(
    device const bfloat *qkvz [[buffer(0)]],
    device const bfloat *gates [[buffer(1)]],
    device const bfloat *conv [[buffer(2)]],
    constant JetGdnLane *lanes [[buffer(3)]],
    device const float *a_scale [[buffer(5)]],
    device const bfloat *dt_bias [[buffer(6)]],
    device const float *norm_w [[buffer(7)]],
    device bfloat *out [[buffer(10)]],
    constant JetGdnParams &params [[buffer(11)]],
    device const uint *parent [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat4 kqv[3][16][32];
    threadgroup float squares[8][16];
    threadgroup uchar4 order[16];
    constant JetGdnLane &l = lanes[group.x];
    JetGdnParams p = params;
    p.rows = l.rows;
    p.slot_id = 0;
    const ulong row = l.row, values = row * p.v_heads * 128;
    jet_gdn_fused_rows<Tree, HalfState>(qkvz + row * p.conv_dim + values, gates + row * 2 * p.v_heads, conv, l.conv_in, l.conv_out,
                       a_scale, dt_bias, norm_w, l.state_in, l.state_out, out + values, p, group.y, lane, sg, kqv,
                       squares, parent + row, order);
}
template [[host_name("jet_gdn_conv_decode_lanes")]] kernel decltype(jet_gdn_conv_decode_lanes_t<false>) jet_gdn_conv_decode_lanes_t<false>;
// 12 parent uint [rows of the pass], counted from the first row of the lane. The states out are not written.
template [[host_name("jet_gdn_conv_decode_tree_lanes")]] kernel decltype(jet_gdn_conv_decode_lanes_t<true, false>) jet_gdn_conv_decode_lanes_t<true, false>;
template [[host_name("jet_gdn_conv_decode_lanes_bf16")]] kernel decltype(jet_gdn_conv_decode_lanes_t<false, true>) jet_gdn_conv_decode_lanes_t<false, true>;
template [[host_name("jet_gdn_conv_decode_tree_lanes_bf16")]] kernel decltype(jet_gdn_conv_decode_lanes_t<true, true>) jet_gdn_conv_decode_lanes_t<true, true>;

// ---- Prefill in blocks of 16 tokens on the neural accelerators ----
// jet_gdn_prefill_solve -> barrier -> jet_gdn_prefill_scan. Same result as jet_gdn_prefill_chunk up to rounding.
//
// With d_t, b_t the decay and beta of token t and D(s, t) = d_{s+1} ... d_t, a block that starts from state S gives
//   update    u_t = b_t (v_t - D(-1, t) S k_t - sum_{s<t} D(s, t) (k_s . k_t) u_s)
//   output    o_t = D(-1, t) S q_t + sum_{s<=t} D(s, t) (k_s . q_t) u_s
//   state     S <- D(-1, 15) S + sum_s D(s, 15) u_s k_s^T
// so u = R U^T and o = D S Q^T + R Y^T for the residuals R = V - D S K^T, where U inverts the unit triangular system.
// The solve pass finds U and Y for all blocks at once, since they depend on the keys and queries only. The scan pass
// then takes the blocks in order and touches the state three times a block. Keeping the state in the registers of a
// cooperative tensor and splitting fp32 operands into two halves follows Splash (Apache-2.0).
#define JET_GDN_BLOCK 16u
struct JetGdnSolution {
    float update[16][16];  // [s][c]: U decayed to the end of the block
    float output[16][16];  // [t][c]: Y
    float decay[16];       // D(-1, t)
};
#define JET_GDN_KEYS (32u * 128u)  // bf16 elements of a block of one key head: 16 keys, then 16 queries

// 0 y (conv output) bf16 [rows][8192], 1 beta raw bf16 [rows][32], 2 alpha raw bf16 [rows][32], 3 a_scale f32 [32],
// 4 dt_bias bf16 [32], 5 keys out bf16 [blocks][16][32][128], 6 solutions out [blocks][32], 7 params.
// blocks = ceil(rows / 16); that is 131072 + 67584 bytes a block. threadgroups = (16, blocks), 128 threads.
[[max_total_threads_per_threadgroup(128)]] kernel void jet_gdn_prefill_solve(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *beta_raw [[buffer(1)]],
    device const bfloat *alpha_raw [[buffer(2)]],
    device const float *a_scale [[buffer(3)]],
    device const bfloat *dt_bias [[buffer(4)]],
    device bfloat *keys [[buffer(5)]],
    device JetGdnSolution *solutions [[buffer(6)]],
    constant JetGdnParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    alignas(16) threadgroup bfloat4 kq[32][32];
    alignas(16) threadgroup float products[32][16];  // k_t . k_s, then q_t . k_s
    threadgroup float weighted[2][32][16], gates[2][2][16];
    const uint key_head = group.x, first = group.y * JET_GDN_BLOCK;
    device bfloat4 *block = (device bfloat4 *)(keys + (ulong(group.y) * p.k_heads + key_head) * JET_GDN_KEYS);

    for (uint i = sg; i < 32; i += 4) {
        const uint t = first + i % 16;
        const bool query = i >= 16;
        bfloat4 unit = bfloat4(0.0bf);
        if (t < p.rows) {
            const ulong at = ulong(t) * p.conv_dim + (query ? 0 : p.k_heads * 128) + key_head * 128;
            const float4 x = float4(((device const bfloat4 *)(y + at))[lane]);
            const float r = rsqrt(simd_sum(dot(x, x)) / 128.0f + p.eps);
            unit = bfloat4(float4(bfloat4(x * r)) * (query ? 0.0078125f : 0.08838834765f));
        }
        kq[i][lane] = unit;
        block[i * 32 + lane] = unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        constexpr auto desc = matmul2d_descriptor(8, 16, 128, false, true, false);
        matmul2d<desc, execution_simdgroup> op;
        auto left = tensor((threadgroup bfloat *)kq[sg * 8], extents<int, 128, 8>(), array<int, 2>{1, 128});
        auto right = tensor((threadgroup bfloat *)kq[0], extents<int, 128, 16>(), array<int, 2>{1, 128});
        auto sums = tensor((threadgroup float *)products[sg * 8], extents<int, 16, 8>(), array<int, 2>{1, 16});
        op.run(left, right, sums);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg >= 2) return;
    const uint head = key_head + sg * p.k_heads;
    device JetGdnSolution &solution = solutions[ulong(group.y) * p.v_heads + head];
    threadgroup float *decay = gates[sg][0], *beta = gates[sg][1];
    const uint token = first + lane;
    if (lane < 16) {
        float d = 1.0f, b = 0.0f;
        if (token < p.rows) {
            const ulong at = token * jet_gdn_stride(p.pad1, p.v_heads) + head;
            b = float(bfloat(jet_sigmoid(float(beta_raw[at]))));
            const float a = float(bfloat(float(alpha_raw[at]) + float(dt_bias[head])));
            d = exp(a_scale[head] * float(bfloat(jet_softplus(a))));
        }
        decay[lane] = d;
        beta[lane] = b;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Lane l weighs row l of the products by the decays since.
    {
        const uint row = lane % 16;
        float since = 1.0f, reached = 1.0f;
        for (int s = 15; s >= 0; --s) {
            weighted[sg][lane][s] = uint(s) <= row ? products[lane][s] * since : 0.0f;
            if (uint(s) <= row) { since *= decay[s]; reached = since; }
        }
        if (lane < 16) solution.decay[lane] = reached;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 16) return;
    // Lane c substitutes forward for column c.
    float4 u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0; t < 16; ++t) {
        threadgroup const float4 *w = (threadgroup const float4 *)weighted[sg][t];
        float known = 0.0f;
        for (uint i = 0; i < 4; ++i) known += dot(w[i], u[i]);  // u[t] is still zero
        u[t / 4][t % 4] = beta[t] * ((t == lane ? 1.0f : 0.0f) - known);
    }
    float end = 1.0f;
    for (int t = 15; t >= 0; --t) {
        threadgroup const float4 *w = (threadgroup const float4 *)weighted[sg][16 + t];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) sum += dot(w[i], u[i]);
        solution.output[t][lane] = sum;
        solution.update[t][lane] = u[t / 4][t % 4] * end;
        end *= decay[t];
    }
}

// v as the sum of two halves. Reassociation would drop the low one.
inline void jet_half_split(float v, thread half &high, thread half &low) {
#pragma clang fp reassociate(off) contract(off)
    high = half(v);
    low = half(v - float(high));
}
// The power of two that brings m into [2^13, 2^14), so that a half holds it.
inline float2 jet_half_scale(float2 m) {
    return as_type<float2>((267u - clamp(as_type<uint2>(m) >> 23, 80u, 187u)) << 23);
}
// Over the four lanes that hold the elements of one row of a cooperative tensor.
template <class T> inline T jet_row_max(T v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}

// 0 y, 1 z bf16 [rows][4096], 2 keys and 3 solutions (from jet_gdn_prefill_solve), 4 norm weight f32 [128],
// 5 state in, 6 state out (may equal 5), 7 out bf16 [rows][4096], 8 params (state layout and flags as above; a bf16
// state is rounded at the end only). threadgroups = 32 (one a value head), 256 threads: a simdgroup holds 16 state rows.
//
// Lane l of matmul2d(16, 32, *) holds, for r and h in 0..1 and i in 0..3, row y + 8r and column x + 16h + i as element
// 8h + 4r + i, both of the destination and of a left operand with K = 32 (K = 16: no h, element 4r + i).
[[max_total_threads_per_threadgroup(256)]] kernel void jet_gdn_prefill_scan(
    device const bfloat *y [[buffer(0)]],
    device const bfloat *z [[buffer(1)]],
    device bfloat *keys [[buffer(2)]],
    device const JetGdnSolution *solutions [[buffer(3)]],
    device const float *norm_w [[buffer(4)]],
    device const void *state_in [[buffer(5)]],
    device void *state_out [[buffer(6)]],
    device bfloat *out [[buffer(7)]],
    constant JetGdnParams &p [[buffer(8)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    constexpr auto project_desc =
        matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto update_desc =
        matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<project_desc, execution_simdgroup> project;
    matmul2d<update_desc, execution_simdgroup> update;
    alignas(16) threadgroup float4 residuals[8][16][4];
    threadgroup float4 squares[2][8][4];
    // A simdgroup moves rows of tokens to and from device memory whole: [token][state row].
    alignas(8) threadgroup bfloat values[8][16][16], gates[8][16][16];

    const uint x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4, yy = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
    const uint value_row[2] = {sg * 16 + yy, sg * 16 + yy + 8};
    const bool half_state = (p.flags & 1u) != 0, state_only = (p.flags & 4u) != 0;
    const ulong state_at = (ulong(p.slot_id) * p.v_heads + head) * 128 * 128;
    device bfloat *block = keys + ulong(head % p.k_heads) * JET_GDN_KEYS;

    const auto key_queries = [&](device bfloat *at, uint g) {
        return tensor(at + 32 * g, extents<int, 32, 32>(), array<int, 2>{1, 128});
    };
    const auto key_columns = [&](device bfloat *at, uint g) {
        return tensor(at + 32 * g, extents<int, 32, 16>(), array<int, 2>{1, 128});
    };
    auto state_high = project.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto state_low = project.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto update_high = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto update_low = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
    using Rows = decltype(key_queries(block, 0));
    using Columns = decltype(key_columns(block, 0));
    // Columns 32g on of the state are tensor g; each row is kept multiplied by `scale`.
#define JET_STATE update.template get_destination_cooperative_tensor<decltype(update_high), Columns, float>()
    auto s0 = JET_STATE, s1 = JET_STATE, s2 = JET_STATE, s3 = JET_STATE;
#undef JET_STATE
    const auto each = [&](auto fn) __attribute__((always_inline)) {
        fn(0u, s0); fn(1u, s1); fn(2u, s2); fn(3u, s3);
    };
    const auto cell = [&](uint g, uint e) {  // of element e, a multiple of 4, in float4 units
        return (state_at + ulong(value_row[(e >> 2) & 1]) * 128 + g * 32 + x + (e >> 3) * 16) / 4;
    };
    each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e += 4) {
            const float4 v = half_state ? float4(((device const bfloat4 *)state_in)[cell(g, e)])
                                        : ((device const float4 *)state_in)[cell(g, e)];
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) s[e + i] = v[i];
        }
    });

    float2 scale = 1.0f;
    uint turn = 0;
    for (uint first = 0; first < p.rows; first += JET_GDN_BLOCK) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint token = first + lane / 2, part = (lane & 1) * 8;
        {
            packed_bfloat4 v[2] = {bfloat4(0.0bf), bfloat4(0.0bf)}, g[2] = {bfloat4(0.0bf), bfloat4(0.0bf)};
            if (token < p.rows) {
                const uint at = head * 128 + sg * 16 + part;
                device const packed_bfloat4 *from =
                    (device const packed_bfloat4 *)(y + ulong(token) * p.conv_dim + 2 * p.k_heads * 128 + at);
                v[0] = from[0]; v[1] = from[1];
                if (!state_only) {
                    from = (device const packed_bfloat4 *)(z + token * jet_gdn_stride(p.pad0, p.v_heads * 128) + at);
                    g[0] = from[0]; g[1] = from[1];
                }
            }
            for (uint i = 0; i < 2; ++i) {
                *(threadgroup bfloat4 *)&values[sg][lane / 2][part + 4 * i] = v[i];
                *(threadgroup bfloat4 *)&gates[sg][lane / 2][part + 4 * i] = g[i];
            }
        }
        // [S K^T | S Q^T]
        float2 top = 0.0f;
        each([&](uint, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort e = 0; e < 16; ++e) top[(e >> 2) & 1] = max(top[(e >> 2) & 1], fabs(s[e]));
        });
        top = jet_row_max(top);
        const float2 lift = jet_half_scale(top);
        auto sums = project.template get_destination_cooperative_tensor<decltype(state_high), Rows, float>();
#pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) sums[e] = 0.0f;
        each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort e = 0; e < 16; ++e) {
                half high, low;
                jet_half_split(s[e] * lift[(e >> 2) & 1], high, low);
                state_high[e] = high;
                state_low[e] = low;
            }
            auto right = key_queries(block, g);
            project.run(state_low, right, sums);
            project.run(state_high, right, sums);
        });

        // R = V - D S K^T, then its products with U and Y.
        device const JetGdnSolution &solution = solutions[head];
        const float4 decay = *(device const float4 *)(solution.decay + x);
        const float2 unit = 1.0f / (lift * scale);
        threadgroup float4 *own = residuals[sg][0];
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
            float4 v, memory;
#pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) {
                v[i] = float(values[sg][x + i][yy + 8 * r]);
                memory[i] = sums[4 * r + i];
            }
            own[(yy + 8 * r) * 4 + x / 4] = fma(-decay * unit[r], memory, v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u[2], o[2];
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
            float4 res[4];
#pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) res[c] = own[(yy + 8 * r) * 4 + c];
#pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) {
                device const float4 *up = (device const float4 *)solution.update[x + i];
                device const float4 *op = (device const float4 *)solution.output[x + i];
                u[r][i] = dot(res[0], up[0]) + dot(res[1], up[1]) + dot(res[2], up[2]) + dot(res[3], up[3]);
                o[r][i] = dot(res[0], op[0]) + dot(res[1], op[1]) + dot(res[2], op[2]) + dot(res[3], op[3]) +
                    decay[i] * unit[r] * sums[8 + 4 * r + i];
            }
        }

        // S <- D S + U K
        const float end = solution.decay[15];
        const float2 grown = jet_row_max(float2(max(max(fabs(u[0].x), fabs(u[0].y)), max(fabs(u[0].z), fabs(u[0].w))),
                                                max(max(fabs(u[1].x), fabs(u[1].y)), max(fabs(u[1].z), fabs(u[1].w)))));
        const float2 next = jet_half_scale(max(top / scale, grown)), keep = end * (next / scale);
#pragma clang loop unroll(full)
        for (ushort e = 0; e < 8; ++e) {
            half high, low;
            jet_half_split(u[e >> 2][e & 3] * next[e >> 2], high, low);
            update_high[e] = high;
            update_low[e] = low;
        }
        each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort e = 0; e < 16; ++e) s[e] *= keep[(e >> 2) & 1];
            auto right = key_columns(block, g);
            update.run(update_low, right, s);
            update.run(update_high, right, s);
        });
        scale = next;
        block += p.k_heads * JET_GDN_KEYS;
        solutions += p.v_heads;
        if (state_only) continue;

        // Gated RMSNorm. The squares alternate between two places, so that one barrier a block is enough.
        float4 sq = o[0] * o[0] + o[1] * o[1];
        sq += simd_shuffle_xor(sq, 2);
        sq += simd_shuffle_xor(sq, 4);
        sq += simd_shuffle_xor(sq, 16);
        if (yy == 0) squares[turn][sg][x / 4] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sq = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) sq += squares[turn][i][x / 4];
        turn ^= 1;
        const float4 inverse = rsqrt(sq / 128.0f + p.eps);
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
            const float weight = norm_w[value_row[r]];
#pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) {
                const float normed = float(bfloat(o[r][i] * inverse[i] * weight));
                const float gate = float(gates[sg][x + i][yy + 8 * r]);
                values[sg][x + i][yy + 8 * r] =
                    bfloat(normed * ((p.flags & 2u) ? jet_sigmoid(gate) : jet_silu(gate)));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (token < p.rows) {
            device packed_bfloat4 *to =
                (device packed_bfloat4 *)(out + ulong(token) * p.v_heads * 128 + head * 128 + sg * 16 + part);
            for (uint i = 0; i < 2; ++i) to[i] = *(threadgroup const bfloat4 *)&values[sg][lane / 2][part + 4 * i];
        }
    }

    each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
        for (uint e = 0; e < 16; e += 4) {
            const float4 v = float4(s[e], s[e + 1], s[e + 2], s[e + 3]) / scale[(e >> 2) & 1];
            if (half_state) ((device bfloat4 *)state_out)[cell(g, e)] = bfloat4(v);
            else ((device float4 *)state_out)[cell(g, e)] = v;
        }
    });
}
