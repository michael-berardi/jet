// PLE (layer 1): n-gram hash + IQ4_NL lookup, then (linear: key, value) -> jet_ple_gate
// -> jet_ple_gate_conv_inject.
#define JET_OPS_HELPERS_ONLY
#include "ops_common.metal"

constant int JET_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline ulong jet_splitmix64(ulong v) {
    v += 0x9E3779B97F4A7C15UL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9UL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBUL;
    return v ^ (v >> 31);
}
// Element `index` of an IQ4_NL row (32 weights per 18-byte block).
inline float jet_ple_dequant_iq4nl(device const uchar *row, uint index) {
    device const uchar *block = row + (index / 32) * 18;
    const uint l = index % 32;
    const float scale = float(as_type<half>(ushort(block[0] | (ushort(block[1]) << 8))));
    const uint q = (block[2 + l % 16] >> (4 * (l / 16))) & 0xF;
    return scale * float(JET_IQ4NL[q]);
}

// Default multipliers when the checkpoint has none. 0 out ulong[3], 1 seed (uint), 2 vocab (uint). threads = 3.
kernel void jet_ple_multipliers(device ulong *out [[buffer(0)]], constant uint &seed [[buffer(1)]],
                                constant uint &vocab [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    const ulong half_range = max(1UL, (0x7FFFFFFFFFFFFFFFUL / ulong(vocab)) / 2);
    out[i] = 2 * (jet_splitmix64(ulong(seed) + 0x9E3779B97F4A7C15UL * (i + 1)) % half_range) + 1;
}

// Fused hash + gather. 0 tokens uint, indexed by absolute position (at least seq_pos + rows),
// 1 multipliers ulong[3], 2 head vocab sizes ulong[16], 3 head offsets ulong[16],
// 4 table (IQ4_NL, 72 bytes per row), 5 e_ple bf16 [rows][2048], 6 params. threads = (2048, rows).
kernel void jet_ple_hash_gather(
    device const uint *tokens [[buffer(0)]],
    device const ulong *mult [[buffer(1)]],
    device const ulong *vocab [[buffer(2)]],
    device const ulong *offsets [[buffer(3)]],
    device const uchar *table [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant JetPleParams &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint t = p.seq_pos + gid.y;
    const uint head = gid.x / p.head_dim;
    uint context[3] = {tokens[t], 0, 0};
    bool cut = false;
    for (uint back = 1; back < 3; ++back) {
        cut = cut || t < back || tokens[t - back] == p.eos_token;
        context[back] = cut ? p.eos_token : tokens[t - back];
    }
    ulong mixed = (ulong(context[0]) * mult[0]) ^ (ulong(context[1]) * mult[1]);
    if (head >= 8) mixed ^= ulong(context[2]) * mult[2];
    const ulong id = mixed % vocab[head] + offsets[head];
    out[ulong(gid.y) * p.n_heads * p.head_dim + gid.x] =
        bfloat(jet_ple_dequant_iq4nl(table + id * (p.head_dim / 32 * 18), gid.x % p.head_dim));
}

// Per-stream gate. 0 K bf16 [rows][8192], 1 streams, 2 V bf16 [rows][2048], 3 keyNorm f32 [8192],
// 4 queryNorm f32 [8192], 5 gate out f32 [rows][8] {g0..g3, sum(V^2), pad}, 6 params. threadgroups = rows.
template <typename S>
kernel void jet_ple_gate_t(
    device const bfloat *key [[buffer(0)]],
    device const S *streams [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const float *key_w [[buffer(3)]],
    device const float *query_w [[buffer(4)]],
    device float *gate [[buffer(5)]],
    constant JetPleParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float partial[64];
    const uint D = p.n_heads * p.head_dim;
    float vv = 0.0f;
    for (uint d = tid; d < D; d += tgs) { float v = float(value[ulong(row) * D + d]); vv += v * v; }
    vv = jet_tg_sum(vv, lane, sg, nsg, partial);
    for (uint s = 0; s < 4; ++s) {
        const ulong base = (ulong(row) * 4 + s) * D;
        float kk = 0.0f, xx = 0.0f, kx = 0.0f;
        for (uint d = tid; d < D; d += tgs) {
            const float k = float(key[base + d]), x = float(streams[base + d]);
            kk += k * k;
            xx += x * x;
            kx += k * x * key_w[s * D + d] * query_w[s * D + d];
        }
        kk = jet_tg_sum(kk, lane, sg, nsg, partial);
        xx = jet_tg_sum(xx, lane, sg, nsg, partial);
        kx = jet_tg_sum(kx, lane, sg, nsg, partial);
        const float score = kx * rsqrt(kk / float(D) + p.eps) * rsqrt(xx / float(D) + p.eps) / sqrt(float(D));
        if (tid == 0) {
            const float root = sqrt(max(fabs(score), 1e-6f));
            gate[row * 8 + s] = jet_sigmoid(score < 0.0f ? -root : root);
        }
    }
    if (tid == 0) gate[row * 8 + 4] = vv;
}
template [[host_name("jet_ple_gate")]] kernel decltype(jet_ple_gate_t<bfloat>) jet_ple_gate_t<bfloat>;
template [[host_name("jet_ple_gate_f32")]] kernel decltype(jet_ple_gate_t<float>) jet_ple_gate_t<float>;

// Conv norm + dilated depthwise conv (4 taps, dilation 3) + gated residual, in place on the streams.
// 0 streams (rw), 1 V bf16, 2 gate f32 [rows][8], 3 convNorm f32 [8192], 4 conv f32 [8192][4],
// 5 history in bf16 [9][8192] (oldest first; zero at sequence start), 6 history out (must differ from 5):
// [9 + rows][8192] for up to 16 rows, so that a sequence keeping n rows continues from row n; else the last 9,
// 7 params. threads = 8192 (one per stream channel; rows run in order).
// Tree: 8 parent uint [rows], row r > 0 follows row parent[r] < r (up to 16 rows).
template <typename S, bool Tree>
kernel void jet_ple_gate_conv_inject_t(
    device S *streams [[buffer(0)]],
    device const bfloat *value [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    device const float *conv_norm [[buffer(3)]],
    device const float *conv [[buffer(4)]],
    device const bfloat *history_in [[buffer(5)]],
    device bfloat *history_out [[buffer(6)]],
    constant JetPleParams &p [[buffer(7)]],
    device const uint *parent [[buffer(8)]],
    uint c [[thread_position_in_grid]])
{
    const uint D = p.n_heads * p.head_dim, W = D * 4, s = c / D, d = c % D;
    float ring[Tree ? 25 : 16];
    const auto up = [&](uint at) { return at > 9 ? parent[at - 9] + 9 : at - 1; };
    for (uint h = 0; h < 9; ++h) ring[h] = float(history_in[ulong(h) * W + c]);
    const float cw = conv_norm[c];
    float4 w;
    for (uint k = 0; k < 4; ++k) w[k] = conv[c * 4 + k];
    for (uint t = 0; t < p.rows; ++t) {
        const float g = gate[t * 8 + s];
        const uint now = t + 9;
        const ulong i = ulong(t) * W + c;
        if (Tree) {
            // Spelled out in the order that fast math gives the chain below, so that a row gets the bits of its path.
#pragma clang fp reassociate(off) contract(off)
            const float v = float(value[ulong(t) * D + d]), gated = g * v;
            const float inv = rsqrt(fma(g * g * gate[t * 8 + 4], 1.0f / float(D), p.eps));
            ring[now] = float(bfloat(inv * (gated * cw)));
            history_out[ulong(now) * W + c] = bfloat(ring[now]);
            const uint c2 = up(up(up(now))), c1 = up(up(up(c2))), c0 = up(up(up(c1)));
            const float sum = fma(w[3], ring[now], fma(w[2], ring[c2], fma(w[1], ring[c1], w[0] * ring[c0])));
            streams[i] = S(float(streams[i]) + fma(sum, (1.0f / (1.0f + fast::exp2(-sum * JET_LOG2E))), gated));
            continue;
        }
        const float gated = g * float(value[ulong(t) * D + d]);
        const float inv = rsqrt(g * g * gate[t * 8 + 4] / float(D) + p.eps);
        ring[now & 15] = float(bfloat(gated * inv * cw));
        if (p.rows <= 16) history_out[ulong(now) * W + c] = bfloat(ring[now & 15]);
        float sum = 0.0f;
        for (uint k = 0; k < 4; ++k) sum += w[k] * ring[(now - (3 - k) * 3) & 15];
        streams[i] = S(float(streams[i]) + (gated + jet_silu(sum)));
    }
    for (uint h = 0; h < 9; ++h)
        history_out[ulong(h) * W + c] = p.rows <= 16 ? history_in[ulong(h) * W + c] : bfloat(ring[(p.rows + h) & 15]);
}
template [[host_name("jet_ple_gate_conv_inject")]] kernel decltype(jet_ple_gate_conv_inject_t<bfloat, false>) jet_ple_gate_conv_inject_t<bfloat, false>;
template [[host_name("jet_ple_gate_conv_inject_f32")]] kernel decltype(jet_ple_gate_conv_inject_t<float, false>) jet_ple_gate_conv_inject_t<float, false>;
template [[host_name("jet_ple_gate_conv_inject_tree")]] kernel decltype(jet_ple_gate_conv_inject_t<bfloat, true>) jet_ple_gate_conv_inject_t<bfloat, true>;

// Dequantize pre-gathered raw IQ4_NL PLE rows [rows * 16][72 bytes] -> bf16 ePle[rows][2048].
// Used with CPU-side SplitMix64 hash + parallel hot-cache pread (zero 11.5 GiB GPU mmap, zero GPU spin!).
kernel void jet_ple_dequant_rows(
    device const uchar *raw_rows [[buffer(0)]],
    device bfloat      *e_ple    [[buffer(1)]],
    constant JetPleParams &p     [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= 2048u || row >= p.rows) return;
    const uint head = col >> 7;        // 0..15 (128 dims per head)
    const uint d    = col & 127u;      // 0..127
    const uint blk  = d >> 5;          // 0..3 (32 weights per 18-byte IQ4_NL block)
    const uint l    = d & 31u;         // 0..31
    const ulong row_idx = ulong(row) * 16ul + ulong(head);
    device const uchar *b = raw_rows + row_idx * 72ul + ulong(blk) * 18ul;
    const ushort d_bits = ushort(b[0]) | (ushort(b[1]) << 8);
    const float scale = float(as_type<half>(d_bits));
    const uchar packed = b[2u + (l & 15u)];
    const uint q = (l < 16u) ? (packed & 0xFu) : (packed >> 4);
    e_ple[ulong(row) * 2048ul + ulong(col)] = bfloat(scale * float(JET_IQ4NL[q]));
}
