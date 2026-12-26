// Hyper-Connection kernels. Streams are [rows][4][2048] (W = 8192); alpha is f32 [rows][4].
// Order per HC block: jet_hc_norm_combine -> (linear: down) -> jet_hc_low_silu -> (linear: up)
// -> jet_hc_mix_apply (or jet_hc_up_mix_apply for dense bf16 up weights). The writeback of the
// sublayer branch is deferred into the next jet_hc_norm_combine, or done by jet_hc_combine.
#define JET_OPS_HELPERS_ONLY
#include "ops_common.metal"
#include "quant_gguf.h"

// 0 streams (rw), 1 prev branch bf16 [rows][2048], 2 prev alpha f32 [rows][4], 3 norm weight f32 [8192],
// 4 inject f32 [4][8192], 5 normalized bf16 [rows][8192], 6 alpha out f32 [rows][4], 7 params.
// has_prev folds branch*alpha first; is_final skips the injection weights (bind dummies for 4 and 6).
// Buffers 2 and 6 may be the same. threadgroups = rows, 256 threads.
template <typename S>
[[max_total_threads_per_threadgroup(256)]] kernel void jet_hc_norm_combine_t(
    device S *streams [[buffer(0)]],
    device const bfloat *branch [[buffer(1)]],
    device const float *alpha_prev [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const float *inject [[buffer(4)]],
    device bfloat *normalized [[buffer(5)]],
    device float *alpha_out [[buffer(6)]],
    constant JetHcParams &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    // A thread owns columns 4 tid and 1024 + 4 tid of each stream.
    threadgroup float4 partial[8];
    constexpr uint Q = 512;  // a stream in float4
    device vec<S, 4> *x = (device vec<S, 4> *)streams + ulong(row) * 4 * Q + tid;
    device const bfloat4 *b = (device const bfloat4 *)branch + ulong(row) * Q + tid;
    const float4 a = p.has_prev ? ((device const float4 *)alpha_prev)[row] : 0.0f;
    float4 v[2][4], sq = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const float4 add = p.has_prev ? float4(b[i * 256]) : 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            v[i][s] = float4(x[s * Q + i * 256]);
            if (p.has_prev) {
                const vec<S, 4> stored = vec<S, 4>(v[i][s] + add * a[s]);
                x[s * Q + i * 256] = stored;
                v[i][s] = float4(stored);
            }
            sq[s] += dot(v[i][s], v[i][s]);
        }
    }
    const float4 r = rsqrt(jet_tg_sum4(sq, lane, sg, nsg, partial) / 2048.0f + p.eps);
    float4 dots = 0.0f;
    device bfloat4 *out = (device bfloat4 *)normalized + ulong(row) * 4 * Q + tid;
    device const float4 *weight = (device const float4 *)norm_w + tid, *to = (device const float4 *)inject + tid;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            const uint c = s * Q + i * 256;
            const bfloat4 n = bfloat4(v[i][s] * r[s] * weight[c]);
            out[c] = n;
            if (!p.is_final)
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) dots[j] += dot(to[j * 4 * Q + c], float4(n));
        }
    if (p.is_final) return;
    dots = jet_tg_sum4(dots, lane, sg, nsg, partial);
    if (tid == 0)
        for (uint j = 0; j < 4; ++j) alpha_out[row * 4 + j] = 2.0f * jet_sigmoid(dots[j] * 0.25f);
}
template [[host_name("jet_hc_norm_combine")]] kernel decltype(jet_hc_norm_combine_t<bfloat>) jet_hc_norm_combine_t<bfloat>;
template [[host_name("jet_hc_norm_combine_f32")]] kernel decltype(jet_hc_norm_combine_t<float>) jet_hc_norm_combine_t<float>;

// u_act = bf16(silu(u / 4)). threads = rows * rank, of which a quarter work, on four values each.
template <typename T>
kernel void jet_hc_low_silu_t(device const vec<T, 4> *u [[buffer(0)]], device bfloat4 *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]], uint n [[threads_per_grid]])
{
    if (i < n / 4) out[i] = bfloat4(jet_silu4(float4(u[i]) * 0.25f));
}
template [[host_name("jet_hc_low_silu")]] kernel decltype(jet_hc_low_silu_t<float>) jet_hc_low_silu_t<float>;
template [[host_name("jet_hc_low_silu_bf16")]] kernel decltype(jet_hc_low_silu_t<bfloat>) jet_hc_low_silu_t<bfloat>;

// h[d] = mean_s(normalized[s,d] * sigmoid(g[s,d])). threads = (512, rows); those of a wider grid return at once.
// 0 normalized bf16, 1 g [rows][8192], 2 h bf16 [rows][2048], 3 params.
template <typename G, int Tag>
kernel void jet_hc_mix_t(
    device const bfloat4 *normalized [[buffer(0)]],
    device const vec<G, 4> *g [[buffer(1)]],
    device bfloat4 *hidden [[buffer(2)]],
    constant JetHcParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint Q = p.hidden / 4;
    if (gid.x >= Q) return;
    const ulong base = ulong(gid.y) * Q * 4 + gid.x;
    float4 sum = 0.0f;
    for (uint s = 0; s < 4; ++s) sum += float4(normalized[base + s * Q]) * jet_sigmoid4(float4(g[base + s * Q]));
    hidden[ulong(gid.y) * Q + gid.x] = bfloat4(sum * 0.25f);
}
template [[host_name("jet_hc_mix_apply")]] kernel decltype(jet_hc_mix_t<float, 0>) jet_hc_mix_t<float, 0>;
template [[host_name("jet_hc_mix_apply_bf16")]] kernel decltype(jet_hc_mix_t<bfloat, 0>) jet_hc_mix_t<bfloat, 0>;
template [[host_name("jet_hc_final_collapse")]] kernel decltype(jet_hc_mix_t<float, 1>) jet_hc_mix_t<float, 1>;
template [[host_name("jet_hc_final_collapse_bf16")]] kernel decltype(jet_hc_mix_t<bfloat, 1>) jet_hc_mix_t<bfloat, 1>;

// Fused silu(u/4) -> dense up projection -> gated stream mean.
// 0 normalized, 1 low u f32 [rows][256] (pre-SiLU), 2 up bf16 [8192][256], 3 h, 4 params.
// threads = (2048, rows).
kernel void jet_hc_up_mix_apply(
    device const bfloat *normalized [[buffer(0)]],
    device const float *low [[buffer(1)]],
    device const bfloat4 *up [[buffer(2)]],
    device bfloat *hidden [[buffer(3)]],
    constant JetHcParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint D = p.hidden, Q = p.rank / 4;
    float4 g = 0.0f;
    for (uint i = 0; i < Q; ++i) {
        const float4 raw = ((device const float4 *)low)[ulong(gid.y) * Q + i];
        float4 act;
        for (uint j = 0; j < 4; ++j) act[j] = float(bfloat(jet_silu(raw[j] * 0.25f)));
        for (uint s = 0; s < 4; ++s) g[s] += dot(float4(up[ulong(s * D + gid.x) * Q + i]), act);
    }
    const ulong base = ulong(gid.y) * D * 4 + gid.x;
    float sum = 0.0f;
    for (uint s = 0; s < 4; ++s) sum += float(normalized[base + s * D]) * jet_sigmoid(g[s]);
    hidden[ulong(gid.y) * D + gid.x] = bfloat(sum * 0.25f);
}

// X[s,d] += branch[d] * alpha[s]. 0 streams, 1 branch, 2 alpha, 3 params.
// threads = (512, rows); those of a wider grid return at once.
template <typename S>
kernel void jet_hc_combine_t(
    device vec<S, 4> *streams [[buffer(0)]],
    device const bfloat4 *branch [[buffer(1)]],
    device const float4 *alpha [[buffer(2)]],
    constant JetHcParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint Q = p.hidden / 4;
    if (gid.x >= Q) return;
    const float4 b = float4(branch[ulong(gid.y) * Q + gid.x]), a = alpha[gid.y];
    for (uint s = 0; s < 4; ++s) {
        const ulong i = (ulong(gid.y) * 4 + s) * Q + gid.x;
        streams[i] = vec<S, 4>(float4(streams[i]) + b * a[s]);
    }
}
template [[host_name("jet_hc_combine")]] kernel decltype(jet_hc_combine_t<bfloat>) jet_hc_combine_t<bfloat>;
template [[host_name("jet_hc_combine_f32")]] kernel decltype(jet_hc_combine_t<float>) jet_hc_combine_t<float>;

// ---- Decode path, up to 16 rows, q8_0 projections: (jet_hc_project_q8_0, jet_hc_advance) -> jet_hc_mix_q8_0 ----
// The norm of a stream is one factor, so the projection runs before it is known and keeps the streams apart.
inline void jet_q8_0_block(device const uchar *block, thread float4 *v) {
    const float scale = float(*(device const half *)block);
    device const packed_char4 *q = (device const packed_char4 *)(block + 2);
    for (uint i = 0; i < 8; ++i) v[i] = scale * float4(char4(q[i]));
}
inline float4 jet_hc_stream4(device const bfloat *streams, device const bfloat *branch, float alpha, bool has_prev,
                             ulong row, uint s, uint d) {
    const float4 x = float4(*(device const bfloat4 *)(streams + (row * 4 + s) * 2048 + d));
    return has_prev ? float4(bfloat4(x + float4(*(device const bfloat4 *)(branch + row * 2048 + d)) * alpha)) : x;
}

// 0 streams bf16, 1 prev branch bf16, 2 prev alpha f32 [rows][4], 3 norm weight f32 [8192],
// 4 down and inject rows q8_0 [260][8192], 5 dots f32 [rows][260][4 streams], 6 params.
// threadgroups = (260 / Outs, rows), 32 threads. Both sizes give the same bits: Outs = 2 (jet_hc_project_q8_0) is the
// faster one for a row or two, 5 (jet_hc_project_wide_q8_0) for more.
template <uint Outs>
[[max_total_threads_per_threadgroup(32)]] kernel void jet_hc_project_t(
    device const bfloat *streams [[buffer(0)]],
    device const bfloat *branch [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const uchar *down [[buffer(4)]],
    device float4 *dots [[buffer(5)]],
    constant JetHcParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.y, first = group.x * Outs, row_bytes = 8192 / 32 * 34;
    float4 acc[Outs];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Outs; ++r) acc[r] = 0.0f;
    for (uint q = lane; q < 256; q += 32) {
        const uint s = q / 64, d = (q % 64) * 32;
        const float a = p.has_prev ? alpha[row * 4 + s] : 0.0f;
        float4 x[8];
        for (uint i = 0; i < 8; ++i)
            x[i] = jet_hc_stream4(streams, branch, a, p.has_prev, row, s, d + i * 4) *
                *(device const float4 *)(norm_w + s * 2048 + d + i * 4);
#pragma clang loop unroll(full)
        for (uint r = 0; r < Outs; ++r) {
            float4 v[8];
            jet_q8_0_block(down + (first + r) * row_bytes + q * 34, v);
            float sum = 0.0f;
            for (uint i = 0; i < 8; ++i) sum += dot(v[i], x[i]);
            acc[r][s] += sum;
        }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < Outs; ++r) {
        const float4 total = simd_sum(acc[r]);
        if (lane == 0) dots[ulong(row) * 260 + first + r] = total;
    }
}
template [[host_name("jet_hc_project_q8_0")]] kernel decltype(jet_hc_project_t<2>) jet_hc_project_t<2>;
template [[host_name("jet_hc_project_wide_q8_0")]] kernel decltype(jet_hc_project_t<5>) jet_hc_project_t<5>;

// Writes the streams with the previous branch added, and their squares in 16 parts.
// 0 streams in, 1 prev branch, 2 prev alpha, 3 streams out (not buffer 0), 4 squares f32 [rows][16][4], 5 params.
// threadgroups = (16, rows), 32 threads.
[[max_total_threads_per_threadgroup(32)]] kernel void jet_hc_advance(
    device const bfloat *streams [[buffer(0)]],
    device const bfloat *branch [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    device float4 *squares [[buffer(4)]],
    constant JetHcParams &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.y, d = group.x * 128 + lane * 4;
    float4 sq;
    for (uint s = 0; s < 4; ++s) {
        const float4 x = jet_hc_stream4(streams, branch, p.has_prev ? alpha[row * 4 + s] : 0.0f, p.has_prev, row, s, d);
        *(device bfloat4 *)(out + (ulong(row) * 4 + s) * 2048 + d) = bfloat4(x);
        sq[s] = dot(x, x);
    }
    sq = simd_sum(sq);
    if (lane == 0) squares[ulong(row) * 16 + group.x] = sq;
}

// 0 streams out of jet_hc_advance, 1 squares, 2 dots, 3 norm weight f32, 4 up q8_0 [8192][256],
// 5 h bf16 [rows][2048], 6 alpha out f32 [rows][4], 7 params. threadgroups = (64, rows), 32 threads.
[[max_total_threads_per_threadgroup(32)]] kernel void jet_hc_mix_q8_0(
    device const bfloat *streams [[buffer(0)]],
    device const float4 *squares [[buffer(1)]],
    device const float4 *dots [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const uchar *up [[buffer(4)]],
    device bfloat *hidden [[buffer(5)]],
    device float *alpha [[buffer(6)]],
    constant JetHcParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float act[256];
    const uint row = group.y, d = group.x * 32 + lane;
    float4 r = 0.0f;
    for (uint i = 0; i < 16; ++i) r += squares[ulong(row) * 16 + i];
    r = rsqrt(r / 2048.0f + p.eps);
    device const float4 *low = dots + ulong(row) * 260;
    for (uint j = lane; j < 256; j += 32) act[j] = float(bfloat(jet_silu(dot(low[j], r) * 0.25f)));
    if (group.x == 0 && lane < 4) alpha[row * 4 + lane] = 2.0f * jet_sigmoid(dot(low[256 + lane], r) * 0.25f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        const uint c = s * 2048 + d;
        float gate = 0.0f;
        for (uint q = 0; q < 8; ++q) {
            float4 v[8];
            jet_q8_0_block(up + c * 272 + q * 34, v);
            threadgroup const float4 *a = (threadgroup const float4 *)(act + q * 32);
            for (uint i = 0; i < 8; ++i) gate += dot(v[i], a[i]);
        }
        sum += float(bfloat(float(streams[ulong(row) * 8192 + c]) * r[s] * norm_w[c])) * jet_sigmoid(gate);
    }
    hidden[ulong(row) * 2048 + d] = bfloat(sum * 0.25f);
}

// ---- All rows in one pass over the weights, q8_0 projections on the neural accelerators ----
// Up to 16 rows: jet_hc_down_batched_q8_0 -> jet_hc_down_reduce_silu -> jet_hc_up_mix_batched_q8_0, a barrier after each.
// More rows: jet_hc_norm_combine -> down -> jet_hc_low_silu -> jet_hc_up_mix_normalized_q8_0.
// A tile always multiplies 16 rows, so a row's bits depend neither on the number of rows nor on its place. Both operands
// of a product are in registers, which is much faster than handing it tensors in device memory.
#define JET_HC_SLICES 32u  // of 256 stream values each, eight a stream
#define JET_HC_OUTS 264u   // 256 low + 4 inject outputs, padded

// ---- Aligned q8_0: codes and scales apart ----
// jet_hc_repack_q8_0 splits an [N][K] tensor into char codes[N][K] and, at the next multiple of 256 bytes, half
// scales[N][K / 32]: the size of the raw tensor whenever N K is a multiple of 256. The kernels for many rows need
// this layout. The *_aligned_q8_0 kernels do the work of the *_batched_q8_0 ones on it, at the same speed and with the same
// buffers, so that one copy of the weights serves every number of rows.
inline device const half *jet_hc_scales(device const char *w, uint n, uint k) {
    return (device const half *)(w + ((ulong(n) * k + 255) & ~255ul));
}

// 0 raw q8_0 [N][K], 1 aligned out (not buffer 0, 256-byte aligned), 2 JetLinearParams (N, K). threads = (K / 32, N).
kernel void jet_hc_repack_q8_0(
    device const uchar *raw [[buffer(0)]],
    device char *out [[buffer(1)]],
    constant JetLinearParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint blocks = p.K / 32;
    if (gid.x >= blocks || gid.y >= p.N) return;
    const ulong at = ulong(gid.y) * blocks + gid.x;
    device const ushort *block = (device const ushort *)(raw + at * 34);
    ((device ushort *)jet_hc_scales(out, p.N, p.K))[at] = block[0];
    device ushort4 *codes = (device ushort4 *)(out + at * 32);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        codes[i] = ushort4(block[4 * i + 1], block[4 * i + 2], block[4 * i + 3], block[4 * i + 4]);
}

// One pass over the R (16 or 32) rows by 32 columns of a tile. x16(r, i, v) puts inputs i .. i + 15 of
// row y + 8 r in v[4]. A lane
// reads 16 consecutive inputs of every 64: the first eight go into one product, the others into the next.
template <uint R, class T, class X16>
inline void jet_hc_aligned_sums(X16 x16, device const char *codes, device const half *scales, uint k, uint cols,
                                uint from, uint to, uint lane, thread JetSums<R> &out)
{
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(int(R), int(JET_TILE_N), 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T, half, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, half, float>();
    auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    const JetLane at(lane);
    const uint entry = at.x / 4;
    device const char4 *w[4];
    device const half *d[4];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const ulong n = min(at.y + 8 * j, cols - 1);
        w[j] = (device const char4 *)(codes + n * k) + 4 * entry;
        d[j] = scales + n * (k / 32) + entry / 2;
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < R; ++e) c[e] = 0.0f;
    for (uint g = from; g < to; ++g) {  // of 64 inputs
        half4 v[4][4];
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            const uint4 q = *(device const uint4 *)(w[j] + 16 * g);
            const half s = d[j][2 * g];
            v[j][0] = half4(as_type<char4>(q.x)) * s;
            v[j][1] = half4(as_type<char4>(q.y)) * s;
            v[j][2] = half4(as_type<char4>(q.z)) * s;
            v[j][3] = half4(as_type<char4>(q.w)) * s;
        }
        vec<T, 4> x[R / 8][4];
#pragma clang loop unroll(full)
        for (uint r = 0; r < R / 8; ++r) x16(r, 64 * g + 16 * entry, x[r]);
#pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) { b[4 * j + i] = v[j][2 * t][i]; b[16 + 4 * j + i] = v[j][2 * t + 1][i]; }
#pragma clang loop unroll(full)
                for (uint r = 0; r < R / 8; ++r) {
                    a[16 * (r / 2) + 4 * (r % 2) + i] = x[r][2 * t][i];
                    a[16 * (r / 2) + 8 + 4 * (r % 2) + i] = x[r][2 * t + 1][i];
                }
            }
            op.run(a, b, c);
        }
    }
#pragma clang loop unroll(full)
    for (uint q = 0; q < R / 4; ++q) out.v[q] = float4(c[4 * q], c[4 * q + 1], c[4 * q + 2], c[4 * q + 3]);
}

// Adds the previous branch to the streams, and projects each slice of them with the norm of its stream left out.
// 0 streams bf16 [rows][4][2048], 1 prev branch bf16 [rows][2048], 2 prev alpha f32 [rows][4], 3 norm weight f32 [8192],
// 4 down and inject rows [260][8192] (is_final: 256 rows, no inject), raw q8_0 or aligned, 5 partial sums out f32 [rows][32][264],
// 6 streams out (may equal 0), 7 squares out f32 [rows][32], 8 params. threadgroups = (32, ceil(rows / 16)), 288 threads: 32 outputs a simdgroup.
template <bool Aligned>
[[max_total_threads_per_threadgroup(288)]] kernel void jet_hc_down_batched_t(
    device const bfloat *streams [[buffer(0)]],
    device const bfloat *branch [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const uchar *down [[buffer(4)]],
    device float *partial [[buffer(5)]],
    device bfloat *next [[buffer(6)]],
    device float *squares [[buffer(7)]],
    constant JetHcParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]])
{
    using namespace mpp::tensor_ops;
    alignas(16) threadgroup half xs[16][256];
    threadgroup float units[16];  // what a row of xs is to be multiplied by
    const uint slice = group.x, s = slice / 8, m0 = group.y * 16;
    if (slice >= JET_HC_SLICES || m0 >= p.rows) return;
    const uint rows = min(16u, p.rows - m0);
    device const float4 *weight = (device const float4 *)(norm_w + slice * 256) + lane;
    for (uint m = sg; m < rows; m += sgs) {
        const uint row = m0 + m;
        const float a = p.has_prev ? alpha[row * 4 + s] : 0.0f;
        device bfloat4 *to = (device bfloat4 *)(next + ulong(row) * 8192 + slice * 256) + lane;
        float sq = 0.0f;
        float4 x[2];
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            const float4 v = jet_hc_stream4(streams, branch, a, p.has_prev, row, s, slice % 8 * 256 + i * 128 + lane * 4);
            to[i * 32] = bfloat4(v);
            sq += dot(v, v);
            x[i] = v * weight[i * 32];
        }
        sq = simd_sum(sq);
        // The power of two that brings the largest value into [2^13, 2^14), so that halves keep 11 bits of it.
        const float4 top = max(fabs(x[0]), fabs(x[1]));
        const uint e = clamp(as_type<uint>(simd_max(max(max(top.x, top.y), max(top.z, top.w)))) >> 23, 80u, 187u);
        const float lift = as_type<float>((267u - e) << 23);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) *(threadgroup half4 *)(xs[m] + i * 128 + lane * 4) = half4(x[i] * lift);
        if (lane == 0) {
            squares[ulong(row) * JET_HC_SLICES + slice] = sq;
            units[m] = as_type<float>((e - 13u) << 23);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = sg * JET_TILE_N, outs = p.is_final ? 256 : 260;
    if (n0 >= outs) return;
    const uint cols = min(JET_TILE_N, outs - n0);
    const JetLane at(lane);
    JetSums<16> sums;
    if (Aligned) {
        device const char *w = (device const char *)down;
        jet_hc_aligned_sums<16, half>(
            [&](uint r, uint i, thread half4 (&v)[4]) __attribute__((always_inline)) {
                threadgroup const half4 *x = (threadgroup const half4 *)(xs[min(at.y + 8 * r, rows - 1)] + i);
#pragma clang loop unroll(full)
                for (uint q = 0; q < 4; ++q) v[q] = x[q];
            },
            w + ulong(n0) * 8192 + slice * 256, jet_hc_scales(w, outs, 8192) + n0 * 256 + slice * 8, 8192, cols, 0, 4,
            lane, sums);
    } else {
        constexpr uint RowBytes = 8192 / 32 * 34;
        device const uchar *w = down + ulong(n0) * RowBytes;
        constexpr auto desc = matmul2d_descriptor(16, int(JET_TILE_N), 32, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto a = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto b = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
#pragma clang loop unroll(full)
        for (uint e = 0; e < 16; ++e) c[e] = 0.0f;
        for (uint g = 0; g < 8; ++g) {
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                float4 lo, hi;
                JetQ8_0::decode8(w + min(at.y + 8 * j, cols - 1) * RowBytes, slice * 8 + g, at.x / 4, lo, hi);
#pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) { b[4 * j + i] = half(lo[i]); b[16 + 4 * j + i] = half(hi[i]); }
            }
#pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                threadgroup const half4 *x = (threadgroup const half4 *)(xs[min(at.y + 8 * r, rows - 1)] + g * 32 + 2 * at.x);
#pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) { a[4 * r + i] = x[0][i]; a[8 + 4 * r + i] = x[1][i]; }
            }
            op.run(a, b, c);
        }
#pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) sums.v[q] = float4(c[4 * q], c[4 * q + 1], c[4 * q + 2], c[4 * q + 3]);
    }
#pragma clang loop unroll(full)
    for (uint q = 0; q < 4; ++q) {
        const uint m = at.y + 8 * (q % 2), n = at.x + 16 * (q / 2);
        if (m >= rows || n >= cols) continue;
        *(device packed_float4 *)(partial + (ulong(m0 + m) * JET_HC_SLICES + slice) * JET_HC_OUTS + n0 + n) =
            sums.v[q] * units[m];
    }
}
template [[host_name("jet_hc_down_batched_q8_0")]] kernel decltype(jet_hc_down_batched_t<false>) jet_hc_down_batched_t<false>;
template [[host_name("jet_hc_down_aligned_q8_0")]] kernel decltype(jet_hc_down_batched_t<true>) jet_hc_down_batched_t<true>;

// Sums the slices with the norm factors of their streams.
// 0 partial sums and 1 squares (of jet_hc_down_batched_q8_0), 2 low out bf16 [rows][256] = silu(u / 4),
// 3 norm factors out f32 [rows][4], 4 alpha out f32 [rows][4], 5 params. threadgroups = rows, 288 threads.
kernel void jet_hc_down_reduce_silu(
    device const float *partial [[buffer(0)]],
    device const float *squares [[buffer(1)]],
    device bfloat *low [[buffer(2)]],
    device float4 *factors [[buffer(3)]],
    device float *alpha [[buffer(4)]],
    constant JetHcParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float4 r = 0.0f;
    r[lane / 8] = squares[ulong(row) * JET_HC_SLICES + lane];
    r = rsqrt(simd_sum(r) / 2048.0f + p.eps);
    if (tid == 0) factors[row] = r;
    if (tid >= (p.is_final ? 256u : 260u)) return;
    device const float *in = partial + ulong(row) * JET_HC_SLICES * JET_HC_OUTS + tid;
    float sum = 0.0f;
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4; ++s) {
        float part = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) part += in[(s * 8 + i) * JET_HC_OUTS];
        sum += part * r[s];
    }
    if (tid < 256) low[ulong(row) * 256 + tid] = bfloat(jet_silu(sum * 0.25f));
    else alpha[ulong(row) * 4 + tid - 256] = 2.0f * jet_sigmoid(sum * 0.25f);
}

// Up projection, gates and stream mean in one, 32 columns of all four streams a threadgroup.
// 0 streams out of jet_hc_down_batched_q8_0, or normalized bf16 [rows][8192] (jet_hc_up_mix_normalized_q8_0),
// 1 low bf16 [rows][256], 2 norm factors f32 [rows][4], 3 norm weight f32 (dummies for 2 and 3 when normalized),
// 4 up [8192][256], raw q8_0 or aligned, 5 h bf16 [rows][2048], 6 params.
// threadgroups = (64, ceil(rows / 16)), 512 threads (batched: K in four parts, fastest up to 16 rows) or 128 (normalized).
template <bool Normalized, uint Splits, bool Aligned>
[[max_total_threads_per_threadgroup(128 * Splits)]] kernel void jet_hc_up_mix_t(
    device const bfloat *streams [[buffer(0)]],
    device const bfloat *low [[buffer(1)]],
    device const float4 *factors [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const uchar *up [[buffer(4)]],
    device bfloat *hidden [[buffer(5)]],
    constant JetHcParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup JetSums<16> part[4 * Splits][32];
    const uint m0 = group.y * 16, d0 = group.x * JET_TILE_N;
    if (d0 >= 2048 || m0 >= p.rows) return;
    const uint rows = min(16u, p.rows - m0);
    const JetLane at(lane);
    device const bfloat *x = low + ulong(m0) * 256;
    JetSums<16> sums;
    if (Aligned) {
        device const char *w = (device const char *)up;
        const uint first = sg % 4 * 2048 + d0;
        jet_hc_aligned_sums<16, bfloat>(
            [&](uint r, uint i, thread bfloat4 (&v)[4]) __attribute__((always_inline)) {
                device const uint4 *from = (device const uint4 *)(x + min(at.y + 8 * r, rows - 1) * 256 + i);
                const uint4 lo = from[0], hi = from[1];
                v[0] = as_type<bfloat4>(lo.xy);
                v[1] = as_type<bfloat4>(lo.zw);
                v[2] = as_type<bfloat4>(hi.xy);
                v[3] = as_type<bfloat4>(hi.zw);
            },
            w + ulong(first) * 256, jet_hc_scales(w, 8192, 256) + first * 8, 256, JET_TILE_N, 4 * (sg / 4) / Splits,
            4 * (sg / 4 + 1) / Splits, lane, sums);
    } else {
        jet_tile_sums<JetQ8_0, 16, bfloat>([=](uint m) { return x + m * 256; }, rows,
                                           up + ulong(sg % 4 * 2048 + d0) * 272, 272, JET_TILE_N,
                                           jet_span(8, sg / 4, Splits), lane, sums);
    }
    part[sg][lane] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
#pragma clang loop unroll(full)
    for (uint q = 0; q < 4; ++q) {
        const uint m = at.y + 8 * (q % 2), d = d0 + at.x + 16 * (q / 2);
        if (m >= rows) continue;
        const ulong row = m0 + m;
        const float4 r = Normalized ? 1.0f : factors[row];
        float4 sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            float4 gate = part[s][lane].v[q];
            for (uint k = 1; k < Splits; ++k) gate += part[k * 4 + s][lane].v[q];
            float4 v = float4(*(device const bfloat4 *)(streams + row * 8192 + s * 2048 + d));
            if (!Normalized) v = float4(bfloat4(v * r[s] * *(device const float4 *)(norm_w + s * 2048 + d)));
            sum += v * jet_sigmoid4(gate);
        }
        *(device bfloat4 *)(hidden + row * 2048 + d) = bfloat4(sum * 0.25f);
    }
}
template [[host_name("jet_hc_up_mix_batched_q8_0")]] kernel decltype(jet_hc_up_mix_t<false, 4, false>) jet_hc_up_mix_t<false, 4, false>;
template [[host_name("jet_hc_up_mix_normalized_q8_0")]] kernel decltype(jet_hc_up_mix_t<true, 1, false>) jet_hc_up_mix_t<true, 1, false>;
template [[host_name("jet_hc_up_mix_aligned_q8_0")]] kernel decltype(jet_hc_up_mix_t<false, 4, true>) jet_hc_up_mix_t<false, 4, true>;

// ---- Many rows (more than 64) ----
// jet_hc_norm_factors -> jet_hc_down_split_* -> jet_hc_split_reduce_silu -> jet_hc_up_mix_wide_*, a barrier after each.
// The same numbers as jet_hc_norm_combine and what follows it, but the normalized rows are never stored, and the inputs
// of the down projection are split: with only 256 outputs, a simdgroup that takes all 8192 inputs of its own outputs
// leaves most of the GPU without work.

// Adds the previous branch, and finds the norm factors and alphas. A thread owns columns 4 tid and 1024 + 4 tid.
// 0 streams bf16 (rw), 1 prev branch bf16 [rows][2048], 2 prev alpha f32 [rows][4], 3 norm weight f32 [8192],
// 4 inject f32 [4][8192], 5 factors out f32 [rows][4], 6 alpha out f32 [rows][4] (may be buffer 2), 7 params.
// threadgroups = rows, 256 threads.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_hc_norm_factors(
    device bfloat4 *streams [[buffer(0)]],
    device const bfloat4 *branch [[buffer(1)]],
    device const float4 *alpha_prev [[buffer(2)]],
    device const float4 *norm_w [[buffer(3)]],
    device const float4 *inject [[buffer(4)]],
    device float4 *factors [[buffer(5)]],
    device float4 *alpha_out [[buffer(6)]],
    constant JetHcParams &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float4 partial[8][5];
    constexpr uint Q = 512;  // a stream in float4
    device bfloat4 *x = streams + ulong(row) * 4 * Q + tid;
    device const bfloat4 *b = branch + ulong(row) * Q + tid;
    const float4 a = p.has_prev ? alpha_prev[row] : 0.0f;
    float4 sums[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // the squares, and inject row j over each stream
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const float4 add = p.has_prev ? float4(b[i * 256]) : 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            const uint c = s * Q + i * 256;
            bfloat4 v = x[c];
            if (p.has_prev) x[c] = v = bfloat4(float4(v) + add * a[s]);
            const float4 y = float4(v);
            sums[0][s] += dot(y, y);
            if (p.is_final) continue;
            const float4 z = y * norm_w[tid + c];
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) sums[1 + j][s] += dot(inject[j * 4 * Q + tid + c], z);
        }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 5; ++i) {
        const float4 v = simd_sum(sums[i]);
        if (lane == 0) partial[sg][i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 5; ++i) {
        sums[i] = 0.0f;
        for (uint k = 0; k < nsg; ++k) sums[i] += partial[k][i];
    }
    const float4 r = rsqrt(sums[0] / 2048.0f + p.eps);
    factors[row] = r;
    if (!p.is_final)
        alpha_out[row] = 2.0f * jet_sigmoid4(float4(dot(sums[1], r), dot(sums[2], r), dot(sums[3], r), dot(sums[4], r)) * 0.25f);
}

// A row of the normalized streams: 16 values from input i on.
struct JetHcRow {
    device const bfloat *x;
    device const float *weight;
    float factor;
    inline void load(uint i, thread bfloat4 (&v)[4]) const {
        const uint4 lo = *(device const uint4 *)(x + i), hi = *(device const uint4 *)(x + i + 8);
        device const float4 *w = (device const float4 *)(weight + i);
        v[0] = bfloat4(float4(as_type<bfloat4>(lo.xy)) * factor * w[0]);
        v[1] = bfloat4(float4(as_type<bfloat4>(lo.zw)) * factor * w[1]);
        v[2] = bfloat4(float4(as_type<bfloat4>(hi.xy)) * factor * w[2]);
        v[3] = bfloat4(float4(as_type<bfloat4>(hi.zw)) * factor * w[3]);
    }
};

// 0 streams, 1 factors, 2 norm weight, 3 aligned down rows [n][8192], 4 partial sums out f32 [rows][parts][256],
// 5 params, 6 uint2 {n (260 with the inject rows, which this does not read), parts (4 to 32, a power of two)}.
// threadgroups = (8 * parts, ceil(rows / 32)), 32 threads.
[[max_total_threads_per_threadgroup(32)]] kernel void jet_hc_down_split_q8_0(
    device const bfloat *streams [[buffer(0)]],
    device const float *factors [[buffer(1)]],
    device const float *norm_w [[buffer(2)]],
    device const char *down [[buffer(3)]],
    device float *partial [[buffer(4)]],
    constant JetHcParams &p [[buffer(5)]],
    constant uint2 &shape [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint parts = shape.y, n0 = group.x % 8 * JET_TILE_N, part = group.x / 8, m0 = group.y * 32;
    if (part >= parts || m0 >= p.rows) return;
    const uint rows = min(32u, p.rows - m0), size = 8192 / parts, from = part * size, s = from / 2048;
    const JetLane at(lane);
    JetHcRow x[4];
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        const ulong m = m0 + min(at.y + 8 * r, rows - 1);
        x[r] = {streams + m * 8192, norm_w, factors[m * 4 + s]};
    }
    JetSums<32> sums;
    jet_hc_aligned_sums<32, bfloat>(
        [&](uint r, uint i, thread bfloat4 (&v)[4]) __attribute__((always_inline)) { x[r].load(i, v); },
        down + ulong(n0) * 8192, jet_hc_scales(down, shape.x, 8192) + n0 * 256, 8192, JET_TILE_N, from / 64,
        (from + size) / 64, lane, sums);
#pragma clang loop unroll(full)
    for (uint q = 0; q < 8; ++q) {
        const uint m = at.y + 8 * (q % 2) + 16 * (q / 4), n = n0 + at.x + 16 * (q / 2 % 2);
        if (m < rows) *(device float4 *)(partial + (ulong(m0 + m) * parts + part) * 256 + n) = sums.v[q];
    }
}

// 0 partial sums, 1 low out bf16 [rows][256] = silu(u / 4), 2 params, 3 the uint2 of the down pass.
// threads = (64, rows).
kernel void jet_hc_split_reduce_silu(
    device const float4 *partial [[buffer(0)]],
    device bfloat4 *low [[buffer(1)]],
    constant JetHcParams &p [[buffer(2)]],
    constant uint2 &shape [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 64 || gid.y >= p.rows) return;
    float4 u = 0.0f;
    for (uint k = 0; k < shape.y; ++k) u += partial[(ulong(gid.y) * shape.y + k) * 64 + gid.x];
    low[ulong(gid.y) * 64 + gid.x] = bfloat4(jet_silu4(u * 0.25f));
}

// 0 streams, 1 low, 2 factors, 3 norm weight, 4 aligned up [8192][256], 5 h bf16 [rows][2048], 6 params.
// threadgroups = (64, ceil(rows / 32)), 128 threads: a stream a simdgroup.
[[max_total_threads_per_threadgroup(128)]] kernel void jet_hc_up_mix_wide_q8_0(
    device const bfloat *streams [[buffer(0)]],
    device const bfloat *low [[buffer(1)]],
    device const float *factors [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const char *up [[buffer(4)]],
    device bfloat *hidden [[buffer(5)]],
    constant JetHcParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint s [[simdgroup_index_in_threadgroup]])
{
    threadgroup JetSums<32> part[4][32];
    const uint m0 = group.y * 32, d0 = group.x * JET_TILE_N, first = s * 2048 + d0;
    if (d0 >= 2048 || m0 >= p.rows) return;
    const uint rows = min(32u, p.rows - m0);
    const JetLane at(lane);
    JetSums<32> sums;
    jet_hc_aligned_sums<32, bfloat>(
        [&](uint r, uint i, thread bfloat4 (&v)[4]) __attribute__((always_inline)) {
            device const uint4 *from =
                (device const uint4 *)(low + ulong(m0 + min(at.y + 8 * r, rows - 1)) * 256 + i);
            const uint4 lo = from[0], hi = from[1];
            v[0] = as_type<bfloat4>(lo.xy);
            v[1] = as_type<bfloat4>(lo.zw);
            v[2] = as_type<bfloat4>(hi.xy);
            v[3] = as_type<bfloat4>(hi.zw);
        },
        up + ulong(first) * 256, jet_hc_scales(up, 8192, 256) + first * 8, 256, JET_TILE_N, 0, 4, lane, sums);
    // Each simdgroup weighs its own stream, then sums eight of the rows over the streams.
#pragma clang loop unroll(full)
    for (uint q = 0; q < 8; ++q) {
        const ulong m = m0 + min(at.y + 8 * (q % 2) + 16 * (q / 4), rows - 1);
        const uint c = first + at.x + 16 * (q / 2 % 2);
        const bfloat4 x = bfloat4(float4(*(device const bfloat4 *)(streams + m * 8192 + c)) * factors[m * 4 + s] *
                                  *(device const float4 *)(norm_w + c));
        part[s][lane].v[q] = float4(x) * jet_sigmoid4(sums.v[q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = at.y + 8 * s;
    if (m >= rows) return;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 2; ++j) {
        const uint q = 4 * (s / 2) + s % 2 + 2 * j;
        *(device bfloat4 *)(hidden + ulong(m0 + m) * 2048 + d0 + at.x + 16 * j) =
            bfloat4((part[0][lane].v[q] + part[1][lane].v[q] + part[2][lane].v[q] + part[3][lane].v[q]) * 0.25f);
    }
}

// ---- Many rows (more than 64) on int8 products ----
// jet_hc_norm_factors_int8 -> jet_hc_down_int8_q8_0 -> jet_hc_up_mix_int8_q8_0, a barrier after each: what the kernels
// for many rows above do, in about three quarters of the time. The inputs of both projections are rounded to int8 in
// groups of 32, each by the pass that makes them, so none is read again as floats. This is the only step that is not
// exact, about 1 % rms of h. The streams, factors and alphas are those of jet_hc_norm_factors bit for bit.
// Fusing the norm with the down projection, or 64 rows a simdgroup in the up projection, was not faster.

// jet_hc_norm_factors, which also rounds streams * norm weight. The factor of a stream is not known yet: the down pass
// applies it to the stream's sum. Buffers 0 to 7 are the same; 8 codes out char [rows][8192], 9 scales out f32
// [rows][256]. By row, as rows that share cache lines cost the writes a third of their speed.
// threadgroups = rows, 256 threads.
[[max_total_threads_per_threadgroup(256)]] kernel void jet_hc_norm_factors_int8(
    device bfloat4 *streams [[buffer(0)]],
    device const bfloat4 *branch [[buffer(1)]],
    device const float4 *alpha_prev [[buffer(2)]],
    device const float4 *norm_w [[buffer(3)]],
    device const float4 *inject [[buffer(4)]],
    device float4 *factors [[buffer(5)]],
    device float4 *alpha_out [[buffer(6)]],
    constant JetHcParams &p [[buffer(7)]],
    device uint *codes [[buffer(8)]],
    device float *scales [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float4 partial[8][5];
    constexpr uint Q = 512;  // a stream in float4
    const uint word = lane % 8;
    device bfloat4 *x = streams + ulong(row) * 4 * Q + tid;
    device const bfloat4 *b = branch + ulong(row) * Q + tid;
    const float4 a = p.has_prev ? alpha_prev[row] : 0.0f;
    float4 sums[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // the squares, and inject row j over each stream
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const float4 add = p.has_prev ? float4(b[i * 256]) : 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            const uint c = s * Q + i * 256, g = (tid + c) / 8;
            bfloat4 v = x[c];
            if (p.has_prev) x[c] = v = bfloat4(float4(v) + add * a[s]);
            const float4 f = float4(v);
            sums[0][s] += dot(f, f);
            const float4 z = f * norm_w[tid + c];
            if (!p.is_final)
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) sums[1 + j][s] += dot(inject[j * 4 * Q + tid + c], z);
            const float4 most = fabs(z);
            float largest = quad_max(max(max(most.x, most.y), max(most.z, most.w)));
            largest = max(largest, simd_shuffle_xor(largest, ushort(4)));
            const float2 k = jet_int8_scale(largest);
            codes[ulong(row) * 2048 + tid + c] = as_type<uint>(char4(jet_int8_round(z, k.y)));
            if (word == 0) scales[ulong(row) * 256 + g] = k.x;
        }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 5; ++i) {
        const float4 v = simd_sum(sums[i]);
        if (lane == 0) partial[sg][i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 5; ++i) {
        sums[i] = 0.0f;
        for (uint k = 0; k < nsg; ++k) sums[i] += partial[k][i];
    }
    const float4 r = rsqrt(sums[0] / 2048.0f + p.eps);
    factors[row] = r;
    if (!p.is_final)
        alpha_out[row] = 2.0f * jet_sigmoid4(float4(dot(sums[1], r), dot(sums[2], r), dot(sums[3], r), dot(sums[4], r)) * 0.25f);
}

// A lane's rows y + 8 r of 32 rows of those codes, as JetTileRows.
struct JetHcRows {
    device const uint2 *code[4];
    device const float *scale[4];
    JetHcRows(device const uint2 *codes, device const float *scales, uint m0, uint rows, uint lane) {
        const JetLane at(lane);
#pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            const ulong m = m0 + min(at.y + 8 * r, rows - 1);
            code[r] = codes + m * 1024 + at.x / 4;
            scale[r] = scales + m * 256;
        }
    }
    uint4 codes(uint g, uint f, bool) const {
        const uint2 a = code[2 * f][4 * g], b = code[2 * f + 1][4 * g];
        return uint4(a.x, b.x, a.y, b.y);
    }
    float4 scales(uint g) const { return float4(scale[0][g], scale[1][g], scale[2][g], scale[3][g]); }
};

// 32 rows of codes by 32 rows of aligned weights with k inputs, over the groups [from, to) of 32 inputs.
template <class Rows>
inline void jet_hc_int8_sums(Rows x, device const char *codes, device const half *scales, uint k, uint from,
                             uint to, uint lane, thread JetSums<32> &out)
{
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, int(JET_TILE_N), 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto c0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
    const JetLane at(lane);
    device const uint2 *w = (device const uint2 *)(codes + at.y * k) + at.x / 4;
    // Column 16 h + x + i of the sums is row 16 h + x + i of the weights.
    device const half *d = scales + at.x * (k / 32);
#pragma clang loop unroll(full)
    for (uint q = 0; q < 8; ++q) out.v[q] = 0.0f;
    const uint wide = k / 8, groups = k / 32;
    uint4 n0 = x.codes(from, 0, false), n1 = x.codes(from, 1, false);
    for (uint g = from; g < to; ++g) {
        const uint4 x0 = n0, x1 = n1;
        const uint gn = min(g + 1, to - 1);
        n0 = x.codes(gn, 0, false); n1 = x.codes(gn, 1, false);
        const uint2 w0 = w[4 * g], w1 = w[4 * g + 8 * wide], w2 = w[4 * g + 16 * wide], w3 = w[4 * g + 24 * wide];
        const float4 sx = x.scales(g);
        device const half *e = d + g;
        const float4 ka = float4(e[0], e[groups], e[2 * groups], e[3 * groups]);
        e += 16 * groups;
        const float4 kb = float4(e[0], e[groups], e[2 * groups], e[3 * groups]);
        jet_put16(b, 0, uint4(w0.x, w1.x, w2.x, w3.x));
        jet_put16(b, 16, uint4(w0.y, w1.y, w2.y, w3.y));
        jet_put16(a, 0, x0);
        op.run(a, b, c0);
        jet_put16(a, 0, x1);
        op.run(a, b, c1);
#pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q)
            out.v[q] = fma((q / 2 ? kb : ka) * sx[q % 2], float4(c0[4 * q], c0[4 * q + 1], c0[4 * q + 2], c0[4 * q + 3]), out.v[q]);
#pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q)
            out.v[4 + q] = fma((q / 2 ? kb : ka) * sx[2 + q % 2], float4(c1[4 * q], c1[4 * q + 1], c1[4 * q + 2], c1[4 * q + 3]), out.v[4 + q]);
    }
}

// The down projection, and silu(u / 4) rounded to int8 for the up projection.
// 0 codes and 1 scales of jet_hc_norm_factors_int8, 2 factors f32 [rows][4], 3 aligned down rows [260][8192],
// 4 low codes out jet_int8_code_bytes(rows, 256) and 5 low scales out jet_int8_scale_bytes(rows, 256), by tiles,
// 6 params. threadgroups = (8, ceil(rows / 32)); 128 threads, a simdgroup a stream, or 256 for
// jet_hc_down_int8_split_q8_0, which halves the streams and is the
// faster one up to 256 rows. Both give the same up to rounding.
template <uint Splits>
[[max_total_threads_per_threadgroup(128 * Splits)]] kernel void jet_hc_down_int8_t(
    device const uint2 *codes [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const float4 *factors [[buffer(2)]],
    device const char *down [[buffer(3)]],
    device uint4 *low [[buffer(4)]],
    device float4 *low_scales [[buffer(5)]],
    constant JetHcParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup JetSums<32> part[4 * Splits][32];
    const uint n0 = group.x * JET_TILE_N, m0 = group.y * 32, s = sg / Splits, size = 64 / Splits;
    if (n0 >= 256 || m0 >= p.rows) return;
    const JetLane at(lane);
    JetSums<32> sums;
    jet_hc_int8_sums(JetHcRows(codes, scales, m0, min(32u, p.rows - m0), lane), down + ulong(n0) * 8192,
                     jet_hc_scales(down, 260, 8192) + n0 * 256, 8192, sg * size, (sg + 1) * size, lane, sums);
#pragma clang loop unroll(full)
    for (uint q = 0; q < 8; ++q) {
        const uint m = m0 + at.y + 8 * (q % 2) + 16 * (q / 4);
        part[sg][lane].v[q] = m < p.rows ? sums.v[q] * factors[m][s] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    jet_int8_store<32>(low + ulong(group.y) * 8 * 64, low_scales + ulong(group.y) * 8 * 16, 8, group.x, lane,
                       [&](uint q) __attribute__((always_inline)) {
        float4 u = part[0][lane].v[q];
#pragma clang loop unroll(full)
        for (uint k = 1; k < 4 * Splits; ++k) u += part[k][lane].v[q];
        return jet_silu4(u * 0.25f);
    });
}
template [[host_name("jet_hc_down_int8_q8_0")]] kernel decltype(jet_hc_down_int8_t<1>) jet_hc_down_int8_t<1>;
template [[host_name("jet_hc_down_int8_split_q8_0")]] kernel decltype(jet_hc_down_int8_t<2>) jet_hc_down_int8_t<2>;

// jet_hc_up_mix_wide_q8_0 on int8 products. 0 streams, 1 low codes, 2 factors, 3 norm weight, 4 aligned up [8192][256],
// 5 h bf16 [rows][2048], 6 params, 7 low scales. threadgroups = (64, ceil(rows / 32)), 128 threads.
[[max_total_threads_per_threadgroup(128)]] kernel void jet_hc_up_mix_int8_q8_0(
    device const bfloat *streams [[buffer(0)]],
    device const uint4 *low [[buffer(1)]],
    device const float *factors [[buffer(2)]],
    device const float *norm_w [[buffer(3)]],
    device const char *up [[buffer(4)]],
    device bfloat *hidden [[buffer(5)]],
    constant JetHcParams &p [[buffer(6)]],
    device const float4 *low_scales [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint s [[simdgroup_index_in_threadgroup]])
{
    threadgroup JetSums<32> part[4][32];
    const uint m0 = group.y * 32, d0 = group.x * JET_TILE_N, first = s * 2048 + d0;
    if (d0 >= 2048 || m0 >= p.rows) return;
    const uint rows = min(32u, p.rows - m0);
    const JetLane at(lane);
    JetSums<32> sums;
    jet_hc_int8_sums(JetTileRows(low, low_scales, group.y, 8, lane), up + ulong(first) * 256,
                     jet_hc_scales(up, 8192, 256) + first * 8, 256, 0, 8, lane, sums);
#pragma clang loop unroll(full)
    for (uint q = 0; q < 8; ++q) {
        const ulong m = m0 + min(at.y + 8 * (q % 2) + 16 * (q / 4), rows - 1);
        const uint c = first + at.x + 16 * (q / 2 % 2);
        const float4 x = float4(*(device const bfloat4 *)(streams + m * 8192 + c)) * factors[m * 4 + s] *
                         *(device const float4 *)(norm_w + c);
        part[s][lane].v[q] = x * jet_sigmoid4(sums.v[q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = at.y + 8 * s;
    if (m >= rows) return;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 2; ++j) {
        const uint q = 4 * (s / 2) + s % 2 + 2 * j;
        *(device bfloat4 *)(hidden + ulong(m0 + m) * 2048 + d0 + at.x + 16 * j) =
            bfloat4((part[0][lane].v[q] + part[1][lane].v[q] + part[2][lane].v[q] + part[3][lane].v[q]) * 0.25f);
    }
}
