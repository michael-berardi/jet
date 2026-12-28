// Linear layers of few rows or few outputs. y[M, N] = x[M, K] . w[N, K]^T with w a raw GGUF tensor.
//
// Buffers: 0 JetLinearParams, 1 x (bf16, or f32 with JET_LINEAR_IN_F32), 2 w, 3 y (f32, or bf16 with
// JET_LINEAR_OUT_BF16), 4 bias f32[N] (read only with JET_LINEAR_BIAS; bind any buffer otherwise).
// Strides are in elements and multiples of 4; K is a multiple of 32 and of the format's block.
//
// jet_gemv_<fmt>     M <= 4  threadgroups (ceil(N / 32)), 128 threads each; weights and sums in fp32
// jet_gemm_mpp_<fmt> any M   threadgroups (ceil(N / 32), ceil(M / 16)), 128 to 512 threads each; weights in fp16
//
// A threadgroup's simdgroups take equal shares of K, so that even a narrow layer fills the GPU. A row's result from
// jet_gemm_mpp depends neither on M nor on the row's place, but its last bits do on the threads: choose them by N and K
// alone. Layers with M N >= 2^19 run faster through jet_prefill_mpp (linear_prefill.metal).
//
// Threads of a threadgroup that are fastest up to 16 rows, for jet_gemm_mpp and jet_tgemm alike:
//   N <= 512                                  512, by jet_gemm_narrow_<fmt> (bf16, q8_0) or jet_tgemm_narrow_<fmt>
//                                             (q8_0, q4_0); 256 for the other formats
//   N <= 1024, or N <= 2048 with K >= 4096    256
//   others                                    128
// The narrow kernels are the same code with 30 KB of threadgroup memory in place of 14: wide layers lose up to 45 % by
// them, as a core then holds few threadgroups. 14 KB suits wide layers better than the 6 that 128 threads need.
#include <metal_stdlib>
#include "quant_gguf.h"
using namespace metal;

template <class F, class In>
inline void jet_gemv_body(constant JetLinearParams &p, device const In *x, device const uchar *w, device void *y,
                          device const float *bias, uint first, uint lane) {
  const uint team = jet_team(p.K);
  const ulong stride = p.in_stride;
  // The simdgroup's eight columns, two at a time for each team.
  jet_runs(min(p.M, 4u), [&](uint m0, auto run) {
    constexpr uint R = decltype(run)::value;
    const auto row_at = [=](uint m) { return x + (m0 + m) * stride; };
    const auto columns = [&](uint n, auto count) {
      constexpr uint C = decltype(count)::value;
      float sums[C][R];
      jet_dots<F, C, R, In>(row_at, w + ulong(n) * F::row_bytes(p.K), p.K, lane, team, sums);
      if (lane % team != 0) return;
      for (uint i = 0; i < C * R; ++i)
        jet_store(y, ulong(m0 + i % R) * p.row_stride + n + i / R, sums[i / R][i % R], bias, n + i / R, p.flags);
    };
    for (uint n = first + lane / team * 2; n < min(first + 8, p.N); n += 32 / team * 2)
      if (n + 1 < p.N) columns(n, integral_constant<uint, 2>());
      else columns(n, integral_constant<uint, 1>());
  });
}

template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_gemv(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint first = (group * 4 + sg) * 8;
  if (p.flags & JET_LINEAR_IN_F32) jet_gemv_body<F>(p, (device const float *)x, w, y, bias, first, lane);
  else jet_gemv_body<F>(p, (device const bfloat *)x, w, y, bias, first, lane);
}

template <class F, class In>
inline void jet_gemm_body(constant JetLinearParams &p, device const In *x, device const uchar *w, device void *y,
                          device const float *bias, threadgroup JetSums<16> *part, uint2 group, uint sg, uint sgs,
                          uint lane) {
  const uint n0 = group.x * JET_TILE_N, m0 = group.y * 16;
  if (n0 >= p.N || m0 >= p.M) return;
  const uint cols = min(JET_TILE_N, p.N - n0), rows = min(16u, p.M - m0), rb = F::row_bytes(p.K);
  const ulong stride = p.in_stride;
  device const In *first = x + m0 * stride;
  JetSums<16> sums;
  jet_tile_sums<F, 16, In>([=](uint m) { return first + m * stride; }, rows, w + ulong(n0) * rb, rb, cols,
                           jet_span(p.K / 32, sg, sgs), lane, sums);
  if (sg != 0) part[(sg - 1) * 32 + lane] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  jet_each<16>(rows, cols, lane, [&](uint q) {
    float4 v = sums.v[q];
    for (uint s = 1; s < sgs; ++s) v += part[(s - 1) * 32 + lane].v[q];
    return v;
  }, [&](uint m, uint n, float v) {
    jet_store(y, ulong(m0 + m) * p.row_stride + n0 + n, v, bias, n0 + n, p.flags);
  });
}

template <class F, uint Most>
[[kernel, max_total_threads_per_threadgroup(Most * 32)]] void jet_gemm_mpp(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetSums<16> part[(Most - 1) * 32];
  if (p.flags & JET_LINEAR_IN_F32) jet_gemm_body<F>(p, (device const float *)x, w, y, bias, part, group, sg, sgs, lane);
  else jet_gemm_body<F>(p, (device const bfloat *)x, w, y, bias, part, group, sg, sgs, lane);
}

#define JET_INSTANTIATE(F, f)                                                                        \
  template [[host_name("jet_gemv_" #f)]] [[kernel]] decltype(jet_gemv<F>) jet_gemv<F>;               \
  template [[host_name("jet_gemm_mpp_" #f)]] [[kernel]] decltype(jet_gemm_mpp<F, 8>) jet_gemm_mpp<F, 8>;
JET_FORMATS(JET_INSTANTIATE)
#define JET_INSTANTIATE_NARROW(F, f) \
  template [[host_name("jet_gemm_narrow_" #f)]] [[kernel]] decltype(jet_gemm_mpp<F, 16>) jet_gemm_mpp<F, 16>;
JET_INSTANTIATE_NARROW(JetBF16, bf16) JET_INSTANTIATE_NARROW(JetQ8_0, q8_0)

// ---- Packed weights (jet_repack_<fmt>, quant_gguf.h) ----
//
// The same y = x w^T, parameters and buffers with a packed w (K a multiple of 256):
// Use tgemv for M <= 2 and tgemm above; only tgemm's rows do not depend on M.
// jet_tgemv_<fmt>  M <= 4   threadgroups (ceil(N / 32)), 128 threads each; weights in fp16, sums in fp32
// jet_tgemm_<fmt>  any M    threadgroups (ceil(N / 32), ceil(M / 16)), 128 to 512 threads each (see the top)

// Rows m0 .. m0 + R - 1 of the simdgroup's 32 columns. A lane sums its eight inputs of four columns.
template <class P, uint R, class In>
inline void jet_tgemv_rows(constant JetLinearParams &p, device const In *x, device const uchar *w, device void *y,
                           device const float *bias, uint n0, uint m0, uint2 span, threadgroup float4 *part, uint sg,
                           uint sgs, uint lane) {
  const uint row = lane / 4, l = lane % 4;
  device const vec<In, 4> *from[R];
#pragma unroll
  for (uint m = 0; m < R; ++m) from[m] = (device const vec<In, 4> *)(x + ulong(m0 + m) * p.in_stride) + 2 * l;
  float4 sums[R];
#pragma unroll
  for (uint m = 0; m < R; ++m) sums[m] = 0.0f;
  for (uint t = span.x; t < span.y; t += 2) {
    const uint s = t / 8;
    device const uchar *rec = w + ulong(s) * P::RECORD;
    const typename P::Meta meta = P::open(rec, row, l);
#pragma unroll
    for (uint g = t % 8; g < t % 8 + 2; ++g) {
      half4 lo[4], hi[4];
      P::load(rec, meta, g, row, l, lo, hi);
#pragma unroll
      for (uint m = 0; m < R; ++m) {
        const float4 u = float4(from[m][64 * s + 8 * g]), v = float4(from[m][64 * s + 8 * g + 1]);
        JET_EACH_J sums[m][j] += dot(float4(lo[j]), u) + dot(float4(hi[j]), v);
      }
    }
  }
  if (sg != 0)
    for (uint m = 0; m < R; ++m) part[((sg - 1) * 32 + lane) * 4 + m] = sums[m];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint m = 0; m < R && sg == 0; ++m) {
    float4 v = sums[m];
    for (uint o = 1; o < sgs; ++o) v += part[((o - 1) * 32 + lane) * 4 + m];
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    if (l != 0) continue;
    JET_EACH_J {
      const uint n = n0 + row + 8 * j;
      if (n < p.N) jet_store(y, ulong(m0 + m) * p.row_stride + n, v[j], bias, n, p.flags);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // the next rows reuse part
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tgemv(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[3 * 32 * 4];
  const uint n0 = group * JET_TILE_N;
  const uint2 span = jet_span(p.K / 64, sg, sgs) * 2;
  if (n0 >= p.N) return;
  w += ulong(n0 / 32) * (p.K / 256) * P::RECORD;
  jet_runs(min(p.M, 4u), [&](uint m0, auto run) {
    constexpr uint R = decltype(run)::value;
    if (p.flags & JET_LINEAR_IN_F32)
      jet_tgemv_rows<P, R>(p, (device const float *)x, w, y, bias, n0, m0, span, part, sg, sgs, lane);
    else jet_tgemv_rows<P, R>(p, (device const bfloat *)x, w, y, bias, n0, m0, span, part, sg, sgs, lane);
  });
}

template <class P, class In>
inline void jet_tgemm_body(constant JetLinearParams &p, device const In *x, device const uchar *w, device void *y,
                           device const float *bias, threadgroup JetSums<16> *part, uint2 group, uint sg, uint sgs,
                           uint lane) {
  const uint n0 = group.x * JET_TILE_N, m0 = group.y * 16;
  if (n0 >= p.N || m0 >= p.M) return;
  const uint cols = min(JET_TILE_N, p.N - n0), rows = min(16u, p.M - m0);
  const ulong stride = p.in_stride;
  device const In *first = x + m0 * stride;
  JetSums<16> sums;
  jet_packed_sums<P, 16, In>([=](uint m) { return first + m * stride; }, rows,
                             w + ulong(group.x) * (p.K / 256) * P::RECORD, jet_span(p.K / 64, sg, sgs) * 2, lane, sums);
  if (sg != 0) part[(sg - 1) * 32 + lane] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  jet_each<16>(rows, cols, lane, [&](uint q) {
    float4 v = sums.v[q];
    for (uint s = 1; s < sgs; ++s) v += part[(s - 1) * 32 + lane].v[q];
    return v;
  }, [&](uint m, uint n, float v) {
    jet_store(y, ulong(m0 + m) * p.row_stride + n0 + n, v, bias, n0 + n, p.flags);
  });
}
template <class P, uint Most>
[[kernel, max_total_threads_per_threadgroup(Most * 32)]] void jet_tgemm(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetSums<16> part[(Most - 1) * 32];
  if (p.flags & JET_LINEAR_IN_F32)
    jet_tgemm_body<P>(p, (device const float *)x, w, y, bias, part, group, sg, sgs, lane);
  else jet_tgemm_body<P>(p, (device const bfloat *)x, w, y, bias, part, group, sg, sgs, lane);
}
#define JET_INSTANTIATE_PACKED(P, f)                                                        \
  template [[host_name("jet_tgemv_" #f)]] [[kernel]] decltype(jet_tgemv<P>) jet_tgemv<P>;   \
  template [[host_name("jet_tgemm_" #f)]] [[kernel]] decltype(jet_tgemm<P, 8>) jet_tgemm<P, 8>;
JET_PACKED_FORMATS(JET_INSTANTIATE_PACKED)
#define JET_INSTANTIATE_PACKED_NARROW(P, f) \
  template [[host_name("jet_tgemm_narrow_" #f)]] [[kernel]] decltype(jet_tgemm<P, 16>) jet_tgemm<P, 16>;
JET_INSTANTIATE_PACKED_NARROW(JetPQ8_0, q8_0) JET_INSTANTIATE_PACKED_NARROW(JetPQ4_0, q4_0)

// ---- The draft head and its candidates in one pass ----
//
// The K (up to 16) largest of y = x w^T over a draft vocabulary, by shards of 384 tokens: what jet_tgemm_q6_k and
// jet_sample_shard_topk_narrow leave, without the logits in between. The vocabulary is the rows [0, 95744) of w and
// [248000, 248320), whose candidates carry those ids; equal logits go in ascending order of their ids.
// 0 JetLinearParams (M rows, K inputs, in_stride, JET_LINEAR_IN_F32; the rest is unused), 1 x, 2 packed w from row 0 on,
// 3 packed w from row 248000 on, 4 candidates out {logit, id} [M][shards][64], of which the first top_k + 1 are written,
// the last with the id 0xffffffff, 5 uint2 {shards of the output (251 or more; those past 251 are empty), top_k}.
// threadgroups = (shards, ceil(M / 16)), 384 threads. A simdgroup takes one of the 12 tiles over all of K, so a row's
// logits depend neither on M nor on its place. Past 16 rows the two passes are faster, as they read w once for 32.
struct JetHeadCandidate { float logit; uint id; };
constant constexpr uint kjet_head_rows = 95744, kjet_head_tail = 248000, kjet_head_all = 96064, kjet_head_tiles = 12;
template <class P, class In>
inline void jet_tgemm_topk_body(constant JetLinearParams &p, device const In *x, device const uchar *head,
                                device const uchar *tail, device JetHeadCandidate *out, uint2 shape,
                                threadgroup float (&logits)[16][32 * kjet_head_tiles], uint2 group, uint sg, uint sgs,
                                uint lane) {
  const uint m0 = group.y * 16, n0 = group.x * 32 * kjet_head_tiles, k = min(shape.y, 16u);
  if (m0 >= p.M || group.x >= shape.x) return;
  const uint rows = min(16u, p.M - m0), cols = n0 < kjet_head_all ? min(32 * kjet_head_tiles, kjet_head_all - n0) : 0;
  const ulong stride = p.in_stride, record = ulong(p.K / 256) * P::RECORD;
  device const In *first = x + m0 * stride;
  for (uint t = sg; t * 32 < cols; t += sgs) {
    const uint n = n0 + t * 32;
    device const uchar *w = n < kjet_head_rows ? head + n / 32 * record : tail + (n - kjet_head_rows) / 32 * record;
    JetSums<16> sums;
    jet_packed_sums<P, 16, In>([=](uint m) { return first + m * stride; }, rows, w, uint2(0, p.K / 32), lane, sums);
    const JetLane at(lane);
#pragma unroll
    for (uint q = 0; q < 4; ++q)
      *(threadgroup float4 *)(logits[at.y + 8 * (q % 2)] + t * 32 + at.x + 16 * (q / 2)) = sums.v[q];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A simdgroup a row: a lane sorts its run of 12, then the lanes give up their best in turn.
  for (uint m = sg; m < rows; m += sgs) {
    device JetHeadCandidate *to = out + (ulong(m0 + m) * shape.x + group.x) * 64;
    float own[13];
    uint ids[13], count = 0;
    for (uint n = lane * 12; n < min(lane * 12 + 12, cols); ++n) {
      const float v = logits[m][n];
      uint i = count++;
      for (; i > 0 && own[i - 1] < v; --i) { own[i] = own[i - 1]; ids[i] = ids[i - 1]; }
      own[i] = v;
      ids[i] = n;
    }
    own[count] = -INFINITY;
    uint next = 0, found = min(k, cols);
    for (uint i = 0; i < found; ++i) {
      const float mine = own[next], best = simd_max(mine);
      if (simd_min(mine == best && next < count ? lane : 32u) != lane) continue;
      const uint id = n0 + ids[next++];
      to[i] = {mine, id < kjet_head_rows ? id : id + (kjet_head_tail - kjet_head_rows)};
    }
    if (lane == 0) to[found] = {-FLT_MAX, 0xffffffffu};
  }
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(384)]] void jet_tgemm_topk_narrow(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]],
    device const uchar *head [[buffer(2)]], device const uchar *tail [[buffer(3)]],
    device JetHeadCandidate *out [[buffer(4)]], constant uint2 &shape [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float logits[16][32 * kjet_head_tiles];
  if (p.flags & JET_LINEAR_IN_F32)
    jet_tgemm_topk_body<P>(p, (device const float *)x, head, tail, out, shape, logits, group, sg, sgs, lane);
  else jet_tgemm_topk_body<P>(p, (device const bfloat *)x, head, tail, out, shape, logits, group, sg, sgs, lane);
}
template [[host_name("jet_tgemm_q6_k_topk_narrow")]] [[kernel]] decltype(jet_tgemm_topk_narrow<JetPQ6_K>) jet_tgemm_topk_narrow<JetPQ6_K>;


// ---- Fused full-vocab target LM head + per-tile argmax (eliminates s.logits DRAM traffic) ----
// 0 JetLinearParams (M rows, N vocab, K hidden, in_stride), 1 x bf16[M, K], 2 packed w (Q6_K),
// 3 partials JetHeadCandidate[M][grid.x]. threadgroups = (ceil(N / 32), ceil(M / 16)), 64 threads (2 simdgroups).
// Uses the exact K/4 split of jet_tgemm_q6_k for bit-identical logits and maximum M5 occupancy, then reduces each
// 32-column tile in registers via JetLane quad-shuffles (lowest token id wins ties).
template <class P>
[[kernel, max_total_threads_per_threadgroup(64)]] void jet_tgemm_argmax_partial(
    constant JetLinearParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    device JetHeadCandidate *partials [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup JetSums<16> part[32];
  const uint n0 = group.x * JET_TILE_N, m0 = group.y * 16u;
  if (n0 >= p.N || m0 >= p.M) return;
  const uint cols = min(JET_TILE_N, p.N - n0), rows = min(16u, p.M - m0);
  const ulong stride = p.in_stride;
  device const bfloat *first = x + m0 * stride;
  JetSums<16> sums;
  jet_packed_sums<P, 16, bfloat>([=](uint m) { return first + m * stride; }, rows,
                                 w + ulong(group.x) * (p.K / 256u) * P::RECORD,
                                 jet_span(p.K / 64u, sg, sgs) * 2u, lane, sums);
  if (sg != 0) part[lane] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const JetLane at(lane);
#pragma unroll
  for (uint hi = 0; hi < 2; ++hi) {
    const uint m = at.y + 8u * hi;
    if (m >= rows) continue;
    float bv = -FLT_MAX;
    uint bi = 0xffffffffu;
#pragma unroll
    for (uint half_c = 0; half_c < 2; ++half_c) {
      const uint q = 2u * half_c + hi;
      const float4 v = sgs > 1u ? (sums.v[q] + part[lane].v[q]) : sums.v[q];
      const uint c0 = at.x + 16u * half_c;
      const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        const uint c = c0 + j;
        if (c < cols) {
          const float fv = vals[j];
          const uint id = n0 + c;
          if (fv > bv || (fv == bv && id < bi)) { bv = fv; bi = id; }
        }
      }
    }
    const float v1 = simd_shuffle_xor(bv, 1);
    const uint i1 = simd_shuffle_xor(bi, 1);
    if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
    const float v8 = simd_shuffle_xor(bv, 8);
    const uint i8 = simd_shuffle_xor(bi, 8);
    if (v8 > bv || (v8 == bv && i8 < bi)) { bv = v8; bi = i8; }
    if ((lane & 9u) == 0u) {
      partials[ulong(m0 + m) * grid.x + group.x] = {bv, bi};
    }
  }
}
template [[host_name("jet_tgemm_q6_k_argmax_partial")]] [[kernel]] decltype(jet_tgemm_argmax_partial<JetPQ6_K>) jet_tgemm_argmax_partial<JetPQ6_K>;

// Native R=32 fused full-vocab target LM head + per-tile argmax (reads 417 MB output.weight ONCE for M=17..32!).
template <class P>
[[kernel, max_total_threads_per_threadgroup(64)]] void jet_tgemm_argmax_partial_batch(
    constant JetLinearParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    device JetHeadCandidate *partials [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
  threadgroup JetSums<32> part[32];
  const uint n0 = group.x * JET_TILE_N, m0 = group.y * 32u;
  if (n0 >= p.N || m0 >= p.M) return;
  const uint cols = min(JET_TILE_N, p.N - n0), rows = min(32u, p.M - m0);
  const ulong stride = p.in_stride;
  device const bfloat *first = x + m0 * stride;
  JetSums<32> sums;
  jet_packed_sums<P, 32, bfloat>([=](uint m) { return first + m * stride; }, rows,
                                 w + ulong(group.x) * (p.K / 256u) * P::RECORD,
                                 jet_span(p.K / 64u, sg, sgs) * 2u, lane, sums);
  if (sg != 0) part[lane] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const JetLane at(lane);
#pragma unroll
  for (uint blk = 0; blk < 2; ++blk) {
#pragma unroll
    for (uint hi = 0; hi < 2; ++hi) {
      const uint m = at.y + 8u * hi + 16u * blk;
      if (m >= rows) continue;
      float bv = -FLT_MAX;
      uint bi = 0xffffffffu;
#pragma unroll
      for (uint half_c = 0; half_c < 2; ++half_c) {
        const uint q = 4u * blk + 2u * half_c + hi;
        const float4 v = sgs > 1u ? (sums.v[q] + part[lane].v[q]) : sums.v[q];
        const uint c0 = at.x + 16u * half_c;
        const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
          const uint c = c0 + j;
          if (c < cols) {
            const float fv = vals[j];
            const uint id = n0 + c;
            if (fv > bv || (fv == bv && id < bi)) { bv = fv; bi = id; }
          }
        }
      }
      const float v1 = simd_shuffle_xor(bv, 1);
      const uint i1 = simd_shuffle_xor(bi, 1);
      if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      const float v8 = simd_shuffle_xor(bv, 8);
      const uint i8 = simd_shuffle_xor(bi, 8);
      if (v8 > bv || (v8 == bv && i8 < bi)) { bv = v8; bi = i8; }
      if ((lane & 9u) == 0u) {
        partials[ulong(m0 + m) * grid.x + group.x] = {bv, bi};
      }
    }
  }
}
template [[host_name("jet_tgemm_q6_k_argmax_partial_batch")]] [[kernel]] decltype(jet_tgemm_argmax_partial_batch<JetPQ6_K>) jet_tgemm_argmax_partial_batch<JetPQ6_K>;
