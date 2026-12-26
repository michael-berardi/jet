// Prefill linear layers, many rows by many outputs (M N >= 2^19). Same math and buffers as linear_decode.metal.
//
// jet_prefill_mpp_<fmt>  threadgroups (ceil(N / 128), ceil(M / 32)), 128 threads each
// jet_tprefill_<fmt>      the same grid, w packed by jet_repack_<fmt> (K a multiple of 256)
// jet_tprefill_int8_<fmt> packed w and x from jet_quant_act_int8, for M > 64: threadgroups (ceil(N / 32),
//                        ceil(M / 128)), 128 threads. Buffer 1 is the codes and 5 the scales. About 1.6 times as fast
//                        at 512 rows, with an error of about 0.5 % rms from rounding x. For q8_0, q5_k, q4_k, q4_0,
//                        iq4_xs, iq3_s, iq3_xxs and iq2_xxs.
//
// Each simdgroup multiplies 32 rows by its own 32 outputs over all of K; nothing is shared but the cached x. The four of
// jet_tprefill_int8 take 128 rows by the same 32 outputs and decode the weights together.
#include <metal_stdlib>
#include "quant_gguf.h"
using namespace metal;

template <class F, class In>
inline void jet_prefill_body(constant JetLinearParams &p, device const In *x, device const uchar *w, device void *y,
                             device const float *bias, uint n0, uint m0, uint lane) {
  if (n0 >= p.N || m0 >= p.M) return;
  const uint cols = min(JET_TILE_N, p.N - n0), rows = min(32u, p.M - m0), rb = F::row_bytes(p.K);
  const ulong stride = p.in_stride;
  device const In *first = x + m0 * stride;
  JetSums<32> sums;
  jet_tile_sums<F, 32, In>([=](uint m) { return first + m * stride; }, rows, w + ulong(n0) * rb, rb, cols,
                           uint2(0, p.K / 32), lane, sums);
  jet_each<32>(rows, cols, lane, [&](uint q) { return sums.v[q]; }, [&](uint m, uint n, float v) {
    jet_store(y, ulong(m0 + m) * p.row_stride + n0 + n, v, bias, n0 + n, p.flags);
  });
}

template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_prefill_mpp(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = group.x * JET_TILE_THREADS + sg * JET_TILE_N, m0 = group.y * 32;
  if (p.flags & JET_LINEAR_IN_F32) jet_prefill_body<F>(p, (device const float *)x, w, y, bias, n0, m0, lane);
  else jet_prefill_body<F>(p, (device const bfloat *)x, w, y, bias, n0, m0, lane);
}

#define JET_INSTANTIATE(F, f) \
  template [[host_name("jet_prefill_mpp_" #f)]] [[kernel]] decltype(jet_prefill_mpp<F>) jet_prefill_mpp<F>;
JET_FORMATS(JET_INSTANTIATE)
// Rounds x to int8 for the *_int8 kernels, in tiles or with JET_LINEAR_BY_ROW by row (quant_gguf.h).
// Threadgroups (ceil(K / 128), ceil(M / 32)), 128 threads: a simdgroup takes 32 inputs of 32 rows.
// Buffers: 0 JetLinearParams, 1 x, 2 codes jet_int8_code_bytes(M, K), 3 scales jet_int8_scale_bytes(M, K).
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_quant_act_int8(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device uint4 *codes [[buffer(2)]],
    device float4 *scales [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint G = p.K / 32, g = group.x * 4 + sg, l = lane % 4, y = lane / 4;  // a quad holds four rows
  if (g >= G || group.y * 32 >= p.M) return;
  uint4 lo = 0, hi = 0;  // the codes of rows y + 8 r, inputs 8 l .. + 3 and 8 l + 4 .. + 7
  float4 scale = 0.0f, term = 0.0f;
#pragma unroll
  for (uint r = 0; r < 4; ++r) {
    const uint m = group.y * 32 + y + 8 * r;
    if (m >= p.M) continue;
    const ulong from = ulong(m) * p.in_stride + 32 * g + 8 * l;
    float4 a, b;
    if (p.flags & JET_LINEAR_IN_F32) {
      device const float4 *v = (device const float4 *)((device const float *)x + from);
      a = v[0]; b = v[1];
    } else {
      const uint4 v = *(device const uint4 *)((device const bfloat *)x + from);
      a = float4(as_type<bfloat4>(v.xy)); b = float4(as_type<bfloat4>(v.zw));
    }
    const float4 most = max(fabs(a), fabs(b));
    const float2 k = jet_int8_scale(quad_max(max(max(most.x, most.y), max(most.z, most.w))));
    const int4 c = jet_int8_round(a, k.y), d = jet_int8_round(b, k.y), sum = c + d;
    lo[r] = as_type<uint>(char4(c));
    hi[r] = as_type<uint>(char4(d));
    scale[r] = k.x;
    term[r] = k.x * float(quad_sum(sum.x + sum.y + sum.z + sum.w));
    if (p.flags & JET_LINEAR_BY_ROW) {
      ((device uint2 *)codes)[ulong(m) * G * 4 + 4 * g + l] = uint2(lo[r], hi[r]);
      if (l == 0) ((device float2 *)scales)[ulong(m) * G + g] = float2(scale[r], term[r]);
    }
  }
  if (p.flags & JET_LINEAR_BY_ROW) return;
  const ulong at = ulong(group.y) * G + g;
  device uint4 *to = codes + at * 64 + jet_lane_of(y, l);
  to[0] = uint4(lo.xy, hi.xy);
  to[32] = uint4(lo.zw, hi.zw);
  if (l != 0) return;
  scales += (ulong(group.y) * 2 * G + g) * 8 + y;
  scales[0] = scale;
  scales[8 * G] = term;
}

template <class P, class In>
inline void jet_tprefill_body(constant JetLinearParams &p, device const In *x, device const uchar *w, device void *y,
                              device const float *bias, uint n0, uint m0, uint lane) {
  if (n0 >= p.N || m0 >= p.M) return;
  const uint cols = min(JET_TILE_N, p.N - n0), rows = min(32u, p.M - m0);
  const ulong stride = p.in_stride;
  device const In *first = x + m0 * stride;
  JetSums<32> sums;
  jet_packed_sums<P, 32, In>([=](uint m) { return first + m * stride; }, rows,
                             w + ulong(n0 / 32) * (p.K / 256) * P::RECORD, uint2(0, p.K / 32), lane, sums);
  jet_each<32>(rows, cols, lane, [&](uint q) { return sums.v[q]; }, [&](uint m, uint n, float v) {
    jet_store(y, ulong(m0 + m) * p.row_stride + n0 + n, v, bias, n0 + n, p.flags);
  });
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tprefill(
    constant JetLinearParams &p [[buffer(0)]], device const void *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = group.x * JET_TILE_THREADS + sg * JET_TILE_N, m0 = group.y * 32;
  if (p.flags & JET_LINEAR_IN_F32) jet_tprefill_body<P>(p, (device const float *)x, w, y, bias, n0, m0, lane);
  else jet_tprefill_body<P>(p, (device const bfloat *)x, w, y, bias, n0, m0, lane);
}

template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tprefill_int8(
    constant JetLinearParams &p [[buffer(0)]], device const uint4 *codes [[buffer(1)]],
    device const uchar *w [[buffer(2)]], device void *y [[buffer(3)]], device const float *bias [[buffer(4)]],
    device const float4 *scales [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetInt8Stage<P> stages[2];
  const uint n0 = group.x * JET_TILE_N, tiles = (p.M + 31) / 32, first = group.y * sgs, tile = first + sg;
  if (n0 >= p.N || first >= tiles) return;
  const bool live = tile < tiles;
  JetSums<32> sums;
  jet_int8_stage_sums<P>(JetTileRows(codes, scales, live ? tile : 0, p.K / 32, lane),
                         w + ulong(group.x) * (p.K / 256) * P::RECORD, p.K / 256, live, stages, sg, sgs, lane, sums);
  if (!live) return;
  const uint m0 = tile * 32;
  jet_each<32>(min(32u, p.M - m0), min(JET_TILE_N, p.N - n0), lane, [&](uint q) { return sums.v[q]; },
               [&](uint m, uint n, float v) {
    jet_store(y, ulong(m0 + m) * p.row_stride + n0 + n, v, bias, n0 + n, p.flags);
  });
}
#define JET_INSTANTIATE_PACKED(P, f)                                                                  \
  template [[host_name("jet_tprefill_" #f)]] [[kernel]] decltype(jet_tprefill<P>) jet_tprefill<P>;
JET_PACKED_FORMATS(JET_INSTANTIATE_PACKED)
#define JET_INSTANTIATE_INT8(P, f) \
  template [[host_name("jet_tprefill_int8_" #f)]] [[kernel]] decltype(jet_tprefill_int8<P>) jet_tprefill_int8<P>;
JET_INT8_FORMATS(JET_INSTANTIATE_INT8)
