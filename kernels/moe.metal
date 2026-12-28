// Qwen4-35B-A3B MoE: 256 experts, top 8, expert width 512, plus a shared expert behind a scalar sigmoid gate.
// Expert weights are raw GGUF tensors [256, rows, K]; expert e starts at e * <tensor>_exp_bytes.
// gate_exps and up_exps share a format (gate_type). x is bf16[M, 2048].
//
// Both paths start with linear layers: router logits f32[M, 256] and the shared expert's scalar gate f32[M].
// Shared expert:   shared_gate_up_<fmt> -> shared_down_<fmt>, for any M
// One token:       topk -> expert_gate_up_<fmt> -> expert_down_<fmt>, which also combines
// More tokens:     zero counts -> topk -> group (writes indirect args) -> expert_gate_up_batched_<fmt> ->
//                  expert_down_batched_<fmt> -> combine. An expert's weights are read once for up to 32 routes.
// Packed weights: the jet_tmoe_* kernels below, one path for any M:
//   tmoe_shared_gate_up -> tmoe_route + tmoe_shared_down (M > 64: tmoe_topk + tmoe_shared_down -> group) ->
//   tmoe_gate_up_batched -> tmoe_down_batched -> combine, with JET_MOE_EXACT off. For M <= 16 take tmoe_gate_up_split
//   and tmoe_down_split, or for M <= 4 tmoe_fused, which gives the same bits: it takes the place of tmoe_shared_down,
//   both of them and combine.
// With JET_MOE_EXACT a token's result is the same bits on both paths and for any M; without it expert_out is bf16.
#include <metal_stdlib>
#include "quant_gguf.h"
using namespace metal;

#define JET_MOE_D JET_Q4_HIDDEN
#define JET_MOE_I JET_Q4_EXPERT_INTER
#define JET_MOE_E JET_Q4_EXPERTS
#define JET_MOE_K JET_Q4_TOP_K
#define JET_MOE_TILE_ROUTES 32u

inline float jet_silu(float v) { return v / (1.0f + exp(-v)); }

// Threads (M).
// Buffers: 0 JetMoeParams, 1 router logits f32[M, 256], 2 shared gate logit f32[M], 3 expert_ids u32[M*8],
//          4 expert_weights f32[M*8], 5 counts atomic_uint[256] (zeroed by the host; routes per expert, used by
//          jet_moe_group), 6 shared weight f32[M].
kernel void jet_moe_topk(
    constant JetMoeParams &p [[buffer(0)]], device const float *all_logits [[buffer(1)]],
    device const float *shared_logit [[buffer(2)]], device uint *ids [[buffer(3)]],
    device float *weights [[buffer(4)]], device atomic_uint *counts [[buffer(5)]],
    device float *shared_weight [[buffer(6)]], uint token [[thread_position_in_grid]]) {
  device const float *logits = all_logits + ulong(token) * JET_MOE_E;
  shared_weight[token] = 1.0f / (1.0f + exp(-shared_logit[token]));
  // Descending score, then ascending expert id.
  float best[JET_MOE_K];
  uint id[JET_MOE_K];
  uint n = 0;
  for (uint i = 0; i < JET_MOE_E; ++i) {
    const float s = logits[i];
    if (n == JET_MOE_K && !(s > best[JET_MOE_K - 1])) continue;
    uint at = n < JET_MOE_K ? n : JET_MOE_K - 1;
    for (; at > 0 && s > best[at - 1]; --at) { best[at] = best[at - 1]; id[at] = id[at - 1]; }
    best[at] = s;
    id[at] = i;
    n = min(n + 1, uint(JET_MOE_K));
  }
  float total = 0.0f;
  if (p.flags & 2u) {
    for (uint k = 0; k < JET_MOE_K; ++k) total += exp(best[k] - best[0]);
  } else {
    for (uint i = 0; i < JET_MOE_E; ++i) total += exp(logits[i] - best[0]);
  }
  for (uint k = 0; k < JET_MOE_K; ++k) {
    ids[token * JET_MOE_K + k] = id[k];
    weights[token * JET_MOE_K + k] = exp(best[k] - best[0]) / total;
    atomic_fetch_add_explicit(&counts[id[k]], 1u, memory_order_relaxed);
  }
}

// mid[m, n0 + n] = silu(x . gate^T) (x . up^T) for one 32-column tile. The threadgroup's four simdgroups take half of
// K each for gate (0, 1) and for up (2, 3).
template <class F, uint R, class RowAt>
inline void jet_gate_up_tile(RowAt row_at, uint rows, device const uchar *wg, device const uchar *wu, uint n0,
                             device bfloat *mid, threadgroup float4 *part, uint sg, uint lane) {
  const uint rb = F::row_bytes(JET_MOE_D);
  JetSums<R> sums;
  jet_tile_sums<F, R, bfloat>(row_at, rows, (sg < 2 ? wg : wu) + ulong(n0) * rb, rb, JET_TILE_N,
                              jet_span(JET_MOE_D / 32, sg % 2, 2), lane, sums);
  if (sg != 0)
    for (uint q = 0; q < R / 4; ++q) part[((sg - 1) * 32 + lane) * (R / 4) + q] = sums.v[q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  jet_each<R>(rows, JET_TILE_N, lane, [&](uint q) {
    const float4 g = sums.v[q] + part[lane * (R / 4) + q];
    const float4 u = part[(32 + lane) * (R / 4) + q] + part[(64 + lane) * (R / 4) + q];
    return g / (1.0f + exp(-g)) * u;
  }, [&](uint m, uint n, float v) { mid[ulong(m) * JET_MOE_I + n0 + n] = bfloat(v); });
}

// The same by dots, for R rows and the simdgroup's four columns from n.
template <class F, uint R, class RowAt>
inline void jet_gate_up_dots(RowAt row_at, device const uchar *wg, device const uchar *wu, uint n, device bfloat *mid,
                             uint lane) {
  const uint rb = F::row_bytes(JET_MOE_D);
  float g[4][R], u[4][R];
  jet_dots<F, 4, R, bfloat>(row_at, wg + ulong(n) * rb, JET_MOE_D, lane, 32, g);
  jet_dots<F, 4, R, bfloat>(row_at, wu + ulong(n) * rb, JET_MOE_D, lane, 32, u);
  if (lane != 0) return;
#pragma unroll
  for (uint i = 0; i < 4 * R; ++i)
    mid[ulong(i % R) * JET_MOE_I + n + i / R] = bfloat(jet_silu(g[i / R][i % R]) * u[i / R][i % R]);
}

// Down projection of R rows by dots: fn(m, n, sum) for the simdgroup's eight columns from n.
template <class F, uint R, class RowAt, class Fn>
inline void jet_down_dots(RowAt row_at, device const uchar *w, uint n, uint lane, Fn fn) {
  const uint own = n + lane / 16 * 4;
  float e[4][R];
  jet_dots<F, 4, R, bfloat>(row_at, w + ulong(own) * F::row_bytes(JET_MOE_I), JET_MOE_I, lane, 16, e);
  if (lane % 16 != 0) return;
#pragma unroll
  for (uint i = 0; i < 4 * R; ++i) fn(i % R, own + i / R, e[i / R][i % R]);
}

// Shared expert, first half. Threadgroups (32, ceil(M / 4)) for M <= 16, else (16, ceil(M / 16)); 128 threads.
// Buffers: 0 JetMoeParams, 1 x, 2 gate_shexp, 3 up_shexp, 4 mid bf16[M, 512].
template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_moe_shared_gate_up(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]], device const uchar *wg [[buffer(2)]],
    device const uchar *wu [[buffer(3)]], device bfloat *mid [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[3 * 32 * 4];
  const bool dots = p.rows <= 16;
  const uint high = dots ? 4 : 16, m0 = group.y * high, n0 = dots ? group.x * 16 + sg * 4 : group.x * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_I) return;
  device const bfloat *first = x + ulong(m0) * JET_MOE_D;
  const auto row_at = [=](uint m) { return first + m * JET_MOE_D; };
  const uint rows = min(high, p.rows - m0);
  mid += ulong(m0) * JET_MOE_I;
  if (dots)
    jet_runs(rows, [&](uint m4, auto run) {
      jet_gate_up_dots<F, decltype(run)::value>([=](uint m) { return row_at(m4 + m); }, wg, wu, n0,
                                                mid + m4 * JET_MOE_I, lane);
    });
  else jet_gate_up_tile<F, 16>(row_at, rows, wg, wu, n0, mid, part, sg, lane);
}

// Shared expert, second half. Threadgroups (64, ceil(M / 4)) for M <= 16, else (16, ceil(M / 16)); 128 threads.
// Buffers: 0 JetMoeParams, 1 mid, 2 down_shexp, 3 shared_out f32[M, 2048].
template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_moe_shared_down(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uchar *wd [[buffer(2)]], device float *out [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool dots = p.rows <= 16;
  const uint high = dots ? 4 : 16, wide = dots ? 8 : JET_TILE_N, rb = F::row_bytes(JET_MOE_I);
  const uint m0 = group.y * high, n0 = (group.x * 4 + sg) * wide;
  if (m0 >= p.rows || n0 >= JET_MOE_D) return;
  const uint rows = min(high, p.rows - m0);
  device const bfloat *first = mid + ulong(m0) * JET_MOE_I;
  if (dots)
    return jet_runs(rows, [&](uint m4, auto run) {
      jet_down_dots<F, decltype(run)::value>(
          [=](uint m) { return first + (m4 + m) * JET_MOE_I; }, wd, n0, lane,
          [&](uint m, uint n, float v) { out[ulong(m0 + m4 + m) * JET_MOE_D + n] = v; });
    });
  JetSums<16> sums;
  jet_tile_sums<F, 16, bfloat>([=](uint m) { return first + m * JET_MOE_I; }, rows, wd + ulong(n0) * rb, rb,
                               JET_TILE_N, uint2(0, JET_MOE_I / 32), lane, sums);
  jet_each<16>(rows, JET_TILE_N, lane, [&](uint q) { return sums.v[q]; }, [&](uint m, uint n, float v) {
    out[ulong(m0 + m) * JET_MOE_D + n0 + n] = v;
  });
}
#define JET_INSTANTIATE_SHARED(F, f)                                                                       \
  template [[host_name("jet_moe_shared_gate_up_" #f)]] [[kernel]] decltype(jet_moe_shared_gate_up<F>)      \
      jet_moe_shared_gate_up<F>;                                                                           \
  template [[host_name("jet_moe_shared_down_" #f)]] [[kernel]] decltype(jet_moe_shared_down<F>) jet_moe_shared_down<F>;
JET_INSTANTIATE_SHARED(JetQ8_0, q8_0) JET_INSTANTIATE_SHARED(JetQ4_K, q4_k) JET_INSTANTIATE_SHARED(JetBF16, bf16)

// Direct gate+up, one route at a time. Threadgroups (32, M * 8), 128 threads.
// Buffers: 0 JetMoeParams, 1 x, 2 expert_ids, 3 gate_exps, 4 up_exps, 5 mid bf16[M*8, 512].
template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_moe_gate_up(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device const uchar *wg [[buffer(3)]], device const uchar *wu [[buffer(4)]],
    device bfloat *mid [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint route = group.y, n0 = group.x * 16 + sg * 4;
  if (route >= p.rows * JET_MOE_K || n0 >= JET_MOE_I) return;
  const uint e = ids[route];
  device const bfloat *h = x + ulong(route / JET_MOE_K) * JET_MOE_D;
  jet_gate_up_dots<F, 1>([=](uint) { return h; }, wg + ulong(e) * p.gate_exp_bytes, wu + ulong(e) * p.up_exp_bytes,
                         n0, mid + ulong(route) * JET_MOE_I, lane);
}

// sum + w e, the same bits in both combines.
inline float4 jet_mix(float4 sum, float w, float4 e) { return fma(float4(w), e, sum); }

// Direct down projection fused with the whole combine: dst = sum_k w_k E_k + w_shared shared (+ dst).
// Threadgroups (64, M), 128 threads.
// Buffers: 0 JetMoeParams, 1 mid, 2 expert_ids, 3 expert_weights, 4 down_exps,
//          5 shared_out f32[M, 2048] (read only with flags bit 0), 6 dst bf16[M, 2048],
//          7 shared weight f32[M].
template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_moe_down(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device const float *weights [[buffer(3)]],
    device const uchar *wd [[buffer(4)]], device const float *shared_out [[buffer(5)]],
    device bfloat *dst [[buffer(6)]], device const float *shared_weight [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint token = group.y, n0 = (group.x * 4 + sg) * 8;
  if (token >= p.rows || n0 >= JET_MOE_D) return;
  float4 sum = 0.0f;  // of the team's four columns
  const uint own = n0 + lane / 16 * 4;
  for (uint k = 0; k < JET_MOE_K; ++k) {
    const ulong route = ulong(token) * JET_MOE_K + k;
    device const bfloat *h = mid + route * JET_MOE_I;
    float4 e;
    jet_down_dots<F, 1>([=](uint) { return h; }, wd + ulong(ids[route]) * p.down_exp_bytes, n0, lane,
                        [&](uint, uint n, float v) { e[n - own] = v; });
    sum = jet_mix(sum, weights[route], e);
  }
  if (lane % 16 != 0) return;
  const ulong at = (ulong(token) * JET_MOE_D + own) / 4;
  if (p.flags & 1u) sum = jet_mix(sum, shared_weight[token], ((device const float4 *)shared_out)[at]);
  device bfloat4 *out = (device bfloat4 *)dst + at;
  if (p.flags & JET_MOE_ACCUMULATE) sum += float4(*out);
  *out = bfloat4(sum);
}

// Threadgroups of a tile in gate_up's grid; with JET_MOE_INT8 tmoe_gate_up_int8's, whose simdgroups take 32 columns
// each where the format's products are int8.
inline uint jet_gate_up_groups(constant JetMoeParams &p) {
  const uint t = p.gate_type;
  const bool wide = t == JET_TYPE_Q6_K || t == JET_TYPE_IQ2_S || t == JET_TYPE_IQ2_XS || t == JET_TYPE_IQ1_M;
  return p.flags & JET_MOE_INT8 && !wide ? JET_MOE_I / JET_TILE_THREADS : JET_MOE_I / JET_TILE_N;
}
// One threadgroup of 256 threads (any power of two works). Groups routes by expert into tiles of at most 32 routes.
// The order of an expert's routes is not fixed; no result depends on it.
// Buffers: 0 JetMoeParams, 1 expert_ids, 2 counts, 3 grouped_routes u32[M*8] (position -> route),
//          4 route_pos u32[M*8] (route -> position), 5 tiles uint4[>= min(M*8, 256 + M*8/32)]
//          (expert, first position, routes, 0), 6 args u32[6]: indirect threadgroups for gate_up_batched
//          (16, tiles, 1) and for down_batched (16, tiles, 1), or 32 and 64 with JET_MOE_EXACT.
[[kernel, max_total_threads_per_threadgroup(JET_MOE_E)]] void jet_moe_group(
    constant JetMoeParams &p [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uint *counts [[buffer(2)]], device uint *grouped [[buffer(3)]], device uint *route_pos [[buffer(4)]],
    device uint4 *tiles [[buffer(5)]], device uint *args [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint next[JET_MOE_E];
  threadgroup uint2 totals[8];
  uint2 done = 0;  // routes and tiles of the experts before this round's
  for (uint e = tid; e < JET_MOE_E; e += threads) {
    const uint c = counts[e];
    const uint2 own = uint2(c, (c + JET_MOE_TILE_ROUTES - 1) / JET_MOE_TILE_ROUTES), all = simd_sum(own);
    uint2 at = done + simd_prefix_exclusive_sum(own);
    if (lane == 0) totals[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < sgs; ++s) {
      if (s < sg) at += totals[s];
      done += totals[s];
    }
    atomic_store_explicit(&next[e], at.x, memory_order_relaxed);
    for (uint r = 0; r < c; r += JET_MOE_TILE_ROUTES)
      tiles[at.y++] = uint4(e, at.x + r, min(JET_MOE_TILE_ROUTES, c - r), 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint route = tid; route < p.rows * JET_MOE_K; route += threads) {
    const uint pos = atomic_fetch_add_explicit(&next[ids[route]], 1u, memory_order_relaxed);
    grouped[pos] = route;
    route_pos[route] = pos;
  }
  if (tid != 0) return;
  const bool exact = p.flags & JET_MOE_EXACT;
  args[0] = exact ? JET_MOE_I / 16 : jet_gate_up_groups(p); args[1] = done.y; args[2] = 1;
  args[3] = exact ? JET_MOE_D / 32 : JET_MOE_D / JET_TILE_THREADS; args[4] = done.y; args[5] = 1;
}

// Grid (512, M*8) threads: grouped_x[pos, c*4 ..] = x[token of pos]. Not needed with JET_MOE_UNGATHERED.
// Buffers: 0 JetMoeParams, 1 x, 2 grouped_routes, 3 grouped_x bf16[M*8, 2048].
kernel void jet_moe_gather(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device const uint *grouped [[buffer(2)]], device bfloat *out [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
  if (id.y >= p.rows * JET_MOE_K || id.x >= JET_MOE_D / 4) return;
  const ulong src = ulong(grouped[id.y] / JET_MOE_K) * (JET_MOE_D / 4) + id.x;
  ((device bfloat4 *)out)[ulong(id.y) * (JET_MOE_D / 4) + id.x] = ((device const bfloat4 *)x)[src];
}

// Batched gate+up: an expert's weights are decoded once per tile of its routes.
// Indirect threadgroups args[0..2], 128 threads.
// Buffers: 0 JetMoeParams, 1 grouped_x (x itself with JET_MOE_UNGATHERED), 2 tiles, 3 gate_exps, 4 up_exps,
//          5 mid bf16[M*8, 512] (by position), 6 grouped_routes (read only with JET_MOE_UNGATHERED).
template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_moe_gate_up_batched(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wg [[buffer(3)]],
    device const uchar *wu [[buffer(4)]], device bfloat *mid [[buffer(5)]], device const uint *grouped [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[3 * 32 * 8];
  const uint4 tile = tiles[group.y];
  const bool ungathered = p.flags & JET_MOE_UNGATHERED;
  const auto row_at = [=](uint m) {
    const uint pos = tile.y + m;
    return x + ulong(ungathered ? grouped[pos] / JET_MOE_K : pos) * JET_MOE_D;
  };
  device const uchar *g = wg + ulong(tile.x) * p.gate_exp_bytes, *u = wu + ulong(tile.x) * p.up_exp_bytes;
  device bfloat *out = mid + ulong(tile.y) * JET_MOE_I;
  if (p.flags & JET_MOE_EXACT)
    return jet_runs(tile.z, [&](uint m0, auto run) {
      jet_gate_up_dots<F, decltype(run)::value>([=](uint m) { return row_at(m0 + m); }, g, u, group.x * 16 + sg * 4,
                                                out + m0 * JET_MOE_I, lane);
    });
  const uint n0 = group.x * JET_TILE_N;
  if (tile.z <= 16) jet_gate_up_tile<F, 16>(row_at, tile.z, g, u, n0, out, part, sg, lane);
  else jet_gate_up_tile<F, 32>(row_at, tile.z, g, u, n0, out, part, sg, lane);
}

template <class F, uint R>
inline void jet_down_tile(device const bfloat *mid, uint rows, device const uchar *w, uint n0, device bfloat *out,
                          ulong at, uint lane) {
  JetSums<R> sums;
  jet_tile_sums<F, R, bfloat>([=](uint m) { return mid + m * JET_MOE_I; }, rows, w, F::row_bytes(JET_MOE_I),
                              JET_TILE_N, uint2(0, JET_MOE_I / 32), lane, sums);
  jet_each<R>(rows, JET_TILE_N, lane, [&](uint q) { return sums.v[q]; }, [&](uint m, uint n, float v) {
    out[(at + m) * JET_MOE_D + n0 + n] = bfloat(v);
  });
}

// Batched down. Indirect threadgroups args[3..5], 128 threads.
// Buffers: 0 JetMoeParams, 1 mid, 2 tiles, 3 down_exps, 4 expert_out [M*8, 2048] (by position), bf16 or f32 with
//          JET_MOE_EXACT.
template <class F>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_moe_down_batched(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wd [[buffer(3)]], device void *out [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint4 tile = tiles[group.y];
  const bool exact = p.flags & JET_MOE_EXACT;
  const uint n0 = (group.x * 4 + sg) * (exact ? 8 : JET_TILE_N);
  device const uchar *w = wd + ulong(tile.x) * p.down_exp_bytes;
  device const bfloat *first = mid + ulong(tile.y) * JET_MOE_I;
  if (exact)
    return jet_runs(tile.z, [&](uint m0, auto run) {
      jet_down_dots<F, decltype(run)::value>([=](uint m) { return first + (m0 + m) * JET_MOE_I; }, w, n0, lane,
                                             [&](uint m, uint n, float v) {
                                               ((device float *)out)[ulong(tile.y + m0 + m) * JET_MOE_D + n] = v;
                                             });
    });
  w += ulong(n0) * F::row_bytes(JET_MOE_I);
  if (tile.z <= 16) jet_down_tile<F, 16>(first, tile.z, w, n0, (device bfloat *)out, tile.y, lane);
  else jet_down_tile<F, 32>(first, tile.z, w, n0, (device bfloat *)out, tile.y, lane);
}

// Grid (512, M) threads: dst = sum_k w_k expert_out[route_pos] + w_shared shared (+ dst), in route order, fp32.
// Buffers: 0 JetMoeParams, 1 expert_out (bf16, or f32 with JET_MOE_EXACT), 2 route_pos, 3 expert_weights,
//          4 shared_out, 5 dst bf16[M, 2048], 6 shared weight f32[M].
kernel void jet_moe_combine(
    constant JetMoeParams &p [[buffer(0)]], device const void *expert_out [[buffer(1)]],
    device const uint *route_pos [[buffer(2)]], device const float *weights [[buffer(3)]],
    device const float *shared_out [[buffer(4)]], device bfloat *dst [[buffer(5)]],
    device const float *shared_weight [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]) {
  if (id.y >= p.rows || id.x >= JET_MOE_D / 4) return;
  const ulong at = ulong(id.y) * (JET_MOE_D / 4) + id.x;
  float4 sum = 0.0f;
  for (uint k = 0; k < JET_MOE_K; ++k) {
    const uint route = id.y * JET_MOE_K + k;
    const ulong from = ulong(route_pos[route]) * (JET_MOE_D / 4) + id.x;
    const float4 e = p.flags & JET_MOE_EXACT ? ((device const float4 *)expert_out)[from]
                                               : float4(((device const bfloat4 *)expert_out)[from]);
    sum = jet_mix(sum, weights[route], e);
  }
  if (p.flags & 1u) sum = jet_mix(sum, shared_weight[id.y], ((device const float4 *)shared_out)[at]);
  device bfloat4 *out = (device bfloat4 *)dst + at;
  if (p.flags & JET_MOE_ACCUMULATE) sum += float4(*out);
  *out = bfloat4(sum);
}

#define JET_INSTANTIATE(F, f)                                                                                  \
  template [[host_name("jet_moe_expert_gate_up_" #f)]] [[kernel]] decltype(jet_moe_gate_up<F>)                 \
      jet_moe_gate_up<F>;                                                                                      \
  template [[host_name("jet_moe_expert_down_" #f)]] [[kernel]] decltype(jet_moe_down<F>) jet_moe_down<F>;      \
  template [[host_name("jet_moe_expert_gate_up_batched_" #f)]] [[kernel]]                                      \
      decltype(jet_moe_gate_up_batched<F>) jet_moe_gate_up_batched<F>;                                         \
  template [[host_name("jet_moe_expert_down_batched_" #f)]] [[kernel]] decltype(jet_moe_down_batched<F>)       \
      jet_moe_down_batched<F>;
JET_INSTANTIATE(JetIQ1_M, iq1_m) JET_INSTANTIATE(JetIQ2_XXS, iq2_xxs) JET_INSTANTIATE(JetIQ2_XS, iq2_xs)
JET_INSTANTIATE(JetIQ2_S, iq2_s) JET_INSTANTIATE(JetIQ3_XXS, iq3_xxs) JET_INSTANTIATE(JetIQ3_S, iq3_s)
JET_INSTANTIATE(JetQ4_K, q4_k) JET_INSTANTIATE(JetQ5_K, q5_k) JET_INSTANTIATE(JetQ6_K, q6_k)
JET_INSTANTIATE(JetQ8_0, q8_0) JET_INSTANTIATE(JetBF16, bf16)

// ---- Packed experts (jet_repack_<fmt>, quant_gguf.h) ----
//
// Same buffers, grids and results per token as the *_batched and shared kernels without JET_MOE_EXACT, reading packed
// tensors; *_exp_bytes stay the GGUF sizes. A token's result does not depend on M, so short passes need no exact path.

// store(value_at), value_at(q) as jet_each takes it, gets silu(gate) up of the threadgroup's 32 columns from n0. S of
// its 2 S simdgroups take a share of K each for gate, the others for up. The sums' last bits depend on S.
template <class P, uint R, uint S = 2, class RowAt, class Store>
inline void jet_packed_gate_up(RowAt row_at, uint rows, device const uchar *wg, device const uchar *wu, uint n0,
                               threadgroup float4 *part, uint sg, uint lane, Store store) {
  JetSums<R> sums;
  jet_packed_sums<P, R, bfloat>(row_at, rows, (sg < S ? wg : wu) + ulong(n0 / 32) * (JET_MOE_D / 256) * P::RECORD,
                                jet_span(JET_MOE_D / 32, sg % S, S), lane, sums);
  if (sg != 0)
    for (uint q = 0; q < R / 4; ++q) part[((sg - 1) * 32 + lane) * (R / 4) + q] = sums.v[q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const auto of = [&](uint s, uint q) { return part[((s - 1) * 32 + lane) * (R / 4) + q]; };
  store([&](uint q) {
    float4 g = sums.v[q], u = of(S, q);
#pragma unroll
    for (uint s = 1; s < S; ++s) { g += of(s, q); u += of(S + s, q); }
    return g / (1.0f + exp(-g)) * u;
  });
}
template <class P, uint R, uint S = 2, class RowAt>
inline void jet_packed_gate_up_tile(RowAt row_at, uint rows, device const uchar *wg, device const uchar *wu, uint n0,
                                    device bfloat *mid, threadgroup float4 *part, uint sg, uint lane) {
  jet_packed_gate_up<P, R, S>(row_at, rows, wg, wu, n0, part, sg, lane, [&](auto value_at) {
    jet_each<R>(rows, JET_TILE_N, lane, value_at,
                [&](uint m, uint n, float v) { mid[ulong(m) * JET_MOE_I + n0 + n] = bfloat(v); });
  });
}

template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_gate_up_batched(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wg [[buffer(3)]],
    device const uchar *wu [[buffer(4)]], device bfloat *mid [[buffer(5)]], device const uint *grouped [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[3 * 32 * 8];
  const uint4 tile = tiles[group.y];
  const bool ungathered = p.flags & JET_MOE_UNGATHERED;
  const auto row_at = [=](uint m) {
    const uint pos = tile.y + m;
    return x + ulong(ungathered ? grouped[pos] / JET_MOE_K : pos) * JET_MOE_D;
  };
  device const uchar *g = wg + ulong(tile.x) * p.gate_exp_bytes, *u = wu + ulong(tile.x) * p.up_exp_bytes;
  device bfloat *out = mid + ulong(tile.y) * JET_MOE_I;
  const uint n0 = group.x * JET_TILE_N;
  if (tile.z <= 16) jet_packed_gate_up_tile<P, 16>(row_at, tile.z, g, u, n0, out, part, sg, lane);
  else jet_packed_gate_up_tile<P, 32>(row_at, tile.z, g, u, n0, out, part, sg, lane);
}

// jet_tmoe_gate_up_batched for up to 16 tokens, on the same grid but of 256 threads: a quarter of K for each simdgroup.
// The same buffers; the last bits differ from jet_tmoe_gate_up_batched's, but do not depend on M.
template <class P>
[[kernel, max_total_threads_per_threadgroup(2 * JET_TILE_THREADS)]] void jet_tmoe_gate_up_split(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wg [[buffer(3)]],
    device const uchar *wu [[buffer(4)]], device bfloat *mid [[buffer(5)]], device const uint *grouped [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[1280];  // 7 * 32 * 4 used: 20 KB hold a core to fewer threadgroups at once, which is faster
  const uint4 tile = tiles[group.y];
  const bool ungathered = p.flags & JET_MOE_UNGATHERED;
  const auto row_at = [=](uint m) {
    const uint pos = tile.y + m;
    return x + ulong(ungathered ? grouped[pos] / JET_MOE_K : pos) * JET_MOE_D;
  };
  jet_packed_gate_up_tile<P, 16, 4>(row_at, tile.z, wg + ulong(tile.x) * p.gate_exp_bytes,
                                    wu + ulong(tile.x) * p.up_exp_bytes, group.x * JET_TILE_N,
                                    mid + ulong(tile.y) * JET_MOE_I, part, sg, lane);
}

template <class P, uint R, class Out>
inline void jet_packed_down_tile(device const bfloat *mid, uint rows, device const uchar *w, uint n0, device Out *out,
                                 ulong at, uint lane) {
  JetSums<R> sums;
  jet_packed_sums<P, R, bfloat>([=](uint m) { return mid + m * JET_MOE_I; }, rows,
                                w + ulong(n0 / 32) * (JET_MOE_I / 256) * P::RECORD, uint2(0, JET_MOE_I / 32), lane,
                                sums);
  jet_each<R>(rows, JET_TILE_N, lane, [&](uint q) { return sums.v[q]; }, [&](uint m, uint n, float v) {
    out[(at + m) * JET_MOE_D + n0 + n] = Out(v);
  });
}

// jet_packed_down_tile by two simdgroups, half of K each.
template <class P, uint R>
inline void jet_packed_down_halves(device const bfloat *mid, uint rows, device const uchar *w, uint n0,
                                   device bfloat *out, ulong at, threadgroup JetSums<32> *part, uint sg, uint lane) {
  JetSums<R> sums;
  jet_packed_sums<P, R, bfloat>([=](uint m) { return mid + m * JET_MOE_I; }, rows,
                                w + ulong(n0 / 32) * (JET_MOE_I / 256) * P::RECORD, jet_span(JET_MOE_I / 32, sg, 2),
                                lane, sums);
  if (sg != 0)
    for (uint q = 0; q < R / 4; ++q) part[lane].v[q] = sums.v[q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  jet_each<R>(rows, JET_TILE_N, lane, [&](uint q) { return sums.v[q] + part[lane].v[q]; },
              [&](uint m, uint n, float v) { out[(at + m) * JET_MOE_D + n0 + n] = bfloat(v); });
}

// jet_tmoe_down_batched for up to 16 tokens: the grid that jet_tmoe_route and jet_tmoe_router_and_route then write to
// args[3..5], of 64 threads. Two simdgroups take half of K each: short threadgroups leave the GPU less idle at the end
// of the dispatch. The same buffers; the last bits differ from jet_tmoe_down_batched's, but do not depend on M.
template <class P>
[[kernel, max_total_threads_per_threadgroup(64)]] void jet_tmoe_down_split(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wd [[buffer(3)]], device bfloat *out [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetSums<32> part[48];  // 32 used: 6 KB hold a core to fewer threadgroups at once, which is faster
  const uint4 tile = tiles[group.y];
  const uint n0 = group.x * JET_TILE_N;
  device const uchar *w = wd + ulong(tile.x) * p.down_exp_bytes;
  device const bfloat *first = mid + ulong(tile.y) * JET_MOE_I;
  jet_packed_down_halves<P, 16>(first, tile.z, w, n0, out, tile.y, part, sg, lane);
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_down_batched(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wd [[buffer(3)]], device bfloat *out [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint4 tile = tiles[group.y];
  const uint n0 = (group.x * 4 + sg) * JET_TILE_N;
  if (n0 >= JET_MOE_D) return;  // on the grid of jet_tmoe_down_split
  device const uchar *w = wd + ulong(tile.x) * p.down_exp_bytes;
  device const bfloat *first = mid + ulong(tile.y) * JET_MOE_I;
  if (tile.z <= 16) jet_packed_down_tile<P, 16>(first, tile.z, w, n0, out, tile.y, lane);
  else jet_packed_down_tile<P, 32>(first, tile.z, w, n0, out, tile.y, lane);
}
#define JET_INSTANTIATE_PACKED(P, f)                                                                              \
  template [[host_name("jet_tmoe_gate_up_batched_" #f)]] [[kernel]] decltype(jet_tmoe_gate_up_batched<P>)         \
      jet_tmoe_gate_up_batched<P>;                                                                                \
  template [[host_name("jet_tmoe_down_batched_" #f)]] [[kernel]] decltype(jet_tmoe_down_batched<P>)               \
      jet_tmoe_down_batched<P>;                                                                                   \
  template [[host_name("jet_tmoe_gate_up_split_" #f)]] [[kernel]] decltype(jet_tmoe_gate_up_split<P>)             \
      jet_tmoe_gate_up_split<P>;                                                                                  \
  template [[host_name("jet_tmoe_down_split_" #f)]] [[kernel]] decltype(jet_tmoe_down_split<P>)                   \
      jet_tmoe_down_split<P>;
JET_PACKED_EXPERTS(JET_INSTANTIATE_PACKED)

// ---- Up to 16 tokens in one dispatch ----
//
// tmoe_gate_up_split, tmoe_shared_down, tmoe_down_split and combine without the barriers between them, bit for bit.
// Faster only where few weights are read: 0.1 ms of 40 layers at M = 1 and 2 (M5 Max, 32 cores). From M = 8 on
// memory bounds both, and at 12 and 16 this one is slower.
//
// The grid is a line, as threadgroups of a plane do not start row by row: 16 threadgroups for each tile's gate and up,
// 16 for the shared expert's down, 16 for each tile's down. A tile's w (the routing kernels write 0) counts its gate/up
// threadgroups that are done. A down threadgroup waits for them for a bounded time, then sets bit 8 + column of w and
// leaves its columns to the last of them, so none depends on another's progress.
constant constexpr uint kjet_fused_columns = JET_MOE_I / JET_TILE_N;  // also JET_MOE_D / 128
constant constexpr uint kjet_fused_polls = 8000;
inline uint jet_fused_groups(uint tiles) { return kjet_fused_columns * (2 * tiles + 1); }
// What another threadgroup of the dispatch wrote is read through these.
typedef coherent(device) device bfloat *JetSharedMid;

// Counts one more threadgroup in `at`, whose writes whoever counts later sees; the count before it.
inline uint jet_arrive(device atomic_uint *at) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  const uint before = atomic_fetch_add_explicit(at, 1u, memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return before;
}

// Indirect threadgroups args[0..2] as written with JET_MOE_FUSED, 256 threads. JET_MOE_UNGATHERED is implied.
// Buffers: 0 JetMoeParams, 1 x, 2 tiles, 3 gate_exps, 4 up_exps, 5 mid bf16[M*8, 512], 6 grouped_routes, 7 down_exps,
//          8 expert_out bf16[M*8, 2048], 9 shared mid bf16[M, 512], 10 down_shexp (packed q8_0), 11 shared_out
//          f32[M, 2048], 12 route_pos, 13 expert_weights, 14 dst bf16[M, 2048], 15 shared weight f32[M],
//          16 joined u32[16], which the host zeroes once: each pass leaves it at zero.
template <class P, class Q, class S>
[[kernel, required_threads_per_threadgroup(256, 1, 1)]] void jet_tmoe_fused(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device uint4 *tiles [[buffer(2)]], device const uchar *wg [[buffer(3)]], device const uchar *wu [[buffer(4)]],
    coherent(device) device bfloat *mid [[buffer(5)]], device const uint *grouped [[buffer(6)]],
    device const uchar *wd [[buffer(7)]], coherent(device) device bfloat *out [[buffer(8)]],
    device const bfloat *shared_mid [[buffer(9)]], device const uchar *ws [[buffer(10)]],
    coherent(device) device float *shared_out [[buffer(11)]], device const uint *route_pos [[buffer(12)]],
    device const float *weights [[buffer(13)]], device bfloat *dst [[buffer(14)]],
    device const float *shared_weight [[buffer(15)]], device atomic_uint *joined [[buffer(16)]],
    uint index [[threadgroup_position_in_grid]], uint count [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[1280];  // as in jet_tmoe_gate_up_split
  threadgroup uint word[1];
  constexpr uint UPS = kjet_fused_columns;
  const uint live = (count / UPS - 1) / 2, y = index / UPS, column = index % UPS;
  const uint t = y < live ? y : y - live - 1;
  const uint3 tile = y == live ? uint3(0) : uint3(((device const packed_uint3 *)(tiles + t))[0]);
  device atomic_uint *state = (device atomic_uint *)(tiles + t) + 3;
  JetSharedMid own = mid + ulong(tile.y) * JET_MOE_I;
  // The last of a column's down threadgroups sums the routes of its 128 outputs.
  const auto join = [&](uint c) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
      word[0] = jet_arrive(joined + c) == live;
      if (word[0]) atomic_store_explicit(joined + c, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (!word[0]) return;
    const uint at = c * 32 + lane;
    for (uint m = sg; m < p.rows; m += 8) {
      float4 sum = 0.0f;
#pragma unroll
      for (uint k = 0; k < JET_MOE_K; ++k) {
        const uint route = m * JET_MOE_K + k;
        const ulong from = ulong(route_pos[route]) * (JET_MOE_D / 4) + at;
        const float4 e = float4(((coherent(device) device const bfloat4 *)out)[from]);
        sum = jet_mix(sum, weights[route], e);
      }
      const uint to = m * (JET_MOE_D / 4) + at;
      if (p.flags & 1u) sum = jet_mix(sum, shared_weight[m], ((coherent(device) device const float4 *)shared_out)[to]);
      device bfloat4 *o = (device bfloat4 *)dst + to;
      if (p.flags & JET_MOE_ACCUMULATE) sum += float4(*o);
      *o = bfloat4(sum);
    }
  };
  const auto down = [&](uint c) {
    const uint n0 = (c * 4 + sg / 2) * JET_TILE_N, at = (sg / 2 * 32 + lane) * 4;
    JetSums<16> sums;
    jet_packed_sums<Q, 16, bfloat, coherent(device) device const bfloat4 *>(
        [=](uint m) { return own + m * JET_MOE_I; }, tile.z,
        wd + ulong(tile.x) * p.down_exp_bytes + ulong(n0 / 32) * (JET_MOE_I / 256) * Q::RECORD,
        jet_span(JET_MOE_I / 32, sg % 2, 2), lane, sums);
    if (sg % 2 != 0)
      for (uint q = 0; q < 4; ++q) part[at + q] = sums.v[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % 2 != 0) return;
    jet_each<16>(tile.z, JET_TILE_N, lane, [&](uint q) { return sums.v[q] + part[at + q]; },
                 [&](uint m, uint n, float v) { out[ulong(tile.y + m) * JET_MOE_D + n0 + n] = bfloat(v); });
  };
  if (y < live) {
    const uint n0 = column * JET_TILE_N;
    const auto row_at = [=](uint m) { return x + ulong(grouped[tile.y + m] / JET_MOE_K) * JET_MOE_D; };
    jet_packed_gate_up<P, 16, 4>(row_at, tile.z, wg + ulong(tile.x) * p.gate_exp_bytes,
                                 wu + ulong(tile.x) * p.up_exp_bytes, n0, part, sg, lane, [&](auto value_at) {
      jet_each<16>(tile.z, JET_TILE_N, lane, value_at,
                   [&](uint m, uint n, float v) { own[ulong(m) * JET_MOE_I + n0 + n] = bfloat(v); });
    });
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
      const uint before = jet_arrive(state);
      word[0] = before % 256 == UPS - 1 ? before / 256 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint left = word[0]; left != 0; left &= left - 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      down(ctz(left));
      join(ctz(left));
    }
    return;
  }
  if (y == live) {
    if (sg < 4) {
      const uint n0 = (column * 4 + sg) * JET_TILE_N;
      JetSums<16> sums;
      jet_packed_sums<S, 16, bfloat>([=](uint m) { return shared_mid + m * JET_MOE_I; }, p.rows,
                                     ws + ulong(n0 / 32) * (JET_MOE_I / 256) * S::RECORD, uint2(0, JET_MOE_I / 32), lane,
                                     sums);
      jet_each<16>(p.rows, JET_TILE_N, lane, [&](uint q) { return sums.v[q]; },
                   [&](uint m, uint n, float v) { shared_out[ulong(m) * JET_MOE_D + n0 + n] = v; });
    }
    return join(column);
  }
  if (tid == 0) {
    bool ready = false;
    for (uint poll = 0; poll < kjet_fused_polls && !ready; ++poll)
      ready = atomic_load_explicit(state, memory_order_relaxed) % 256 == UPS;
    if (!ready) ready = atomic_fetch_or_explicit(state, 256u << column, memory_order_relaxed) % 256 == UPS;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    word[0] = ready;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (!word[0]) return;
  down(column);
  join(column);
}
// Gate and up format, down format: the pairs of Qwen4-35B-A3B's layers.
#define JET_FUSED(P, p, Q, q)                                                                              \
  template [[host_name("jet_tmoe_fused_" #p "_" #q)]] [[kernel]] decltype(jet_tmoe_fused<P, Q, JetPQ8_0>) \
      jet_tmoe_fused<P, Q, JetPQ8_0>;
JET_FUSED(JetPIQ3_S, iq3_s, JetPIQ3_S, iq3_s) JET_FUSED(JetPIQ3_S, iq3_s, JetPIQ2_S, iq2_s)
JET_FUSED(JetPIQ2_S, iq2_s, JetPIQ3_S, iq3_s) JET_FUSED(JetPIQ2_S, iq2_s, JetPIQ2_S, iq2_s)
JET_FUSED(JetPIQ2_S, iq2_s, JetPIQ3_XXS, iq3_xxs) JET_FUSED(JetPIQ2_XXS, iq2_xxs, JetPIQ3_S, iq3_s)
JET_FUSED(JetPIQ2_XXS, iq2_xxs, JetPIQ2_XS, iq2_xs) JET_FUSED(JetPIQ2_XS, iq2_xs, JetPIQ3_S, iq3_s)
JET_FUSED(JetPIQ2_XS, iq2_xs, JetPIQ2_S, iq2_s) JET_FUSED(JetPIQ2_XS, iq2_xs, JetPIQ3_XXS, iq3_xxs)
JET_FUSED(JetPIQ3_XXS, iq3_xxs, JetPIQ3_S, iq3_s) JET_FUSED(JetPIQ3_XXS, iq3_xxs, JetPIQ3_XXS, iq3_xxs)
JET_FUSED(JetPIQ1_M, iq1_m, JetPIQ2_XXS, iq2_xxs)

// One token's top experts by a simdgroup, as jet_moe_topk writes them; count(id) runs once for each.
template <class Logits, class Count>
inline void jet_top_experts(constant JetMoeParams &p, Logits all, uint lane, device uint *ids, device float *weights,
                            Count count) {
  constexpr uint N = JET_MOE_E / 32;
  const Logits logits = all + lane * N;
  float v[N], sum = 0.0f, first = 0.0f, best[JET_MOE_K];
#pragma unroll
  for (uint i = 0; i < N; ++i) v[i] = logits[i];
  for (uint k = 0; k < JET_MOE_K; ++k) {  // descending score, then ascending expert id
    uint at = 0;
#pragma unroll
    for (uint i = 1; i < N; ++i)
      if (v[i] > v[at]) at = i;
    const float most = simd_max(v[at]);
    const uint own = lane * N + at, id = simd_min(v[at] == most ? own : ~0u);
    if (id == own) v[at] = -FLT_MAX;
    if (k == 0) first = most;
    best[k] = exp(most - first);
    sum += best[k];
    if (lane != 0) continue;
    const uint expert = id < JET_MOE_E ? id : 0u;  // no lane matches when the logits are NaN; ids index memory
    ids[k] = expert;
    count(expert);
  }
  if (!(p.flags & 2u)) {
    sum = 0.0f;
#pragma unroll
    for (uint i = 0; i < N; ++i) sum += exp(logits[i] - first);
    sum = simd_sum(sum);
  }
  if (lane == 0)
    for (uint k = 0; k < JET_MOE_K; ++k) weights[k] = best[k] / sum;
}

// jet_moe_topk by simdgroups, for more than 64 tokens: the same buffers. Threadgroups (ceil(M / 4)), 128 threads.
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_topk(
    constant JetMoeParams &p [[buffer(0)]], device const float *logits [[buffer(1)]],
    device const float *shared_logit [[buffer(2)]], device uint *ids [[buffer(3)]],
    device float *weights [[buffer(4)]], device atomic_uint *counts [[buffer(5)]],
    device float *shared_weight [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint token = group * 4 + sg;
  if (token >= p.rows) return;
  jet_top_experts(p, logits + ulong(token) * JET_MOE_E, lane, ids + token * JET_MOE_K, weights + token * JET_MOE_K,
                  [&](uint id) { atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed); });
  if (lane == 0) shared_weight[token] = 1.0f / (1.0f + exp(-shared_logit[token]));
}

// Groups the routes of ids by expert as jet_moe_group does, from the threadgroup's counts of each expert's routes.
inline void jet_group_routes(constant JetMoeParams &p, threadgroup atomic_uint *counts, threadgroup uint2 *totals,
                             device const uint *ids, device uint *grouped, device uint *route_pos, device uint4 *tiles,
                             device uint *args, uint tid, uint threads, uint sg, uint sgs, uint lane) {
  uint2 done = 0;  // routes and tiles of the experts before this round's
  for (uint e = tid; e < JET_MOE_E; e += threads) {
    const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
    const uint2 own = uint2(c, (c + JET_MOE_TILE_ROUTES - 1) / JET_MOE_TILE_ROUTES), all = simd_sum(own);
    uint2 at = done + simd_prefix_exclusive_sum(own);
    if (lane == 0) totals[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < sgs; ++s) {
      if (s < sg) at += totals[s];
      done += totals[s];
    }
    atomic_store_explicit(&counts[e], at.x, memory_order_relaxed);  // now the expert's next position
    for (uint r = 0; r < c; r += JET_MOE_TILE_ROUTES)
      tiles[at.y++] = uint4(e, at.x + r, min(JET_MOE_TILE_ROUTES, c - r), 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint route = tid; route < p.rows * JET_MOE_K; route += threads) {
    const uint pos = atomic_fetch_add_explicit(&counts[ids[route]], 1u, memory_order_relaxed);
    grouped[pos] = route;
    route_pos[route] = pos;
  }
  if (tid != 0) return;
  const bool fused = p.flags & JET_MOE_FUSED;
  args[0] = fused ? jet_fused_groups(done.y) : jet_gate_up_groups(p); args[1] = fused ? 1 : done.y; args[2] = 1;
  args[3] = JET_MOE_D / (p.rows <= 16 ? JET_TILE_N : JET_TILE_THREADS); args[4] = done.y; args[5] = 1;
}

// jet_moe_topk and jet_moe_group in one dispatch, for up to 64 tokens: one threadgroup of 256 threads, no counts.
// Buffers: 0 JetMoeParams, 1 router logits f32[M, 256], 2 shared gate logit f32[M], 3 expert_ids, 4 expert_weights,
//          5 shared weight f32[M], 6 grouped_routes, 7 route_pos, 8 tiles, 9 args, as those two write them (args and
//          tiles for the kernels below).
[[kernel, max_total_threads_per_threadgroup(JET_MOE_E)]] void jet_tmoe_route(
    constant JetMoeParams &p [[buffer(0)]], device const float *all_logits [[buffer(1)]],
    device const float *shared_logit [[buffer(2)]], device uint *ids [[buffer(3)]],
    device float *weights [[buffer(4)]], device float *shared_weight [[buffer(5)]],
    device uint *grouped [[buffer(6)]], device uint *route_pos [[buffer(7)]], device uint4 *tiles [[buffer(8)]],
    device uint *args [[buffer(9)]], uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[JET_MOE_E];
  threadgroup uint2 totals[8];
  for (uint e = tid; e < JET_MOE_E; e += threads) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint token = sg; token < p.rows; token += sgs) {
    jet_top_experts(p, all_logits + ulong(token) * JET_MOE_E, lane, ids + token * JET_MOE_K,
                    weights + token * JET_MOE_K,
                    [&](uint id) { atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed); });
    if (lane == 0) shared_weight[token] = 1.0f / (1.0f + exp(-shared_logit[token]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  jet_group_routes(p, counts, totals, ids, grouped, route_pos, tiles, args, tid, threads, sg, sgs, lane);
}

// The router, the shared expert's scalar gate and jet_tmoe_route in one dispatch, for up to 64 tokens. Threadgroups
// (8, ceil(M / 16)), 256 threads: each multiplies 32 experts by 16 tokens, and the last to finish routes them all. (In
// one threadgroup a core reads the router alone, at half the speed of separate dispatches.) A token's result does not
// depend on M.
// Buffers: 0 JetMoeParams, 1 x bf16[M, 2048], 2 router bf16[256, 2048], 3 shared scalar gate bf16[2048], 4 expert_ids,
//          5 expert_weights, 6 shared weight f32[M], 7 grouped_routes, 8 route_pos, 9 tiles, 10 args,
//          11 logits f32[M, 256], 12 arrived u32, which the host zeroes once: the last threadgroup leaves it at zero.
[[kernel, required_threads_per_threadgroup(JET_MOE_E, 1, 1)]] void jet_tmoe_router_and_route(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]],
    device const uchar *router [[buffer(2)]], device const bfloat4 *scalar [[buffer(3)]],
    device uint *ids [[buffer(4)]], device float *weights [[buffer(5)]], device float *shared_weight [[buffer(6)]],
    device uint *grouped [[buffer(7)]], device uint *route_pos [[buffer(8)]], device uint4 *tiles [[buffer(9)]],
    device uint *args [[buffer(10)]], coherent(device) device float *logits [[buffer(11)]],
    device atomic_uint *arrived [[buffer(12)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetSums<16> part[7 * 32];
  threadgroup atomic_uint counts[JET_MOE_E];
  threadgroup uint2 totals[8];
  threadgroup bool last[1];
  const uint m0 = group.y * 16, n0 = group.x * JET_TILE_N;
  device const bfloat *first = x + ulong(m0) * JET_MOE_D;
  JetSums<16> sums;
  jet_bf16_sums<16>([=](uint m) { return first + m * JET_MOE_D; }, min(16u, p.rows - m0),
                    router + n0 * JET_MOE_D * 2, JET_MOE_D * 2, JET_TILE_N, jet_span(JET_MOE_D / 32, sg, sgs), lane,
                    sums);
  if (sg != 0) part[(sg - 1) * 32 + lane] = sums;
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0)
    jet_each<16>(min(16u, p.rows - m0), JET_TILE_N, lane, [&](uint q) {
      float4 v = sums.v[q];
      for (uint s = 1; s < sgs; ++s) v += part[(s - 1) * 32 + lane].v[q];
      return v;
    }, [&](uint m, uint n, float v) { logits[ulong(m0 + m) * JET_MOE_E + n0 + n] = v; });
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    // Release this threadgroup's logits; whoever counts last acquires all of them.
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint before = atomic_fetch_add_explicit(arrived, 1u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    last[0] = before + 1 == grid.x * grid.y;
    if (last[0]) atomic_store_explicit(arrived, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (!last[0]) return;
  for (uint token = sg; token < p.rows; token += sgs) {
    jet_top_experts(p, logits + ulong(token) * JET_MOE_E, lane, ids + token * JET_MOE_K, weights + token * JET_MOE_K,
                    [&](uint id) { atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed); });
    device const bfloat4 *row = (device const bfloat4 *)(x + ulong(token) * JET_MOE_D);
    float logit = 0.0f;
    for (uint i = lane; i < JET_MOE_D / 4; i += 32) logit += dot(float4(row[i]), float4(scalar[i]));
    logit = simd_sum(logit);
    if (lane == 0) shared_weight[token] = 1.0f / (1.0f + exp(-logit));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  jet_group_routes(p, counts, totals, ids, grouped, route_pos, tiles, args, tid, JET_MOE_E, sg, sgs, lane);
}

// Shared expert on packed tensors: threadgroups (16, ceil(M / 16)) of 128 threads for both halves and any M. Buffers as
// jet_moe_shared_gate_up and jet_moe_shared_down.
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_shared_gate_up(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]], device const uchar *wg [[buffer(2)]],
    device const uchar *wu [[buffer(3)]], device bfloat *mid [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[3 * 32 * 4];
  const uint m0 = group.y * 16, n0 = group.x * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_I) return;
  device const bfloat *first = x + ulong(m0) * JET_MOE_D;
  jet_packed_gate_up_tile<P, 16>([=](uint m) { return first + m * JET_MOE_D; }, min(16u, p.rows - m0), wg, wu, n0,
                                 mid + ulong(m0) * JET_MOE_I, part, sg, lane);
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_shared_down(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uchar *wd [[buffer(2)]], device float *out [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint m0 = group.y * 16, n0 = (group.x * 4 + sg) * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_D) return;
  jet_packed_down_tile<P, 16>(mid + ulong(m0) * JET_MOE_I, min(16u, p.rows - m0), wd, n0, out, m0, lane);
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_shared_gate_up_batch(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *x [[buffer(1)]], device const uchar *wg [[buffer(2)]],
    device const uchar *wu [[buffer(3)]], device bfloat *mid [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[3 * 32 * 8];
  const uint m0 = group.y * 32, n0 = group.x * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_I) return;
  device const bfloat *first = x + ulong(m0) * JET_MOE_D;
  jet_packed_gate_up_tile<P, 32>([=](uint m) { return first + m * JET_MOE_D; }, min(32u, p.rows - m0), wg, wu, n0,
                                 mid + ulong(m0) * JET_MOE_I, part, sg, lane);
}
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_shared_down_batch(
    constant JetMoeParams &p [[buffer(0)]], device const bfloat *mid [[buffer(1)]],
    device const uchar *wd [[buffer(2)]], device float *out [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint m0 = group.y * 32, n0 = (group.x * 4 + sg) * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_D) return;
  jet_packed_down_tile<P, 32>(mid + ulong(m0) * JET_MOE_I, min(32u, p.rows - m0), wd, n0, out, m0, lane);
}
#define JET_INSTANTIATE_SHARED_PACKED(P, f)                                                                      \
  template [[host_name("jet_tmoe_shared_gate_up_" #f)]] [[kernel]] decltype(jet_tmoe_shared_gate_up<P>)          \
      jet_tmoe_shared_gate_up<P>;                                                                                \
  template [[host_name("jet_tmoe_shared_down_" #f)]] [[kernel]] decltype(jet_tmoe_shared_down<P>)                \
      jet_tmoe_shared_down<P>;                                                                                   \
  template [[host_name("jet_tmoe_shared_gate_up_batch_" #f)]] [[kernel]]                                         \
      decltype(jet_tmoe_shared_gate_up_batch<P>) jet_tmoe_shared_gate_up_batch<P>;                               \
  template [[host_name("jet_tmoe_shared_down_batch_" #f)]] [[kernel]]                                            \
      decltype(jet_tmoe_shared_down_batch<P>) jet_tmoe_shared_down_batch<P>;
JET_INSTANTIATE_SHARED_PACKED(JetPQ8_0, q8_0) JET_INSTANTIATE_SHARED_PACKED(JetPQ4_K, q4_k)
JET_INSTANTIATE_SHARED_PACKED(JetPQ5_K, q5_k) JET_INSTANTIATE_SHARED_PACKED(JetPQ6_K, q6_k)

// ---- INT8 experts: packed weights by x rounded to int8 (quant_gguf.h), for passes of many tokens ----
//
// jet_quant_act_int8 with JET_LINEAR_BY_ROW on x -> tmoe_shared_gate_up_int8 -> route or topk and group as above, with
// JET_MOE_INT8 for these grids -> tmoe_gate_up_int8 -> tmoe_down_int8 -> combine. The product of gate and up is rounded
// again, by tiles: tile t of its codes is uint4[16][2][32] (16 KiB) at t, of its scales float4[2][16][8] (4 KiB).

// value_at(q), silu(gate) up of 32 columns from n0, into tile t of mid.
template <uint R, class ValueAt>
inline void jet_int8_mid(device uint4 *mid, device float4 *mid_scales, uint t, uint n0, uint lane, ValueAt value_at) {
  constexpr uint G = JET_MOE_I / 32;
  jet_int8_store<R>(mid + ulong(t) * G * 64, mid_scales + ulong(t) * G * 16, G, n0 / 32, lane, value_at);
}

// Indirect threadgroups args[0..2], 128 threads.
// Buffers: 0 JetMoeParams, 1 codes of x by row, 2 tiles, 3 gate_exps, 4 up_exps, 5 mid codes, 6 grouped_routes,
//          7 scales of x, 8 mid scales, 9 x bf16[M, 2048]; mid has a tile for each of `tiles`.
// Formats with a scale for each 16 inputs multiply bf16 x on the grid of tmoe_gate_up_batched: a product of 16 inputs
// costs more time than its int8 saves.
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_gate_up_int8(
    constant JetMoeParams &p [[buffer(0)]], device const char *codes [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wg [[buffer(3)]],
    device const uchar *wu [[buffer(4)]], device uint4 *mid [[buffer(5)]], device const uint *grouped [[buffer(6)]],
    device const float2 *scales [[buffer(7)]], device float4 *mid_scales [[buffer(8)]],
    device const bfloat *x [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr bool WIDE = JetInt8<P>::HALVES;
  threadgroup JetInt8Scales<P> stage[WIDE ? 1 : 4];
  threadgroup float4 part[WIDE ? 3 * 32 * 8 : 1];
  const uint4 tile = tiles[group.y];
  const auto token = [&](uint m) { return grouped[tile.y + m] / JET_MOE_K; };
  const uint n0 = (WIDE ? group.x : group.x * 4 + sg) * JET_TILE_N;
  device const uchar *g = wg + ulong(tile.x) * p.gate_exp_bytes, *u = wu + ulong(tile.x) * p.up_exp_bytes;
  const auto run = [&](auto rows) {
    constexpr uint R = decltype(rows)::value;
    if constexpr (WIDE) {
      jet_packed_gate_up<P, R>([&](uint m) { return x + ulong(token(m)) * JET_MOE_D; }, tile.z, g, u, n0, part, sg,
                               lane, [&](auto value_at) { jet_int8_mid<R>(mid, mid_scales, group.y, n0, lane, value_at); });
    } else {
      constexpr uint S = JET_MOE_D / 256;
      const JetScatteredRows at(codes, scales, tile.z, JET_MOE_D / 32, lane, token);
      const ulong from = ulong(n0 / 32) * S * P::RECORD;
      JetSums<R> gate, up;
      jet_int8_sums<P, R>(at, g + from, uint2(0, S), lane, stage[sg], gate);
      jet_int8_sums<P, R>(at, u + from, uint2(0, S), lane, stage[sg], up);
      jet_int8_mid<R>(mid, mid_scales, group.y, n0, lane,
                      [&](uint q) { return gate.v[q] / (1.0f + exp(-gate.v[q])) * up.v[q]; });
    }
  };
  if (tile.z <= 16) run(integral_constant<uint, 16>());
  else run(integral_constant<uint, 32>());
}

template <class P, uint R, class Out>
inline void jet_int8_down(device const uint4 *mid, device const float4 *mid_scales, uint t, uint rows,
                          device const uchar *w, uint n0, device Out *out, ulong first, uint lane,
                          threadgroup JetInt8Scales<P> &stage) {
  JetSums<R> sums;
  jet_int8_sums<P, R>(JetTileRows(mid, mid_scales, t, JET_MOE_I / 32, lane),
                      w + ulong(n0 / 32) * (JET_MOE_I / 256) * P::RECORD, uint2(0, JET_MOE_I / 256), lane, stage, sums);
  jet_each<R>(rows, JET_TILE_N, lane, [&](uint q) { return sums.v[q]; }, [&](uint m, uint n, float v) {
    out[(first + m) * JET_MOE_D + n0 + n] = Out(v);
  });
}

// Indirect threadgroups args[3..5], 128 threads.
// Buffers: 0 JetMoeParams, 1 mid codes, 2 tiles, 3 down_exps, 4 expert_out bf16[M*8, 2048] (by position), 5 mid scales.
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_down_int8(
    constant JetMoeParams &p [[buffer(0)]], device const uint4 *mid [[buffer(1)]],
    device const uint4 *tiles [[buffer(2)]], device const uchar *wd [[buffer(3)]], device bfloat *out [[buffer(4)]],
    device const float4 *mid_scales [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetInt8Scales<P> stage[4];
  const uint4 tile = tiles[group.y];
  const uint n0 = (group.x * 4 + sg) * JET_TILE_N;
  device const uchar *w = wd + ulong(tile.x) * p.down_exp_bytes;
  if (tile.z <= 16)
    jet_int8_down<P, 16>(mid, mid_scales, group.y, tile.z, w, n0, out, tile.y, lane, stage[sg]);
  else jet_int8_down<P, 32>(mid, mid_scales, group.y, tile.z, w, n0, out, tile.y, lane, stage[sg]);
}
#define JET_INSTANTIATE_INT8(P, f)                                                                          \
  template [[host_name("jet_tmoe_gate_up_int8_" #f)]] [[kernel]] decltype(jet_tmoe_gate_up_int8<P>)         \
      jet_tmoe_gate_up_int8<P>;                                                                             \
  template [[host_name("jet_tmoe_down_int8_" #f)]] [[kernel]] decltype(jet_tmoe_down_int8<P>)               \
      jet_tmoe_down_int8<P>;
JET_PACKED_EXPERTS(JET_INSTANTIATE_INT8)

// Shared expert. Threadgroups (16, ceil(M / 32)) for both halves, 128 threads. Each simdgroup of the first takes a
// quarter of K, or the few tiles would leave most of the GPU idle.
// Buffers: 0 JetMoeParams, 1 codes of x by row, 2 gate_shexp, 3 up_shexp, 4 mid codes, 5 scales of x, 6 mid scales; mid
// has ceil(M / 32) tiles.
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_shared_gate_up_int8(
    constant JetMoeParams &p [[buffer(0)]], device const char *codes [[buffer(1)]],
    device const uchar *wg [[buffer(2)]], device const uchar *wu [[buffer(3)]], device uint4 *mid [[buffer(4)]],
    device const float2 *scales [[buffer(5)]], device float4 *mid_scales [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetInt8Scales<P> stage[4];
  threadgroup JetSums<32> part[3 * 32][2];
  const uint m0 = group.y * 32, n0 = group.x * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_I) return;
  const JetScatteredRows x(codes, scales, min(32u, p.rows - m0), JET_MOE_D / 32, lane,
                           [&](uint m) { return m0 + m; });
  const uint2 span = jet_span(JET_MOE_D / 256, sg, 4);
  const ulong from = ulong(group.x) * (JET_MOE_D / 256) * P::RECORD;
  JetSums<32> g, u;
  jet_int8_sums<P, 32>(x, wg + from, span, lane, stage[sg], g);
  jet_int8_sums<P, 32>(x, wu + from, span, lane, stage[sg], u);
  if (sg != 0) { part[(sg - 1) * 32 + lane][0] = g; part[(sg - 1) * 32 + lane][1] = u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const auto whole = [&](thread const JetSums<32> &own, uint of, uint q) {
    return own.v[q] + part[lane][of].v[q] + part[32 + lane][of].v[q] + part[64 + lane][of].v[q];
  };
  jet_int8_mid<32>(mid, mid_scales, group.y, n0, lane, [&](uint q) {
    const float4 gate = whole(g, 0, q);
    return gate / (1.0f + exp(-gate)) * whole(u, 1, q);
  });
}
// Buffers: 0 JetMoeParams, 1 mid codes, 2 down_shexp, 3 shared_out f32[M, 2048], 4 mid scales.
template <class P>
[[kernel, max_total_threads_per_threadgroup(JET_TILE_THREADS)]] void jet_tmoe_shared_down_int8(
    constant JetMoeParams &p [[buffer(0)]], device const uint4 *mid [[buffer(1)]],
    device const uchar *wd [[buffer(2)]], device float *out [[buffer(3)]],
    device const float4 *mid_scales [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup JetInt8Scales<P> stage[4];
  const uint m0 = group.y * 32, n0 = (group.x * 4 + sg) * JET_TILE_N;
  if (m0 >= p.rows || n0 >= JET_MOE_D) return;
  jet_int8_down<P, 32>(mid, mid_scales, group.y, min(32u, p.rows - m0), wd, n0, out, m0, lane, stage[sg]);
}
#define JET_INSTANTIATE_SHARED_INT8(P, f)                                                                         \
  template [[host_name("jet_tmoe_shared_gate_up_int8_" #f)]] [[kernel]] decltype(jet_tmoe_shared_gate_up_int8<P>) \
      jet_tmoe_shared_gate_up_int8<P>;                                                                            \
  template [[host_name("jet_tmoe_shared_down_int8_" #f)]] [[kernel]] decltype(jet_tmoe_shared_down_int8<P>)       \
      jet_tmoe_shared_down_int8<P>;
JET_INSTANTIATE_SHARED_INT8(JetPQ8_0, q8_0) JET_INSTANTIATE_SHARED_INT8(JetPQ4_K, q4_k)
JET_INSTANTIATE_SHARED_INT8(JetPQ5_K, q5_k) JET_INSTANTIATE_SHARED_INT8(JetPQ6_K, q6_k)
