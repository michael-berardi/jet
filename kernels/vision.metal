// Qwen4 vision tower. Patches are in 2x2-merge-block-major order. Linear layers run elsewhere:
// patchify -> (patch proj + bias) + positions -> 27 x [layernorm, (qkv), qkv_prepare, attention,
// (out), add, layernorm, (up), gelu_tanh, (down), add] -> layernorm -> (mm.0) -> gelu_erf -> (mm.2).
#define JET_OPS_HELPERS_ONLY
#include "ops_common.metal"

typedef struct { jet_u32 grid_width, grid_height, tokens, padded_tokens; } JetVisionParams;

constant uint JET_V_HIDDEN = 1152, JET_V_HEADS = 16, JET_V_HEAD = 72, JET_V_QK = 80;

inline uint2 jet_vision_position(uint token, uint width) {  // (row, col)
    const uint block = token / 4, inner = token % 4, bw = width / 2;
    return uint2((block / bw) * 2 + inner / 2, (block % bw) * 2 + inner % 2);
}

// 0 RGB8 pixels (H, W, 3), 1 patches bf16 [tokens][1536], 2 params. threads = (1536, tokens).
kernel void jet_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant JetVisionParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint2 at = jet_vision_position(gid.y, p.grid_width);
    const uint channel = gid.x / 512, within = gid.x % 256;
    const ulong pixel = (ulong(at.x * 16 + within / 16) * (p.grid_width * 16) + at.y * 16 + within % 16) * 3 + channel;
    patches[ulong(gid.y) * 1536 + gid.x] = bfloat(float(pixels[pixel]) * (1.0f / 127.5f) - 1.0f);
}

// 0 table bf16 [2304][1152], 1 pos out f32 [tokens][1152], 2 rope cos f32 [tokens][72], 3 sin,
// 4 params. threads = (1152, tokens).
kernel void jet_vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *out [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant JetVisionParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x, token = gid.y;
    const uint2 at = jet_vision_position(token, p.grid_width);
    const uint2 size = uint2(p.grid_height, p.grid_width);
    const float2 source = float2(size.x > 1 ? float(at.x) * 47.0f / float(size.x - 1) : 0.0f,
                                 size.y > 1 ? float(at.y) * 47.0f / float(size.y - 1) : 0.0f);
    const float2 lower = floor(source);
    float value = 0.0f;
    for (uint h = 0; h < 2; ++h) {
        for (uint w = 0; w < 2; ++w) {
            const float2 tap = lower + float2(h, w);
            const float2 weight = max(1.0f - fabs(source - tap), 0.0f);
            const uint2 i = uint2(clamp(tap, 0.0f, 47.0f));
            value += weight.x * weight.y * float(table[(ulong(i.x) * 48 + i.y) * JET_V_HIDDEN + d]);
        }
    }
    out[ulong(token) * JET_V_HIDDEN + d] = value;
    if (d < JET_V_HEAD) {
        const float inverse = pow(10000.0f, -float(2 * (d % 18)) / 36.0f);
        const float angle = float(((d / 18) & 1) ? at.y : at.x) * inverse;
        rope_cos[ulong(token) * JET_V_HEAD + d] = cos(angle);
        rope_sin[ulong(token) * JET_V_HEAD + d] = sin(angle);
    }
}

// LayerNorm (eps 1e-6). 0 x, 1 weight f32 [cols], 2 bias f32 [cols], 3 out, 4 JetLinearParams
// {M rows, K cols, in_stride, row_stride}. threadgroups = M.
kernel void jet_vision_layernorm(
    device const bfloat *src [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *dst [[buffer(3)]],
    constant JetLinearParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float partial[64];
    device const bfloat *in = src + ulong(row) * p.in_stride;
    float sum = 0.0f;
    for (uint d = tid; d < p.K; d += tgs) sum += float(in[d]);
    const float mean = jet_tg_sum(sum, lane, sg, nsg, partial) / float(p.K);
    float var = 0.0f;
    for (uint d = tid; d < p.K; d += tgs) { float x = float(in[d]) - mean; var += x * x; }
    const float inv = rsqrt(jet_tg_sum(var, lane, sg, nsg, partial) / float(p.K) + 1e-6f);
    for (uint d = tid; d < p.K; d += tgs)
        dst[ulong(row) * p.row_stride + d] = bfloat((float(in[d]) - mean) * inv * weight[d] + bias[d]);
}

// 0 qkv bf16 [tokens][3456], 1 cos, 2 sin, 3 Q [16][padded][80], 4 K [16][padded][80],
// 5 V [16][padded][72], 6 params. threads = (16 * 80, padded_tokens).
kernel void jet_vision_qkv_prepare(
    device const bfloat *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device bfloat *queries [[buffer(3)]],
    device bfloat *keys [[buffer(4)]],
    device bfloat *values [[buffer(5)]],
    constant JetVisionParams &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint head = gid.x / JET_V_QK, d = gid.x % JET_V_QK, token = gid.y;
    const ulong row = ulong(head) * p.padded_tokens + token;
    float q = 0.0f, k = 0.0f;
    if (token < p.tokens && d < JET_V_HEAD) {
        device const bfloat *src = qkv + ulong(token) * 3 * JET_V_HIDDEN + head * JET_V_HEAD;
        const uint other = d < 36 ? d + 36 : d - 36;
        const float c = rope_cos[ulong(token) * JET_V_HEAD + d];
        const float s = (d < 36 ? -1.0f : 1.0f) * rope_sin[ulong(token) * JET_V_HEAD + d];
        q = float(src[d]) * c + float(src[other]) * s;
        k = float(src[JET_V_HIDDEN + d]) * c + float(src[JET_V_HIDDEN + other]) * s;
    }
    queries[row * JET_V_QK + d] = bfloat(q);
    keys[row * JET_V_QK + d] = bfloat(k);
    if (d < JET_V_HEAD)
        values[row * JET_V_HEAD + d] = token < p.tokens
            ? qkv[ulong(token) * 3 * JET_V_HIDDEN + 2 * JET_V_HIDDEN + head * JET_V_HEAD + d]
            : bfloat(0.0f);
}

// Dense bidirectional attention, scale 1/sqrt(72). Lane l < 18 owns dims 4l..4l+3 (SIMD width 32).
// 0 Q, 1 K, 2 V, 3 out bf16 [tokens][16][72], 4 params. threadgroups = (16, tokens), 256 threads.
kernel void jet_vision_attention(
    device const bfloat *queries [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant JetVisionParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float4 parts[8][32];
    threadgroup float tops[8], sums[8];
    const uint head = group.x, token = group.y;
    const ulong base = ulong(head) * p.padded_tokens;
    const bool active = lane < 18;
    float4 q = 0.0f, acc = 0.0f;
    if (active) q = float4(bfloat4(*(device const packed_bfloat4 *)(queries + (base + token) * JET_V_QK + lane * 4)));
    float top = -FLT_MAX, sum = 0.0f;
    for (uint t = sg; t < p.tokens; t += nsg) {
        float4 k = 0.0f, v = 0.0f;
        if (active) {
            k = float4(bfloat4(*(device const packed_bfloat4 *)(keys + (base + t) * JET_V_QK + lane * 4)));
            v = float4(bfloat4(*(device const packed_bfloat4 *)(values + (base + t) * JET_V_HEAD + lane * 4)));
        }
        const float score = simd_sum(dot(q, k)) * rsqrt(72.0f);
        float keep = 1.0f;
        if (score > top) { keep = exp(top - score); top = score; }
        const float w = exp(score - top);
        acc = acc * keep + w * v;
        sum = sum * keep + w;
    }
    parts[sg][lane] = acc;
    if (lane == 0) { tops[sg] = top; sums[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || !active) return;
    float best = -FLT_MAX;
    for (uint i = 0; i < nsg; ++i) best = max(best, tops[i]);
    float4 total = 0.0f;
    float mass = 0.0f;
    for (uint i = 0; i < nsg; ++i) {
        if (sums[i] == 0.0f) continue;
        const float w = exp(tops[i] - best);
        total += w * parts[i][lane];
        mass += w * sums[i];
    }
    *(device packed_bfloat4 *)(out + (ulong(token) * JET_V_HEADS + head) * JET_V_HEAD + lane * 4) =
        bfloat4(total / mass);
}

// dst += src + bias. 0 dst, 1 src, 2 bias f32 [cols] (zeros if already applied), 3 cols (uint).
// threads = (cols, rows).
template <typename T>
kernel void jet_vision_add_t(device T *dst [[buffer(0)]], device const bfloat *src [[buffer(1)]],
                             device const float *bias [[buffer(2)]], constant uint &cols [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]])
{
    const ulong i = ulong(gid.y) * cols + gid.x;
    dst[i] = T(float(dst[i]) + float(src[i]) + bias[gid.x]);
}
template [[host_name("jet_vision_add_bias")]] kernel decltype(jet_vision_add_t<bfloat>) jet_vision_add_t<bfloat>;
template [[host_name("jet_vision_add_bias_f32")]] kernel decltype(jet_vision_add_t<float>) jet_vision_add_t<float>;

// threads = element count
kernel void jet_vision_gelu_tanh(device const bfloat *src [[buffer(0)]], device bfloat *dst [[buffer(1)]],
                                 uint i [[thread_position_in_grid]])
{
    const float x = float(src[i]);
    dst[i] = bfloat(0.5f * x * (1.0f + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -20.0f, 20.0f))));
}
kernel void jet_vision_gelu_erf(device const bfloat *src [[buffer(0)]], device bfloat *dst [[buffer(1)]],
                                uint i [[thread_position_in_grid]])
{
    const float x = float(src[i]), z = fabs(x) * 0.7071067812f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float erf_value = copysign(1.0f - poly * exp(-z * z), x);
    dst[i] = bfloat(0.5f * x * (1.0f + erf_value));
}
