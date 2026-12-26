// Repacks GGUF tensors into the 32-row interleaved layout of quant_gguf.h, bit for bit and in the same number of bytes.
//
// jet_repack_<fmt>  threads (32, ceil(N / 32) * (K / 256)), threadgroup (32, 1) or larger
// Buffers: 0 JetLinearParams (N rows and K inputs; an expert tensor [E, N, K] goes in as E N rows), 1 raw GGUF tensor,
//          2 packed tensor, jet_packed_bytes(fmt, N, K) bytes at a multiple of 16. The buffers must not overlap.
// N is a uint: more than 2^32 records or rows need several dispatches. Thread x writes slot x of a record.
#include <metal_stdlib>
#include "quant_gguf.h"
using namespace metal;

// The 256-input piece of the lane's row j, or null past the last row, which packs as zeros.
struct JetRawRows {
  device const uchar *at[4];
  uint live;  // how many of the four rows exist
};
template <class T, class Fn> inline T jet_or4(JetRawRows raw, Fn fn) {  // or of fn(row's piece, j) over the live rows
  T v = T(0);
#pragma unroll
  for (uint j = 0; j < 4; ++j)
    if (j < raw.live) v |= fn(raw.at[j], j);
  return v;
}
inline uint jet_u16(device const uchar *p) { return *(device const ushort *)p; }
template <class T> inline void jet_put(device uchar *rec, uint offset, uint index, T v) {
  ((device T *)(rec + offset))[index] = v;
}
// d plane at `offset` from the halves at byte `from` of the rows.
inline void jet_put_halves(device uchar *rec, uint offset, uint index, uint from, JetRawRows raw) {
  jet_put(rec, offset, index, ushort4(jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
    return select(uint4(0), uint4(jet_u16(p + from)), uint4(0, 1, 2, 3) == j);
  })));
}
// Nibble i of bytes p[0 .. 3] and of p[0 .. 3] >> 4 (half = 1): four 4-bit codes, one per byte.
inline uint jet_nibbles(device const uchar *p, uint half_) { return (jet_ld32(p) >> (4 * half_)) & 0x0F0F0F0Fu; }

template <class P> struct JetRepack;
template <> struct JetRepack<JetPQ8_0> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      const uint at = 32 * g + 4 * y + l;
      const auto word = [&](uint half_) {
        return jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
          return select(uint4(0), uint4(jet_ld32(p + 34 * g + 2 + 8 * l + 4 * half_)), uint4(0, 1, 2, 3) == j);
        });
      };
      const uint4 a = word(0), b = word(1);
      jet_put(rec, 512, 2 * at, uint4(a.x, b.x, a.y, b.y));
      jet_put(rec, 512, 2 * at + 1, uint4(a.z, b.z, a.w, b.w));
      if (l == 0) jet_put_halves(rec, 0, 8 * g + y, 34 * g, raw);
    }
  }
};
template <> struct JetRepack<JetPQ4_0> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      jet_put(rec, 512, 32 * g + 4 * y + l, jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
        device const uchar *q = p + 18 * g + 2 + 8 * (l % 2);  // inputs 16 on are the high nibbles
        const uint codes = jet_nibbles(q, l / 2) | jet_nibbles(q + 4, l / 2) << 4;
        return select(uint4(0), uint4(codes), uint4(0, 1, 2, 3) == j);
      }));
      if (l == 0) jet_put_halves(rec, 0, 8 * g + y, 18 * g, raw);
    }
  }
};
// Six-bit scale (or min, half_ = 1) of sub-block g.
inline uint jet_k4_field(device const uchar *s, uint g, uint half_) {
  if (g < 4) return s[g + 4 * half_] & 63;
  const uint low = half_ ? s[g + 4] >> 4 : s[g + 4] & 15;
  return low | (uint(s[g - 4 + 4 * half_]) >> 6) << 4;
}
inline void jet_repack_k4(JetRawRows raw, device uchar *rec, uint y, uint l, uint codes, uint fifths) {
#pragma unroll
  for (uint g = 0; g < 8; ++g) {
    const uint at = 32 * g + 4 * y + l;
    jet_put(rec, 512, at, jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
      device const uchar *q = p + codes + g / 2 * 32 + 8 * l;
      return select(uint4(0), uint4(jet_nibbles(q, g % 2) | jet_nibbles(q + 4, g % 2) << 4), uint4(0, 1, 2, 3) == j);
    }));
    if (fifths != 0)
      jet_put(rec, 4608, at, jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        const uint2 f = (jet_ld64(p + fifths + 8 * l) >> g) & 0x01010101u;
        return (f.x | f.y << 1) << (2 * j);
      }));
    if (l != 0) continue;
    const auto fields = [&](uint half_) {
      return jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        return jet_k4_field(p + 4, g, half_) << (6 * j);
      });
    };
    const uint mins = fields(1);
    jet_put(rec, 128, 8 * g + y, fields(0) | mins << 24);
    jet_put(rec, 384, 8 * g + y, ushort(mins >> 8));
  }
  if (l != 0) return;
  jet_put_halves(rec, 0, y, 0, raw);
  jet_put_halves(rec, 64, y, 2, raw);
}
template <> struct JetRepack<JetPQ4_K> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) { jet_repack_k4(raw, rec, y, l, 16, 0); }
};
template <> struct JetRepack<JetPQ5_K> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) { jet_repack_k4(raw, rec, y, l, 48, 16); }
};
template <> struct JetRepack<JetPQ6_K> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      const uint at = 32 * g + 4 * y + l, part = g / 4, t = g % 4;
      jet_put(rec, 576, at, jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
        device const uchar *q = p + 64 * part + 32 * (t & 1) + 8 * l;
        const uint codes = jet_nibbles(q, t >> 1) | jet_nibbles(q + 4, t >> 1) << 4;
        return select(uint4(0), uint4(codes), uint4(0, 1, 2, 3) == j);
      }));
      jet_put(rec, 4672, at, jet_or4<uint2>(raw, [&](device const uchar *p, uint j) {
        const uint2 f = (jet_ld64(p + 128 + 32 * part + 8 * l) >> (2 * t)) & 0x03030303u;
        return select(uint2(0), uint2((f.x | f.y << 2) << (4 * (j % 2))), uint2(0, 1) == j / 2);
      }));
      if (l % 2 == 0)
        jet_put(rec, 64, 2 * (8 * g + y) + l / 2, jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
          return uint(p[192 + 2 * g + l / 2]) << (8 * j);
        }));
    }
    if (l == 0) jet_put_halves(rec, 0, y, 208, raw);
  }
};
template <> struct JetRepack<JetPIQ4_XS> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      jet_put(rec, 256, 32 * g + 4 * y + l, jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
        // Codes 8 l .. 8 l + 7 lie one to a byte, in the low nibbles for l < 2.
        uint2 q = (jet_ld64(p + 8 + 16 * g + 8 * (l % 2)) >> (4 * (l / 2))) & 0x0F0F0F0Fu;
        q = (q | q >> 4) & 0x00FF00FFu;
        q = (q | q >> 8) & 0x0000FFFFu;
        return select(uint4(0), uint4(q.x | q.y << 16), uint4(0, 1, 2, 3) == j);
      }));
      if (l != 0) continue;
      jet_put(rec, 64, 8 * g + y, ushort(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        return ((uint(p[4 + g / 2]) >> (4 * (g % 2))) & 15) << (4 * j);
      })));
      jet_put(rec, 192, 8 * g + y, uchar(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        return ((jet_u16(p + 2) >> (2 * g)) & 3) << (2 * j);
      })));
    }
    if (l == 0) jet_put_halves(rec, 0, y, 0, raw);
  }
};
// Two bytes for each row at byte `from`, as the ushort4 of rows.
inline void jet_put_shorts(device uchar *rec, uint offset, uint index, uint from, JetRawRows raw) {
  jet_put_halves(rec, offset, index, from, raw);
}
inline uint jet_or_bytes(JetRawRows raw, uint from) {
  return jet_or4<uint>(raw, [&](device const uchar *p, uint j) { return uint(p[from]) << (8 * j); });
}
template <> struct JetRepack<JetPIQ3_S> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      const uint slot = 4 * y + l, at = 32 * g + slot;
      jet_put_shorts(rec, 1472, at, 2 + 8 * g + 2 * l, raw);
      jet_put(rec, 448, at, jet_or_bytes(raw, 74 + 4 * g + l));
      jet_put(rec, 192, 8 * slot + g, uchar(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        return ((uint(p[66 + g]) >> (2 * l)) & 3) << (2 * j);
      })));
      if (l == 0)
        jet_put(rec, 64, 8 * y + g, ushort(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
          return ((uint(p[106 + g / 2]) >> (4 * (g % 2))) & 15) << (4 * j);
        })));
    }
    if (l == 0) jet_put_halves(rec, 0, y, 0, raw);
  }
};
// The scale nibbles of iq2_s and iq2_xs, from the byte of group g at `from` + g.
inline void jet_repack_sixteenths(JetRawRows raw, device uchar *rec, uint g, uint y, uint l, uint from) {
  if (l % 2 != 0) return;
  jet_put(rec, 64, 8 * (2 * y + l / 2) + g, ushort(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
    return ((uint(p[from + g]) >> (2 * l)) & 15) << (4 * j);
  })));
}
template <> struct JetRepack<JetPIQ2_S> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      const uint slot = 4 * y + l;
      jet_put(rec, 576, 32 * g + slot, uint2(jet_or_bytes(raw, 2 + 4 * g + l), jet_or_bytes(raw, 34 + 4 * g + l)));
      jet_put(rec, 320, 8 * slot + g, uchar(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        return ((uint(p[66 + g]) >> (2 * l)) & 3) << (2 * j);
      })));
      jet_repack_sixteenths(raw, rec, g, y, l, 74);
    }
    if (l == 0) jet_put_halves(rec, 0, y, 0, raw);
  }
};
template <> struct JetRepack<JetPIQ2_XS> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      jet_put_shorts(rec, 320, 32 * g + 4 * y + l, 2 + 8 * g + 2 * l, raw);
      jet_repack_sixteenths(raw, rec, g, y, l, 66);
    }
    if (l == 0) jet_put_halves(rec, 0, y, 0, raw);
  }
};
// Sign codes and scales of iq3_xxs and iq2_xxs, from the word of group g at `from` + step g.
inline void jet_repack_aux(JetRawRows raw, device uchar *rec, uint g, uint y, uint l, uint from, uint step) {
  jet_put(rec, 64, 32 * g + 4 * y + l, jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
    const uint aux = jet_ld32(p + from + step * g);
    return ((aux >> (7 * l)) & 127) << (7 * j) | (j == l ? aux & 0xF0000000u : 0u);
  }));
}
template <> struct JetRepack<JetPIQ3_XXS> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      jet_put_shorts(rec, 1088, 32 * g + 4 * y + l, 2 + 8 * g + 2 * l, raw);
      jet_repack_aux(raw, rec, g, y, l, 66, 4);
    }
    if (l == 0) jet_put_halves(rec, 0, y, 0, raw);
  }
};
template <> struct JetRepack<JetPIQ2_XXS> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      jet_put(rec, 1088, 32 * g + 4 * y + l, jet_or_bytes(raw, 2 + 8 * g + l));
      jet_repack_aux(raw, rec, g, y, l, 6, 8);
    }
    if (l == 0) jet_put_halves(rec, 0, y, 0, raw);
  }
};
template <> struct JetRepack<JetPIQ1_M> {
  static void run(JetRawRows raw, device uchar *rec, uint y, uint l) {
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      const uint slot = 4 * y + l;
      jet_put(rec, 768, 32 * g + slot, jet_or_bytes(raw, 4 * g + l));
      jet_put(rec, 256, 8 * slot + g, ushort(jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
        return ((uint(p[32 + 2 * g + l / 2]) >> (4 * (l % 2))) & 15) << (4 * j);
      })));
    }
    if (l % 2 == 0) {
      const auto twelve = [&](uint g) {  // the four rows' 3-bit scales of group g, half h
        return jet_or4<uint>(raw, [&](device const uchar *p, uint j) {
          return ((jet_u16(p + 48 + g / 2 * 2) >> (6 * (g % 2) + 3 * (l / 2))) & 7) << (3 * j);
        });
      };
      const uint last = twelve(6) | twelve(7) << 12;
      jet_put(rec, 64, 2 * y + l / 2, packed_uint3(twelve(0) | twelve(1) << 12 | last << 24,
                                                   twelve(2) | twelve(3) << 12 | (last >> 8) << 24,
                                                   twelve(4) | twelve(5) << 12 | (last >> 16) << 24));
    }
    if (l == 0)
      jet_put(rec, 0, y, ushort4(jet_or4<uint4>(raw, [&](device const uchar *p, uint j) {
        const uint d = jet_u16(p + 48) >> 12 | jet_u16(p + 50) >> 12 << 4 | jet_u16(p + 52) >> 12 << 8 |
                       jet_u16(p + 54) >> 12 << 12;
        return select(uint4(0), uint4(d), uint4(0, 1, 2, 3) == j);
      })));
  }
};

// The 256-input pieces, of BB bytes in the file, of the rows that slot (y, l) of record `at` holds.
inline JetRawRows jet_raw_rows(constant JetLinearParams &p, device const uchar *raw, uint at, uint y, uint BB) {
  const uint records = p.K / 256;
  const ulong row = ulong(at / records) * 32 + y;
  JetRawRows rows;
  rows.live = row < p.N ? min(uint((p.N - uint(row) + 7) / 8), 4u) : 0;
#pragma unroll
  for (uint j = 0; j < 4; ++j) rows.at[j] = raw + ((row + 8 * j) * records + at % records) * BB;
  return rows;
}
template <class P>
[[kernel]] void jet_repack(constant JetLinearParams &p [[buffer(0)]], device const uchar *raw [[buffer(1)]],
                           device uchar *packed [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
  const uint y = id.x / 4, l = id.x % 4;
  if (id.x >= 32 || id.y >= (p.N + 31) / 32 * (p.K / 256)) return;
  JetRepack<P>::run(jet_raw_rows(p, raw, id.y, y, P::BB), packed + ulong(id.y) * P::RECORD, y, l);
}
#define JET_INSTANTIATE(P, f) \
  template [[host_name("jet_repack_" #f)]] [[kernel]] decltype(jet_repack<P>) jet_repack<P>;
JET_PACKED_FORMATS(JET_INSTANTIATE)

// A raw Q8_0 tensor to packed q4_0, rounded as GGML quantizes to Q4_0: each 32 inputs to 16 levels from their largest.
// Grid and buffers of jet_repack_<fmt>; the result has jet_packed_bytes(q4_0, N, K) bytes, 9 / 17 of the input's.
kernel void jet_repack_q8_to_q4_0(constant JetLinearParams &p [[buffer(0)]], device const uchar *raw [[buffer(1)]],
                                  device uchar *packed [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
  const uint y = id.x / 4, l = id.x % 4;
  if (id.x >= 32 || id.y >= (p.N + 31) / 32 * (p.K / 256)) return;
  const JetRawRows rows = jet_raw_rows(p, raw, id.y, y, 272);
  device uchar *rec = packed + ulong(id.y) * JetPQ4_0::RECORD;
#pragma unroll
  for (uint g = 0; g < 8; ++g) {
    half4 d = 0.0h;
    uint4 codes = 0;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      if (j >= rows.live) continue;
      device const uchar *q = rows.at[j] + 34 * g;
      int most = 0;  // the first of the largest magnitudes, with its sign
#pragma unroll
      for (uint i = 0; i < 32; ++i) {
        const int v = as_type<char>(q[2 + i]);
        if (abs(v) > abs(most)) most = v;
      }
      d[j] = half(float(*(device const half *)q) * float(most) / -8.0f);
      if (most == 0) { codes[j] = 0x88888888u; continue; }
#pragma unroll
      for (uint i = 0; i < 8; ++i) {
        const float v = float(as_type<char>(q[2 + 8 * l + i])) * (-8.0f / float(most));
        codes[j] |= uint(min(15.0f, floor(v + 8.5f))) << (8 * (i % 4) + 4 * (i / 4));
      }
    }
    jet_put(rec, 512, 32 * g + 4 * y + l, codes);
    if (l == 0) jet_put(rec, 0, 8 * g + y, d);
  }
}

// F32 to BF16, ties to even. Threads (K / 4, N). Buffers: 0 JetLinearParams (N rows, K a multiple of 4), 1 f32[N, K],
// 2 bf16[N, K].
kernel void jet_repack_f32_to_bf16(constant JetLinearParams &p [[buffer(0)]], device const float4 *from [[buffer(1)]],
                                   device bfloat4 *to [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.K / 4 || id.y >= p.N) return;
  const ulong at = ulong(id.y) * (p.K / 4) + id.x;
  to[at] = bfloat4(from[at]);
}
