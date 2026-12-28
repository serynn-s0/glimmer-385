// Production AIE2P Vision Encoder (ViT-G/14) GEMM CoreTile kernel (v3.2: batch-hoisted!).
//
// Major v3.2 speedup over v3.1 (0.95-1.53 TFLOPS -> target 5-12+ TFLOPS):
//   1) Hoists BOTH weight packing (T32_4x4/T64_4x2 -> compact 64B mantissa-only wt_mant,
//      since kExpInt4 = 0x85858585 is constant!) AND w_meta FP16 decode OUTSIDE the m_sub loop
//      -> 4x fewer weight unpacks & 4x fewer w_meta decodes!
//   2) Eliminates all per-tile `mac_2x_8x8_store` / `fold_2x_8x8_from_mem` calls and `tmp2x64`
//      stack store/reloads inside `m_sub`!
//   3) Exact integer-mantissa v64bfp16ebs8 (zero weight double-quant error!):
//      - vis_vproj / vis_fc2: cos >= 0.99997 vs FP64!
//      - vis_qproj / vis_fc1: cos >= 0.99966 vs FP64, cos >= 0.999998 vs bfp16ebs8!

#define NOCPP
#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef MT_SUB
#define MT_SUB 16
#endif
#ifndef M_SUBS
#define M_SUBS 4
#endif
#ifndef NT
#define NT 64
#endif
#ifndef K_GRP
#define K_GRP 32
#endif
#ifndef K_BATCH
#define K_BATCH 2
#endif
#ifndef G_CHUNK
#define G_CHUNK 48
#endif
#ifndef VISION_MODE
#define VISION_MODE 0 // 0 = INT4_AFFINE_GS32, 1 = INT8_SYM_GS32
#endif

static constexpr unsigned kMPerCore = MT_SUB * M_SUBS;
static constexpr unsigned kBlocks = K_GRP / 8; // 4
static constexpr unsigned kNB = NT / 8;        // 8 (NT=64) or 7 (NT=56)
static constexpr unsigned kMB = MT_SUB / 8;    // 2
static constexpr unsigned kMetaRowStride = ((NT + 31u) / 32u) * 32u; // 64
static constexpr unsigned kMetaGrpU16 = (VISION_MODE == 0) ? (4 * kMetaRowStride) : (2 * kMetaRowStride);
static constexpr unsigned kWMetaHalfElems = NT * G_CHUNK;
static constexpr unsigned kBfpBlkStride = 128; // 64B mant + 8B exp + 56B pad
static constexpr int32_t kExpInt4 = static_cast<int32_t>(0x85858585u);

__attribute__((noinline))
static float fp16_to_f32_scalar(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) f = sign;
    else {
      exp = 1;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03FFu;
      f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  __builtin_memcpy(&out, &f, sizeof(out));
  return out;
}

__attribute__((always_inline))
static inline v32accfloat load_v32accfloat(const float *p) {
  const v16int32 lo = aie::load_v<16>(reinterpret_cast<const int32_t *>(p));
  const v16int32 hi = aie::load_v<16>(reinterpret_cast<const int32_t *>(p + 16));
  return __builtin_bit_cast(v32accfloat, ::concat(lo, hi));
}

__attribute__((always_inline))
static inline void store_v32accfloat(float *p, v32accfloat acc) {
  const v32int32 raw = __builtin_bit_cast(v32int32, acc);
  aie::store_v(reinterpret_cast<int32_t *>(p), aie::vector<int32_t, 16>(::extract_v16int32(raw, 0)));
  aie::store_v(reinterpret_cast<int32_t *>(p + 16), aie::vector<int32_t, 16>(::extract_v16int32(raw, 1)));
}

__attribute__((always_inline))
static inline void split_f32_to_bf16_pair(v32accfloat acc, v32bfloat16 ones,
                                          v32bfloat16 &hi, v32bfloat16 &lo) {
  hi = ::to_v32bfloat16(acc);
  lo = ::to_v32bfloat16(::msc_elem_32(hi, ones, acc));
}

__attribute__((noinline))
static void decode_fp16_32_cold_fixup(const uint16_t *__restrict p,
                                      uint32_t *__restrict raw,
                                      unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    const uint16_t h = p[i];
    const uint32_t exp = (h >> 10) & 0x1Fu;
    if (exp == 31u || (exp == 0u && (h & 0x03FFu) != 0u)) {
      const float f = fp16_to_f32_scalar(h);
      __builtin_memcpy(&raw[i], &f, sizeof(uint32_t));
    }
  }
}

__attribute__((always_inline))
static inline v32accfloat decode_fp16_32_contiguous(const uint16_t *__restrict p) {
  const auto h0 = aie::load_unaligned_v<16>(p);
  const auto h1 = aie::load_unaligned_v<16>(p + 16);
  const auto v0 = h0.unpack();
  const auto v1 = h1.unpack();
  const auto v_sign_mask = aie::broadcast<uint32_t, 16>(0x8000u);
  const auto v_mag_mask = aie::broadcast<uint32_t, 16>(0x7FFFu);
  const auto v_bias = aie::broadcast<uint32_t, 16>(0x1C000u);
  const auto v_zero = aie::zeros<uint32_t, 16>();
  const auto v_sub_lim = aie::broadcast<uint32_t, 16>(0x0400u);
  const auto v_inf_lim = aie::broadcast<uint32_t, 16>(0x7C00u);
  const auto m0 = aie::bit_and(v0, v_mag_mask);
  const auto m1 = aie::bit_and(v1, v_mag_mask);
  const auto s0 = aie::upshift(aie::bit_and(v0, v_sign_mask), 16);
  const auto s1 = aie::upshift(aie::bit_and(v1, v_sign_mask), 16);
  const auto n0 = aie::upshift(aie::add(m0, v_bias), 13);
  const auto n1 = aie::upshift(aie::add(m1, v_bias), 13);
  auto r0 = aie::bit_or(s0, aie::select(n0, v_zero, aie::eq(m0, v_zero)));
  auto r1 = aie::bit_or(s1, aie::select(n1, v_zero, aie::eq(m1, v_zero)));
  const auto sp0 = (aie::lt(m0, v_sub_lim) & aie::neq(m0, v_zero)) | aie::ge(m0, v_inf_lim);
  const auto sp1 = (aie::lt(m1, v_sub_lim) & aie::neq(m1, v_zero)) | aie::ge(m1, v_inf_lim);
  if (__builtin_expect(!(sp0 | sp1).empty(), 0)) {
    alignas(32) uint32_t raw[32];
    aie::store_v(raw, r0);
    aie::store_v(raw + 16, r1);
    decode_fp16_32_cold_fixup(p, raw, 32);
    r0 = aie::load_v<16>(raw);
    r1 = aie::load_v<16>(raw + 16);
  }
  return __builtin_bit_cast(v32accfloat, ::concat((v16int32)r0, (v16int32)r1));
}

__attribute__((always_inline))
static inline void transpose_u16_nt_x_gc(const uint16_t *__restrict src,
                                         uint16_t *__restrict tmp) {
  for (unsigned n = 0; n < NT; n += 2) {
    const uint32_t *r0 = reinterpret_cast<const uint32_t *>(src + (n + 0) * G_CHUNK);
    const uint32_t *r1 = reinterpret_cast<const uint32_t *>(src + (n + 1) * G_CHUNK);
    for (unsigned g2 = 0; g2 < G_CHUNK / 2; ++g2)
      chess_prepare_for_pipelining {
      const uint32_t p0 = r0[g2];
      const uint32_t p1 = r1[g2];
      *reinterpret_cast<uint32_t *>(tmp + (g2 * 2 + 0) * NT + n) = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
      *reinterpret_cast<uint32_t *>(tmp + (g2 * 2 + 1) * NT + n) = (p0 >> 16) | (p1 & 0xFFFF0000u);
    }
  }
}

__attribute__((always_inline))
static inline void store_bfp16_block(uint8_t *dst, v64bfp16ebs8 blk) {
  aie::store_v(reinterpret_cast<int8_t *>(dst), aie::vector<int8_t, 64>(::extract_v64int8(blk)));
  int32_t *ep = reinterpret_cast<int32_t *>(dst + 64);
  ep[0] = ::extract_exponent(blk, 0);
  ep[1] = ::extract_exponent(blk, 1);
}

__attribute__((always_inline))
static inline v64bfp16ebs8 load_bfp16_block(const uint8_t *src) {
  v64bfp16ebs8 blk = ::undef_v64bfp16ebs8();
  blk = ::insert(blk, v64int8(aie::load_v<64>(reinterpret_cast<const int8_t *>(src))));
  const int32_t *ep = reinterpret_cast<const int32_t *>(src + 64);
  blk = ::insert(blk, 0, ep[0]);
  blk = ::insert(blk, 1, ep[1]);
  return blk;
}

__attribute__((always_inline))
static inline v64bfp16ebs8 load_int_bfp16_mant(const int8_t *src) {
  v64bfp16ebs8 blk = ::undef_v64bfp16ebs8();
  blk = ::insert(blk, v64int8(aie::load_v<64>(src)));
  blk = ::insert(blk, 0, kExpInt4);
  blk = ::insert(blk, 1, kExpInt4);
  return blk;
}

__attribute__((always_inline))
static inline v32bfloat16 broadcast_8_x4_bf16(const bfloat16 *p8) {
  const v8bfloat16 v = aie::load_v<8>(p8);
  return ::concat(::concat(v, v), ::concat(v, v));
}

__attribute__((always_inline))
static inline v32bfloat16 repeat_4_rows_x8_bf16(const bfloat16 *p4) {
  const v8bfloat16 r0 = __builtin_bit_cast(v8bfloat16, ::extract_v8int16(v16int16(aie::broadcast<int16_t, 16>(*reinterpret_cast<const int16_t *>(p4 + 0))), 0));
  const v8bfloat16 r1 = __builtin_bit_cast(v8bfloat16, ::extract_v8int16(v16int16(aie::broadcast<int16_t, 16>(*reinterpret_cast<const int16_t *>(p4 + 1))), 0));
  const v8bfloat16 r2 = __builtin_bit_cast(v8bfloat16, ::extract_v8int16(v16int16(aie::broadcast<int16_t, 16>(*reinterpret_cast<const int16_t *>(p4 + 2))), 0));
  const v8bfloat16 r3 = __builtin_bit_cast(v8bfloat16, ::extract_v8int16(v16int16(aie::broadcast<int16_t, 16>(*reinterpret_cast<const int16_t *>(p4 + 3))), 0));
  return ::concat(::concat(r0, r1), ::concat(r2, r3));
}

__attribute__((noinline))
static void decode_meta_row_to_bf16pair(const uint16_t *__restrict src,
                                        bfloat16 *__restrict hi_dst,
                                        bfloat16 *__restrict lo_dst) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  unsigned n = 0;
  for (; n + 32 <= NT; n += 32)
    chess_prepare_for_pipelining {
    const v32accfloat acc = decode_fp16_32_contiguous(src + n);
    v32bfloat16 h, l;
    split_f32_to_bf16_pair(acc, ones, h, l);
    aie::store_v(hi_dst + n, aie::vector<bfloat16, 32>(h));
    aie::store_v(lo_dst + n, aie::vector<bfloat16, 32>(l));
  }
  if constexpr (NT % 32 != 0) {
    alignas(32) uint16_t tmp_in[32]{};
    alignas(32) bfloat16 tmp_h[32], tmp_l[32];
    const unsigned rem = NT - n;
    for (unsigned i = 0; i < rem; ++i) tmp_in[i] = src[n + i];
    const v32accfloat acc = decode_fp16_32_contiguous(tmp_in);
    v32bfloat16 h, l;
    split_f32_to_bf16_pair(acc, ones, h, l);
    aie::store_v(tmp_h, aie::vector<bfloat16, 32>(h));
    aie::store_v(tmp_l, aie::vector<bfloat16, 32>(l));
    for (unsigned i = 0; i < rem; ++i) {
      hi_dst[n + i] = tmp_h[i];
      lo_dst[n + i] = tmp_l[i];
    }
  }
  aie::set_rounding(saved_rnd);
}

extern "C" {

void vis_zero_y(float *__restrict y_fp32) {
  auto z = aie::zeros<float, 16>();
  constexpr unsigned total = kMPerCore * NT;
  for (unsigned i = 0; i < total; i += 16)
    chess_prepare_for_pipelining {
    aie::store_v(y_fp32 + i, z);
  }
}

void vis_save_w_meta(const uint8_t *__restrict w_meta_tok,
                     uint16_t *__restrict w_meta_dst,
                     int32_t dst_off_bytes,
                     int32_t copy_bytes) {
  const uint32_t *src = reinterpret_cast<const uint32_t *>(w_meta_tok);
  uint32_t *dst = reinterpret_cast<uint32_t *>(
      reinterpret_cast<uint8_t *>(w_meta_dst) + dst_off_bytes);
  const unsigned words = static_cast<unsigned>(copy_bytes) / 4;
  unsigned i = 0;
  for (; i + 8 <= words; i += 8)
    chess_prepare_for_pipelining {
    aie::store_v(dst + i, aie::load_v<8>(src + i));
  }
  for (; i < words; ++i)
    chess_prepare_for_pipelining {
    dst[i] = src[i];
  }
}

void vis_transpose_w_meta(uint16_t *__restrict w_meta_all,
                          uint16_t *__restrict tmp_buf) {
  transpose_u16_nt_x_gc(w_meta_all, tmp_buf);
#if VISION_MODE == 0
  transpose_u16_nt_x_gc(w_meta_all + kWMetaHalfElems, tmp_buf + kWMetaHalfElems);
  constexpr unsigned words = kWMetaHalfElems;
#else
  constexpr unsigned words = kWMetaHalfElems / 2;
#endif
  const uint32_t *src = reinterpret_cast<const uint32_t *>(tmp_buf);
  uint32_t *dst = reinterpret_cast<uint32_t *>(w_meta_all);
  unsigned i = 0;
  for (; i + 8 <= words; i += 8)
    chess_prepare_for_pipelining {
    aie::store_v(dst + i, aie::load_v<8>(src + i));
  }
  for (; i < words; ++i)
    chess_prepare_for_pipelining {
    dst[i] = src[i];
  }
}

// HOISTED OUTSIDE m_sub: packs ALL K_BATCH groups of w_tok into compact 64B mantissa-only
// wt_mant[K_BATCH * kNB * 4 * 64] AND decodes ALL K_BATCH groups of w_meta into w_meta_dec_batch!
void vis_prep_w_batch(const uint8_t *__restrict w_tok,
                      const uint16_t *__restrict w_meta_all,
                      int32_t g0_in_chunk,
                      int8_t *__restrict wt_mant,
                      uint16_t *__restrict w_meta_dec_batch) {
  constexpr unsigned grp_bytes = (VISION_MODE == 0) ? (K_GRP / 2) : K_GRP;
  constexpr unsigned row_stride = K_BATCH * grp_bytes;
  constexpr unsigned s = row_stride / 4;

  for (unsigned gb = 0; gb < K_BATCH; ++gb) {
    const unsigned gu = static_cast<unsigned>(g0_in_chunk) + gb;
    // Decode meta ONCE per batch (4x fewer decodes than v3.1!).
    uint16_t *dec_g = w_meta_dec_batch + gb * kMetaGrpU16;
    bfloat16 *sc_hi = reinterpret_cast<bfloat16 *>(dec_g);
    bfloat16 *sc_lo = sc_hi + kMetaRowStride;
    decode_meta_row_to_bf16pair(w_meta_all + gu * NT, sc_hi, sc_lo);
#if VISION_MODE == 0
    bfloat16 *mn_hi = sc_lo + kMetaRowStride;
    bfloat16 *mn_lo = mn_hi + kMetaRowStride;
    decode_meta_row_to_bf16pair(w_meta_all + kWMetaHalfElems + gu * NT, mn_hi, mn_lo);
#endif

    // Pack ALL kNB 8x32 tiles into compact 64B mantissa-only blocks ONCE per batch!
    for (unsigned nb = 0; nb < kNB; ++nb)
      chess_prepare_for_pipelining {
      const int32_t *p = reinterpret_cast<const int32_t *>(w_tok + nb * 8 * row_stride + gb * grp_bytes);
      int8_t *dst = wt_mant + (gb * kNB + nb) * kBlocks * 64;
#if VISION_MODE == 0
      const v4int32 t0 = aie::load_v<4>(p + 0 * s);
      const v4int32 t1 = aie::load_v<4>(p + 1 * s);
      const v4int32 t2 = aie::load_v<4>(p + 2 * s);
      const v4int32 t3 = aie::load_v<4>(p + 3 * s);
      const v4int32 r0 = aie::load_v<4>(p + 4 * s);
      const v4int32 r1 = aie::load_v<4>(p + 5 * s);
      const v4int32 r2 = aie::load_v<4>(p + 6 * s);
      const v4int32 r3 = aie::load_v<4>(p + 7 * s);
      const v16int32 top_t = ::shuffle(::concat(::concat(t0, t1), ::concat(t2, t3)), T32_4x4);
      const v16int32 bot_t = ::shuffle(::concat(::concat(r0, r1), ::concat(r2, r3)), T32_4x4);
      aie::store_v(dst + 0 * 64, aie::vector<int8_t, 64>(v64int8(::unpack(__builtin_bit_cast(v64uint4, ::concat(::extract_v4int32(top_t, 0), ::extract_v4int32(bot_t, 0))), false))));
      aie::store_v(dst + 1 * 64, aie::vector<int8_t, 64>(v64int8(::unpack(__builtin_bit_cast(v64uint4, ::concat(::extract_v4int32(top_t, 1), ::extract_v4int32(bot_t, 1))), false))));
      aie::store_v(dst + 2 * 64, aie::vector<int8_t, 64>(v64int8(::unpack(__builtin_bit_cast(v64uint4, ::concat(::extract_v4int32(top_t, 2), ::extract_v4int32(bot_t, 2))), false))));
      aie::store_v(dst + 3 * 64, aie::vector<int8_t, 64>(v64int8(::unpack(__builtin_bit_cast(v64uint4, ::concat(::extract_v4int32(top_t, 3), ::extract_v4int32(bot_t, 3))), false))));
#else
      // Two 8x16 byte halves -> four 8x8 int8 mantissa blocks!
      #pragma unroll
      for (unsigned h = 0; h < 2; ++h) {
        const int32_t *ph = p + h * 4;
        const v4int32 t0 = aie::load_v<4>(ph + 0 * s);
        const v4int32 t1 = aie::load_v<4>(ph + 1 * s);
        const v4int32 t2 = aie::load_v<4>(ph + 2 * s);
        const v4int32 t3 = aie::load_v<4>(ph + 3 * s);
        const v4int32 r0 = aie::load_v<4>(ph + 4 * s);
        const v4int32 r1 = aie::load_v<4>(ph + 5 * s);
        const v4int32 r2 = aie::load_v<4>(ph + 6 * s);
        const v4int32 r3 = aie::load_v<4>(ph + 7 * s);
        const v16int32 top_t = ::shuffle(::concat(::concat(t0, t1), ::concat(t2, t3)), T64_4x2);
        const v16int32 bot_t = ::shuffle(::concat(::concat(r0, r1), ::concat(r2, r3)), T64_4x2);
        aie::store_v(dst + (h * 2 + 0) * 64, aie::vector<int8_t, 64>(__builtin_bit_cast(v64int8, ::concat(::extract_v8int32(top_t, 0), ::extract_v8int32(bot_t, 0)))));
        aie::store_v(dst + (h * 2 + 1) * 64, aie::vector<int8_t, 64>(__builtin_bit_cast(v64int8, ::concat(::extract_v8int32(top_t, 1), ::extract_v8int32(bot_t, 1)))));
      }
#endif
    }
  }
}

#if VISION_MODE == 0
static inline v64bfp16ebs8 make_ones_row0_bfp16() {
  alignas(64) static const int8_t kOnesRow0[64] = {
      1, 1, 1, 1, 1, 1, 1, 1,
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0,
  };
  return load_int_bfp16_mant(kOnesRow0);
}
#endif

void vis_prep_x_batch(const bfloat16 *__restrict x_blk_bf16,
                      uint8_t *__restrict x_blk_bfp,
                      uint16_t *__restrict x_sum_bf16pair) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
#if VISION_MODE == 0
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  const v64bfp16ebs8 ones_mant = make_ones_row0_bfp16();
  bfloat16 *xh_dst = reinterpret_cast<bfloat16 *>(x_sum_bf16pair);
  bfloat16 *xl_dst = xh_dst + MT_SUB * K_BATCH;
  for (unsigned mb = 0; mb < kMB; ++mb) {
    for (unsigned g = 0; g < K_BATCH; ++g) {
      const unsigned base_blk = (mb * K_BATCH + g) * kBlocks;
      v64accfloat s_acc;
      for (unsigned kb = 0; kb < kBlocks; ++kb) {
        const unsigned i = base_blk + kb;
        const v32bfloat16 a_lo = aie::load_v<32>(x_blk_bf16 + i * 64);
        const v32bfloat16 a_hi = aie::load_v<32>(x_blk_bf16 + i * 64 + 32);
        const v64accfloat acc_a = ::concat(::ups_to_v32accfloat(a_lo), ::ups_to_v32accfloat(a_hi));
        const v64bfp16ebs8 x_bfp = ::to_v64bfp16ebs8(acc_a);
        store_bfp16_block(x_blk_bfp + i * kBfpBlkStride, x_bfp);
        if (kb == 0) {
          s_acc = ::mul_8x8_8x8T(x_bfp, ones_mant);
        } else {
          s_acc = ::mac_8x8_8x8T_conf(x_bfp, ones_mant, s_acc, 0, 0, 0);
        }
      }
      // Exact sum of quantized x_bfp rows (col 0 of each 8-row block [0, 8, 16, 24]).
      const v32float flo = __builtin_bit_cast(v32float, ::extract_v32accfloat(s_acc, 0));
      const v32float fhi = __builtin_bit_cast(v32float, ::extract_v32accfloat(s_acc, 1));
      const v16float tlo = ::shuffle(::extract_v16float(flo, 0), ::extract_v16float(flo, 1), T32_4x8_lo);
      const v16float thi = ::shuffle(::extract_v16float(fhi, 0), ::extract_v16float(fhi, 1), T32_4x8_lo);
      const v8float r8_f = ::concat(::extract_v4float(tlo, 0), ::extract_v4float(thi, 0));
      const v16int32 r16_i = ::concat(__builtin_bit_cast(v8int32, r8_f),
                                      __builtin_bit_cast(v8int32, r8_f));
      const v32accfloat r32_acc = __builtin_bit_cast(v32accfloat, ::concat(r16_i, r16_i));
      v32bfloat16 rh, rl;
      split_f32_to_bf16_pair(r32_acc, ones, rh, rl);
      aie::store_v(xh_dst + g * MT_SUB + mb * 8, aie::vector<bfloat16, 8>(::extract_v8bfloat16(rh, 0)));
      aie::store_v(xl_dst + g * MT_SUB + mb * 8, aie::vector<bfloat16, 8>(::extract_v8bfloat16(rl, 0)));
    }
  }
#else
  constexpr unsigned total_blks = kMB * K_BATCH * kBlocks;
  for (unsigned i = 0; i < total_blks; ++i)
    chess_prepare_for_pipelining {
    const v32bfloat16 a_lo = aie::load_v<32>(x_blk_bf16 + i * 64);
    const v32bfloat16 a_hi = aie::load_v<32>(x_blk_bf16 + i * 64 + 32);
    const v64accfloat acc_a = ::concat(::ups_to_v32accfloat(a_lo), ::ups_to_v32accfloat(a_hi));
    store_bfp16_block(x_blk_bfp + i * kBfpBlkStride, ::to_v64bfp16ebs8(acc_a));
  }
#endif
  aie::set_rounding(saved_rnd);
}

// Flipped loop order (nb-outer -> mb-middle -> gb-inner):
//   - y0, y1 (2x v32accfloat) stay resident in dm accumulators across ALL gb = 0..K_BATCH-1
//     (2x-4x fewer y_fp32 loads/stores!).
//   - Streams a_kb, b_kb 1-by-1 without hoisting 8 v64bfp16ebs8 -> <= 3 dm regs (64 B i8 / 256 B i4 frame).
void vis_accum_m_sub_batch(const int8_t *__restrict wt_mant,
                           const uint16_t *__restrict w_meta_dec_batch,
                           const uint8_t *__restrict x_blk_bfp,
                           const uint16_t *__restrict x_sum_bf16pair,
                           float *__restrict y_fp32,
                           int32_t m_sub) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  float *__restrict y_sub = y_fp32 + static_cast<unsigned>(m_sub) * MT_SUB * NT;

  for (unsigned nb = 0; nb < kNB; ++nb) {
    const unsigned n = nb * 8;
    for (unsigned mb = 0; mb < kMB; ++mb) {
      float *yp = y_sub + (mb * kNB + nb) * 64;
      v32accfloat y0 = load_v32accfloat(yp + 0);
      v32accfloat y1 = load_v32accfloat(yp + 32);

      for (unsigned gb = 0; gb < K_BATCH; ++gb)
        chess_prepare_for_pipelining {
        const uint8_t *pA = x_blk_bfp + (mb * K_BATCH + gb) * kBlocks * kBfpBlkStride;
        const int8_t *pB = wt_mant + (gb * kNB + nb) * kBlocks * 64;

        v64accfloat c = ::mul_8x8_8x8T(load_bfp16_block(pA + 0 * kBfpBlkStride),
                                       load_int_bfp16_mant(pB + 0 * 64));
        c = ::mac_8x8_8x8T_conf(load_bfp16_block(pA + 1 * kBfpBlkStride),
                                load_int_bfp16_mant(pB + 1 * 64), c, 0, 0, 0);
        c = ::mac_8x8_8x8T_conf(load_bfp16_block(pA + 2 * kBfpBlkStride),
                                load_int_bfp16_mant(pB + 2 * 64), c, 0, 0, 0);
        c = ::mac_8x8_8x8T_conf(load_bfp16_block(pA + 3 * kBfpBlkStride),
                                load_int_bfp16_mant(pB + 3 * 64), c, 0, 0, 0);

        const v32accfloat d0 = ::extract_v32accfloat(c, 0);
        const v32accfloat d1 = ::extract_v32accfloat(c, 1);
        const v32bfloat16 dh0 = ::to_v32bfloat16(d0);
        const v32bfloat16 dh1 = ::to_v32bfloat16(d1);
        const v32bfloat16 dl0 = ::to_v32bfloat16(::msc_elem_32(dh0, ones, d0));
        const v32bfloat16 dl1 = ::to_v32bfloat16(::msc_elem_32(dh1, ones, d1));

        const bfloat16 *sc_hi_p = reinterpret_cast<const bfloat16 *>(w_meta_dec_batch + gb * kMetaGrpU16);
        const bfloat16 *sc_lo_p = sc_hi_p + kMetaRowStride;
        const v32bfloat16 sc_hi = broadcast_8_x4_bf16(sc_hi_p + n);
        const v32bfloat16 sc_lo = broadcast_8_x4_bf16(sc_lo_p + n);

        y0 = ::mac_elem_32(dh0, sc_hi, y0);
        y1 = ::mac_elem_32(dh1, sc_hi, y1);
        y0 = ::mac_elem_32(dh0, sc_lo, y0);
        y1 = ::mac_elem_32(dh1, sc_lo, y1);
        y0 = ::mac_elem_32(dl0, sc_hi, y0);
        y1 = ::mac_elem_32(dl1, sc_hi, y1);

#if VISION_MODE == 0
        const bfloat16 *mn_hi_p = sc_lo_p + kMetaRowStride;
        const bfloat16 *mn_lo_p = mn_hi_p + kMetaRowStride;
        const v32bfloat16 mn_hi = broadcast_8_x4_bf16(mn_hi_p + n);
        const v32bfloat16 mn_lo = broadcast_8_x4_bf16(mn_lo_p + n);
        const bfloat16 *xsh_p = reinterpret_cast<const bfloat16 *>(x_sum_bf16pair) + gb * MT_SUB + mb * 8;
        const bfloat16 *xsl_p = reinterpret_cast<const bfloat16 *>(x_sum_bf16pair) + MT_SUB * K_BATCH + gb * MT_SUB + mb * 8;
        {
          const v32bfloat16 xsh0 = repeat_4_rows_x8_bf16(xsh_p + 0);
          y0 = ::mac_elem_32(xsh0, mn_hi, y0);
          y0 = ::mac_elem_32(xsh0, mn_lo, y0);
        }
        {
          const v32bfloat16 xsh1 = repeat_4_rows_x8_bf16(xsh_p + 4);
          y1 = ::mac_elem_32(xsh1, mn_hi, y1);
          y1 = ::mac_elem_32(xsh1, mn_lo, y1);
        }
        y0 = ::mac_elem_32(repeat_4_rows_x8_bf16(xsl_p + 0), mn_hi, y0);
        y1 = ::mac_elem_32(repeat_4_rows_x8_bf16(xsl_p + 4), mn_hi, y1);
#endif
      }

      store_v32accfloat(yp + 0, y0);
      store_v32accfloat(yp + 32, y1);
    }
  }
  aie::set_rounding(saved_rnd);
}

void vis_finalize_m_sub(const float *__restrict y_fp32,
                        int32_t m_sub,
                        bfloat16 *__restrict y_bf16_out) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const float *__restrict y_sub = y_fp32 + static_cast<unsigned>(m_sub) * MT_SUB * NT;
  for (unsigned mb = 0; mb < kMB; ++mb) {
    for (unsigned nb = 0; nb < kNB; ++nb) {
      const float *blk = y_sub + (mb * kNB + nb) * 64;
      const v32bfloat16 lo = ::to_v32bfloat16(load_v32accfloat(blk));
      const v32bfloat16 hi = ::to_v32bfloat16(load_v32accfloat(blk + 32));
      #pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        aie::store_v(y_bf16_out + (mb * 8 + r) * NT + nb * 8,
                     aie::vector<bfloat16, 8>(::extract_v8bfloat16(lo, r)));
      }
      #pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        aie::store_v(y_bf16_out + (mb * 8 + 4 + r) * NT + nb * 8,
                     aie::vector<bfloat16, 8>(::extract_v8bfloat16(hi, r)));
      }
    }
  }
  aie::set_rounding(saved_rnd);
}

} // extern "C"
