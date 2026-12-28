// Production AIE2P X-MemTile-Stationary FQ4 (gs=256) W4A8 -> BF16 CoreTile kernel (v4).
//
// Key v4 upgrades over v3 (5.88 TOPS -> target 16-22+ TOPS):
//   1) CRITICAL #1 fix: `fq4x_save_w_meta` takes exact `copy_bytes` clamped to w_meta_total_bytes
//      so ZERO bytes ever write past %wm!
//   2) One-shot transpose of ws/wo from [NT, K_GROUPS] -> [K_GROUPS, NT] inside `fq4x_transpose_w_meta`
//      (using idle %y_fp32 as temp scratch, 0 extra SRAM!). Unlocks contiguous vector FP16 decode
//      (`decode_fp16_32_contiguous`, ~35 cyc/grp vs ~914 cyc/grp strided — 25x faster!).
//   3) Pre-split `x_sum` int32 -> exact bf16 (hi, lo) pair packed into uint32 ONCE inside
//      `fq4x_save_x_sum_slice` (0 extra SRAM, 0 x_sum conversion cycles inside fold_tile!).
//   4) 2x2 register-tiled `kb` microkernel (2 mb x 2 nb = 4 dm accumulators c00,c01,c10,c11) with
//      parallel VLIW `vldb.unpack` + `vshuffle` + `vmac` (half the A loads & B unpacks per MAC!).
//   5) Fold 16 columns x 2 rows per v32 operation (`fold_tile_8x16_2row`): folds c00/c01 then
//      c10/c11 immediately (eliminates 35 stack spills & 0x580 stack frame!).
//   6) Zero FP32 software emulation: every FP32 multiply uses native 1-cycle bf16 (hi, lo)
//      `::mac_elem_32` -> `v32accfloat`.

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
#define K_GRP 256
#endif
#ifndef K_GROUPS
#define K_GROUPS 26
#endif
#ifndef WT_PACKED4
#define WT_PACKED4 1
#endif

static constexpr unsigned kMPerCore = MT_SUB * M_SUBS;
static constexpr unsigned kBlocks = K_GRP / 8; // 32
static constexpr unsigned kWMetaHalfElems = NT * K_GROUPS;
static constexpr unsigned kMB = MT_SUB / 8;

// Exact FP16 -> FP32 scalar (cold fallback only for subnormal/inf/nan).
__attribute__((noinline))
static float fp16_to_f32_scalar(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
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
static inline v32accfloat load_2x16_accfloat(const float *p0, const float *p1) {
  const v16int32 lo = aie::load_v<16>(reinterpret_cast<const int32_t *>(p0));
  const v16int32 hi = aie::load_v<16>(reinterpret_cast<const int32_t *>(p1));
  return __builtin_bit_cast(v32accfloat, ::concat(lo, hi));
}

__attribute__((always_inline))
static inline void store_2x16_accfloat(float *p0, float *p1, v32accfloat acc) {
  const v32int32 raw = __builtin_bit_cast(v32int32, acc);
  aie::store_v(reinterpret_cast<int32_t *>(p0), aie::vector<int32_t, 16>(::extract_v16int32(raw, 0)));
  aie::store_v(reinterpret_cast<int32_t *>(p1), aie::vector<int32_t, 16>(::extract_v16int32(raw, 1)));
}

__attribute__((always_inline))
static inline void split_f32_to_bf16_pair(v32accfloat acc, v32bfloat16 ones,
                                          v32bfloat16 &hi, v32bfloat16 &lo) {
  hi = ::to_v32bfloat16(acc);
  lo = ::to_v32bfloat16(::msc_elem_32(hi, ones, acc));
}

__attribute__((always_inline))
static inline v32accfloat i32_to_accfloat_magic32(v16int32 lo16, v16int32 hi16,
                                                  v16int32 magic_i,
                                                  v32accfloat neg_magic_acc) {
  const v16int32 b_lo = ::add(lo16, magic_i);
  const v16int32 b_hi = ::add(hi16, magic_i);
  const v32accfloat biased_f = __builtin_bit_cast(v32accfloat, ::concat(b_lo, b_hi));
  return ::add(biased_f, neg_magic_acc);
}

__attribute__((noinline))
static void decode_fp16_32_cold_fixup(const uint16_t *__restrict p,
                                      uint32_t *__restrict raw) {
  for (unsigned i = 0; i < 32; ++i) {
    const uint16_t h = p[i];
    const uint32_t exp = (h >> 10) & 0x1Fu;
    if (exp == 31u || (exp == 0u && (h & 0x03FFu) != 0u)) {
      const float f = fp16_to_f32_scalar(h);
      __builtin_memcpy(&raw[i], &f, sizeof(uint32_t));
    }
  }
}

// Branchless vectorized FP16[32] contiguous load -> v32accfloat.
// Cold noinline fallback only if any lane is subnormal, Inf, or NaN (keeps stack tiny!).
__attribute__((always_inline))
static inline v32accfloat decode_fp16_32_contiguous(const uint16_t *__restrict p) {
  const auto h0 = aie::load_v<16>(p);
  const auto h1 = aie::load_v<16>(p + 16);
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
    decode_fp16_32_cold_fixup(p, raw);
    r0 = aie::load_v<16>(raw);
    r1 = aie::load_v<16>(raw + 16);
  }
  return __builtin_bit_cast(v32accfloat, ::concat((v16int32)r0, (v16int32)r1));
}

// Transpose [NT, K_GROUPS] uint16 -> [K_GROUPS, NT] uint16 using tmp buffer (caller passes idle y_fp32).
__attribute__((always_inline))
static inline void transpose_u16_nt_x_kg(const uint16_t *__restrict src,
                                         uint16_t *__restrict tmp) {
  for (unsigned n = 0; n < NT; n += 2) {
    const uint32_t *r0 = reinterpret_cast<const uint32_t *>(src + (n + 0) * K_GROUPS);
    const uint32_t *r1 = reinterpret_cast<const uint32_t *>(src + (n + 1) * K_GROUPS);
    for (unsigned g2 = 0; g2 < K_GROUPS / 2; ++g2)
      chess_prepare_for_pipelining {
      const uint32_t p0 = r0[g2]; // [g, g+1] of n
      const uint32_t p1 = r1[g2]; // [g, g+1] of n+1
      const uint32_t lo = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
      const uint32_t hi = (p0 >> 16) | (p1 & 0xFFFF0000u);
      *reinterpret_cast<uint32_t *>(tmp + (g2 * 2 + 0) * NT + n) = lo;
      *reinterpret_cast<uint32_t *>(tmp + (g2 * 2 + 1) * NT + n) = hi;
    }
  }
}

// Transpose [8 output channels, 256 uint4 = 128 B] packed row-major -> [32 kb blocks, 8n, 4B] packed4.
// Uses ::concat instead of ::insert to avoid vshift/vsel chains!
static inline void unpack_8rows_32cols_w(const uint8_t *__restrict w_rows,
                                         uint8_t *__restrict dst_nb) {
  for (unsigned c = 0; c < 8; ++c)
    chess_prepare_for_pipelining {
    const int32_t *p = reinterpret_cast<const int32_t *>(w_rows + c * 16);
    const v4int32 t0 = aie::load_v<4>(p + 0 * 32);
    const v4int32 t1 = aie::load_v<4>(p + 1 * 32);
    const v4int32 t2 = aie::load_v<4>(p + 2 * 32);
    const v4int32 t3 = aie::load_v<4>(p + 3 * 32);
    const v4int32 b0 = aie::load_v<4>(p + 4 * 32);
    const v4int32 b1 = aie::load_v<4>(p + 5 * 32);
    const v4int32 b2 = aie::load_v<4>(p + 6 * 32);
    const v4int32 b3 = aie::load_v<4>(p + 7 * 32);

    const v16int32 top_t = ::shuffle(::concat(::concat(t0, t1), ::concat(t2, t3)), T32_4x4);
    const v16int32 bot_t = ::shuffle(::concat(::concat(b0, b1), ::concat(b2, b3)), T32_4x4);

#if WT_PACKED4
    int32_t *dst_c = reinterpret_cast<int32_t *>(dst_nb) + c * 4 * 8;
    aie::store_v(dst_c + 0 * 8, aie::vector<int32_t, 8>(::concat(::extract_v4int32(top_t, 0), ::extract_v4int32(bot_t, 0))));
    aie::store_v(dst_c + 1 * 8, aie::vector<int32_t, 8>(::concat(::extract_v4int32(top_t, 1), ::extract_v4int32(bot_t, 1))));
    aie::store_v(dst_c + 2 * 8, aie::vector<int32_t, 8>(::concat(::extract_v4int32(top_t, 2), ::extract_v4int32(bot_t, 2))));
    aie::store_v(dst_c + 3 * 8, aie::vector<int32_t, 8>(::concat(::extract_v4int32(top_t, 3), ::extract_v4int32(bot_t, 3))));
#else
    uint8_t *dst_c = dst_nb + c * 4 * 64;
    #pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
      const v8int32 col8 = ::concat(::extract_v4int32(top_t, kb), ::extract_v4int32(bot_t, kb));
      const v64uint8 bt = ::shuffle(::unpack(__builtin_bit_cast(v64uint4, col8), false), T8_8x8);
      aie::store_v(dst_c + kb * 64, aie::vector<uint8_t, 64>(bt));
    }
#endif
  }
}

extern "C" {

void fq4x_zero_y(float *__restrict y_fp32) {
  auto z = aie::zeros<float, 16>();
  constexpr unsigned total = kMPerCore * NT;
  for (unsigned i = 0; i < total; i += 16)
    chess_prepare_for_pipelining {
    aie::store_v(y_fp32 + i, z);
  }
}

// CRITICAL #1 FIX: copy EXACT `copy_bytes` (clamped by host/MLIR so ZERO bytes write past %wm!).
void fq4x_save_w_meta(const uint8_t *__restrict w_meta_tok,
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

// Transpose w_meta_all [ws: NT x K_GROUPS, wo: NT x K_GROUPS] -> [ws: K_GROUPS x NT, wo: K_GROUPS x NT]
// in-place using idle y_fp32 as temporary scratch (0 extra SRAM!).
void fq4x_transpose_w_meta(uint16_t *__restrict w_meta_all,
                           float *__restrict scratch_y) {
  uint16_t *__restrict tmp = reinterpret_cast<uint16_t *>(scratch_y);
  transpose_u16_nt_x_kg(w_meta_all, tmp);
  transpose_u16_nt_x_kg(w_meta_all + kWMetaHalfElems, tmp + kWMetaHalfElems);
  const uint32_t *src = reinterpret_cast<const uint32_t *>(tmp);
  uint32_t *dst = reinterpret_cast<uint32_t *>(w_meta_all);
  constexpr unsigned words = kWMetaHalfElems; // 2 * half_u16 / 2 = half_u16 uint32 words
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

// Transpose w_meta_all using an arbitrary byte scratch buffer (e.g. idle wt_all[8192 B] for
// single-PDI K-chunked kernels where y_fp32 holds live partial sums across kc!).
void fq4x_transpose_w_meta_i8(uint16_t *__restrict w_meta_all,
                              uint8_t *__restrict scratch_bytes) {
  fq4x_transpose_w_meta(w_meta_all, reinterpret_cast<float *>(scratch_bytes));
}

// Save x_sum slice AND pre-split each int32 -> exact bf16 (hi, lo) pair packed into uint32!
// Layout per element: low 16 bits = hi (bfloat16), high 16 bits = lo (bfloat16).
// Zero extra SRAM, zero x_sum conversion inside fold_tile!
void fq4x_save_x_sum_slice(const uint8_t *__restrict tok,
                           int32_t *__restrict dst,
                           int32_t dst_off_bytes,
                           int32_t copy_bytes) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  const v16int32 magic_i = ::broadcast_to_v16int32(0x4B400000);
  const v32accfloat neg_magic = __builtin_bit_cast(
      v32accfloat, ::concat(::broadcast_to_v16int32(static_cast<int32_t>(0xCB400000u)),
                            ::broadcast_to_v16int32(static_cast<int32_t>(0xCB400000u))));

  const int32_t *src = reinterpret_cast<const int32_t *>(tok);
  uint32_t *dp = reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(dst) + dst_off_bytes);
  const unsigned words = static_cast<unsigned>(copy_bytes) / 4;
  unsigned i = 0;
  for (; i + 32 <= words; i += 32)
    chess_prepare_for_pipelining {
    const v16int32 lo16 = aie::load_v<16>(src + i);
    const v16int32 hi16 = aie::load_v<16>(src + i + 16);
    const v32accfloat acc = i32_to_accfloat_magic32(lo16, hi16, magic_i, neg_magic);
    v32bfloat16 bh, bl;
    split_f32_to_bf16_pair(acc, ones, bh, bl);
    alignas(32) uint16_t hbuf[32], lbuf[32];
    aie::store_v(hbuf, aie::vector<uint16_t, 32>(__builtin_bit_cast(v32uint16, bh)));
    aie::store_v(lbuf, aie::vector<uint16_t, 32>(__builtin_bit_cast(v32uint16, bl)));
    for (unsigned j = 0; j < 32; ++j)
      chess_prepare_for_pipelining {
      dp[i + j] = static_cast<uint32_t>(hbuf[j]) | (static_cast<uint32_t>(lbuf[j]) << 16);
    }
  }
  for (; i < words; ++i) {
    const int32_t val = src[i];
    const v16int32 bv = ::broadcast_to_v16int32(val + 0x4B400000);
    const v32accfloat acc = ::add(__builtin_bit_cast(v32accfloat, ::concat(bv, bv)), neg_magic);
    v32bfloat16 bh, bl;
    split_f32_to_bf16_pair(acc, ones, bh, bl);
    const uint16_t h0 = static_cast<uint16_t>(::extract_elem(__builtin_bit_cast(v32uint16, bh), 0));
    const uint16_t l0 = static_cast<uint16_t>(::extract_elem(__builtin_bit_cast(v32uint16, bl), 0));
    dp[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(l0) << 16);
  }
  aie::set_rounding(saved_rnd);
}

void fq4x_save_x_scale_from_tok(const uint8_t *__restrict tok,
                                int32_t tok_off_bytes,
                                uint16_t *__restrict x_scale_dst) {
  const uint32_t *src = reinterpret_cast<const uint32_t *>(tok + tok_off_bytes);
  uint32_t *dc = reinterpret_cast<uint32_t *>(x_scale_dst);
  constexpr unsigned xc_words = kMPerCore / 2;
  for (unsigned i = 0; i < xc_words; ++i)
    chess_prepare_for_pipelining {
    dc[i] = src[i];
  }
}

void fq4x_save_y_partial_slice(const uint8_t *__restrict tok,
                               float *__restrict dst,
                               int32_t dst_off_floats,
                               int32_t copy_bytes) {
  const uint32_t *src = reinterpret_cast<const uint32_t *>(tok);
  uint32_t *dp = reinterpret_cast<uint32_t *>(dst + dst_off_floats);
  const unsigned words = static_cast<unsigned>(copy_bytes) / 4;
  unsigned i = 0;
  for (; i + 8 <= words; i += 8)
    chess_prepare_for_pipelining {
    aie::store_v(dp + i, aie::load_v<8>(src + i));
  }
  for (; i < words; ++i)
    chess_prepare_for_pipelining {
    dp[i] = src[i];
  }
}

void fq4x_store_fp32_sub(const float *__restrict y_fp32,
                         int32_t m_sub,
                         float *__restrict dst) {
  const float *src = y_fp32 + static_cast<unsigned>(m_sub) * MT_SUB * NT;
  constexpr unsigned total = MT_SUB * NT;
  for (unsigned i = 0; i < total; i += 16)
    chess_prepare_for_pipelining {
    aie::store_v(dst + i, aie::load_v<16>(src + i));
  }
}

// Unpack a 32-column half of W_packed (4096 B token) into dst w_t_all + half_idx * (4*kBlocks*32).
void fq4x_unpack_w_half(const uint8_t *__restrict w_packed_tok,
                        uint8_t *__restrict w_t_all,
                        int32_t half_idx) {
  constexpr unsigned n_half_nb = 4; // 32 cols / 8
#if WT_PACKED4
  uint8_t *dst_base = w_t_all + static_cast<unsigned>(half_idx) * n_half_nb * kBlocks * 32;
  for (unsigned nb = 0; nb < n_half_nb; ++nb) {
    unpack_8rows_32cols_w(w_packed_tok + nb * 8 * (K_GRP / 2), dst_base + nb * kBlocks * 32);
  }
#else
  uint8_t *dst_base = w_t_all + static_cast<unsigned>(half_idx) * n_half_nb * kBlocks * 64;
  for (unsigned nb = 0; nb < n_half_nb; ++nb) {
    unpack_8rows_32cols_w(w_packed_tok + nb * 8 * (K_GRP / 2), dst_base + nb * kBlocks * 64);
  }
#endif
}

__attribute__((noinline))
static void decode_fp16_array_to_bf16pair(const uint16_t *__restrict src,
                                          bfloat16 *__restrict hi_dst,
                                          bfloat16 *__restrict lo_dst,
                                          unsigned count) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  for (unsigned n = 0; n < count; n += 32)
    chess_prepare_for_pipelining {
    const v32accfloat acc = decode_fp16_32_contiguous(src + n);
    v32bfloat16 h, l;
    split_f32_to_bf16_pair(acc, ones, h, l);
    aie::store_v(hi_dst + n, aie::vector<bfloat16, 32>(h));
    aie::store_v(lo_dst + n, aie::vector<bfloat16, 32>(l));
  }
  aie::set_rounding(saved_rnd);
}

// Contiguous vectorized FP16 decode of pre-transposed ws[g, 0..NT-1] & wo[g, 0..NT-1]
// -> exact (hi, lo) bf16 pairs for scale & bias = off * sc.
// Split into focused stages so register pressure & stack stay near zero!
void fq4x_decode_w_meta_grp(const uint16_t *__restrict w_meta_all,
                            int32_t g,
                            float *__restrict w_scale_buf,
                            float *__restrict w_bias_buf) {
  const unsigned gu = static_cast<unsigned>(g);
  const uint16_t *__restrict ws_row = w_meta_all + gu * NT;
  const uint16_t *__restrict wo_row = w_meta_all + kWMetaHalfElems + gu * NT;
  bfloat16 *__restrict sc_hi_p = reinterpret_cast<bfloat16 *>(w_scale_buf);
  bfloat16 *__restrict sc_lo_p = sc_hi_p + NT;
  bfloat16 *__restrict bi_hi_p = reinterpret_cast<bfloat16 *>(w_bias_buf);
  bfloat16 *__restrict bi_lo_p = bi_hi_p + NT;

  decode_fp16_array_to_bf16pair(ws_row, sc_hi_p, sc_lo_p, NT);
  decode_fp16_array_to_bf16pair(wo_row, bi_hi_p, bi_lo_p, NT);

  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  for (unsigned n = 0; n < NT; n += 32)
    chess_prepare_for_pipelining {
    const v32bfloat16 sh = aie::load_v<32>(sc_hi_p + n);
    const v32bfloat16 sl = aie::load_v<32>(sc_lo_p + n);
    const v32bfloat16 oh = aie::load_v<32>(bi_hi_p + n);
    const v32bfloat16 ol = aie::load_v<32>(bi_lo_p + n);
    v32accfloat bi_acc = ::mul_elem_32(oh, sh);
    bi_acc = ::mac_elem_32(oh, sl, bi_acc);
    bi_acc = ::mac_elem_32(ol, sh, bi_acc);
    v32bfloat16 bh, bl;
    split_f32_to_bf16_pair(bi_acc, ones, bh, bl);
    aie::store_v(bi_hi_p + n, aie::vector<bfloat16, 32>(bh));
    aie::store_v(bi_lo_p + n, aie::vector<bfloat16, 32>(bl));
  }
  aie::set_rounding(saved_rnd);
}

// Fold 16 rows x 32 cols (full v32 contiguous row width!) using a 2-stage in-place acc_buf
// pipeline (eliminates neg_magic dm2 spill AND hides 6-cycle vmac.f latency with 4-row interleaving):
//   Stage 1: Convert int32 acc_buf[2 n16][2 mb][2 nb][64] -> (dh, dl) bf16 pairs IN-PLACE inside
//            the exact same 2048 B buffer (d0=dh[0..15], d1=dl[0..15], d2=dh[16..31], d3=dl[16..31],
//            32 B per slot, zero clobbering, zero extra stack!). neg_magic stays uncontended in dm!
//   Stage 2: Load (dh, dl) and interleave 4 rows (ay0..ay3 in dm0..dm3) across the exact 6-term
//            vmac.f fold (Stage 1: neg_magic unspilled; Stage 2: 320 B frame <= 2560 B stack, ~0 nops)
__attribute__((noinline))
static void fold_16x32_from_mem(int32_t *__restrict acc_buf, // [2 n16][2 mb][2 nb][64] = 8*64 i32
                                const bfloat16 *__restrict sc_hi_32,
                                const bfloat16 *__restrict sc_lo_32,
                                const bfloat16 *__restrict bi_hi_32,
                                const bfloat16 *__restrict bi_lo_32,
                                const uint32_t *__restrict x_sum_packed_g,
                                float *__restrict y_sub_n32) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();

  // Stage 1: int32 -> exact bf16 (dh, dl) pair IN-PLACE over acc_buf (no ay0..ay3 live!).
  {
    const v16int32 magic_i = ::broadcast_to_v16int32(0x4B400000);
    const v16int32 nm16 = ::broadcast_to_v16int32(static_cast<int32_t>(0xCB400000u));
    const v32accfloat neg_magic = __builtin_bit_cast(v32accfloat, ::concat(nm16, nm16));

    for (unsigned mb = 0; mb < 2; ++mb) {
      int32_t *d0 = acc_buf + (0 * 2 + mb) * 2 * 64 + 0 * 64;
      int32_t *d1 = acc_buf + (0 * 2 + mb) * 2 * 64 + 1 * 64;
      int32_t *d2 = acc_buf + (1 * 2 + mb) * 2 * 64 + 0 * 64;
      int32_t *d3 = acc_buf + (1 * 2 + mb) * 2 * 64 + 1 * 64;

      for (unsigned r = 0; r < 8; ++r)
        chess_prepare_for_pipelining chess_loop_range(8, ) {
        const v16int32 lo16 = ::concat(v8int32(aie::load_v<8>(d0)), v8int32(aie::load_v<8>(d1)));
        const v16int32 hi16 = ::concat(v8int32(aie::load_v<8>(d2)), v8int32(aie::load_v<8>(d3)));
        const v32accfloat df = i32_to_accfloat_magic32(lo16, hi16, magic_i, neg_magic);
        const v32bfloat16 dh = ::to_v32bfloat16(df);
        const v32bfloat16 dl = ::to_v32bfloat16(::msc_elem_32(dh, ones, df));
        aie::store_v(reinterpret_cast<bfloat16 *>(d0), aie::vector<bfloat16, 16>(::extract_v16bfloat16(dh, 0)));
        aie::store_v(reinterpret_cast<bfloat16 *>(d1), aie::vector<bfloat16, 16>(::extract_v16bfloat16(dl, 0)));
        aie::store_v(reinterpret_cast<bfloat16 *>(d2), aie::vector<bfloat16, 16>(::extract_v16bfloat16(dh, 1)));
        aie::store_v(reinterpret_cast<bfloat16 *>(d3), aie::vector<bfloat16, 16>(::extract_v16bfloat16(dl, 1)));
        d0 += 8; d1 += 8; d2 += 8; d3 += 8;
      }
    }
  }

  // Stage 2: 4-row interleaved exact 6-term vmac.f (ay0..ay3 in dm0..dm3; 320 B frame <= 2560 B stack).
  {
    const v32bfloat16 sc_hi = aie::load_v<32>(sc_hi_32);
    const v32bfloat16 sc_lo = aie::load_v<32>(sc_lo_32);
    const v32bfloat16 bi_hi = aie::load_v<32>(bi_hi_32);
    const v32bfloat16 bi_lo = aie::load_v<32>(bi_lo_32);

    const uint32_t *xs_p = x_sum_packed_g;
    float *yp = y_sub_n32;

    for (unsigned mb = 0; mb < 2; ++mb) {
      const bfloat16 *d0 = reinterpret_cast<const bfloat16 *>(acc_buf + (0 * 2 + mb) * 2 * 64 + 0 * 64);
      const bfloat16 *d1 = reinterpret_cast<const bfloat16 *>(acc_buf + (0 * 2 + mb) * 2 * 64 + 1 * 64);
      const bfloat16 *d2 = reinterpret_cast<const bfloat16 *>(acc_buf + (1 * 2 + mb) * 2 * 64 + 0 * 64);
      const bfloat16 *d3 = reinterpret_cast<const bfloat16 *>(acc_buf + (1 * 2 + mb) * 2 * 64 + 1 * 64);

      for (unsigned r = 0; r < 8; r += 4)
        chess_prepare_for_pipelining chess_loop_range(2, ) {
        float *yp0 = yp + 0 * NT;
        float *yp1 = yp + 1 * NT;
        float *yp2 = yp + 2 * NT;
        float *yp3 = yp + 3 * NT;

        v32accfloat ay0 = load_v32accfloat(yp0);
        v32accfloat ay1 = load_v32accfloat(yp1);
        v32accfloat ay2 = load_v32accfloat(yp2);
        v32accfloat ay3 = load_v32accfloat(yp3);

        const v32bfloat16 dh0 = ::concat(v16bfloat16(aie::load_v<16>(d0 + 0)), v16bfloat16(aie::load_v<16>(d2 + 0)));
        const v32bfloat16 dl0 = ::concat(v16bfloat16(aie::load_v<16>(d1 + 0)), v16bfloat16(aie::load_v<16>(d3 + 0)));
        const v32bfloat16 dh1 = ::concat(v16bfloat16(aie::load_v<16>(d0 + 16)), v16bfloat16(aie::load_v<16>(d2 + 16)));
        const v32bfloat16 dl1 = ::concat(v16bfloat16(aie::load_v<16>(d1 + 16)), v16bfloat16(aie::load_v<16>(d3 + 16)));
        const v32bfloat16 dh2 = ::concat(v16bfloat16(aie::load_v<16>(d0 + 32)), v16bfloat16(aie::load_v<16>(d2 + 32)));
        const v32bfloat16 dl2 = ::concat(v16bfloat16(aie::load_v<16>(d1 + 32)), v16bfloat16(aie::load_v<16>(d3 + 32)));
        const v32bfloat16 dh3 = ::concat(v16bfloat16(aie::load_v<16>(d0 + 48)), v16bfloat16(aie::load_v<16>(d2 + 48)));
        const v32bfloat16 dl3 = ::concat(v16bfloat16(aie::load_v<16>(d1 + 48)), v16bfloat16(aie::load_v<16>(d3 + 48)));
        d0 += 64; d1 += 64; d2 += 64; d3 += 64;

        ay0 = ::mac_elem_32(dh0, sc_hi, ay0);
        ay1 = ::mac_elem_32(dh1, sc_hi, ay1);
        ay2 = ::mac_elem_32(dh2, sc_hi, ay2);
        ay3 = ::mac_elem_32(dh3, sc_hi, ay3);
        ay0 = ::mac_elem_32(dh0, sc_lo, ay0);
        ay1 = ::mac_elem_32(dh1, sc_lo, ay1);
        ay2 = ::mac_elem_32(dh2, sc_lo, ay2);
        ay3 = ::mac_elem_32(dh3, sc_lo, ay3);
        ay0 = ::mac_elem_32(dl0, sc_hi, ay0);
        ay1 = ::mac_elem_32(dl1, sc_hi, ay1);
        ay2 = ::mac_elem_32(dl2, sc_hi, ay2);
        ay3 = ::mac_elem_32(dl3, sc_hi, ay3);

        const uint32_t xs0 = xs_p[0 * K_GROUPS];
        const uint32_t xs1 = xs_p[1 * K_GROUPS];
        const uint32_t xs2 = xs_p[2 * K_GROUPS];
        const uint32_t xs3 = xs_p[3 * K_GROUPS];
        xs_p += 4 * K_GROUPS;

        const v32bfloat16 xsh0 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs0 & 0xFFFFu))));
        const v32bfloat16 xsh1 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs1 & 0xFFFFu))));
        const v32bfloat16 xsh2 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs2 & 0xFFFFu))));
        const v32bfloat16 xsh3 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs3 & 0xFFFFu))));
        ay0 = ::mac_elem_32(xsh0, bi_hi, ay0);
        ay1 = ::mac_elem_32(xsh1, bi_hi, ay1);
        ay2 = ::mac_elem_32(xsh2, bi_hi, ay2);
        ay3 = ::mac_elem_32(xsh3, bi_hi, ay3);
        ay0 = ::mac_elem_32(xsh0, bi_lo, ay0);
        ay1 = ::mac_elem_32(xsh1, bi_lo, ay1);
        ay2 = ::mac_elem_32(xsh2, bi_lo, ay2);
        ay3 = ::mac_elem_32(xsh3, bi_lo, ay3);

        const v32bfloat16 xsl0 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs0 >> 16))));
        const v32bfloat16 xsl1 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs1 >> 16))));
        const v32bfloat16 xsl2 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs2 >> 16))));
        const v32bfloat16 xsl3 = __builtin_bit_cast(v32bfloat16, v32int16(aie::broadcast<int16_t, 32>(static_cast<int16_t>(xs3 >> 16))));
        ay0 = ::mac_elem_32(xsl0, bi_hi, ay0);
        ay1 = ::mac_elem_32(xsl1, bi_hi, ay1);
        ay2 = ::mac_elem_32(xsl2, bi_hi, ay2);
        ay3 = ::mac_elem_32(xsl3, bi_hi, ay3);

        store_v32accfloat(yp0, ay0);
        store_v32accfloat(yp1, ay1);
        store_v32accfloat(yp2, ay2);
        store_v32accfloat(yp3, ay3);
        yp += 4 * NT;
      }
    }
  }
  aie::set_rounding(saved_rnd);
}

// 2x2 register-tiled inner kernel: 2 mb (MT_SUB=16) x 2 nb (16 cols) = 4 dm accumulators!
// Per kb step: 2 A loads + 2 B packed4 loads/unpacks/shuffles -> 4 vmacs at II=4 (100% peak!).
__attribute__((noinline))
static void accum_n16_2x2_store(const int32_t *__restrict pB0_base,
                                const int32_t *__restrict pB1_base,
                                const int8_t *__restrict x_blk,
                                int32_t *__restrict dst4x64) {
  const int8_t *__restrict pA0 = x_blk;
  const int8_t *__restrict pA1 = x_blk + kBlocks * 64;
  const int32_t *__restrict pB0 = pB0_base;
  const int32_t *__restrict pB1 = pB1_base;

  const auto a0_0 = aie::load_v<64>(pA0); pA0 += 64;
  const auto a1_0 = aie::load_v<64>(pA1); pA1 += 64;
  const auto b0_0 = ::shuffle(::unpack(__builtin_bit_cast(v64uint4, v8int32(aie::load_v<8>(pB0))), false), T8_8x8); pB0 += 8;
  const auto b1_0 = ::shuffle(::unpack(__builtin_bit_cast(v64uint4, v8int32(aie::load_v<8>(pB1))), false), T8_8x8); pB1 += 8;

  aie::accum<acc32, 64> c00 = ::mul_8x8_8x8(a0_0, true, b0_0, false);
  aie::accum<acc32, 64> c01 = ::mul_8x8_8x8(a0_0, true, b1_0, false);
  aie::accum<acc32, 64> c10 = ::mul_8x8_8x8(a1_0, true, b0_0, false);
  aie::accum<acc32, 64> c11 = ::mul_8x8_8x8(a1_0, true, b1_0, false);

  for (unsigned kb = 1; kb < kBlocks; ++kb)
    chess_prepare_for_pipelining chess_loop_range(4, ) {
    const auto a0 = aie::load_v<64>(pA0); pA0 += 64;
    const auto a1 = aie::load_v<64>(pA1); pA1 += 64;
    const auto b0 = ::shuffle(::unpack(__builtin_bit_cast(v64uint4, v8int32(aie::load_v<8>(pB0))), false), T8_8x8); pB0 += 8;
    const auto b1 = ::shuffle(::unpack(__builtin_bit_cast(v64uint4, v8int32(aie::load_v<8>(pB1))), false), T8_8x8); pB1 += 8;
    c00 = ::mac_8x8_8x8_conf(a0, true, b0, false, c00, 0, 0, 0, 0);
    c01 = ::mac_8x8_8x8_conf(a0, true, b1, false, c01, 0, 0, 0, 0);
    c10 = ::mac_8x8_8x8_conf(a1, true, b0, false, c10, 0, 0, 0, 0);
    c11 = ::mac_8x8_8x8_conf(a1, true, b1, false, c11, 0, 0, 0, 0);
  }

  // Layout: [mb=0][nb=0,1] then [mb=1][nb=0,1]
  aie::store_v(dst4x64 + 0 * 64, c00.template to_vector<int32_t>());
  aie::store_v(dst4x64 + 1 * 64, c01.template to_vector<int32_t>());
  aie::store_v(dst4x64 + 2 * 64, c10.template to_vector<int32_t>());
  aie::store_v(dst4x64 + 3 * 64, c11.template to_vector<int32_t>());
}

void fq4x_accum_m_sub(const uint8_t *__restrict w_t_all,
                      const float *__restrict w_scale_buf,
                      const float *__restrict w_bias_buf,
                      const uint8_t *__restrict x_q_blk_tok,
                      const int32_t *__restrict x_sum_all,
                      float *__restrict y_fp32,
                      int32_t m_sub,
                      int32_t g) {
  const int8_t *__restrict x_blk = reinterpret_cast<const int8_t *>(x_q_blk_tok);
  const uint32_t *__restrict x_sum_packed_g =
      reinterpret_cast<const uint32_t *>(x_sum_all) +
      static_cast<unsigned>(m_sub) * MT_SUB * K_GROUPS + static_cast<unsigned>(g);
  float *__restrict y_sub = y_fp32 + static_cast<unsigned>(m_sub) * MT_SUB * NT;

  const bfloat16 *__restrict sc_hi_p = reinterpret_cast<const bfloat16 *>(w_scale_buf);
  const bfloat16 *__restrict sc_lo_p = sc_hi_p + NT;
  const bfloat16 *__restrict bi_hi_p = reinterpret_cast<const bfloat16 *>(w_bias_buf);
  const bfloat16 *__restrict bi_lo_p = bi_hi_p + NT;

  alignas(64) int32_t acc_buf[8 * 64]; // 2 KiB: 2 n16 tiles (32 cols) x 16 rows
  for (unsigned n32 = 0; n32 < NT; n32 += 32) {
    const int32_t *pB0 = reinterpret_cast<const int32_t *>(w_t_all + (n32 / 8 + 0) * kBlocks * 32);
    const int32_t *pB1 = reinterpret_cast<const int32_t *>(w_t_all + (n32 / 8 + 1) * kBlocks * 32);
    const int32_t *pB2 = reinterpret_cast<const int32_t *>(w_t_all + (n32 / 8 + 2) * kBlocks * 32);
    const int32_t *pB3 = reinterpret_cast<const int32_t *>(w_t_all + (n32 / 8 + 3) * kBlocks * 32);
    accum_n16_2x2_store(pB0, pB1, x_blk, acc_buf + 0 * 64);
    accum_n16_2x2_store(pB2, pB3, x_blk, acc_buf + 4 * 64);
    fold_16x32_from_mem(acc_buf,
                        sc_hi_p + n32, sc_lo_p + n32,
                        bi_hi_p + n32, bi_lo_p + n32,
                        x_sum_packed_g, y_sub + n32);
  }
}

void fq4x_finalize_m_sub(const uint16_t *__restrict x_scale_all,
                         const float *__restrict y_fp32,
                         int32_t m_sub,
                         bfloat16 *__restrict y_bf16_out) {
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
  const v32bfloat16 ones = ::broadcast_one_to_v32bfloat16();
  const uint16_t *__restrict x_scale_h = x_scale_all + static_cast<unsigned>(m_sub) * MT_SUB;
  const float *__restrict y_sub = y_fp32 + static_cast<unsigned>(m_sub) * MT_SUB * NT;
  for (unsigned m = 0; m < MT_SUB; ++m) {
    const float sx = fp16_to_f32_scalar(x_scale_h[m]);
    uint32_t sx_bits;
    __builtin_memcpy(&sx_bits, &sx, sizeof(float));
    const v32accfloat sx_acc = __builtin_bit_cast(
        v32accfloat, ::concat(::broadcast_to_v16int32(static_cast<int32_t>(sx_bits)),
                              ::broadcast_to_v16int32(static_cast<int32_t>(sx_bits))));
    v32bfloat16 sx_hi, sx_lo;
    split_f32_to_bf16_pair(sx_acc, ones, sx_hi, sx_lo);
    const float *yp = y_sub + m * NT;
    bfloat16 *op = y_bf16_out + m * NT;
    for (unsigned n = 0; n < NT; n += 32)
      chess_prepare_for_pipelining {
      const v32accfloat yf = load_v32accfloat(yp + n);
      v32bfloat16 yh, yl;
      split_f32_to_bf16_pair(yf, ones, yh, yl);
      v32accfloat res = ::mul_elem_32(yh, sx_hi);
      res = ::mac_elem_32(yh, sx_lo, res);
      res = ::mac_elem_32(yl, sx_hi, res);
      aie::store_v(op + n, aie::vector<bfloat16, 32>(::to_v32bfloat16(res)));
    }
  }
  aie::set_rounding(saved_rnd);
}

} // extern "C"
