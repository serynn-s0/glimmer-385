#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace glimmer385::gpu {

// Exact Meta QAT dynamic per-token symmetric INT8 activation quantization constants:
//   x_scale = fp16(max(amax / 127.0f, 2^-24))
//   x_q     = clamp(rtne(x / float(x_scale)), -127, 127)
inline constexpr float kActScaleMin = 5.960464477539063e-8f;  // 2^-24 (FP16 min subnormal)

// Alignment & stride preconditions:
//   K3 (gemv_fq4_w4a8): W_packed, x_even, x_odd must be 16-byte aligned (row stride K/2
//     bytes must be a multiple of 16, guaranteed for K % 32 == 0).
//   K4/K5 (WMMA GEMMs): W_packed and x_q must be 16-byte aligned (K % 32 == 0 ensures
//     16-byte aligned row strides for both W_packed [N, K/2] and x_q [M, K]).
//   packed_row_stride_bytes (K3/K4/K4-SplitK/K5): optional W_packed row stride in bytes.
//     0 => tightly packed K/2. When non-zero, must satisfy >= K/2 and 16-byte aligned
//     (e.g. 2176 B for o_proj 6656x4096 to defeat 2 KiB DRAM/L2 stride aliasing).
//     Padding bytes in [K/2, packed_row_stride_bytes) are never read.
//   K4 Split-K: splitk_workspace must be 16-byte aligned and sized >=
//     gemm_fq4_w4a8_m16_splitk_workspace_bytes(M, N, split_k).

// -----------------------------------------------------------------------------
// K1: Fused RMSNorm (exact bf16(w + 1) numerics) + dynamic per-token INT8 quant
//     + group-size x_sum (+ optional de-interleaved x_even/x_odd for M=1 GEMV).
//
// Shapes:
//   x       : [M, K] (bf16 or fp32)
//   weight  : [K] bf16, or nullptr for weightless RMSNorm (e.g., embd_norm)
//   x_q     : [M, K] int8 (optional, may be nullptr)
//   x_even  : [M, K/2] int8 (optional, may be nullptr; x_even[j] = x_q[2*j])
//   x_odd   : [M, K/2] int8 (optional, may be nullptr; x_odd[j]  = x_q[2*j + 1])
//   x_scale : [M] fp16
//   x_sum   : [M, K/group_size] int32
//
//   plus_one: true for target LLM's 4 per-layer sandwich norms (exact bf16(w + 1));
//             false for target final norm (model.language_model.norm.weight) and all
//             DFlash-2 norms (apply w directly). Ignored when weight == nullptr.
//
// Requirements: group_size in {32, 64, 256}, K > 0, K % group_size == 0.
// -----------------------------------------------------------------------------
hipError_t rmsnorm_quant_i8_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size,
    float eps,
    hipStream_t stream = nullptr,
    bool plus_one = true);

hipError_t rmsnorm_quant_i8_f32(
    const float* x,
    const __hip_bfloat16* weight,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size,
    float eps,
    hipStream_t stream = nullptr,
    bool plus_one = true);

// -----------------------------------------------------------------------------
// Fused A4 + K1: Post-norm (post_eps) + residual add -> hidden_out (BF16)
//                followed by Pre-norm (pre_eps) + dynamic per-token INT8 quant.
//
// Aliasing: hidden_out MAY alias residual in-place (UB-free; no __restrict__).
// Numerics: intermediate hidden state is rounded to BF16 before pre-norm so
//           hidden_out, x_scale, x_q/x_even/x_odd, and x_sum match running
//           post_norm_residual_add_bf16 followed by rmsnorm_quant_i8_bf16.
// Requirements: group_size in {32, 64, 256}, H > 0, H % group_size == 0.
// -----------------------------------------------------------------------------
hipError_t post_norm_residual_add_rmsnorm_quant_i8_bf16(
    const __hip_bfloat16* proj,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* w_post,
    const __hip_bfloat16* w_pre,
    __hip_bfloat16* hidden_out,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int H,
    int group_size,
    float post_eps,
    float pre_eps,
    bool post_plus_one = true,
    bool pre_plus_one = true,
    hipStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// K2: Fused SwiGLU (silu(gate) * up in FP32) + dynamic per-token INT8 quant
//     + group-size x_sum (+ optional de-interleaved x_even/x_odd for M=1 GEMV).
// -----------------------------------------------------------------------------
hipError_t swiglu_quant_i8_bf16(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size,
    hipStream_t stream = nullptr);

hipError_t swiglu_quant_i8_f32(
    const float* gate,
    const float* up,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size,
    hipStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// K3: Decode M=1 fractional_q4 W4A8 GEMV (gfx1151 v_dot4_i32_iu8 / sudot4).
//
// Weight layout (exact Meta fractional_q4, low_nibble_even_col):
//   W_packed : [N, K/2] uint8      (q_even = byte & 0x0F, q_odd = byte >> 4)
//   W_scale  : [N, K/group_size] __half
//   W_offset : [N, K/group_size] __half (fractional zero-point; 0.0 for symmetric)
// Activation:
//   x_even   : [K/2] int8
//   x_odd    : [K/2] int8
//   x_scale  : [1] __half
//   x_sum    : [K/group_size] int32
// Output:
//   y_bf16   : [N] bf16  (or y_f32: [N] fp32)
//
// Requirements: group_size in {32, 64, 256}, K > 0, K % group_size == 0.
// -----------------------------------------------------------------------------
hipError_t gemv_fq4_w4a8_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_even,
    const int8_t* x_odd,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* y,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

hipError_t gemv_fq4_w4a8_f32(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_even,
    const int8_t* x_odd,
    const __half* x_scale,
    const int32_t* x_sum,
    float* y,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

// -----------------------------------------------------------------------------
// K4: DFlash-2 Verify M=16 (1 <= M <= 16) fractional_q4 W4A8 skinny-GEMM
//     (gfx1151 v_wmma_i32_16x16x16_iu8, signA=true/i8 x signB=false/u8).
//
// Activation:
//   x_q      : [M, K] int8
//   x_scale  : [M] __half
//   x_sum    : [M, K/group_size] int32
// Output:
//   y        : [M, N] bf16 (or fp32)
//
// Requirements: 1 <= M <= 16, group_size in {32, 64, 256}, K % group_size == 0.
// -----------------------------------------------------------------------------
hipError_t gemm_fq4_w4a8_m16_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

hipError_t gemm_fq4_w4a8_m16_f32(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

// Deterministic Split-K variant of K4 for wave-tail elimination (e.g. down_proj 6656x19968,
// o_proj 6656x4096, k/v_proj 256x6656). Splits strictly on BK=256 (group) boundaries, writes
// partial FP32 sums [split_k, M, N] into splitk_workspace, then deterministically sums in
// order s = 0..split_k-1 (no atomicAdd). bn must be 32 or 64; split_k >= 1.
inline constexpr size_t gemm_fq4_w4a8_m16_splitk_workspace_bytes(int M, int N, int split_k) {
    return (M > 0 && N > 0 && split_k > 0)
               ? static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) *
                     sizeof(float)
               : 0u;
}

hipError_t gemm_fq4_w4a8_m16_splitk_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    int group_size,
    int split_k,
    int bn,
    float* splitk_workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

hipError_t gemm_fq4_w4a8_m16_splitk_f32(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int split_k,
    int bn,
    float* splitk_workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

// -----------------------------------------------------------------------------
// Fused K4 M<=16 gate_proj + up_proj + SwiGLU (silu(gate)*up in FP32) -> BF16.
// Reads x_q ONCE per BK=256 tile for both W_gate and W_up, halves BF16 output
// writes, and optionally tracks per-row absmax of the BF16-rounded output into
// row_amax[M] (must be zero-initialized before first call; quant_i8_from_bf16_amax
// resets row_amax[m] = 0.0f for zero-memset reuse).
// Requirements: 1 <= M <= 16, group_size == 256, K % 256 == 0.
// -----------------------------------------------------------------------------
hipError_t gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
    const uint8_t* Wg_packed,
    const __half* Wg_scale,
    const __half* Wg_offset,
    const uint8_t* Wu_packed,
    const __half* Wu_scale,
    const __half* Wu_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* d_swiglu,
    float* row_amax,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int wg_row_stride_bytes = 0,
    int wu_row_stride_bytes = 0);

// Single-pass dynamic symmetric INT8 quantization from BF16 + precomputed per-row
// absmax. Reads row_amax[m] and resets it to 0.0f after computing x_scale[m].
// Requirements: M > 0, K > 0, group_size in {32, 64, 256}, K % group_size == 0.
hipError_t quant_i8_from_bf16_amax(
    const __hip_bfloat16* x,
    float* row_amax,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size,
    hipStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// K5: Prefill M>=16..1024+ fractional_q4 W4A8 tiled GEMM
//     (gfx1151 v_wmma_i32_16x16x16_iu8, signA=true/i8 x signB=false/u8).
//
// Requirements: M >= 1, N >= 1, group_size in {32, 64, 256}, K % group_size == 0.
// -----------------------------------------------------------------------------
hipError_t gemm_fq4_w4a8_prefill_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

hipError_t gemm_fq4_w4a8_prefill_f32(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

// Optional tuning selector for K5 benchmarking inside test_w4a8_kernels.
enum class PrefillTileConfig : int {
    Auto = 0,
    BM64_BN128_BK64_W8,       // 8 waves (2x4), 2x2 WMMA/wave (32 acc_i32 + 32 acc_f)
    BM128_BN128_BK64_W16,     // 16 waves (4x4), 2x2 WMMA/wave
    BM128_BN128_BK128_W16,    // 16 waves (4x4), 2x2 WMMA/wave, double-buf BK=128
    BM128_BN64_BK64_W8,       // 8 waves (4x2), 2x2 WMMA/wave
    BM128_BN128_BK64_W8_4x2,  // 8 waves (4x2), 2x4 WMMA/wave, double-buf BK=64
    BM64_BN128_BK128_W8,      // 8 waves (2x4), 2x2 WMMA/wave, double-buf BK=128
    BM128_BN128_BK128_W8_4x2, // 8 waves (4x2), 2x4 WMMA/wave, double-buf BK=128
    BM128_BN256_BK64_W16_4x4, // 16 waves (4x4), 2x4 WMMA/wave, double-buf BK=64 (32 KiB LDS)
    BM64_BN256_BK128_W8_2x4,  // 8 waves (2x4), 2x4 WMMA/wave, double-buf BK=128 (48 KiB LDS)
    BM128_BN128_BK256_W16_SGL,// 16 waves (4x4), 2x2 WMMA/wave, single-buf BK=256 (1 grp/tile)
};

hipError_t gemm_fq4_w4a8_prefill_bf16_cfg(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    int group_size,
    PrefillTileConfig cfg,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0);

}  // namespace glimmer385::gpu
