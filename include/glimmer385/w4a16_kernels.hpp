#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace glimmer385::gpu {

// Deterministic Split-K workspace sizing for W4A16 WMMA GEMM.
// Writes partial FP32 sums [split_k, M, N] and reduces in order s = 0..split_k-1 (no atomicAdd).
inline constexpr size_t gemm_fq4_w4a16_splitk_workspace_bytes(int M, int N, int split_k) {
    return (M > 0 && N > 0 && split_k > 1)
               ? static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) *
                     sizeof(float)
               : 0u;
}

// Exact fractional_q4 W4A16 (unquantized BF16 activations, weight-only INT4):
//   w = (float(q) + float(W_offset)) * float(W_scale)
//   y[m, n] = sum_k x[m, k] * w[n, k]
//
// Dispatch:
//   - M == 1       : vectorized uint4 BF16 GEMV
//   - 2 <= M <= 16 : gfx1151 v_wmma_f32_16x16x16_bf16_w32 skinny-GEMM (+ optional Split-K)
//   - M > 16       : tiled v_wmma_f32_16x16x16_bf16_w32 prefill GEMM (LDS X & W tiles)
//
// Requirements:
//   - group_size in {32, 64, 256}, K > 0, K % group_size == 0
//   - packed_row_stride_bytes == 0 -> K/2; when non-zero, >= K/2 and 16-byte aligned.
//   - When M > 1, W_packed and x must be 16-byte aligned (uint4 loads).
//   - split_k == 0 selects an automatic CU-saturating split factor when workspace suffices.
hipError_t gemm_fq4_w4a16_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    int group_size = 256,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0,
    int split_k = 0,
    float* splitk_workspace = nullptr,
    size_t workspace_bytes = 0);

hipError_t gemm_fq4_w4a16_f32(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const __hip_bfloat16* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size = 256,
    hipStream_t stream = nullptr,
    int packed_row_stride_bytes = 0,
    int split_k = 0,
    float* splitk_workspace = nullptr,
    size_t workspace_bytes = 0,
    float out_mul = 1.0f,
    float softcap = 0.0f);

}  // namespace glimmer385::gpu
