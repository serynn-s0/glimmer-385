#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace glimmer385::gpu {

// Muse Glimmer 1.5 exact model constants (verified from config.json & qat_quantization_spec.json)
inline constexpr int kGlimmerHiddenSize = 6656;
inline constexpr int kGlimmerVocabSize = 202048;
inline constexpr int kGlimmerNumQHeads = 32;
inline constexpr int kGlimmerNumKvHeads = 2;
inline constexpr int kGlimmerHeadDim = 128;
inline constexpr int kGlimmerQDim = kGlimmerNumQHeads * kGlimmerHeadDim;      // 4096
inline constexpr int kGlimmerKvDim = kGlimmerNumKvHeads * kGlimmerHeadDim;    // 256
inline constexpr int kGlimmerQkvGateDim = kGlimmerQDim + 2 * kGlimmerKvDim + kGlimmerQDim;  // 8704
inline constexpr int kGlimmerSwaWindow = 2048;
inline constexpr float kGlimmerRopeTheta = 500000.0f;
inline constexpr float kGlimmerRmsEps = 1e-5f;
inline constexpr float kGlimmerPostNormEps = 1e-8f;
inline constexpr float kGlimmerQkScaleFactor = 3.87f;
inline constexpr float kGlimmerKqScale = 0.08838834764831845f;  // 1 / sqrt(128)
inline constexpr float kGlimmerOutputMultiplier = 0.19611613513818404f;
inline constexpr float kGlimmerLogitSoftcap = 20.0f;
inline constexpr float kGlimmerKvScaleMin = 5.960464477539063e-8f;  // 2^-24

// Global NoPE KV cache quantization format (13 layers: 3,7,11,...,51).
enum class GlobalKvFormat : int {
    FQ4_GS32 = 0,  // Exact Meta QAT fractional_q4 gs=32 (80 B / head / tok: 64B q + 8B scale + 8B offset)
    Q8_GS32  = 1,  // Symmetric INT8 gs=32 (136 B / head / tok: 128B q + 8B scale)
};

// SoA view over a single global NoPE layer's KV cache.
// For head_dim = 128, group_size = 32 -> 4 groups per head:
//   FQ4_GS32:
//     k_packed, v_packed : [capacity, n_kv_heads, 64] uint8  (low_nibble_even_col)
//     k_scale,  v_scale  : [capacity, n_kv_heads, 4]  __half
//     k_offset, v_offset : [capacity, n_kv_heads, 4]  __half
//   Q8_GS32:
//     k_packed, v_packed : [capacity, n_kv_heads, 128] uint8 (reinterpreted as int8_t)
//     k_scale,  v_scale  : [capacity, n_kv_heads, 4]   __half
//     k_offset, v_offset : nullptr (unused)
struct GlobalKvCacheView {
    GlobalKvFormat format = GlobalKvFormat::FQ4_GS32;
    int capacity = 0;
    int n_kv_heads = kGlimmerNumKvHeads;
    uint8_t* k_packed = nullptr;
    uint8_t* v_packed = nullptr;
    __half* k_scale = nullptr;
    __half* v_scale = nullptr;
    __half* k_offset = nullptr;
    __half* v_offset = nullptr;
};

// Fixed-size sliding-window BF16 ring-buffer KV cache view (39 layers: l % 4 != 3).
//   k, v : [ring_capacity, n_kv_heads, head_dim] __hip_bfloat16
//   ring_capacity defaults to window when <= 0; must be a power of 2 >= window.
struct SlidingKvCacheView {
    int window = kGlimmerSwaWindow;
    int n_kv_heads = kGlimmerNumKvHeads;
    __hip_bfloat16* k = nullptr;
    __hip_bfloat16* v = nullptr;
    int ring_capacity = 0;
};

// -----------------------------------------------------------------------------
// A1: Fused embed_tokens fractional_q4 lookup + weightless RMSNorm (embd_norm).
//
// Weights:
//   W_packed : [vocab_size, K/2] uint8   (low_nibble_even_col)
//   W_scale  : [vocab_size, K/group_size] __half
//   W_offset : [vocab_size, K/group_size] __half
// Inputs:
//   token_ids : [M] int32
// Output:
//   out       : [M, K] __hip_bfloat16
//
// Each looked-up weight is dequantized to BF16 (matching exact trained embedding
// table values), and when apply_rms_norm == true weightless FP32 RMSNorm (eps = 1e-5)
// is applied in registers (set false for DFlash-2, which reuses embed_tokens directly).
// -----------------------------------------------------------------------------
hipError_t embd_lookup_norm_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int32_t* token_ids,
    __hip_bfloat16* out,
    int M,
    int vocab_size,
    int K,
    int group_size = 256,
    float eps = kGlimmerRmsEps,
    hipStream_t stream = nullptr,
    bool apply_rms_norm = true);

// -----------------------------------------------------------------------------
// A2: Fused QK weightless RMSNorm (+ qk_scale_factor on Q, 1.0 on K)
//     + HF half-split RoPE (sliding layers only; NoPE on global layers)
//     + KV cache write (BF16 ring buffer OR global FQ4_GS32 / Q8_GS32).
//
// Input:
//   qkv_gate : [M, qkv_gate_stride] __hip_bfloat16
//              Default row layout: Q[n_q*128] | K[n_kv*128] | V[n_kv*128] | Gate[n_q*128]
//              (qkv_gate_stride == 0 uses n_q*128 + 2*n_kv*128 + n_q*128 = 8704).
// Output:
//   q_ready  : [M, n_q_heads, 128] __hip_bfloat16 (normed, scaled, RoPE'd if sliding)
//   kv_swa   : non-null when is_global == false
//   kv_glob  : non-null when is_global == true
// -----------------------------------------------------------------------------
hipError_t qk_norm_rope_kv_write_bf16(
    const __hip_bfloat16* qkv_gate,
    __hip_bfloat16* q_ready,
    SlidingKvCacheView* kv_swa,
    GlobalKvCacheView* kv_glob,
    int M,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    bool is_global,
    float rope_theta = kGlimmerRopeTheta,
    float qk_scale_factor = kGlimmerQkScaleFactor,
    float rms_eps = kGlimmerRmsEps,
    int qkv_gate_stride = 0,
    hipStream_t stream = nullptr,
    const int32_t* d_start_pos = nullptr);

// -----------------------------------------------------------------------------
// A3: Online-softmax FlashAttention2 + Fused Sigmoid Gate + Dynamic Per-Token
//     Symmetric INT8 Quantization Epilogue (ready for o_proj W4A8 GEMV/GEMM).
//
// Workspace sizing helpers (both sliding and global standardize on BF16 gated_buf):
//   - Sliding: partial_O [M, n_q_heads, num_splits, head_dim] float (if split),
//     partial_ml [M, n_q_heads, num_splits] float2 (if split), gated [M, q_dim] bf16.
//   - Global (split-KV): same layout, BF16 gated_buf matching Meta QAT spec.
// -----------------------------------------------------------------------------
inline constexpr int flash_attn_default_num_splits(int M, int kv_len) {
    if (M > 16 || kv_len <= 512) return 1;
    if (kv_len <= 2048) return 8;
    if (kv_len <= 8192) return 16;
    if (kv_len <= 32768) return 32;
    return 64;
}

inline constexpr int flash_attn_sliding_default_num_splits(int M, int kv_len) {
    if (M > 16 || kv_len <= 128) return 1;
    if (M == 1) return (kv_len <= 512) ? 8 : 32;
    return 8;
}

inline constexpr size_t flash_attn_sliding_workspace_bytes(
    int M,
    int q_dim,
    int num_splits = 32,
    int head_dim = kGlimmerHeadDim) {
    if (M <= 0 || q_dim <= 0) return 0u;
    const size_t gated_bytes = static_cast<size_t>(M) * static_cast<size_t>(q_dim) * sizeof(__hip_bfloat16);
    if (num_splits <= 1) return gated_bytes;
    const int n_q_heads = q_dim / head_dim;
    const size_t po_bytes = static_cast<size_t>(M) * static_cast<size_t>(n_q_heads) *
                            static_cast<size_t>(num_splits) * static_cast<size_t>(head_dim) * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(M) * static_cast<size_t>(n_q_heads) *
                            static_cast<size_t>(num_splits) * sizeof(float2);
    const size_t po_aligned = (po_bytes + 15u) & ~size_t(15u);
    const size_t ml_aligned = (ml_bytes + 15u) & ~size_t(15u);
    return po_aligned + ml_aligned + gated_bytes;
}

inline constexpr size_t flash_attn_global_workspace_bytes(int M, int n_q_heads, int head_dim, int num_splits) {
    if (M <= 0 || n_q_heads <= 0 || head_dim <= 0 || num_splits <= 0) return 0u;
    const size_t q_dim = static_cast<size_t>(n_q_heads) * static_cast<size_t>(head_dim);
    const size_t gated_bytes = static_cast<size_t>(M) * q_dim * sizeof(__hip_bfloat16);
    if (num_splits <= 1) return gated_bytes;
    const size_t po_bytes = static_cast<size_t>(M) * static_cast<size_t>(n_q_heads) *
                            static_cast<size_t>(num_splits) * static_cast<size_t>(head_dim) * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(M) * static_cast<size_t>(n_q_heads) *
                            static_cast<size_t>(num_splits) * sizeof(float2);
    // Align each sub-region to 16 bytes
    const size_t po_aligned = (po_bytes + 15u) & ~size_t(15u);
    const size_t ml_aligned = (ml_bytes + 15u) & ~size_t(15u);
    return po_aligned + ml_aligned + gated_bytes;
}

// Standalone dynamic per-token symmetric INT8 quant (used internally by A3 epilogue,
// also callable directly for testing or fused pipelines).
hipError_t quant_i8_per_token_bf16(
    const __hip_bfloat16* x,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size = 256,
    hipStream_t stream = nullptr);

hipError_t quant_i8_per_token_f32(
    const float* x,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size = 256,
    hipStream_t stream = nullptr);

// Sliding-window (BF16 ring buffer) FlashAttention2 + sigmoid(gate) + INT8 quant epilogue.
// gate        : pointer to row 0, col 0 of the gate matrix [M, q_dim] (e.g. qkv_gate + q_dim + 2*kv_dim)
// gate_stride : row stride of gate in __hip_bfloat16 elements (0 -> q_dim)
// attn_gated_out : optional BF16 output [M, q_dim] after sigmoid gate (may be nullptr)
hipError_t flash_attn_sliding_gated_quant_i8(
    const __hip_bfloat16* q_ready,
    const SlidingKvCacheView& kv_swa,
    const __hip_bfloat16* gate,
    int gate_stride,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    void* workspace,
    size_t workspace_bytes,
    int M,
    int start_pos,
    int n_q_heads,
    int head_dim,
    int group_size = 256,
    float kq_scale = kGlimmerKqScale,
    __hip_bfloat16* attn_gated_out = nullptr,
    hipStream_t stream = nullptr,
    int num_splits = 0,
    const int32_t* d_start_pos = nullptr);

// Global NoPE (FQ4_GS32 or Q8_GS32) FlashDecoding (Split-KV for M <= 16) + sigmoid(gate)
// + INT8 quant epilogue.
// num_splits == 0 selects flash_attn_default_num_splits(M, start_pos + M).
hipError_t flash_attn_global_gated_quant_i8(
    const __hip_bfloat16* q_ready,
    const GlobalKvCacheView& kv_glob,
    const __hip_bfloat16* gate,
    int gate_stride,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    void* workspace,
    size_t workspace_bytes,
    int M,
    int start_pos,
    int n_q_heads,
    int head_dim,
    int group_size = 256,
    int num_splits = 0,
    float kq_scale = kGlimmerKqScale,
    __hip_bfloat16* attn_gated_out = nullptr,
    hipStream_t stream = nullptr,
    const int32_t* d_start_pos = nullptr);

// -----------------------------------------------------------------------------
// A4: Fused Post-Norm + Residual Add (BF16).
//   out[m, k] = bf16(residual[m, k] + rmsnorm(x[m], eps) * w_eff[k])
//   where w_eff[k] = plus_one ? bf16(w[k] + 1.0f) : w[k].
//   (Supports in-place out == residual or out == x.)
// -----------------------------------------------------------------------------
hipError_t post_norm_residual_add_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* weight,
    __hip_bfloat16* out,
    int M,
    int K,
    float eps = kGlimmerPostNormEps,
    bool plus_one = true,
    hipStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// A5: Logit scaling and tanh softcapping (FP32).
//   if softcap > 0: out[i] = softcap * tanh((in[i] * output_multiplier) / softcap)
//   else:           out[i] = in[i] * output_multiplier
//   (Supports in-place out == in.)
// -----------------------------------------------------------------------------
hipError_t logit_scale_softcap_f32(
    const float* in,
    float* out,
    int64_t n,
    float output_multiplier = kGlimmerOutputMultiplier,
    float softcap = kGlimmerLogitSoftcap,
    hipStream_t stream = nullptr);

}  // namespace glimmer385::gpu
