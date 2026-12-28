#include "glimmer385/attn_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace glimmer385::gpu {
namespace {

inline constexpr float kLog2e = 1.4426950408889634f;
using f16x16  = _Float16 __attribute__((ext_vector_type(16)));
using bf16x16 = short __attribute__((ext_vector_type(16)));
using f32x8   = float __attribute__((ext_vector_type(8)));

// -----------------------------------------------------------------------------
// Shared device helpers (Wave32 gfx1151, race-free reductions, exact QAT math)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor(val, off, 32);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor(val, off, 32));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_min(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fminf(val, __shfl_xor(val, off, 32));
    }
    return val;
}

// Race-free block reductions (requires smem >= blockDim.x / 32 floats).
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    val = warp_reduce_sum(val);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wval = (lane < n_warps) ? smem[lane] : 0.0f;
        wval = warp_reduce_sum(wval);
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    val = warp_reduce_max(val);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wval = (lane < n_warps) ? smem[lane] : -INFINITY;
        wval = warp_reduce_max(wval);
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int8_t quant_i8_rtne(float val, float scale_f) {
    float q = rintf(val / scale_f);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(q));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ short bf16_to_raw(float v) {
    const __hip_bfloat16 b = __float2bfloat16(v);
    short r;
    __builtin_memcpy(&r, &b, sizeof(r));
    return r;
}

// HF half-split RoPE frequency computation in FP64 with FP64 range reduction + sincosf
// (zero phase drift up to 1M+ ctx, ~10x faster than full FP64 pow+sincos on gfx1151).
__device__ __forceinline__ void rope_cos_sin(int pos, int i, int head_dim, float theta,
                                             float& c, float& s) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
    const double inv_freq = exp2(-exponent * log2(static_cast<double>(theta)));
    const double angle = static_cast<double>(pos) * inv_freq;
    const double reduced = angle - floor(angle * kInvTwoPi) * kTwoPi;
    sincosf(static_cast<float>(reduced), &s, &c);
}

// Exact Meta QAT fractional_q4 gs=32 quantization of one 32-element group mapped
// 1-to-1 across a Wave32 warp (lane l holds element l of the group).
__device__ __forceinline__ void quant_store_fq4_gs32_warp(
    float val,
    uint8_t* dst_packed16,
    __half* dst_scale,
    __half* dst_offset) {
    const int lane = threadIdx.x & 31;
    const float low = warp_reduce_min(val);
    const float high = warp_reduce_max(val);
    const float span = (high - low > 0.0f) ? (high - low) : fabsf(high);
    const __half scale_h = __float2half_rn(fmaxf(span / 15.0f, kGlimmerKvScaleMin));
    const float scale_f = __half2float(scale_h);
    const __half offset_h = __float2half_rn(low / scale_f);
    const float offset_f = __half2float(offset_h);

    float qf = rintf(val / scale_f - offset_f);
    qf = fminf(fmaxf(qf, 0.0f), 15.0f);
    const uint32_t q = static_cast<uint32_t>(static_cast<int>(qf));
    const uint32_t q_odd = __shfl_down(q, 1, 32);

    if ((lane & 1) == 0) {
        dst_packed16[lane >> 1] = static_cast<uint8_t>(q | (q_odd << 4));
    }
    if (lane == 0) {
        *dst_scale = scale_h;
        *dst_offset = offset_h;
    }
}

// Symmetric INT8 gs=32 quantization of one 32-element group across a Wave32 warp.
__device__ __forceinline__ void quant_store_q8_gs32_warp(
    float val,
    uint8_t* dst_q32,
    __half* dst_scale) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_reduce_max(fabsf(val));
    const __half scale_h = __float2half_rn(fmaxf(amax / 127.0f, kGlimmerKvScaleMin));
    const float scale_f = __half2float(scale_h);
    reinterpret_cast<int8_t*>(dst_q32)[lane] = quant_i8_rtne(val, scale_f);
    if (lane == 0) {
        *dst_scale = scale_h;
    }
}

// -----------------------------------------------------------------------------
// A1: Fused embed_tokens fractional_q4 lookup + optional weightless RMSNorm (BF16).
// -----------------------------------------------------------------------------
__global__ void embd_lookup_norm_bf16_kernel(
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const int32_t* __restrict__ token_ids,
    __hip_bfloat16* __restrict__ out,
    int vocab_size,
    int K,
    int group_size,
    float eps,
    bool apply_rms_norm) {
    __shared__ float smem[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tok = token_ids[m];
    if (tok < 0 || tok >= vocab_size) return;

    const int n_groups = K / group_size;
    const uint8_t* row_p = W_packed + static_cast<int64_t>(tok) * (K >> 1);
    const __half* row_s = W_scale + static_cast<int64_t>(tok) * n_groups;
    const __half* row_o = W_offset + static_cast<int64_t>(tok) * n_groups;
    __hip_bfloat16* row_out = out + static_cast<int64_t>(m) * K;

    float sum_sq = 0.0f;
    const int half_K = K >> 1;
    for (int j = tid; j < half_K; j += blockDim.x) {
        const uint8_t b = row_p[j];
        const int g = (j << 1) / group_size;
        const float sc = __half2float(row_s[g]);
        const float off = __half2float(row_o[g]);
        const __hip_bfloat16 w0_bf = __float2bfloat16((static_cast<float>(b & 0xFu) + off) * sc);
        const __hip_bfloat16 w1_bf = __float2bfloat16((static_cast<float>(b >> 4) + off) * sc);
        if (apply_rms_norm) {
            const float w0 = __bfloat162float(w0_bf);
            const float w1 = __bfloat162float(w1_bf);
            sum_sq += w0 * w0 + w1 * w1;
        }
        row_out[2 * j] = w0_bf;
        row_out[2 * j + 1] = w1_bf;
    }

    if (!apply_rms_norm) return;
    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
    for (int i = tid; i < K; i += blockDim.x) {
        row_out[i] = __float2bfloat16(__bfloat162float(row_out[i]) * inv_rms);
    }
}

__global__ void embd_lookup_norm_bf16_k6656_kernel(
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const int32_t* __restrict__ token_ids,
    __hip_bfloat16* __restrict__ out,
    int vocab_size,
    int group_size,
    float eps,
    bool apply_rms_norm) {
    constexpr int K = 6656;
    constexpr int N_BYTES = 13;
    __shared__ float smem[8];

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tok = token_ids[m];
    if (tok < 0 || tok >= vocab_size) return;

    const int n_groups = K / group_size;
    const uint8_t* row_p = W_packed + static_cast<int64_t>(tok) * (K >> 1);
    const __half* row_s = W_scale + static_cast<int64_t>(tok) * n_groups;
    const __half* row_o = W_offset + static_cast<int64_t>(tok) * n_groups;
    __hip_bfloat162* row_out2 = reinterpret_cast<__hip_bfloat162*>(out + static_cast<int64_t>(m) * K);

    __hip_bfloat162 vals[N_BYTES];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_BYTES; ++it) {
        const int j = tid + it * 256;
        const uint8_t b = row_p[j];
        const int g = (j << 1) / group_size;
        const float sc = __half2float(row_s[g]);
        const float off = __half2float(row_o[g]);
        const __hip_bfloat16 w0_bf = __float2bfloat16((static_cast<float>(b & 0xFu) + off) * sc);
        const __hip_bfloat16 w1_bf = __float2bfloat16((static_cast<float>(b >> 4) + off) * sc);
        if (apply_rms_norm) {
            const float w0 = __bfloat162float(w0_bf);
            const float w1 = __bfloat162float(w1_bf);
            sum_sq += w0 * w0 + w1 * w1;
        }
        vals[it] = __halves2bfloat162(w0_bf, w1_bf);
    }

    if (!apply_rms_norm) {
        #pragma unroll
        for (int it = 0; it < N_BYTES; ++it) {
            row_out2[tid + it * 256] = vals[it];
        }
        return;
    }

    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
    #pragma unroll
    for (int it = 0; it < N_BYTES; ++it) {
        const float w0 = __bfloat162float(vals[it].x) * inv_rms;
        const float w1 = __bfloat162float(vals[it].y) * inv_rms;
        row_out2[tid + it * 256] = __halves2bfloat162(__float2bfloat16(w0), __float2bfloat16(w1));
    }
}

// -----------------------------------------------------------------------------
// A2: QK weightless RMSNorm (+ qk_scale_factor on Q) + FP64-phase HF RoPE
//     (sliding only; NoPE on global) + KV write (BF16 ring or FQ4_GS32 / Q8_GS32).
// -----------------------------------------------------------------------------
__global__ void qk_norm_rope_kv_write_d128_kernel(
    const __hip_bfloat16* __restrict__ qkv_gate,
    __hip_bfloat16* __restrict__ q_ready,
    __hip_bfloat16* __restrict__ swa_k,
    __hip_bfloat16* __restrict__ swa_v,
    int swa_window_mask,
    uint8_t* __restrict__ glob_k_packed,
    uint8_t* __restrict__ glob_v_packed,
    __half* __restrict__ glob_k_scale,
    __half* __restrict__ glob_v_scale,
    __half* __restrict__ glob_k_offset,
    __half* __restrict__ glob_v_offset,
    int glob_format,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    bool is_global,
    float rope_theta,
    float qk_scale_factor,
    float rms_eps,
    int qkv_gate_stride,
    const int32_t* d_start_pos) {
    __shared__ float smem[2];
    const int head_block = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int pos = (d_start_pos ? *d_start_pos : start_pos) + m;
    const int q_dim = n_q_heads * 128;
    const int kv_dim = n_kv_heads * 128;

    const __hip_bfloat16* row = qkv_gate + static_cast<int64_t>(m) * qkv_gate_stride;

    if (head_block < n_q_heads) {
        const int h = head_block;
        const __hip_bfloat16* src = row + h * 128;
        float x0 = __bfloat162float(src[tid]);
        float x1 = __bfloat162float(src[tid + 64]);
        const float sum_sq = block_reduce_sum(x0 * x0 + x1 * x1, smem);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + rms_eps) * qk_scale_factor;
        x0 *= inv_rms;
        x1 *= inv_rms;
        if (!is_global && rope_theta > 0.0f) {
            float c, s;
            rope_cos_sin(pos, tid, 128, rope_theta, c, s);
            const float r0 = x0 * c - x1 * s;
            const float r1 = x1 * c + x0 * s;
            x0 = r0;
            x1 = r1;
        }
        __hip_bfloat16* dst = q_ready + (static_cast<int64_t>(m) * n_q_heads + h) * 128;
        dst[tid] = __float2bfloat16(x0);
        dst[tid + 64] = __float2bfloat16(x1);
    } else if (head_block < n_q_heads + n_kv_heads) {
        const int h = head_block - n_q_heads;
        const __hip_bfloat16* src = row + q_dim + h * 128;
        float x0 = __bfloat162float(src[tid]);
        float x1 = __bfloat162float(src[tid + 64]);
        const float sum_sq = block_reduce_sum(x0 * x0 + x1 * x1, smem);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + rms_eps);
        x0 *= inv_rms;
        x1 *= inv_rms;
        if (!is_global) {
            if (rope_theta > 0.0f) {
                float c, s;
                rope_cos_sin(pos, tid, 128, rope_theta, c, s);
                const float r0 = x0 * c - x1 * s;
                const float r1 = x1 * c + x0 * s;
                x0 = r0;
                x1 = r1;
            }
            const int slot = pos & swa_window_mask;
            __hip_bfloat16* dst = swa_k + (static_cast<int64_t>(slot) * n_kv_heads + h) * 128;
            dst[tid] = __float2bfloat16(x0);
            dst[tid + 64] = __float2bfloat16(x1);
        } else {
            const int64_t head_idx = static_cast<int64_t>(pos) * n_kv_heads + h;
            const int g0 = warp;
            const int g1 = warp + 2;
            if (glob_format == static_cast<int>(GlobalKvFormat::FQ4_GS32)) {
                quant_store_fq4_gs32_warp(x0, glob_k_packed + head_idx * 64 + g0 * 16,
                                          glob_k_scale + head_idx * 4 + g0,
                                          glob_k_offset + head_idx * 4 + g0);
                quant_store_fq4_gs32_warp(x1, glob_k_packed + head_idx * 64 + g1 * 16,
                                          glob_k_scale + head_idx * 4 + g1,
                                          glob_k_offset + head_idx * 4 + g1);
            } else {
                quant_store_q8_gs32_warp(x0, glob_k_packed + head_idx * 128 + g0 * 32,
                                         glob_k_scale + head_idx * 4 + g0);
                quant_store_q8_gs32_warp(x1, glob_k_packed + head_idx * 128 + g1 * 32,
                                         glob_k_scale + head_idx * 4 + g1);
            }
        }
    } else {
        const int h = head_block - n_q_heads - n_kv_heads;
        const __hip_bfloat16* src = row + q_dim + kv_dim + h * 128;
        if (!is_global) {
            const int slot = pos & swa_window_mask;
            __hip_bfloat16* dst = swa_v + (static_cast<int64_t>(slot) * n_kv_heads + h) * 128;
            dst[tid] = src[tid];
            dst[tid + 64] = src[tid + 64];
        } else {
            const float x0 = __bfloat162float(src[tid]);
            const float x1 = __bfloat162float(src[tid + 64]);
            const int64_t head_idx = static_cast<int64_t>(pos) * n_kv_heads + h;
            const int g0 = warp;
            const int g1 = warp + 2;
            if (glob_format == static_cast<int>(GlobalKvFormat::FQ4_GS32)) {
                quant_store_fq4_gs32_warp(x0, glob_v_packed + head_idx * 64 + g0 * 16,
                                          glob_v_scale + head_idx * 4 + g0,
                                          glob_v_offset + head_idx * 4 + g0);
                quant_store_fq4_gs32_warp(x1, glob_v_packed + head_idx * 64 + g1 * 16,
                                          glob_v_scale + head_idx * 4 + g1,
                                          glob_v_offset + head_idx * 4 + g1);
            } else {
                quant_store_q8_gs32_warp(x0, glob_v_packed + head_idx * 128 + g0 * 32,
                                         glob_v_scale + head_idx * 4 + g0);
                quant_store_q8_gs32_warp(x1, glob_v_packed + head_idx * 128 + g1 * 32,
                                         glob_v_scale + head_idx * 4 + g1);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// A3 Helper: Dynamic per-token symmetric INT8 quant (+ independent x_even/x_odd + x_sum).
// -----------------------------------------------------------------------------
template <typename T, int GROUP_SIZE>
__global__ void quant_i8_per_token_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ x_q,
    int8_t* __restrict__ x_even,
    int8_t* __restrict__ x_odd,
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int K) {
    __shared__ float smem[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_groups = K / GROUP_SIZE;
    const T* row_x = x + static_cast<int64_t>(m) * K;

    auto read_f32 = [](T v) -> float {
        if constexpr (std::is_same_v<T, __hip_bfloat16>) {
            return __bfloat162float(v);
        } else {
            return v;
        }
    };

    float amax = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(read_f32(row_x[i])));
    }
    const float global_amax = block_reduce_max(amax, smem);
    const __half scale_h = __float2half_rn(fmaxf(global_amax / 127.0f, kGlimmerKvScaleMin));
    const float scale_f = __half2float(scale_h);
    if (tid == 0) x_scale[m] = scale_h;

    int8_t* row_q = x_q ? (x_q + static_cast<int64_t>(m) * K) : nullptr;
    int8_t* row_e = x_even ? (x_even + static_cast<int64_t>(m) * (K >> 1)) : nullptr;
    int8_t* row_o = x_odd ? (x_odd + static_cast<int64_t>(m) * (K >> 1)) : nullptr;
    int32_t* row_s = x_sum ? (x_sum + static_cast<int64_t>(m) * n_groups) : nullptr;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    for (int g = warp; g < n_groups; g += n_warps) {
        int32_t g_sum = 0;
        const int base = g * GROUP_SIZE;
        for (int off = lane * 2; off < GROUP_SIZE; off += 64) {
            const int idx0 = base + off;
            const int idx1 = idx0 + 1;
            const int8_t q0 = quant_i8_rtne(read_f32(row_x[idx0]), scale_f);
            const int8_t q1 = quant_i8_rtne(read_f32(row_x[idx1]), scale_f);
            g_sum += static_cast<int32_t>(q0) + static_cast<int32_t>(q1);
            if (row_q) {
                row_q[idx0] = q0;
                row_q[idx1] = q1;
            }
            if (row_e) row_e[idx0 >> 1] = q0;
            if (row_o) row_o[idx0 >> 1] = q1;
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            g_sum += __shfl_xor(g_sum, sh, 32);
        }
        if (row_s && lane == 0) {
            row_s[g] = g_sum;
        }
    }
}

// -----------------------------------------------------------------------------
// High-throughput gfx1151 WMMA FlashAttention2 / FlashDecoding helpers.
//
// Zero LDS bank-conflict padding (verified for ds_read_b128):
//   Q_STRIDE = 136 halfs (272 B = 68 dwords, 68 % 32 = 4)
//   K_STRIDE = 136 halfs
//   VT_STRIDE = 40 halfs for BK=32 (80 B = 20 dwords) / 24 halfs for BK=16 (48 B = 12 dwords)
//   P_STRIDE = 24 halfs  (48 B = 12 dwords)
//
// Exact verified Wave32 register layout (both f16_w32 & bf16_w32: max_err = 4e-6):
//   lane l: lm = l & 15, lg = l >> 4.
//   A: a[0..15] = A[lm, 0..15], B: b[0..15] = B[0..15, lm]
//   C: c[i] = C[row = lg + 2*i, col = lm] for i = 0..7.
// -----------------------------------------------------------------------------

// BF16 WMMA sub-tile step (16 Q x 16 KV) — zero BF16->FP16 conversion ALU on SWA!
template <int Q_STRIDE, int K_STRIDE, int VT_STRIDE, int P_STRIDE, bool NEED_MASK>
__device__ __forceinline__ void wmma_step_bf16_16x16(
    const short Q_row[16][Q_STRIDE],
    const short K_sub[16][K_STRIDE],
    const short V_T[128][VT_STRIDE],
    int vt_col_base,
    short P_smem[16][P_STRIDE],
    f32x8 O_acc[8],
    float m_run[8],
    float l_run[8],
    int t_start,
    int t_count,
    int mask_lo,
    int mask_hi) {
    const int lane = threadIdx.x & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;

    f32x8 S{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const bf16x16 a = *reinterpret_cast<const bf16x16*>(&Q_row[lm][ks * 16]);
        const bf16x16 b = *reinterpret_cast<const bf16x16*>(&K_sub[lm][ks * 16]);
        S = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, S);
    }

    const int kv_pos = t_start + lm;
    const bool valid_col = (lm < t_count) && (!NEED_MASK || (kv_pos >= mask_lo && kv_pos <= mask_hi));

    float alpha_row[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sc = valid_col ? S[i] : -INFINITY;
        float tmax = sc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor(tmax, off, 16));
        }
        if (tmax == -INFINITY) {
            alpha_row[i] = 1.0f;
            P_smem[lg + 2 * i][lm] = 0;
        } else {
            const float m_old = m_run[i];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            const float p = valid_col ? exp2f(sc - m_new) : 0.0f;
            float l_tile = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_tile += __shfl_xor(l_tile, off, 16);
            }
            m_run[i] = m_new;
            l_run[i] = l_run[i] * alpha + l_tile;
            alpha_row[i] = alpha;
            P_smem[lg + 2 * i][lm] = bf16_to_raw(p);
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            O_acc[nt][i] *= alpha_row[i];
        }
    }

    __builtin_amdgcn_wave_barrier();
    const bf16x16 p_vec = *reinterpret_cast<const bf16x16*>(&P_smem[lm][0]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const bf16x16 v_vec = *reinterpret_cast<const bf16x16*>(&V_T[nt * 16 + lm][vt_col_base]);
        O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_vec, v_vec, O_acc[nt]);
    }
}

// FP16 WMMA sub-tile step (16 Q x 16 KV) — used for Global FQ4_GS32 / Q8_GS32.
template <int Q_STRIDE, int K_STRIDE, int VT_STRIDE, int P_STRIDE, bool NEED_MASK>
__device__ __forceinline__ void wmma_step_f16_16x16(
    const _Float16 Q_row[16][Q_STRIDE],
    const _Float16 K_sub[16][K_STRIDE],
    const _Float16 V_T[128][VT_STRIDE],
    int vt_col_base,
    _Float16 P_smem[16][P_STRIDE],
    f32x8 O_acc[8],
    float m_run[8],
    float l_run[8],
    int t_start,
    int t_count,
    int mask_lo,
    int mask_hi) {
    const int lane = threadIdx.x & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;

    f32x8 S{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const f16x16 a = *reinterpret_cast<const f16x16*>(&Q_row[lm][ks * 16]);
        const f16x16 b = *reinterpret_cast<const f16x16*>(&K_sub[lm][ks * 16]);
        S = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, S);
    }

    const int kv_pos = t_start + lm;
    const bool valid_col = (lm < t_count) && (!NEED_MASK || (kv_pos >= mask_lo && kv_pos <= mask_hi));

    float alpha_row[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sc = valid_col ? S[i] : -INFINITY;
        float tmax = sc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor(tmax, off, 16));
        }
        if (tmax == -INFINITY) {
            alpha_row[i] = 1.0f;
            P_smem[lg + 2 * i][lm] = static_cast<_Float16>(0.0f);
        } else {
            const float m_old = m_run[i];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            const float p = valid_col ? exp2f(sc - m_new) : 0.0f;
            float l_tile = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_tile += __shfl_xor(l_tile, off, 16);
            }
            m_run[i] = m_new;
            l_run[i] = l_run[i] * alpha + l_tile;
            alpha_row[i] = alpha;
            P_smem[lg + 2 * i][lm] = static_cast<_Float16>(p);
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            O_acc[nt][i] *= alpha_row[i];
        }
    }

    __builtin_amdgcn_wave_barrier();
    const f16x16 p_vec = *reinterpret_cast<const f16x16*>(&P_smem[lm][0]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const f16x16 v_vec = *reinterpret_cast<const f16x16*>(&V_T[nt * 16 + lm][vt_col_base]);
        O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_vec, v_vec, O_acc[nt]);
    }
}

// -----------------------------------------------------------------------------
// 128-bit vectorized Global FQ4_GS32 / Q8_GS32 loader:
//   - FQ4_GS32: 1 uint4 = 16 B = 32 nibbles = EXACT 1 gs=32 group (1 scale + 1 offset)!
//               4 lanes = 1 full 128-dim head token (64 B)! 0 redundant scale/offset reads!
//   - Q8_GS32 : 2 uint4 = 32 B = 32 int8s   = EXACT 1 gs=32 group (1 scale)!
//               4 lanes = 1 full 128-dim head token (128 B)!
// -----------------------------------------------------------------------------
template <GlobalKvFormat FMT, int BK, int K_STRIDE, int VT_STRIDE, int N_THREADS>
__device__ __forceinline__ void load_kv_global_u128_d128(
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ k_offset,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scale,
    const __half* __restrict__ v_offset,
    int kv_h,
    int n_kv_heads,
    int t_start,
    int t_count,
    _Float16 K_smem[BK][K_STRIDE],
    _Float16 V_T[128][VT_STRIDE]) {
    constexpr int HALF = N_THREADS >> 1;
    const int tid = threadIdx.x;
    const bool is_v = (tid >= HALF);
    const int ltid = is_v ? (tid - HALF) : tid;
    constexpr int TOK_STEP = HALF >> 2;  // 4 lanes per 128-dim token (1 lane per gs=32 group!)
    const int g = ltid & 3;              // 0..3 group of 32
    const int d0 = g << 5;               // 0, 32, 64, 96

    const uint8_t* pb = is_v ? v_packed : k_packed;
    const __half* sb = is_v ? v_scale : k_scale;
    const __half* ob = is_v ? v_offset : k_offset;

    #pragma unroll
    for (int tok = ltid >> 2; tok < BK; tok += TOK_STEP) {
        if (tok < t_count) {
            const int64_t hi = static_cast<int64_t>(t_start + tok) * n_kv_heads + kv_h;
            const int64_t gsi = hi * 4 + g;
            const float sc = __half2float(sb[gsi]);

            if constexpr (FMT == GlobalKvFormat::FQ4_GS32) {
                const uint4 raw = *reinterpret_cast<const uint4*>(pb + hi * 64 + g * 16);
                const float off = __half2float(ob[gsi]);
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                if (!is_v) {
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t w = words[wi];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            K_smem[tok][d0 + wi * 8 + i] =
                                static_cast<_Float16>((static_cast<float>((w >> (4 * i)) & 0xFu) + off) * sc);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t w = words[wi];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            V_T[d0 + wi * 8 + i][tok] =
                                static_cast<_Float16>((static_cast<float>((w >> (4 * i)) & 0xFu) + off) * sc);
                        }
                    }
                }
            } else {
                const uint4 raw0 = *reinterpret_cast<const uint4*>(pb + hi * 128 + g * 32);
                const uint4 raw1 = *reinterpret_cast<const uint4*>(pb + hi * 128 + g * 32 + 16);
                const int8_t* p0 = reinterpret_cast<const int8_t*>(&raw0);
                const int8_t* p1 = reinterpret_cast<const int8_t*>(&raw1);
                if (!is_v) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        K_smem[tok][d0 + i] = static_cast<_Float16>(static_cast<float>(p0[i]) * sc);
                        K_smem[tok][d0 + 16 + i] = static_cast<_Float16>(static_cast<float>(p1[i]) * sc);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        V_T[d0 + i][tok] = static_cast<_Float16>(static_cast<float>(p0[i]) * sc);
                        V_T[d0 + 16 + i][tok] = static_cast<_Float16>(static_cast<float>(p1[i]) * sc);
                    }
                }
            }
        } else {
            if (!is_v) {
                #pragma unroll
                for (int i = 0; i < 32; ++i) K_smem[tok][d0 + i] = static_cast<_Float16>(0.0f);
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) V_T[d0 + i][tok] = static_cast<_Float16>(0.0f);
            }
        }
    }
}

// Direct zero-conversion BF16 loader for SWA-BF16 (uint4 -> ds_write_b128 for K!).
template <int BK, int K_STRIDE, int VT_STRIDE, int N_THREADS>
__device__ __forceinline__ void load_kv_swa_bf16_u128_d128(
    const __hip_bfloat16* __restrict__ k_ring,
    const __hip_bfloat16* __restrict__ v_ring,
    int window_mask,
    int kv_h,
    int n_kv_heads,
    int t_start,
    int t_count,
    short K_smem[BK][K_STRIDE],
    short V_T[128][VT_STRIDE]) {
    constexpr int HALF = N_THREADS >> 1;
    const int tid = threadIdx.x;
    const bool is_v = (tid >= HALF);
    const int ltid = is_v ? (tid - HALF) : tid;
    constexpr int TOK_STEP = HALF >> 4;  // 16 lanes per token x 8 bf16 = 16 B uint4!
    const int sub = ltid & 15;
    const int d0 = sub << 3;
    const __hip_bfloat16* ring = is_v ? v_ring : k_ring;

    const int tok_base = ltid >> 4;
    #pragma unroll
    for (int it = 0; it < BK / TOK_STEP; ++it) {
        const int tok = tok_base + it * TOK_STEP;
        if (tok < t_count) {
            const int rp = (t_start + tok) & window_mask;
            const int64_t off = (static_cast<int64_t>(rp) * n_kv_heads + kv_h) * 128 + d0;
            const uint4 raw = *reinterpret_cast<const uint4*>(ring + off);
            if (!is_v) {
                // Zero-ALU raw 128-bit copy into K_smem!
                *reinterpret_cast<uint4*>(&K_smem[tok][d0]) = raw;
            } else {
                const short* bf = reinterpret_cast<const short*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    V_T[d0 + i][tok] = bf[i];
                }
            }
        } else {
            if (!is_v) {
                *reinterpret_cast<uint4*>(&K_smem[tok][d0]) = make_uint4(0, 0, 0, 0);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) V_T[d0 + i][tok] = 0;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// A3a: SWA-BF16 Multi-Wave Q-Tile Sharing FlashAttention2 (v_wmma_bf16_w32!).
//   M = 1:   N_WAVES = 2, BK = 16, each wave runs its own half of the split (0 idle waves,
//            0 __syncthreads() in loop, merged once at exit!).
//   M > 1:   N_WAVES = 8 (256 threads), BK = 32, wave w owns token m0 + w (8 tokens share
//            1 K/V tile -> 8x less KV DRAM traffic & 0% idle waves!).
// -----------------------------------------------------------------------------
template <bool SPLIT_KV>
__global__ __launch_bounds__(256, 1) void flash_attn_sliding_mw_bf16_d128_kernel(
    const __hip_bfloat16* __restrict__ q_ready,
    const __hip_bfloat16* __restrict__ k_ring,
    const __hip_bfloat16* __restrict__ v_ring,
    const __hip_bfloat16* __restrict__ gate,
    float* __restrict__ partial_O,
    float2* __restrict__ partial_ml,
    __hip_bfloat16* __restrict__ gated_out,
    int gate_stride,
    int window,
    int window_mask,
    int M,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int num_splits,
    float kq_scale,
    const int32_t* d_start_pos) {
    constexpr int NW = 8;
    constexpr int BK = 32;
    constexpr int Q_STRIDE = 136;
    constexpr int K_STRIDE = 136;
    constexpr int VT_STRIDE = 40;
    constexpr int P_STRIDE = 24;

    __shared__ short Q_smem[NW][16][Q_STRIDE];
    __shared__ short K_smem[BK][K_STRIDE];
    __shared__ short V_T[128][VT_STRIDE];
    __shared__ short P_smem[NW][16][P_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int split_id = blockIdx.x;
    const int m0 = blockIdx.y * NW;
    const int kv_h = blockIdx.z;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int m_count = min(NW, M - m0);
    if (m_count <= 0) return;

    const int eff_start_pos = d_start_pos ? *d_start_pos : start_pos;
    const int my_m = m0 + warp;
    const bool m_valid = (warp < m_count);
    const int my_q_pos = m_valid ? (eff_start_pos + my_m) : (eff_start_pos + m0);
    const int first_pos = eff_start_pos + m0;
    const int last_pos = eff_start_pos + m0 + m_count - 1;
    const int kv_lo_all = max(0, first_pos - (window - 1));
    const int kv_hi_all = last_pos + 1;
    const int kv_span = kv_hi_all - kv_lo_all;
    const int chunk = SPLIT_KV ? ((kv_span + num_splits - 1) / num_splits) : kv_span;
    const int s_begin = SPLIT_KV ? (kv_lo_all + split_id * chunk) : kv_lo_all;
    const int s_end = SPLIT_KV ? min(kv_hi_all, s_begin + chunk) : kv_hi_all;
    const float scale_log2e = kq_scale * kLog2e;

    for (int q_base = 0; q_base < gqa_ratio; q_base += 16) {
        const int n_q_in_kv = min(16, gqa_ratio - q_base);
        // Wave w loads its own token's Q[16][128] scaled by (kq_scale * log2e) into Q_smem[w]
        if (m_valid) {
            for (int i = lane; i < 16 * 128; i += 32) {
                const int r = i >> 7;
                const int d = i & 127;
                if (r < n_q_in_kv) {
                    const int h_abs = kv_h * gqa_ratio + q_base + r;
                    const float qv = __bfloat162float(
                        q_ready[(static_cast<int64_t>(my_m) * n_q_heads + h_abs) * 128 + d]);
                    Q_smem[warp][r][d] = bf16_to_raw(qv * scale_log2e);
                } else {
                    Q_smem[warp][r][d] = 0;
                }
            }
        }

        f32x8 O_acc[8];
        float m_run[8], l_run[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[i] = -INFINITY;
            l_run[i] = 0.0f;
        }
        const int my_lo = max(0, my_q_pos - (window - 1));

        for (int t = s_begin; t < s_end; t += BK) {
            const int t_count = min(BK, s_end - t);
            load_kv_swa_bf16_u128_d128<BK, K_STRIDE, VT_STRIDE, NW * 32>(
                k_ring, v_ring, window_mask, kv_h, n_kv_heads, t, t_count, K_smem, V_T);
            __syncthreads();

            if (m_valid) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int st = t + sub * 16;
                    const int sc = min(16, max(0, t_count - sub * 16));
                    if (sc > 0) {
                        if (sc == 16 && st >= my_lo && st + 15 <= my_q_pos) {
                            wmma_step_bf16_16x16<Q_STRIDE, K_STRIDE, VT_STRIDE, P_STRIDE, false>(
                                Q_smem[warp], K_smem + sub * 16, V_T, sub * 16, P_smem[warp],
                                O_acc, m_run, l_run, st, sc, my_lo, my_q_pos);
                        } else if (st <= my_q_pos && st + sc - 1 >= my_lo) {
                            wmma_step_bf16_16x16<Q_STRIDE, K_STRIDE, VT_STRIDE, P_STRIDE, true>(
                                Q_smem[warp], K_smem + sub * 16, V_T, sub * 16, P_smem[warp],
                                O_acc, m_run, l_run, st, sc, my_lo, my_q_pos);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (m_valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                if (r >= n_q_in_kv) continue;
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                if constexpr (SPLIT_KV) {
                    const int64_t mh_idx = (static_cast<int64_t>(my_m) * n_q_heads + h_abs) * num_splits + split_id;
                    float* po = partial_O + mh_idx * 128;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        po[nt * 16 + lm] = O_acc[nt][i];
                    }
                    if (lm == 0) partial_ml[mh_idx] = make_float2(m_run[i], l_run[i]);
                } else {
                    const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
                    const __hip_bfloat16* gp = gate + static_cast<int64_t>(my_m) * gate_stride + h_abs * 128;
                    __hip_bfloat16* op = gated_out + static_cast<int64_t>(my_m) * (n_q_heads * 128) + h_abs * 128;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int d = nt * 16 + lm;
                        op[d] = __float2bfloat16(O_acc[nt][i] * inv_l * sigmoid_f32(__bfloat162float(gp[d])));
                    }
                }
            }
        }
    }
}

// 2-wave zero-spill M=1 decode kernel for SWA-BF16 (64 threads, O_acc[4], BF16 WMMA, uint4 loads).
template <bool SPLIT_KV>
__global__ void flash_attn_sliding_m1_bf16_d128_kernel(
    const __hip_bfloat16* __restrict__ q_ready,
    const __hip_bfloat16* __restrict__ k_ring,
    const __hip_bfloat16* __restrict__ v_ring,
    const __hip_bfloat16* __restrict__ gate,
    float* __restrict__ partial_O,
    float2* __restrict__ partial_ml,
    __hip_bfloat16* __restrict__ gated_out,
    int window,
    int window_mask,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int num_splits,
    float kq_scale,
    const int32_t* d_start_pos = nullptr) {
    constexpr int BK = 32;
    constexpr int Q_STRIDE = 136;
    constexpr int K_STRIDE = 136;
    constexpr int VT_STRIDE = 40;
    constexpr int P_STRIDE = 24;

    __shared__ short Q_smem[16][Q_STRIDE];
    __shared__ short K_smem[BK][K_STRIDE];
    __shared__ short V_T[128][VT_STRIDE];
    __shared__ short P_smem[16][P_STRIDE];
    __shared__ float alpha_smem[16];
    __shared__ float s_inv_l[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int split_id = blockIdx.x;
    const int kv_h = blockIdx.z;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int q_pos = d_start_pos ? *d_start_pos : start_pos;
    const int kv_lo_all = max(0, q_pos - (window - 1));
    const int kv_hi_all = q_pos + 1;
    const int kv_span = kv_hi_all - kv_lo_all;
    const int chunk = SPLIT_KV ? ((kv_span + num_splits - 1) / num_splits) : kv_span;
    const int s_begin = SPLIT_KV ? (kv_lo_all + split_id * chunk) : kv_lo_all;
    const int s_end = SPLIT_KV ? min(kv_hi_all, s_begin + chunk) : kv_hi_all;
    const float scale_log2e = kq_scale * kLog2e;

    for (int q_base = 0; q_base < gqa_ratio; q_base += 16) {
        const int n_q_in_kv = min(16, gqa_ratio - q_base);
        for (int i = tid; i < 16 * 128; i += 64) {
            const int r = i >> 7;
            const int d = i & 127;
            if (r < n_q_in_kv) {
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                Q_smem[r][d] = bf16_to_raw(__bfloat162float(q_ready[h_abs * 128 + d]) * scale_log2e);
            } else {
                Q_smem[r][d] = 0;
            }
        }
        __syncthreads();

        f32x8 O_acc[4];
        float m_run[8], l_run[8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) O_acc[nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[i] = -INFINITY;
            l_run[i] = 0.0f;
        }

        for (int t = s_begin; t < s_end; t += BK) {
            const int t_count = min(BK, s_end - t);
            load_kv_swa_bf16_u128_d128<BK, K_STRIDE, VT_STRIDE, 64>(
                k_ring, v_ring, window_mask, kv_h, n_kv_heads, t, t_count, K_smem, V_T);
            __syncthreads();

            // Unroll sub-tile loop (explicitly kept unrolled=2; inner loops stay lean for 0 spills)
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int st = t + sub * 16;
                const int sc = min(16, max(0, t_count - sub * 16));
                if (sc <= 0) continue;
                if (warp == 0) {
                    f32x8 S{0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const bf16x16 a = *reinterpret_cast<const bf16x16*>(&Q_smem[lm][ks * 16]);
                        const bf16x16 b = *reinterpret_cast<const bf16x16*>(&K_smem[sub * 16 + lm][ks * 16]);
                        S = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, S);
                    }
                    const int kv_pos = st + lm;
                    const bool valid_col = (lm < sc) && (kv_pos >= kv_lo_all) && (kv_pos <= q_pos);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float score = valid_col ? S[i] : -INFINITY;
                        float tmax = score;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off, 16));
                        if (tmax == -INFINITY) {
                            if (lm == 0) alpha_smem[lg + 2 * i] = 1.0f;
                            P_smem[lg + 2 * i][lm] = 0;
                        } else {
                            const float m_old = m_run[i];
                            const float m_new = fmaxf(m_old, tmax);
                            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                            const float p = valid_col ? exp2f(score - m_new) : 0.0f;
                            float lt = p;
                            #pragma unroll
                            for (int off = 8; off > 0; off >>= 1) lt += __shfl_xor(lt, off, 16);
                            m_run[i] = m_new;
                            l_run[i] = l_run[i] * alpha + lt;
                            if (lm == 0) alpha_smem[lg + 2 * i] = alpha;
                            P_smem[lg + 2 * i][lm] = bf16_to_raw(p);
                        }
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) O_acc[nt][i] *= alpha_smem[lg + 2 * i];
                }
                __builtin_amdgcn_wave_barrier();
    const bf16x16 p_vec = *reinterpret_cast<const bf16x16*>(&P_smem[lm][0]);
                const int base_nt = warp * 4;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const bf16x16 v_vec = *reinterpret_cast<const bf16x16*>(&V_T[(base_nt + nt) * 16 + lm][sub * 16]);
                    O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_vec, v_vec, O_acc[nt]);
                }
                __syncthreads();
            }
        }

        const int base_nt = warp * 4;
        if constexpr (SPLIT_KV) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                if (r >= n_q_in_kv) continue;
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                const int64_t mh_idx = static_cast<int64_t>(h_abs) * num_splits + split_id;
                float* po = partial_O + mh_idx * 128;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) po[(base_nt + nt) * 16 + lm] = O_acc[nt][i];
                if (warp == 0 && lm == 0) partial_ml[mh_idx] = make_float2(m_run[i], l_run[i]);
            }
        } else {
            if (warp == 0 && lm == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_inv_l[lg + 2 * i] = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                if (r >= n_q_in_kv) continue;
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                const float inv_l = s_inv_l[r];
                const __hip_bfloat16* gp = gate + h_abs * 128;
                __hip_bfloat16* op = gated_out + h_abs * 128;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int d = (base_nt + nt) * 16 + lm;
                    op[d] = __float2bfloat16(O_acc[nt][i] * inv_l * sigmoid_f32(__bfloat162float(gp[d])));
                }
            }
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// A3b: Global NoPE Multi-Wave Q-Tile Sharing FlashDecoding (FQ4_GS32 & Q8_GS32).
//   M > 1: N_WAVES = 8 (256 threads), BK = 32, wave w owns token m0 + w
//          (8 tokens share ONE 128-bit uint4 FQ4/Q8 KV load -> 8x less DRAM traffic!).
//   M = 1: N_WAVES = 2, 1-wave-per-half or 1-wave high Split-KV (0 idle waves, 0 spills!).
// -----------------------------------------------------------------------------
template <GlobalKvFormat FMT, bool SPLIT_KV>
__global__ __launch_bounds__(256, 1) void flash_attn_global_mw_f16_d128_kernel(
    const __hip_bfloat16* __restrict__ q_ready,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ k_offset,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scale,
    const __half* __restrict__ v_offset,
    const __hip_bfloat16* __restrict__ gate,
    float* __restrict__ partial_O,
    float2* __restrict__ partial_ml,
    __hip_bfloat16* __restrict__ gated_out,
    int gate_stride,
    int M,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int num_splits,
    float kq_scale,
    const int32_t* d_start_pos) {
    constexpr int NW = 8;
    constexpr int BK = 32;
    constexpr int Q_STRIDE = 136;
    constexpr int K_STRIDE = 136;
    constexpr int VT_STRIDE = 40;
    constexpr int P_STRIDE = 24;

    __shared__ _Float16 Q_smem[NW][16][Q_STRIDE];
    __shared__ _Float16 K_smem[BK][K_STRIDE];
    __shared__ _Float16 V_T[128][VT_STRIDE];
    __shared__ _Float16 P_smem[NW][16][P_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int split_id = blockIdx.x;
    const int m0 = blockIdx.y * NW;
    const int kv_h = blockIdx.z;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int m_count = min(NW, M - m0);
    if (m_count <= 0) return;

    const int eff_start_pos = d_start_pos ? *d_start_pos : start_pos;
    const int my_m = m0 + warp;
    const bool m_valid = (warp < m_count);
    const int my_q_pos = m_valid ? (eff_start_pos + my_m) : (eff_start_pos + m0);
    const int last_pos = eff_start_pos + m0 + m_count - 1;
    const int kv_total = last_pos + 1;
    const int chunk = SPLIT_KV ? ((kv_total + num_splits - 1) / num_splits) : kv_total;
    const int s_begin = SPLIT_KV ? (split_id * chunk) : 0;
    const int s_end = SPLIT_KV ? min(kv_total, s_begin + chunk) : kv_total;
    const float scale_log2e = kq_scale * kLog2e;

    for (int q_base = 0; q_base < gqa_ratio; q_base += 16) {
        const int n_q_in_kv = min(16, gqa_ratio - q_base);
        if (m_valid) {
            for (int i = lane; i < 16 * 128; i += 32) {
                const int r = i >> 7;
                const int d = i & 127;
                if (r < n_q_in_kv) {
                    const int h_abs = kv_h * gqa_ratio + q_base + r;
                    Q_smem[warp][r][d] = static_cast<_Float16>(
                        __bfloat162float(q_ready[(static_cast<int64_t>(my_m) * n_q_heads + h_abs) * 128 + d]) * scale_log2e);
                } else {
                    Q_smem[warp][r][d] = static_cast<_Float16>(0.0f);
                }
            }
        }

        f32x8 O_acc[8];
        float m_run[8], l_run[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[i] = -INFINITY;
            l_run[i] = 0.0f;
        }

        for (int t = s_begin; t < s_end; t += BK) {
            const int t_count = min(BK, s_end - t);
            load_kv_global_u128_d128<FMT, BK, K_STRIDE, VT_STRIDE, NW * 32>(
                k_packed, k_scale, k_offset, v_packed, v_scale, v_offset,
                kv_h, n_kv_heads, t, t_count, K_smem, V_T);
            __syncthreads();

            if (m_valid) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int st = t + sub * 16;
                    const int sc = min(16, max(0, t_count - sub * 16));
                    if (sc > 0) {
                        if (sc == 16 && st + 15 <= my_q_pos) {
                            wmma_step_f16_16x16<Q_STRIDE, K_STRIDE, VT_STRIDE, P_STRIDE, false>(
                                Q_smem[warp], K_smem + sub * 16, V_T, sub * 16, P_smem[warp],
                                O_acc, m_run, l_run, st, sc, 0, my_q_pos);
                        } else if (st <= my_q_pos) {
                            wmma_step_f16_16x16<Q_STRIDE, K_STRIDE, VT_STRIDE, P_STRIDE, true>(
                                Q_smem[warp], K_smem + sub * 16, V_T, sub * 16, P_smem[warp],
                                O_acc, m_run, l_run, st, sc, 0, my_q_pos);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (m_valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                if (r >= n_q_in_kv) continue;
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                if constexpr (SPLIT_KV) {
                    const int64_t mh_idx = (static_cast<int64_t>(my_m) * n_q_heads + h_abs) * num_splits + split_id;
                    float* po = partial_O + mh_idx * 128;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) po[nt * 16 + lm] = O_acc[nt][i];
                    if (lm == 0) partial_ml[mh_idx] = make_float2(m_run[i], l_run[i]);
                } else {
                    const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
                    const __hip_bfloat16* gp = gate + static_cast<int64_t>(my_m) * gate_stride + h_abs * 128;
                    __hip_bfloat16* op = gated_out + static_cast<int64_t>(my_m) * (n_q_heads * 128) + h_abs * 128;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int d = nt * 16 + lm;
                        op[d] = __float2bfloat16(O_acc[nt][i] * inv_l * sigmoid_f32(__bfloat162float(gp[d])));
                    }
                }
            }
        }
    }
}

// 2-wave zero-spill M=1 Global NoPE FlashDecoding: 64 threads, O_acc[4], BK=32, 128-bit uint4 loads.
template <GlobalKvFormat FMT, bool SPLIT_KV>
__global__ void flash_attn_global_m1_f16_d128_kernel(
    const __hip_bfloat16* __restrict__ q_ready,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ k_offset,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_scale,
    const __half* __restrict__ v_offset,
    const __hip_bfloat16* __restrict__ gate,
    float* __restrict__ partial_O,
    float2* __restrict__ partial_ml,
    __hip_bfloat16* __restrict__ gated_out,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int num_splits,
    float kq_scale,
    const int32_t* d_start_pos = nullptr) {
    constexpr int BK = 32;
    constexpr int Q_STRIDE = 136;
    constexpr int K_STRIDE = 136;
    constexpr int VT_STRIDE = 40;
    constexpr int P_STRIDE = 24;

    __shared__ _Float16 Q_smem[16][Q_STRIDE];
    __shared__ _Float16 K_smem[BK][K_STRIDE];
    __shared__ _Float16 V_T[128][VT_STRIDE];
    __shared__ _Float16 P_smem[16][P_STRIDE];
    __shared__ float alpha_smem[16];
    __shared__ float s_inv_l[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int split_id = blockIdx.x;
    const int kv_h = blockIdx.z;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int q_pos = d_start_pos ? *d_start_pos : start_pos;
    const int kv_total = q_pos + 1;
    const int chunk = SPLIT_KV ? ((kv_total + num_splits - 1) / num_splits) : kv_total;
    const int s_begin = SPLIT_KV ? (split_id * chunk) : 0;
    const int s_end = SPLIT_KV ? min(kv_total, s_begin + chunk) : kv_total;
    const float scale_log2e = kq_scale * kLog2e;

    for (int q_base = 0; q_base < gqa_ratio; q_base += 16) {
        const int n_q_in_kv = min(16, gqa_ratio - q_base);
        for (int i = tid; i < 16 * 128; i += 64) {
            const int r = i >> 7;
            const int d = i & 127;
            if (r < n_q_in_kv) {
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                Q_smem[r][d] = static_cast<_Float16>(
                    __bfloat162float(q_ready[h_abs * 128 + d]) * scale_log2e);
            } else {
                Q_smem[r][d] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        f32x8 O_acc[4];
        float m_run[8], l_run[8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) O_acc[nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[i] = -INFINITY;
            l_run[i] = 0.0f;
        }

        for (int t = s_begin; t < s_end; t += BK) {
            const int t_count = min(BK, s_end - t);
            load_kv_global_u128_d128<FMT, BK, K_STRIDE, VT_STRIDE, 64>(
                k_packed, k_scale, k_offset, v_packed, v_scale, v_offset,
                kv_h, n_kv_heads, t, t_count, K_smem, V_T);
            __syncthreads();

            // Unroll sub-tile loop (explicitly kept unrolled=2; inner loops stay lean for 0 spills)
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int st = t + sub * 16;
                const int sc = min(16, max(0, t_count - sub * 16));
                if (sc <= 0) continue;
                if (warp == 0) {
                    f32x8 S{0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const f16x16 a = *reinterpret_cast<const f16x16*>(&Q_smem[lm][ks * 16]);
                        const f16x16 b = *reinterpret_cast<const f16x16*>(&K_smem[sub * 16 + lm][ks * 16]);
                        S = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, S);
                    }
                    const int kv_pos = st + lm;
                    const bool valid_col = (lm < sc) && (kv_pos <= q_pos);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float score = valid_col ? S[i] : -INFINITY;
                        float tmax = score;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off, 16));
                        if (tmax == -INFINITY) {
                            if (lm == 0) alpha_smem[lg + 2 * i] = 1.0f;
                            P_smem[lg + 2 * i][lm] = static_cast<_Float16>(0.0f);
                        } else {
                            const float m_old = m_run[i];
                            const float m_new = fmaxf(m_old, tmax);
                            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                            const float p = valid_col ? exp2f(score - m_new) : 0.0f;
                            float lt = p;
                            #pragma unroll
                            for (int off = 8; off > 0; off >>= 1) lt += __shfl_xor(lt, off, 16);
                            m_run[i] = m_new;
                            l_run[i] = l_run[i] * alpha + lt;
                            if (lm == 0) alpha_smem[lg + 2 * i] = alpha;
                            P_smem[lg + 2 * i][lm] = static_cast<_Float16>(p);
                        }
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) O_acc[nt][i] *= alpha_smem[lg + 2 * i];
                }
                __builtin_amdgcn_wave_barrier();
    const f16x16 p_vec = *reinterpret_cast<const f16x16*>(&P_smem[lm][0]);
                const int base_nt = warp * 4;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const f16x16 v_vec = *reinterpret_cast<const f16x16*>(&V_T[(base_nt + nt) * 16 + lm][sub * 16]);
                    O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_vec, v_vec, O_acc[nt]);
                }
                __syncthreads();
            }
        }

        const int base_nt = warp * 4;
        if constexpr (SPLIT_KV) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                if (r >= n_q_in_kv) continue;
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                const int64_t mh_idx = static_cast<int64_t>(h_abs) * num_splits + split_id;
                float* po = partial_O + mh_idx * 128;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) po[(base_nt + nt) * 16 + lm] = O_acc[nt][i];
                if (warp == 0 && lm == 0) partial_ml[mh_idx] = make_float2(m_run[i], l_run[i]);
            }
        } else {
            if (warp == 0 && lm == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_inv_l[lg + 2 * i] = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                if (r >= n_q_in_kv) continue;
                const int h_abs = kv_h * gqa_ratio + q_base + r;
                const float inv_l = s_inv_l[r];
                const __hip_bfloat16* gp = gate + h_abs * 128;
                __hip_bfloat16* op = gated_out + h_abs * 128;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int d = (base_nt + nt) * 16 + lm;
                    op[d] = __float2bfloat16(O_acc[nt][i] * inv_l * sigmoid_f32(__bfloat162float(gp[d])));
                }
            }
            __syncthreads();
        }
    }
}

// Split-KV combine + fused sigmoid(gate) -> BF16 (shared by sliding & global!).
__global__ void flash_attn_splitkv_combine_gated_bf16_d128_kernel(
    const float* __restrict__ partial_O,
    const float2* __restrict__ partial_ml,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ gated_out,
    int gate_stride,
    int n_q_heads,
    int num_splits) {
    __shared__ float s_m_max;
    __shared__ float s_l_tot;
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    const int64_t mh_base = (static_cast<int64_t>(m) * n_q_heads + h) * num_splits;

    if (d == 0) {
        float m_max = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            const float2 ml = partial_ml[mh_base + s];
            if (ml.y > 0.0f) m_max = fmaxf(m_max, ml.x);
        }
        float l_tot = 0.0f;
        if (m_max > -INFINITY) {
            for (int s = 0; s < num_splits; ++s) {
                const float2 ml = partial_ml[mh_base + s];
                if (ml.y > 0.0f) l_tot += ml.y * exp2f(ml.x - m_max);
            }
        }
        s_m_max = m_max;
        s_l_tot = l_tot;
    }
    __syncthreads();

    const float m_max = s_m_max;
    const float inv_l = (s_l_tot > 0.0f) ? (1.0f / s_l_tot) : 0.0f;
    float acc = 0.0f;
    if (inv_l > 0.0f) {
        for (int s = 0; s < num_splits; ++s) {
            const float2 ml = partial_ml[mh_base + s];
            if (ml.y > 0.0f) {
                acc += partial_O[(mh_base + s) * 128 + d] * exp2f(ml.x - m_max);
            }
        }
    }
    const int col = h * 128 + d;
    const float g = sigmoid_f32(__bfloat162float(gate[static_cast<int64_t>(m) * gate_stride + col]));
    gated_out[static_cast<int64_t>(m) * (n_q_heads * 128) + col] = __float2bfloat16(acc * inv_l * g);
}

// -----------------------------------------------------------------------------
// A4: Fused Post-Norm + Residual Add (BF16) with exact bf16(w + 1).
// No __restrict__ on x, residual, out so in-place aliasing (out == residual or out == x) is UB-free!
// -----------------------------------------------------------------------------
__global__ void post_norm_residual_add_bf16_kernel(
    const __hip_bfloat16* x,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* out,
    int K,
    float eps,
    bool plus_one) {
    __shared__ float smem[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const __hip_bfloat16* rx = x + static_cast<int64_t>(m) * K;
    const __hip_bfloat16* rr = residual + static_cast<int64_t>(m) * K;
    __hip_bfloat16* ro = out + static_cast<int64_t>(m) * K;

    float sum_sq = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        const float v = __bfloat162float(rx[i]);
        sum_sq += v * v;
    }
    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

    for (int i = tid; i < K; i += blockDim.x) {
        const float xv = __bfloat162float(rx[i]);
        const float rv = __bfloat162float(rr[i]);
        const float wv = plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(weight[i]) + 1.0f))
            : __bfloat162float(weight[i]);
        ro[i] = __float2bfloat16(rv + (xv * inv_rms * wv));
    }
}

__global__ void post_norm_residual_add_bf16_k6656_kernel(
    const __hip_bfloat16* x,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* out,
    float eps,
    bool plus_one) {
    constexpr int K = 6656;
    constexpr int N_VEC = 13;
    __shared__ float smem[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    const __hip_bfloat162* rx2 = reinterpret_cast<const __hip_bfloat162*>(x + static_cast<int64_t>(m) * K);
    const __hip_bfloat162* rr2 = reinterpret_cast<const __hip_bfloat162*>(residual + static_cast<int64_t>(m) * K);
    const __hip_bfloat162* rw2 = reinterpret_cast<const __hip_bfloat162*>(weight);
    __hip_bfloat162* ro2 = reinterpret_cast<__hip_bfloat162*>(out + static_cast<int64_t>(m) * K);

    __hip_bfloat162 xreg[N_VEC];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_VEC; ++it) {
        const __hip_bfloat162 v = rx2[tid + it * 256];
        xreg[it] = v;
        const float v0 = __bfloat162float(v.x);
        const float v1 = __bfloat162float(v.y);
        sum_sq += v0 * v0 + v1 * v1;
    }

    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

    #pragma unroll
    for (int it = 0; it < N_VEC; ++it) {
        const int j = tid + it * 256;
        const __hip_bfloat162 r = rr2[j];
        const __hip_bfloat162 w = rw2[j];
        const float w0 = plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(w.x) + 1.0f))
            : __bfloat162float(w.x);
        const float w1 = plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(w.y) + 1.0f))
            : __bfloat162float(w.y);
        const float o0 = __bfloat162float(r.x) + __bfloat162float(xreg[it].x) * inv_rms * w0;
        const float o1 = __bfloat162float(r.y) + __bfloat162float(xreg[it].y) * inv_rms * w1;
        ro2[j] = __halves2bfloat162(__float2bfloat16(o0), __float2bfloat16(o1));
    }
}

// -----------------------------------------------------------------------------
// A5: Logit scaling + optional tanh softcapping (FP32).
// No __restrict__ so in-place (out == in) is UB-free!
// -----------------------------------------------------------------------------
__global__ void logit_scale_softcap_f32_kernel(
    const float* in,
    float* out,
    int64_t n,
    float output_multiplier,
    float softcap) {
    const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 < n && ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        float4 v = *reinterpret_cast<const float4*>(in + idx4);
        if (softcap > 0.0f) {
            const float inv_cap = 1.0f / softcap;
            v.x = softcap * tanhf(v.x * output_multiplier * inv_cap);
            v.y = softcap * tanhf(v.y * output_multiplier * inv_cap);
            v.z = softcap * tanhf(v.z * output_multiplier * inv_cap);
            v.w = softcap * tanhf(v.w * output_multiplier * inv_cap);
        } else {
            v.x *= output_multiplier;
            v.y *= output_multiplier;
            v.z *= output_multiplier;
            v.w *= output_multiplier;
        }
        *reinterpret_cast<float4*>(out + idx4) = v;
    } else {
        for (int64_t i = idx4; i < min(n, idx4 + 4); ++i) {
            float x = in[i] * output_multiplier;
            out[i] = (softcap > 0.0f) ? (softcap * tanhf(x / softcap)) : x;
        }
    }
}

template <typename T>
hipError_t launch_quant_i8_per_token(
    const T* x, int8_t* x_q, int8_t* x_even, int8_t* x_odd,
    __half* x_scale, int32_t* x_sum, int M, int K, int group_size, hipStream_t stream) {
    if (!x || !x_scale || M <= 0 || K <= 0 || (K % group_size) != 0) {
        return hipErrorInvalidValue;
    }
    if (group_size != 32 && group_size != 64 && group_size != 256) {
        return hipErrorInvalidValue;
    }
    if ((K & 1) != 0) return hipErrorInvalidValue;
    dim3 grid(M);
    dim3 block(256);
    if (group_size == 32) {
        quant_i8_per_token_kernel<T, 32><<<grid, block, 0, stream>>>(
            x, x_q, x_even, x_odd, x_scale, x_sum, K);
    } else if (group_size == 64) {
        quant_i8_per_token_kernel<T, 64><<<grid, block, 0, stream>>>(
            x, x_q, x_even, x_odd, x_scale, x_sum, K);
    } else {
        quant_i8_per_token_kernel<T, 256><<<grid, block, 0, stream>>>(
            x, x_q, x_even, x_odd, x_scale, x_sum, K);
    }
    return hipGetLastError();
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Host Launchers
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
    int group_size,
    float eps,
    hipStream_t stream,
    bool apply_rms_norm) {
    if (!W_packed || !W_scale || !W_offset || !token_ids || !out ||
        M <= 0 || vocab_size <= 0 || K <= 0 || group_size <= 0 ||
        (K % 2) != 0 || (K % group_size) != 0) {
        return hipErrorInvalidValue;
    }
    if (K == kGlimmerHiddenSize && (reinterpret_cast<uintptr_t>(out) & 3u) == 0u) {
        embd_lookup_norm_bf16_k6656_kernel<<<M, 256, 0, stream>>>(
            W_packed, W_scale, W_offset, token_ids, out, vocab_size, group_size, eps, apply_rms_norm);
    } else {
        embd_lookup_norm_bf16_kernel<<<M, 256, 0, stream>>>(
            W_packed, W_scale, W_offset, token_ids, out, vocab_size, K, group_size, eps, apply_rms_norm);
    }
    return hipGetLastError();
}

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
    float rope_theta,
    float qk_scale_factor,
    float rms_eps,
    int qkv_gate_stride,
    hipStream_t stream,
    const int32_t* d_start_pos) {
    if (!qkv_gate || !q_ready || M <= 0 || (!d_start_pos && start_pos < 0) ||
        n_q_heads <= 0 || n_kv_heads <= 0 || head_dim != 128) {
        return hipErrorInvalidValue;
    }
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = (qkv_gate_stride > 0) ? qkv_gate_stride : (q_dim + 2 * kv_dim + q_dim);

    if (!is_global) {
        if (!kv_swa || !kv_swa->k || !kv_swa->v || kv_swa->window <= 0 ||
            kv_swa->n_kv_heads != n_kv_heads) {
            return hipErrorInvalidValue;
        }
        const int ring_cap = (kv_swa->ring_capacity > 0) ? kv_swa->ring_capacity : kv_swa->window;
        if (ring_cap < kv_swa->window || (ring_cap & (ring_cap - 1)) != 0 || M > ring_cap) {
            return hipErrorInvalidValue;
        }
        dim3 grid(n_q_heads + 2 * n_kv_heads, M);
        qk_norm_rope_kv_write_d128_kernel<<<grid, 64, 0, stream>>>(
            qkv_gate, q_ready, kv_swa->k, kv_swa->v, ring_cap - 1,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            start_pos, n_q_heads, n_kv_heads, false,
            rope_theta, qk_scale_factor, rms_eps, stride, d_start_pos);
    } else {
        if (!kv_glob || !kv_glob->k_packed || !kv_glob->v_packed ||
            !kv_glob->k_scale || !kv_glob->v_scale ||
            kv_glob->n_kv_heads != n_kv_heads ||
            (!d_start_pos && (start_pos + M) > kv_glob->capacity)) {
            return hipErrorInvalidValue;
        }
        if (kv_glob->format == GlobalKvFormat::FQ4_GS32 &&
            (!kv_glob->k_offset || !kv_glob->v_offset)) {
            return hipErrorInvalidValue;
        }
        dim3 grid(n_q_heads + 2 * n_kv_heads, M);
        qk_norm_rope_kv_write_d128_kernel<<<grid, 64, 0, stream>>>(
            qkv_gate, q_ready, nullptr, nullptr, 0,
            kv_glob->k_packed, kv_glob->v_packed,
            kv_glob->k_scale, kv_glob->v_scale,
            kv_glob->k_offset, kv_glob->v_offset,
            static_cast<int>(kv_glob->format),
            start_pos, n_q_heads, n_kv_heads, true,
            0.0f, qk_scale_factor, rms_eps, stride, d_start_pos);
    }
    return hipGetLastError();
}

hipError_t quant_i8_per_token_bf16(
    const __hip_bfloat16* x, int8_t* x_q, int8_t* x_even, int8_t* x_odd,
    __half* x_scale, int32_t* x_sum, int M, int K, int group_size, hipStream_t stream) {
    return launch_quant_i8_per_token(x, x_q, x_even, x_odd, x_scale, x_sum, M, K, group_size, stream);
}

hipError_t quant_i8_per_token_f32(
    const float* x, int8_t* x_q, int8_t* x_even, int8_t* x_odd,
    __half* x_scale, int32_t* x_sum, int M, int K, int group_size, hipStream_t stream) {
    return launch_quant_i8_per_token(x, x_q, x_even, x_odd, x_scale, x_sum, M, K, group_size, stream);
}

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
    int group_size,
    float kq_scale,
    __hip_bfloat16* attn_gated_out,
    hipStream_t stream,
    int num_splits,
    const int32_t* d_start_pos) {
    const int n_kv_heads = kv_swa.n_kv_heads;
    const int q_dim = n_q_heads * head_dim;
    const int ring_cap = (kv_swa.ring_capacity > 0) ? kv_swa.ring_capacity : kv_swa.window;
    if (!q_ready || !kv_swa.k || !kv_swa.v || !gate || !x_scale || !workspace ||
        M <= 0 || (!d_start_pos && start_pos < 0) || n_q_heads <= 0 || n_kv_heads <= 0 ||
        head_dim != 128 || (n_q_heads % n_kv_heads) != 0 ||
        kv_swa.window <= 0 || ring_cap < kv_swa.window || (ring_cap & (ring_cap - 1)) != 0) {
        return hipErrorInvalidValue;
    }
    const size_t min_need = static_cast<size_t>(M) * static_cast<size_t>(q_dim) * sizeof(__hip_bfloat16);
    if (workspace_bytes < min_need) return hipErrorInvalidValue;

    const int g_stride = (gate_stride > 0) ? gate_stride : q_dim;
    const int kv_len = d_start_pos ? kv_swa.window : min(start_pos + M, kv_swa.window);
    int splits = 1;
    if (num_splits > 0) {
        const size_t split_need = flash_attn_sliding_workspace_bytes(M, q_dim, num_splits, head_dim);
        if (workspace_bytes < split_need) return hipErrorInvalidValue;
        splits = num_splits;
    } else if (M <= 16) {
        const int want = flash_attn_sliding_default_num_splits(M, kv_len);
        const size_t split_need = flash_attn_sliding_workspace_bytes(M, q_dim, want, head_dim);
        if (want > 1 && workspace_bytes >= split_need) splits = want;
    }

    __hip_bfloat16* gated_buf = nullptr;
    float* partial_O = nullptr;
    float2* partial_ml = nullptr;
    if (splits > 1) {
        uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
        const size_t po_aligned = (static_cast<size_t>(M) * n_q_heads * splits * head_dim * sizeof(float) + 15u) & ~size_t(15u);
        const size_t ml_aligned = (static_cast<size_t>(M) * n_q_heads * splits * sizeof(float2) + 15u) & ~size_t(15u);
        partial_O = reinterpret_cast<float*>(ws);
        partial_ml = reinterpret_cast<float2*>(ws + po_aligned);
        gated_buf = attn_gated_out ? attn_gated_out : reinterpret_cast<__hip_bfloat16*>(ws + po_aligned + ml_aligned);
    } else {
        gated_buf = attn_gated_out ? attn_gated_out : reinterpret_cast<__hip_bfloat16*>(workspace);
    }

    if (M == 1) {
        dim3 grid(splits, 1, n_kv_heads);
        if (splits > 1) {
            flash_attn_sliding_m1_bf16_d128_kernel<true><<<grid, 64, 0, stream>>>(
                q_ready, kv_swa.k, kv_swa.v, gate, partial_O, partial_ml, gated_buf,
                kv_swa.window, ring_cap - 1, start_pos,
                n_q_heads, n_kv_heads, splits, kq_scale, d_start_pos);
        } else {
            flash_attn_sliding_m1_bf16_d128_kernel<false><<<grid, 64, 0, stream>>>(
                q_ready, kv_swa.k, kv_swa.v, gate, nullptr, nullptr, gated_buf,
                kv_swa.window, ring_cap - 1, start_pos,
                n_q_heads, n_kv_heads, 1, kq_scale, d_start_pos);
        }
    } else {
        dim3 grid(splits, (M + 7) / 8, n_kv_heads);
        if (splits > 1) {
            flash_attn_sliding_mw_bf16_d128_kernel<true><<<grid, 256, 0, stream>>>(
                q_ready, kv_swa.k, kv_swa.v, gate, partial_O, partial_ml, gated_buf,
                g_stride, kv_swa.window, ring_cap - 1, M, start_pos,
                n_q_heads, n_kv_heads, splits, kq_scale, d_start_pos);
        } else {
            flash_attn_sliding_mw_bf16_d128_kernel<false><<<grid, 256, 0, stream>>>(
                q_ready, kv_swa.k, kv_swa.v, gate, nullptr, nullptr, gated_buf,
                g_stride, kv_swa.window, ring_cap - 1, M, start_pos,
                n_q_heads, n_kv_heads, 1, kq_scale, d_start_pos);
        }
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (splits > 1) {
        dim3 cgrid(n_q_heads, M);
        flash_attn_splitkv_combine_gated_bf16_d128_kernel<<<cgrid, 128, 0, stream>>>(
            partial_O, partial_ml, gate, gated_buf, g_stride, n_q_heads, splits);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    return launch_quant_i8_per_token(gated_buf, x_q, x_even, x_odd, x_scale, x_sum,
                                     M, q_dim, group_size, stream);
}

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
    int group_size,
    int num_splits,
    float kq_scale,
    __hip_bfloat16* attn_gated_out,
    hipStream_t stream,
    const int32_t* d_start_pos) {
    const int n_kv_heads = kv_glob.n_kv_heads;
    const int q_dim = n_q_heads * head_dim;
    if (!q_ready || !kv_glob.k_packed || !kv_glob.v_packed ||
        !kv_glob.k_scale || !kv_glob.v_scale || !gate || !x_scale || !workspace ||
        M <= 0 || (!d_start_pos && start_pos < 0) || n_q_heads <= 0 || n_kv_heads <= 0 ||
        head_dim != 128 || (n_q_heads % n_kv_heads) != 0 ||
        (!d_start_pos && (start_pos + M) > kv_glob.capacity)) {
        return hipErrorInvalidValue;
    }
    if (kv_glob.format == GlobalKvFormat::FQ4_GS32 &&
        (!kv_glob.k_offset || !kv_glob.v_offset)) {
        return hipErrorInvalidValue;
    }
    const int kv_len = d_start_pos ? kv_glob.capacity : (start_pos + M);
    const int splits = (num_splits > 0) ? num_splits : flash_attn_default_num_splits(M, kv_len);
    if (splits <= 0) return hipErrorInvalidValue;
    const size_t need = flash_attn_global_workspace_bytes(M, n_q_heads, head_dim, splits);
    if (workspace_bytes < need) return hipErrorInvalidValue;

    const int g_stride = (gate_stride > 0) ? gate_stride : q_dim;
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    float* partial_O = nullptr;
    float2* partial_ml = nullptr;
    __hip_bfloat16* gated_buf = nullptr;
    if (splits > 1) {
        const size_t po_aligned = (static_cast<size_t>(M) * n_q_heads * splits * head_dim * sizeof(float) + 15u) & ~size_t(15u);
        const size_t ml_aligned = (static_cast<size_t>(M) * n_q_heads * splits * sizeof(float2) + 15u) & ~size_t(15u);
        partial_O = reinterpret_cast<float*>(ws);
        partial_ml = reinterpret_cast<float2*>(ws + po_aligned);
        gated_buf = attn_gated_out ? attn_gated_out : reinterpret_cast<__hip_bfloat16*>(ws + po_aligned + ml_aligned);
    } else {
        gated_buf = attn_gated_out ? attn_gated_out : reinterpret_cast<__hip_bfloat16*>(ws);
    }

    auto launch_fmt = [&]<GlobalKvFormat FMT>() {
        if (M == 1) {
            dim3 grid(splits, 1, n_kv_heads);
            if (splits > 1) {
                flash_attn_global_m1_f16_d128_kernel<FMT, true><<<grid, 64, 0, stream>>>(
                    q_ready, kv_glob.k_packed, kv_glob.k_scale, kv_glob.k_offset,
                    kv_glob.v_packed, kv_glob.v_scale, kv_glob.v_offset,
                    gate, partial_O, partial_ml, gated_buf,
                    start_pos, n_q_heads, n_kv_heads, splits, kq_scale, d_start_pos);
            } else {
                flash_attn_global_m1_f16_d128_kernel<FMT, false><<<grid, 64, 0, stream>>>(
                    q_ready, kv_glob.k_packed, kv_glob.k_scale, kv_glob.k_offset,
                    kv_glob.v_packed, kv_glob.v_scale, kv_glob.v_offset,
                    gate, nullptr, nullptr, gated_buf,
                    start_pos, n_q_heads, n_kv_heads, 1, kq_scale, d_start_pos);
            }
        } else {
            dim3 grid(splits, (M + 7) / 8, n_kv_heads);
            if (splits > 1) {
                flash_attn_global_mw_f16_d128_kernel<FMT, true><<<grid, 256, 0, stream>>>(
                    q_ready, kv_glob.k_packed, kv_glob.k_scale, kv_glob.k_offset,
                    kv_glob.v_packed, kv_glob.v_scale, kv_glob.v_offset,
                    gate, partial_O, partial_ml, gated_buf, g_stride,
                    M, start_pos, n_q_heads, n_kv_heads, splits, kq_scale, d_start_pos);
            } else {
                flash_attn_global_mw_f16_d128_kernel<FMT, false><<<grid, 256, 0, stream>>>(
                    q_ready, kv_glob.k_packed, kv_glob.k_scale, kv_glob.k_offset,
                    kv_glob.v_packed, kv_glob.v_scale, kv_glob.v_offset,
                    gate, nullptr, nullptr, gated_buf, g_stride,
                    M, start_pos, n_q_heads, n_kv_heads, 1, kq_scale, d_start_pos);
            }
        }
    };

    if (kv_glob.format == GlobalKvFormat::FQ4_GS32) {
        launch_fmt.template operator()<GlobalKvFormat::FQ4_GS32>();
    } else {
        launch_fmt.template operator()<GlobalKvFormat::Q8_GS32>();
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (splits > 1) {
        dim3 cgrid(n_q_heads, M);
        flash_attn_splitkv_combine_gated_bf16_d128_kernel<<<cgrid, 128, 0, stream>>>(
            partial_O, partial_ml, gate, gated_buf, g_stride, n_q_heads, splits);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    return launch_quant_i8_per_token(gated_buf, x_q, x_even, x_odd, x_scale, x_sum,
                                     M, q_dim, group_size, stream);
}

hipError_t post_norm_residual_add_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* weight,
    __hip_bfloat16* out,
    int M,
    int K,
    float eps,
    bool plus_one,
    hipStream_t stream) {
    if (!x || !residual || !weight || !out || M <= 0 || K <= 0) {
        return hipErrorInvalidValue;
    }
    if (K == kGlimmerHiddenSize &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(residual) |
          reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(out)) & 3u) == 0u) {
        post_norm_residual_add_bf16_k6656_kernel<<<M, 256, 0, stream>>>(
            x, residual, weight, out, eps, plus_one);
    } else {
        post_norm_residual_add_bf16_kernel<<<M, 256, 0, stream>>>(
            x, residual, weight, out, K, eps, plus_one);
    }
    return hipGetLastError();
}

hipError_t logit_scale_softcap_f32(
    const float* in,
    float* out,
    int64_t n,
    float output_multiplier,
    float softcap,
    hipStream_t stream) {
    if (!in || !out || n <= 0) return hipErrorInvalidValue;
    const int64_t n4 = (n + 3) / 4;
    const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
    logit_scale_softcap_f32_kernel<<<blocks, 256, 0, stream>>>(
        in, out, n, output_multiplier, softcap);
    return hipGetLastError();
}

}  // namespace glimmer385::gpu
