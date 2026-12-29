#include "glimmer385/gpu_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace glimmer385::gpu {
namespace {

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

// -----------------------------------------------------------------------------
// Shared device helpers (race-free block reductions, exact RTNE quant, swizzles)
// -----------------------------------------------------------------------------
// Note: Caller must provide smem with at least (blockDim.x / 32) floats.
// Final __syncthreads() prevents a lagging wave from reading smem[0] after
// wave 0 starts a subsequent reduction reusing the same shared array.
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor(val, off, 32);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wval = (lane < n_warps) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wval += __shfl_xor(wval, off, 32);
        }
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor(val, off, 32));
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wval = (lane < n_warps) ? smem[lane] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wval = fmaxf(wval, __shfl_xor(wval, off, 32));
        }
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <typename OutT>
__device__ __forceinline__ OutT from_f32(float v);

template <>
__device__ __forceinline__ __hip_bfloat16 from_f32<__hip_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

// Exact Meta QAT dynamic symmetric INT8 quantization (RTNE, clamp [-127, 127]).
__device__ __forceinline__ int8_t quant_i8_rtne(float val, float scale_f) {
    float q = rintf(val / scale_f);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(q));
}

// De-interleave 16 sequential int8 activations [a0,a1,...,a15] into
//   e0=[a0,a2,a4,a6], o0=[a1,a3,a5,a7], e1=[a8,a10,a12,a14], o1=[a9,a11,a13,a15].
// Matches unpacked Meta fractional_q4 bytes (p & 0x0F0F0F0F, (p >> 4) & 0x0F0F0F0F)
// so B unpack in WMMA loops avoids v_perm_b32 entirely (only AND + SHR + AND).
__device__ __forceinline__ uint4 deinterleave_i8x16(uint4 v) {
    uint32_t e0 = __builtin_amdgcn_perm(v.y, v.x, 0x06040200u);
    uint32_t o0 = __builtin_amdgcn_perm(v.y, v.x, 0x07050301u);
    uint32_t e1 = __builtin_amdgcn_perm(v.w, v.z, 0x06040200u);
    uint32_t o1 = __builtin_amdgcn_perm(v.w, v.z, 0x07050301u);
    return make_uint4(e0, o0, e1, o1);
}

// Zero-padding XOR swizzle for As[BM][BK] int8 tiles (16-byte ds_write/ds_read_b128):
//   BK=64  -> 4 slots (mask 3), XOR with (r >> 1) & 3 (even/odd rows already alternate
//             banks {0..15} vs {16..31}, so (r >> 1) & 3 gives 0 conflicts across 0..7!).
//   BK=128/256 -> 8 slots (mask 7, full 32-bank spread).
// Eliminates the +16 B row pad so BM64_BN128_BK128_W8 fits in EXACT 32.0 KiB (2 blocks/CU!).
template <int BK>
__device__ __forceinline__ int as_swz_col_bytes(int r, int c16) {
    if constexpr (BK == 64) {
        return (c16 ^ ((r >> 1) & 3)) * 16;
    } else {
        return (c16 ^ (r & 7)) * 16;
    }
}

inline bool resolve_packed_row_stride(int K, int packed_row_stride_bytes, int& out_stride_bytes) {
    const int min_stride = K / 2;
    const int s = (packed_row_stride_bytes == 0) ? min_stride : packed_row_stride_bytes;
    if (s < min_stride || (s & 15) != 0) return false;
    out_stride_bytes = s;
    return true;
}

// Bijective 128-byte super-row LDS swizzle for packed uint4 B tiles (BK in {64, 128, 256}).
// Guarantees 16-byte aligned ds_write_b128 AND bank-conflict-free ds_read_b64 across all
// 16 lanes of a Wave32 half-wave, with zero padding bytes:
//   BK=64  -> 4 rows per 128B super-row (ROWS_PER_128B=4, LOG2_RP=2, COL16_BITS=1)
//   BK=128 -> 2 rows per 128B super-row (ROWS_PER_128B=2, LOG2_RP=1, COL16_BITS=2)
//   BK=256 -> 1 row  per 128B super-row (ROWS_PER_128B=1, LOG2_RP=0, COL16_BITS=3)
template <int BK>
__device__ __forceinline__ void store_bs_packed_u4(uint8_t* bs_base, int r, int col16, uint4 v) {
    constexpr int LOG2_RP = (BK == 64) ? 2 : ((BK == 128) ? 1 : 0);
    constexpr int RP_MASK = (1 << LOG2_RP) - 1;
    constexpr int SR_MASK = (16 >> LOG2_RP) - 1;
    constexpr int COL16_BITS = 3 - LOG2_RP;

    const int super_row = r >> LOG2_RP;
    const int q = r & RP_MASK;
    const int sr = super_row & SR_MASK;
    const int c = (q << COL16_BITS) | col16;
    const int swz_c = c ^ (sr >> 1);
    const uint4 vs = (sr & 1) ? make_uint4(v.z, v.w, v.x, v.y) : v;
    *reinterpret_cast<uint4*>(bs_base + super_row * 128 + swz_c * 16) = vs;
}

template <int BK>
__device__ __forceinline__ uint2 load_bs_packed_u2(const uint8_t* bs_base, int r, int kk) {
    constexpr int LOG2_RP = (BK == 64) ? 2 : ((BK == 128) ? 1 : 0);
    constexpr int RP_MASK = (1 << LOG2_RP) - 1;
    constexpr int SR_MASK = (16 >> LOG2_RP) - 1;
    constexpr int COL16_BITS = 3 - LOG2_RP;

    const int super_row = r >> LOG2_RP;
    const int q = r & RP_MASK;
    const int sr = super_row & SR_MASK;
    const int slot = (q << (COL16_BITS + 1)) | (kk >> 4);
    const int swz_slot = slot ^ sr;
    return *reinterpret_cast<const uint2*>(bs_base + super_row * 128 + swz_slot * 8);
}

__device__ __forceinline__ v4i unpack_u2_to_deint_v4i(uint2 p) {
    v4i b;
    b[0] = static_cast<int>(p.x & 0x0F0F0F0Fu);
    b[1] = static_cast<int>((p.x >> 4) & 0x0F0F0F0Fu);
    b[2] = static_cast<int>(p.y & 0x0F0F0F0Fu);
    b[3] = static_cast<int>((p.y >> 4) & 0x0F0F0F0Fu);
    return b;
}

// Non-temporal 16B load for streaming weight matrices (> MALL size) so weight
// reads do not thrash L2/MALL and evict reused activations/scales/offsets.
__device__ __forceinline__ uint4 ld_u4_nt(const uint4* ptr) {
    uint4 v;
    v.x = __builtin_nontemporal_load(&ptr->x);
    v.y = __builtin_nontemporal_load(&ptr->y);
    v.z = __builtin_nontemporal_load(&ptr->z);
    v.w = __builtin_nontemporal_load(&ptr->w);
    return v;
}

// Warp-collaborative group quantization writeback (used by K1 and K2 global fallback).
template <int GS, typename ReadFn>
__device__ __forceinline__ void quant_write_groups(
    ReadFn&& read_y,
    int8_t* __restrict__ x_q_row,
    int8_t* __restrict__ x_even_row,
    int8_t* __restrict__ x_odd_row,
    int32_t* __restrict__ x_sum_row,
    int K,
    float scale_f) {
    const int n_groups = K / GS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = static_cast<int>(blockDim.x >> 5);

    if constexpr (GS == 32) {
        const int hw = lane >> 4;
        const int sub = lane & 15;
        for (int g = warp * 2 + hw; g < n_groups; g += num_warps * 2) {
            const int k0 = g * 32 + sub * 2;
            const int8_t q0 = quant_i8_rtne(read_y(k0), scale_f);
            const int8_t q1 = quant_i8_rtne(read_y(k0 + 1), scale_f);
            if (x_q_row != nullptr) {
                char2 c2;
                c2.x = q0;
                c2.y = q1;
                *reinterpret_cast<char2*>(x_q_row + k0) = c2;
            }
            if (x_even_row != nullptr) x_even_row[g * 16 + sub] = q0;
            if (x_odd_row != nullptr) x_odd_row[g * 16 + sub] = q1;

            int32_t sum = static_cast<int32_t>(q0) + static_cast<int32_t>(q1);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum += __shfl_down(sum, off, 16);
            }
            if (sub == 0) x_sum_row[g] = sum;
        }
    } else {
        constexpr int PAIRS_PER_GRP = GS / 2;
        for (int g = warp; g < n_groups; g += num_warps) {
            int32_t sum = 0;
            const int base_pair = g * PAIRS_PER_GRP;
            #pragma unroll
            for (int p = lane; p < PAIRS_PER_GRP; p += 32) {
                const int k0 = (base_pair + p) * 2;
                const int8_t q0 = quant_i8_rtne(read_y(k0), scale_f);
                const int8_t q1 = quant_i8_rtne(read_y(k0 + 1), scale_f);
                if (x_q_row != nullptr) {
                    char2 c2;
                    c2.x = q0;
                    c2.y = q1;
                    *reinterpret_cast<char2*>(x_q_row + k0) = c2;
                }
                if (x_even_row != nullptr) x_even_row[base_pair + p] = q0;
                if (x_odd_row != nullptr) x_odd_row[base_pair + p] = q1;
                sum += static_cast<int32_t>(q0) + static_cast<int32_t>(q1);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down(sum, off, 32);
            }
            if (lane == 0) x_sum_row[g] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// K1: Fused RMSNorm (exact bf16(w + 1)) + Dynamic Per-Token INT8 Quant + x_sum
// Uses dynamic shared memory (K * 4 B) when K <= 8192 so K=6656 takes only
// 26.0 KiB LDS (2 blocks/CU instead of 1!) and K=4096 takes 16.0 KiB (4 blocks/CU!).
// -----------------------------------------------------------------------------
template <typename InT, int GS, bool USE_SMEM>
__global__ __launch_bounds__(256) void rmsnorm_quant_i8_kernel(
    const InT* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,  // nullable for embd_norm
    int8_t* __restrict__ x_q,                   // nullable
    int8_t* __restrict__ x_even,                // nullable
    int8_t* __restrict__ x_odd,                 // nullable
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int K,
    float eps,
    bool plus_one) {
    __shared__ float red_smem[8];
    extern __shared__ float y_smem[];

    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t row_off = m * static_cast<size_t>(K);
    const InT* x_row = x + row_off;

    float sum_sq = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float xf = to_f32(x_row[k]);
        sum_sq = fmaf(xf, xf, sum_sq);
        if constexpr (USE_SMEM) {
            y_smem[k] = xf;
        }
    }
    sum_sq = block_reduce_sum(sum_sq, red_smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(K) + eps);

    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float xf = USE_SMEM ? y_smem[k] : to_f32(x_row[k]);
        // Exact Meta Glimmer bf16(w + 1) sandwich norms (plus_one=true),
        // or direct w for target final norm / DFlash-2 norms (plus_one=false).
        float w_eff = 1.0f;
        if (weight != nullptr) {
            float wf = __bfloat162float(weight[k]);
            w_eff = plus_one ? __bfloat162float(__float2bfloat16(wf + 1.0f)) : wf;
        }
        float yv = xf * inv_rms * w_eff;
        if constexpr (USE_SMEM) {
            y_smem[k] = yv;
        }
        amax = fmaxf(amax, fabsf(yv));
    }
    amax = block_reduce_max(amax, red_smem);

    const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
    if (threadIdx.x == 0) {
        x_scale[m] = s_h;
    }
    const float scale_f = __half2float(s_h);

    int8_t* x_q_row = (x_q != nullptr) ? (x_q + row_off) : nullptr;
    int8_t* x_even_row = (x_even != nullptr) ? (x_even + m * static_cast<size_t>(K / 2)) : nullptr;
    int8_t* x_odd_row = (x_odd != nullptr) ? (x_odd + m * static_cast<size_t>(K / 2)) : nullptr;
    int32_t* x_sum_row = x_sum + m * static_cast<size_t>(K / GS);

    if constexpr (USE_SMEM) {
        quant_write_groups<GS>(
            [&](int k) { return y_smem[k]; },
            x_q_row, x_even_row, x_odd_row, x_sum_row, K, scale_f);
    } else {
        quant_write_groups<GS>(
            [&](int k) {
                float w_eff = 1.0f;
                if (weight != nullptr) {
                    float wf = __bfloat162float(weight[k]);
                    w_eff = plus_one ? __bfloat162float(__float2bfloat16(wf + 1.0f)) : wf;
                }
                return to_f32(x_row[k]) * inv_rms * w_eff;
            },
            x_q_row, x_even_row, x_odd_row, x_sum_row, K, scale_f);
    }
}

template <typename InT>
hipError_t launch_rmsnorm_quant(
    const InT* x,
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
    hipStream_t stream,
    bool plus_one) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;

    const dim3 grid(static_cast<unsigned>(M));
    const dim3 block(256);
    const bool use_smem = (K <= 8192);
    const size_t dyn_smem = use_smem ? static_cast<size_t>(K) * sizeof(float) : 0u;

    #define LAUNCH_RMS(GS_VAL)                                                                    \
        if (use_smem) {                                                                           \
            rmsnorm_quant_i8_kernel<InT, GS_VAL, true><<<grid, block, dyn_smem, stream>>>(        \
                x, weight, x_q, x_even, x_odd, x_scale, x_sum, K, eps, plus_one);                 \
        } else {                                                                                  \
            rmsnorm_quant_i8_kernel<InT, GS_VAL, false><<<grid, block, 0, stream>>>(              \
                x, weight, x_q, x_even, x_odd, x_scale, x_sum, K, eps, plus_one);                 \
        }

    if (group_size == 256) {
        LAUNCH_RMS(256);
    } else if (group_size == 64) {
        LAUNCH_RMS(64);
    } else {
        LAUNCH_RMS(32);
    }
    #undef LAUNCH_RMS
    return hipGetLastError();
}

// -----------------------------------------------------------------------------
// Fused A4 + K1: Post-norm + residual add -> hidden_out (BF16)
//                followed by Pre-norm + dynamic per-token INT8 quant.
// NO __restrict__ on proj, residual, hidden_out so in-place hidden_out==residual
// (or hidden_out==proj) is UB-free!
//
// Specialized K=6656, GS=256 path uses the exact blockDim=256 N_VEC=13 reduction
// order of A4 (post_norm_residual_add_bf16_k6656_kernel) and K1's exact
// strided sum_sq_pre / block_reduce order with 26.0 KiB float y_smem
// (2 blocks/CU), guaranteeing bit-exact parity across ALL M with zero residual
// R/W round-trip!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void post_norm_res_rmsnorm_quant_k6656_gs256_kernel(
    const __hip_bfloat16* proj,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* __restrict__ w_post,
    const __hip_bfloat16* __restrict__ w_pre,
    __hip_bfloat16* hidden_out,
    int8_t* __restrict__ x_q,
    int8_t* __restrict__ x_even,
    int8_t* __restrict__ x_odd,
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    float post_eps,
    float pre_eps,
    bool post_plus_one,
    bool pre_plus_one) {
    constexpr int K = 6656;
    constexpr int N_VEC = 13;  // 256 * 13 * 2 = 6656
    __shared__ float red_smem[8];
    __shared__ float y_smem[K];  // 26.0 KiB LDS (2 blocks/CU), exact K1 parity

    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t row_off = m * static_cast<size_t>(K);
    const int tid = threadIdx.x;

    const __hip_bfloat162* rx2 = reinterpret_cast<const __hip_bfloat162*>(proj + row_off);
    const __hip_bfloat162* rr2 = reinterpret_cast<const __hip_bfloat162*>(residual + row_off);
    const __hip_bfloat162* rw_post2 = reinterpret_cast<const __hip_bfloat162*>(w_post);
    const __hip_bfloat162* rw_pre2 = reinterpret_cast<const __hip_bfloat162*>(w_pre);
    __hip_bfloat162* ro2 = reinterpret_cast<__hip_bfloat162*>(hidden_out + row_off);

    // 1. Exact A4_k6656 post-norm RMS
    __hip_bfloat162 xreg[N_VEC];
    float sum_sq_post = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_VEC; ++it) {
        const __hip_bfloat162 v = rx2[tid + it * 256];
        xreg[it] = v;
        const float v0 = __bfloat162float(v.x);
        const float v1 = __bfloat162float(v.y);
        sum_sq_post += v0 * v0 + v1 * v1;
    }
    const float inv_post = rsqrtf(block_reduce_sum(sum_sq_post, red_smem) / static_cast<float>(K) + post_eps);

    // 2. Residual add + exact BF16 round + store hidden_out + pre-norm sum_sq
    //    (accumulate sum_sq_pre in K1's exact k = tid; k < K; k += 256 order).
    #pragma unroll
    for (int it = 0; it < N_VEC; ++it) {
        const int j = tid + it * 256;
        const __hip_bfloat162 r = rr2[j];
        const __hip_bfloat162 w = rw_post2[j];
        const float w0 = post_plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(w.x) + 1.0f))
            : __bfloat162float(w.x);
        const float w1 = post_plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(w.y) + 1.0f))
            : __bfloat162float(w.y);
        const float o0 = __bfloat162float(r.x) + __bfloat162float(xreg[it].x) * inv_post * w0;
        const float o1 = __bfloat162float(r.y) + __bfloat162float(xreg[it].y) * inv_post * w1;
        const __hip_bfloat16 h0 = __float2bfloat16(o0);
        const __hip_bfloat16 h1 = __float2bfloat16(o1);
        ro2[j] = __halves2bfloat162(h0, h1);
        y_smem[j * 2] = __bfloat162float(h0);
        y_smem[j * 2 + 1] = __bfloat162float(h1);
    }
    __syncthreads();
    float sum_sq_pre = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const float hf = y_smem[k];
        sum_sq_pre = fmaf(hf, hf, sum_sq_pre);
    }
    const float inv_pre = rsqrtf(block_reduce_sum(sum_sq_pre, red_smem) / static_cast<float>(K) + pre_eps);

    // 3. Pre-norm scale + amax
    float amax = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_VEC; ++it) {
        const int j = tid + it * 256;
        const __hip_bfloat162 w = rw_pre2[j];
        const float w0 = pre_plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(w.x) + 1.0f))
            : __bfloat162float(w.x);
        const float w1 = pre_plus_one
            ? __bfloat162float(__float2bfloat16(__bfloat162float(w.y) + 1.0f))
            : __bfloat162float(w.y);
        const float y0 = y_smem[j * 2] * inv_pre * w0;
        const float y1 = y_smem[j * 2 + 1] * inv_pre * w1;
        y_smem[j * 2] = y0;
        y_smem[j * 2 + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    amax = block_reduce_max(amax, red_smem);

    const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
    if (tid == 0) {
        x_scale[m] = s_h;
    }
    const float scale_f = __half2float(s_h);

    int8_t* x_q_row = (x_q != nullptr) ? (x_q + row_off) : nullptr;
    int8_t* x_even_row = (x_even != nullptr) ? (x_even + m * static_cast<size_t>(K / 2)) : nullptr;
    int8_t* x_odd_row = (x_odd != nullptr) ? (x_odd + m * static_cast<size_t>(K / 2)) : nullptr;
    int32_t* x_sum_row = x_sum + m * static_cast<size_t>(K / 256);

    quant_write_groups<256>(
        [&](int k) { return y_smem[k]; },
        x_q_row, x_even_row, x_odd_row, x_sum_row, K, scale_f);
}

template <int GS, bool USE_SMEM>
__global__ __launch_bounds__(256) void post_norm_res_rmsnorm_quant_kernel(
    const __hip_bfloat16* proj,
    const __hip_bfloat16* residual,
    const __hip_bfloat16* __restrict__ w_post,
    const __hip_bfloat16* __restrict__ w_pre,  // nullable
    __hip_bfloat16* hidden_out,
    int8_t* __restrict__ x_q,
    int8_t* __restrict__ x_even,
    int8_t* __restrict__ x_odd,
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int H,
    float post_eps,
    float pre_eps,
    bool post_plus_one,
    bool pre_plus_one) {
    __shared__ float red_smem[8];
    extern __shared__ float y_smem[];

    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t row_off = m * static_cast<size_t>(H);
    const __hip_bfloat16* p_row = proj + row_off;
    const __hip_bfloat16* r_row = residual + row_off;
    __hip_bfloat16* h_row = hidden_out + row_off;

    // 1. Post-norm RMS
    float sum_sq_post = 0.0f;
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        const float pv = __bfloat162float(p_row[k]);
        sum_sq_post += pv * pv;
        if constexpr (USE_SMEM) {
            y_smem[k] = pv;
        }
    }
    sum_sq_post = block_reduce_sum(sum_sq_post, red_smem);
    const float inv_post = rsqrtf(sum_sq_post / static_cast<float>(H) + post_eps);

    // 2. Residual add + exact BF16 round + store hidden_out + pre-norm RMS
    float sum_sq_pre = 0.0f;
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        const float pv = USE_SMEM ? y_smem[k] : __bfloat162float(p_row[k]);
        const float rv = __bfloat162float(r_row[k]);
        const float wpf = __bfloat162float(w_post[k]);
        const float gw_post = post_plus_one ? __bfloat162float(__float2bfloat16(wpf + 1.0f)) : wpf;
        const __hip_bfloat16 h_b = __float2bfloat16(rv + (pv * inv_post * gw_post));
        h_row[k] = h_b;
        const float hf = __bfloat162float(h_b);
        if constexpr (USE_SMEM) {
            y_smem[k] = hf;
        }
        sum_sq_pre = fmaf(hf, hf, sum_sq_pre);
    }
    sum_sq_pre = block_reduce_sum(sum_sq_pre, red_smem);
    const float inv_pre = rsqrtf(sum_sq_pre / static_cast<float>(H) + pre_eps);

    // 3. Pre-norm scale + amax
    float amax = 0.0f;
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        const float hf = USE_SMEM ? y_smem[k] : __bfloat162float(h_row[k]);
        float w_eff = 1.0f;
        if (w_pre != nullptr) {
            const float wf = __bfloat162float(w_pre[k]);
            w_eff = pre_plus_one ? __bfloat162float(__float2bfloat16(wf + 1.0f)) : wf;
        }
        const float yv = hf * inv_pre * w_eff;
        if constexpr (USE_SMEM) {
            y_smem[k] = yv;
        }
        amax = fmaxf(amax, fabsf(yv));
    }
    amax = block_reduce_max(amax, red_smem);

    const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
    if (threadIdx.x == 0) {
        x_scale[m] = s_h;
    }
    const float scale_f = __half2float(s_h);

    int8_t* x_q_row = (x_q != nullptr) ? (x_q + row_off) : nullptr;
    int8_t* x_even_row = (x_even != nullptr) ? (x_even + m * static_cast<size_t>(H / 2)) : nullptr;
    int8_t* x_odd_row = (x_odd != nullptr) ? (x_odd + m * static_cast<size_t>(H / 2)) : nullptr;
    int32_t* x_sum_row = x_sum + m * static_cast<size_t>(H / GS);

    if constexpr (USE_SMEM) {
        quant_write_groups<GS>(
            [&](int k) { return y_smem[k]; },
            x_q_row, x_even_row, x_odd_row, x_sum_row, H, scale_f);
    } else {
        quant_write_groups<GS>(
            [&](int k) {
                float w_eff = 1.0f;
                if (w_pre != nullptr) {
                    const float wf = __bfloat162float(w_pre[k]);
                    w_eff = pre_plus_one ? __bfloat162float(__float2bfloat16(wf + 1.0f)) : wf;
                }
                return __bfloat162float(h_row[k]) * inv_pre * w_eff;
            },
            x_q_row, x_even_row, x_odd_row, x_sum_row, H, scale_f);
    }
}

// -----------------------------------------------------------------------------
// Single-pass dynamic symmetric INT8 quant from BF16 + precomputed row_amax[M].
// Resets row_amax[m] = 0.0f after reading so caller avoids hipMemset between calls.
// -----------------------------------------------------------------------------
template <int GS>
__global__ __launch_bounds__(512) void quant_i8_from_bf16_amax_kernel(
    const __hip_bfloat16* __restrict__ x,
    float* __restrict__ row_amax,
    int8_t* __restrict__ x_q,
    int8_t* __restrict__ x_even,
    int8_t* __restrict__ x_odd,
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int K) {
    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t row_off = m * static_cast<size_t>(K);
    const __hip_bfloat16* x_row = x + row_off;

    const float amax = row_amax[m];
    const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
    if (threadIdx.x == 0) {
        x_scale[m] = s_h;
    }
    const float scale_f = __half2float(s_h);

    int8_t* x_q_row = (x_q != nullptr) ? (x_q + row_off) : nullptr;
    int8_t* x_even_row = (x_even != nullptr) ? (x_even + m * static_cast<size_t>(K / 2)) : nullptr;
    int8_t* x_odd_row = (x_odd != nullptr) ? (x_odd + m * static_cast<size_t>(K / 2)) : nullptr;
    int32_t* x_sum_row = x_sum + m * static_cast<size_t>(K / GS);

    quant_write_groups<GS>(
        [&](int k) { return __bfloat162float(x_row[k]); },
        x_q_row, x_even_row, x_odd_row, x_sum_row, K, scale_f);

    __syncthreads();
    if (threadIdx.x == 0) {
        row_amax[m] = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// K2: Fused SwiGLU (silu(gate) * up in FP32) + Dynamic INT8 Quant + x_sum
//
// Register-cached fast path (K <= 20480, blockDim = 512, 16 warps):
//   Caches silu(gate) * up in float y_reg[40] per thread in exact warp-group
//   order -> SINGLE global read, SINGLE expf, ONLY 64 B LDS, 0 scratch spills!
//   (Handles Glimmer down_proj K=19968 with 5 groups/warp x 8 elems/lane = 40 regs.)
// -----------------------------------------------------------------------------
template <typename InT, int GS>
__global__ __launch_bounds__(512) void swiglu_quant_i8_reg_kernel(
    const InT* __restrict__ gate,
    const InT* __restrict__ up,
    int8_t* __restrict__ x_q,     // nullable
    int8_t* __restrict__ x_even,  // nullable
    int8_t* __restrict__ x_odd,   // nullable
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int K) {
    constexpr int MAX_REG = 40;  // 512 * 40 = 20,480 >= 19,968
    (void)MAX_REG;
    __shared__ float red_smem[16];

    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t row_off = m * static_cast<size_t>(K);
    const InT* g_row = gate + row_off;
    const InT* u_row = up + row_off;
    int8_t* x_q_row = (x_q != nullptr) ? (x_q + row_off) : nullptr;
    int8_t* x_even_row = (x_even != nullptr) ? (x_even + m * static_cast<size_t>(K / 2)) : nullptr;
    int8_t* x_odd_row = (x_odd != nullptr) ? (x_odd + m * static_cast<size_t>(K / 2)) : nullptr;
    int32_t* x_sum_row = x_sum + m * static_cast<size_t>(K / GS);

    const int n_groups = K / GS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = 16;

    float amax = 0.0f;

    if constexpr (GS == 32) {
        constexpr int MAX_ITERS = 20;  // 20 * 32 groups = 640 >= 19968/32 (624)
        const int hw = lane >> 4;
        const int sub = lane & 15;
        float y0_reg[MAX_ITERS];
        float y1_reg[MAX_ITERS];
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int g = it * (num_warps * 2) + warp * 2 + hw;
            if (g < n_groups) {
                const int k0 = g * 32 + sub * 2;
                float g0 = to_f32(g_row[k0]), u0 = to_f32(u_row[k0]);
                float g1 = to_f32(g_row[k0 + 1]), u1 = to_f32(u_row[k0 + 1]);
                y0_reg[it] = (g0 / (1.0f + expf(-g0))) * u0;
                y1_reg[it] = (g1 / (1.0f + expf(-g1))) * u1;
                amax = fmaxf(amax, fmaxf(fabsf(y0_reg[it]), fabsf(y1_reg[it])));
            } else {
                y0_reg[it] = 0.0f;
                y1_reg[it] = 0.0f;
            }
        }
        amax = block_reduce_max(amax, red_smem);
        const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
        if (threadIdx.x == 0) x_scale[m] = s_h;
        const float scale_f = __half2float(s_h);

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int g = it * (num_warps * 2) + warp * 2 + hw;
            if (g < n_groups) {
                const int k0 = g * 32 + sub * 2;
                const int8_t q0 = quant_i8_rtne(y0_reg[it], scale_f);
                const int8_t q1 = quant_i8_rtne(y1_reg[it], scale_f);
                if (x_q_row != nullptr) {
                    char2 c2; c2.x = q0; c2.y = q1;
                    *reinterpret_cast<char2*>(x_q_row + k0) = c2;
                }
                if (x_even_row != nullptr) x_even_row[g * 16 + sub] = q0;
                if (x_odd_row != nullptr) x_odd_row[g * 16 + sub] = q1;
                int32_t sum = static_cast<int32_t>(q0) + static_cast<int32_t>(q1);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) sum += __shfl_down(sum, off, 16);
                if (sub == 0) x_sum_row[g] = sum;
            }
        }
    } else {
        constexpr int PAIRS_PER_GRP = GS / 2;
        constexpr int P_ITERS = PAIRS_PER_GRP / 32;  // 4 (GS=256) or 1 (GS=64)
        constexpr int MAX_ITERS = (GS == 256) ? 5 : 20;  // 5*16=80>=78, 20*16=320>=312
        float y0_reg[MAX_ITERS][P_ITERS];
        float y1_reg[MAX_ITERS][P_ITERS];
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int g = it * num_warps + warp;
            if (g < n_groups) {
                const int base_pair = g * PAIRS_PER_GRP;
                #pragma unroll
                for (int pi = 0; pi < P_ITERS; ++pi) {
                    const int p = pi * 32 + lane;
                    const int k0 = (base_pair + p) * 2;
                    float g0 = to_f32(g_row[k0]), u0 = to_f32(u_row[k0]);
                    float g1 = to_f32(g_row[k0 + 1]), u1 = to_f32(u_row[k0 + 1]);
                    y0_reg[it][pi] = (g0 / (1.0f + expf(-g0))) * u0;
                    y1_reg[it][pi] = (g1 / (1.0f + expf(-g1))) * u1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0_reg[it][pi]), fabsf(y1_reg[it][pi])));
                }
            }
        }
        amax = block_reduce_max(amax, red_smem);
        const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
        if (threadIdx.x == 0) x_scale[m] = s_h;
        const float scale_f = __half2float(s_h);

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int g = it * num_warps + warp;
            if (g < n_groups) {
                int32_t sum = 0;
                const int base_pair = g * PAIRS_PER_GRP;
                #pragma unroll
                for (int pi = 0; pi < P_ITERS; ++pi) {
                    const int p = pi * 32 + lane;
                    const int k0 = (base_pair + p) * 2;
                    const int8_t q0 = quant_i8_rtne(y0_reg[it][pi], scale_f);
                    const int8_t q1 = quant_i8_rtne(y1_reg[it][pi], scale_f);
                    if (x_q_row != nullptr) {
                        char2 c2; c2.x = q0; c2.y = q1;
                        *reinterpret_cast<char2*>(x_q_row + k0) = c2;
                    }
                    if (x_even_row != nullptr) x_even_row[base_pair + p] = q0;
                    if (x_odd_row != nullptr) x_odd_row[base_pair + p] = q1;
                    sum += static_cast<int32_t>(q0) + static_cast<int32_t>(q1);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
                if (lane == 0) x_sum_row[g] = sum;
            }
        }
    }
}

template <typename InT, int GS>
__global__ __launch_bounds__(256) void swiglu_quant_i8_global_kernel(
    const InT* __restrict__ gate,
    const InT* __restrict__ up,
    int8_t* __restrict__ x_q,     // nullable
    int8_t* __restrict__ x_even,  // nullable
    int8_t* __restrict__ x_odd,   // nullable
    __half* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int K) {
    __shared__ float red_smem[8];

    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t row_off = m * static_cast<size_t>(K);
    const InT* g_row = gate + row_off;
    const InT* u_row = up + row_off;

    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float gf = to_f32(g_row[k]);
        float uf = to_f32(u_row[k]);
        float yv = (gf / (1.0f + expf(-gf))) * uf;
        amax = fmaxf(amax, fabsf(yv));
    }
    amax = block_reduce_max(amax, red_smem);

    const __half s_h = __float2half_rn(fmaxf(amax / 127.0f, kActScaleMin));
    if (threadIdx.x == 0) x_scale[m] = s_h;
    const float scale_f = __half2float(s_h);

    int8_t* x_q_row = (x_q != nullptr) ? (x_q + row_off) : nullptr;
    int8_t* x_even_row = (x_even != nullptr) ? (x_even + m * static_cast<size_t>(K / 2)) : nullptr;
    int8_t* x_odd_row = (x_odd != nullptr) ? (x_odd + m * static_cast<size_t>(K / 2)) : nullptr;
    int32_t* x_sum_row = x_sum + m * static_cast<size_t>(K / GS);

    quant_write_groups<GS>(
        [&](int k) {
            float gf = to_f32(g_row[k]);
            float uf = to_f32(u_row[k]);
            return (gf / (1.0f + expf(-gf))) * uf;
        },
        x_q_row, x_even_row, x_odd_row, x_sum_row, K, scale_f);
}

template <typename InT>
hipError_t launch_swiglu_quant(
    const InT* gate,
    const InT* up,
    int8_t* x_q,
    int8_t* x_even,
    int8_t* x_odd,
    __half* x_scale,
    int32_t* x_sum,
    int M,
    int K,
    int group_size,
    hipStream_t stream) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;

    const dim3 grid(static_cast<unsigned>(M));
    const bool use_reg = (K <= 20480);

    #define LAUNCH_SWIGLU(GS_VAL)                                                                 \
        if (use_reg) {                                                                            \
            swiglu_quant_i8_reg_kernel<InT, GS_VAL><<<grid, 512, 0, stream>>>(                    \
                gate, up, x_q, x_even, x_odd, x_scale, x_sum, K);                                 \
        } else {                                                                                  \
            swiglu_quant_i8_global_kernel<InT, GS_VAL><<<grid, 256, 0, stream>>>(                 \
                gate, up, x_q, x_even, x_odd, x_scale, x_sum, K);                                 \
        }

    if (group_size == 256) {
        LAUNCH_SWIGLU(256);
    } else if (group_size == 64) {
        LAUNCH_SWIGLU(64);
    } else {
        LAUNCH_SWIGLU(32);
    }
    #undef LAUNCH_SWIGLU
    return hipGetLastError();
}

// -----------------------------------------------------------------------------
// K3: Decode M=1 fractional_q4 W4A8 GEMV (v_dot4_i32_iu8 / sudot4)
// -----------------------------------------------------------------------------
template <int GS, int BLOCK_THREADS, typename OutT>
__global__ __launch_bounds__(BLOCK_THREADS) void gemv_fq4_w4a8_kernel(
    const uint4* __restrict__ W_packed,   // [N, K/32] uint4
    const __half* __restrict__ W_scale,   // [N, K/GS] fp16
    const __half* __restrict__ W_offset,  // [N, K/GS] fp16
    const int4* __restrict__ x_even,      // [K/32] int4
    const int4* __restrict__ x_odd,       // [K/32] int4
    const __half* __restrict__ x_scale,   // [1] fp16
    const int32_t* __restrict__ x_sum,    // [K/GS] int32
    OutT* __restrict__ y,                 // [N]
    int N,
    int K_u4,
    int w_stride_u4,
    int n_groups) {
    constexpr int LANES_PER_GRP = GS / 32;  // 8 (gs=256), 2 (gs=64), 1 (gs=32)
    constexpr int GRPS_PER_STEP = 16 / LANES_PER_GRP;
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / 32) * 2;

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t sub = lane & 15;
    const uint32_t row_in_wave = lane >> 4;
    const uint32_t wave_in_block = threadIdx.x >> 5;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_BLOCK +
                    static_cast<int>(wave_in_block) * 2 +
                    static_cast<int>(row_in_wave);
    if (row >= N) return;

    const uint4* w_row = W_packed + static_cast<size_t>(row) * static_cast<size_t>(w_stride_u4);
    const __half* sc_row = W_scale + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const __half* off_row = W_offset + static_cast<size_t>(row) * static_cast<size_t>(n_groups);

    const uint32_t sub_g = sub & (LANES_PER_GRP - 1);
    const int g_off = static_cast<int>(sub / LANES_PER_GRP);
    const bool is_grp_leader = (sub_g == 0);

    float acc_f = 0.0f;

    int kv = static_cast<int>(sub);
    int g = g_off;
    for (; kv < K_u4; kv += 16, g += GRPS_PER_STEP) {
        const uint4 wv = w_row[kv];
        const int4 xe = x_even[kv];
        const int4 xo = x_odd[kv];

        int32_t dot0 = 0;
        int32_t dot1 = 0;
        dot0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.x & 0x0F0F0F0Fu), true, xe.x, dot0, false);
        dot1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.x >> 4) & 0x0F0F0F0Fu), true, xo.x, dot1, false);
        dot0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.y & 0x0F0F0F0Fu), true, xe.y, dot0, false);
        dot1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.y >> 4) & 0x0F0F0F0Fu), true, xo.y, dot1, false);
        dot0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.z & 0x0F0F0F0Fu), true, xe.z, dot0, false);
        dot1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.z >> 4) & 0x0F0F0F0Fu), true, xo.z, dot1, false);
        dot0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.w & 0x0F0F0F0Fu), true, xe.w, dot0, false);
        dot1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.w >> 4) & 0x0F0F0F0Fu), true, xo.w, dot1, false);

        const float sc = __half2float(sc_row[g]);
        float term = static_cast<float>(dot0 + dot1);
        if (is_grp_leader) {
            const float off = __half2float(off_row[g]);
            term = fmaf(off, static_cast<float>(x_sum[g]), term);
        }
        acc_f = fmaf(term, sc, acc_f);
    }

    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        acc_f += __shfl_down(acc_f, offset, 16);
    }
    if (sub == 0) {
        const float xsc = __half2float(x_scale[0]);
        y[row] = from_f32<OutT>(acc_f * xsc);
    }
}

template <typename OutT>
hipError_t launch_gemv_fq4(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_even,
    const int8_t* x_odd,
    const __half* x_scale,
    const int32_t* x_sum,
    OutT* y,
    int N,
    int K,
    int group_size,
    hipStream_t stream,
    int packed_row_stride_bytes) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (N <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;
    int stride_bytes = 0;
    if (!resolve_packed_row_stride(K, packed_row_stride_bytes, stride_bytes)) {
        return hipErrorInvalidValue;
    }

    const int K_u4 = K / 32;
    const int w_stride_u4 = stride_bytes / 16;
    const int n_groups = K / group_size;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_packed);
    const int4* xe_i4 = reinterpret_cast<const int4*>(x_even);
    const int4* xo_i4 = reinterpret_cast<const int4*>(x_odd);

    #define LAUNCH_GEMV(GS_VAL)                                                                   \
        if (N <= 512) {                                                                           \
            const dim3 grid(static_cast<unsigned>((N + 3) / 4));                                  \
            gemv_fq4_w4a8_kernel<GS_VAL, 64, OutT><<<grid, 64, 0, stream>>>(                      \
                W_u4, W_scale, W_offset, xe_i4, xo_i4, x_scale, x_sum, y, N, K_u4, w_stride_u4, n_groups); \
        } else {                                                                                  \
            const dim3 grid(static_cast<unsigned>((N + 15) / 16));                                \
            gemv_fq4_w4a8_kernel<GS_VAL, 256, OutT><<<grid, 256, 0, stream>>>(                    \
                W_u4, W_scale, W_offset, xe_i4, xo_i4, x_scale, x_sum, y, N, K_u4, w_stride_u4, n_groups); \
        }

    if (group_size == 256) {
        LAUNCH_GEMV(256);
    } else if (group_size == 64) {
        LAUNCH_GEMV(64);
    } else {
        LAUNCH_GEMV(32);
    }
    #undef LAUNCH_GEMV
    return hipGetLastError();
}

// -----------------------------------------------------------------------------
// K4: Skinny M=16 (1 <= M <= 16) fractional_q4 W4A8 WMMA GEMM (+ Split-K)
//
// Shared device body parameterized by SPLIT_K_MODE:
//   - SPLIT_K_MODE == false: computes all kt in [0, num_k), multiplies x_scale,
//     writes OutT y[M, N].
//   - SPLIT_K_MODE == true:  grid.y = split_k; splits strictly on BK=256 (group)
//     boundaries, writes unscaled FP32 partial[split_idx, M, N]. Followed by
//     deterministic splitk_reduce_scale_kernel summing s = 0..split_k-1.
// -----------------------------------------------------------------------------
template <int BN, int GS, bool CHECK_BOUNDS, bool SPLIT_K_MODE, int BUFS, int MIN_BLKS, typename OutT>
__global__ __launch_bounds__(BN * 2, MIN_BLKS) void gemm_fq4_w4a8_m16_kernel(
    const uint8_t* __restrict__ W_packed,   // [N, K/2]
    const __half* __restrict__ W_scale,     // [N, K/GS]
    const __half* __restrict__ W_offset,    // [N, K/GS]
    const int8_t* __restrict__ x_q,         // [M, K]
    const __half* __restrict__ x_scale,     // [M] (unused when SPLIT_K_MODE)
    const int32_t* __restrict__ x_sum,      // [M, K/GS]
    OutT* __restrict__ y,                   // [M, N] or [split_k, M, N] fp32 partial
    int M,
    int N,
    int K,
    int w_row_stride_bytes,
    int n_groups,
    int split_k) {
    constexpr int THREADS = BN * 2;       // 128 (BN=64) or 64 (BN=32)
    constexpr int BK = 256;
    constexpr int K_TILE_BYTES = BK / 2;  // 128 B
    constexpr int A_TOTAL_VEC = 16 * (BK / 16);
    constexpr int B_TOTAL_VEC = BN * (K_TILE_BYTES / 16);
    constexpr int A_ITERS = A_TOTAL_VEC / THREADS;  // 2 (BN=64) or 4 (BN=32)
    constexpr int B_ITERS = B_TOTAL_VEC / THREADS;  // 4 (BN=64) or 4 (BN=32)

    // Zero-padding XOR-swizzled As[BUFS][16][256] + packed Bs_p[BUFS][BN * 128].
    // BUFS=1 for BN=32 drops LDS from 16.5 KiB -> 8.0 KiB (up to 6-8 blocks/CU!).
    __shared__ alignas(16) int8_t As[BUFS][16][BK];
    __shared__ alignas(16) uint8_t Bs_p[BUFS][BN * K_TILE_BYTES];

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int mn = lane & 15;
    const int half = lane >> 4;

    const int out_n = block_n + wave_id * 16 + mn;
    const bool valid_n = !CHECK_BOUNDS || (out_n < N);
    const int num_k = (K + BK - 1) / BK;

    int kt_start = 0;
    int kt_end = num_k;
    OutT* y_out = y;
    if constexpr (SPLIT_K_MODE) {
        const int split_idx = static_cast<int>(blockIdx.y);
        const int tiles_per_split = (num_k + split_k - 1) / split_k;
        kt_start = split_idx * tiles_per_split;
        kt_end = min(kt_start + tiles_per_split, num_k);
        y_out = y + static_cast<size_t>(split_idx) * static_cast<size_t>(M) * static_cast<size_t>(N);
        // Empty split writes deterministic zeros so the reduce kernel never reads poison.
        if (kt_start >= kt_end) {
            if (valid_n) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = i * 2 + half;
                    if (!CHECK_BOUNDS || m < M) {
                        y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(out_n)] =
                            from_f32<OutT>(0.0f);
                    }
                }
            }
            return;
        }
    }

    const int b_r = tid >> 3;
    const int b_col16 = tid & 7;
    const int b_row_step = THREADS >> 3;
    const int a_r = tid >> 4;
    const int a_c16 = tid & 15;
    const int a_c = a_c16 << 4;
    const int a_row_step = THREADS >> 4;
    const int K_half = K / 2;

    uint4 a_buf[A_ITERS];
    uint4 b_buf[B_ITERS];

    auto prefetch_tile = [&](int kt) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int row = a_r + it * a_row_step;
            const int col = kt * BK + a_c;
            if constexpr (CHECK_BOUNDS) {
                a_buf[it] = (row < M && col < K)
                                ? *reinterpret_cast<const uint4*>(&x_q[static_cast<size_t>(row) * static_cast<size_t>(K) + col])
                                : make_uint4(0u, 0u, 0u, 0u);
            } else {
                a_buf[it] = *reinterpret_cast<const uint4*>(&x_q[static_cast<size_t>(row) * static_cast<size_t>(K) + col]);
            }
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int row_l = b_r + it * b_row_step;
            const int row = block_n + row_l;
            const int col_b = kt * K_TILE_BYTES + b_col16 * 16;
            if constexpr (CHECK_BOUNDS) {
                b_buf[it] = (row < N && col_b < K_half)
                                ? ld_u4_nt(reinterpret_cast<const uint4*>(&W_packed[static_cast<size_t>(row) * static_cast<size_t>(w_row_stride_bytes) + col_b]))
                                : make_uint4(0u, 0u, 0u, 0u);
            } else {
                b_buf[it] = ld_u4_nt(reinterpret_cast<const uint4*>(&W_packed[static_cast<size_t>(row) * static_cast<size_t>(w_row_stride_bytes) + col_b]));
            }
        }
    };

    auto commit_tile = [&](int buf) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = a_r + it * a_row_step;
            *reinterpret_cast<uint4*>(&As[buf][r][as_swz_col_bytes<BK>(r, a_c16)]) =
                deinterleave_i8x16(a_buf[it]);
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            store_bs_packed_u4<BK>(Bs_p[buf], b_r + it * b_row_step, b_col16, b_buf[it]);
        }
    };

    float acc_f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const size_t sc_base = static_cast<size_t>(out_n) * static_cast<size_t>(n_groups);

    prefetch_tile(kt_start);
    __half sc_pref = __float2half(0.0f);
    __half off_pref = __float2half(0.0f);
    if constexpr (GS == 256) {
        if (valid_n) {
            sc_pref = W_scale[sc_base + kt_start];
            off_pref = W_offset[sc_base + kt_start];
        }
    }
    commit_tile(0);
    __syncthreads();

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur = (BUFS == 2) ? ((kt - kt_start) & 1) : 0;
        const int nxt = (BUFS == 2) ? (cur ^ 1) : 0;
        const bool has_next = (kt + 1 < kt_end);
        __half sc_cur = sc_pref;
        __half off_cur = off_pref;
        if (has_next) {
            prefetch_tile(kt + 1);
            if constexpr (GS == 256) {
                if (valid_n) {
                    sc_pref = W_scale[sc_base + kt + 1];
                    off_pref = W_offset[sc_base + kt + 1];
                }
            }
        }

        if constexpr (GS == 256) {
            v8i acc_i32 = {0};
            v4i a_cur = *reinterpret_cast<const v4i*>(&As[cur][mn][as_swz_col_bytes<BK>(mn, 0)]);
            uint2 bp_cur = load_bs_packed_u2<BK>(Bs_p[cur], wave_id * 16 + mn, 0);
            #pragma unroll 1
            for (int kk = 0; kk < BK; kk += 16) {
                v4i b_cur = unpack_u2_to_deint_v4i(bp_cur);
                v4i a_nxt = {0};
                uint2 bp_nxt = {0u, 0u};
                if (kk + 16 < BK) {
                    a_nxt = *reinterpret_cast<const v4i*>(&As[cur][mn][as_swz_col_bytes<BK>(mn, (kk + 16) >> 4)]);
                    bp_nxt = load_bs_packed_u2<BK>(Bs_p[cur], wave_id * 16 + mn, kk + 16);
                }
                acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_cur, false, b_cur, acc_i32, false);
                a_cur = a_nxt;
                bp_cur = bp_nxt;
            }
            if (valid_n) {
                const float sc = __half2float(sc_cur);
                const float off = __half2float(off_cur);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = i * 2 + half;
                    const float xs = (!CHECK_BOUNDS || m < M)
                                         ? static_cast<float>(x_sum[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + kt])
                                         : 0.0f;
                    const float tmp = fmaf(off, xs, static_cast<float>(acc_i32[i]));
                    acc_f[i] = fmaf(tmp, sc, acc_f[i]);
                }
            }
        } else {
            constexpr int TILES_PER_GRP = GS / 16;
            #pragma unroll 1
            for (int sub_g = 0; sub_g < BK / GS; ++sub_g) {
                const int g = kt * (BK / GS) + sub_g;
                if constexpr (CHECK_BOUNDS) {
                    if (g >= n_groups) break;
                }
                v8i acc_i32 = {0};
                #pragma unroll 1
                for (int t = 0; t < TILES_PER_GRP; ++t) {
                    const int kk = sub_g * GS + t * 16;
                    const v4i a_frag = *reinterpret_cast<const v4i*>(&As[cur][mn][as_swz_col_bytes<BK>(mn, kk >> 4)]);
                    const uint2 bp = load_bs_packed_u2<BK>(Bs_p[cur], wave_id * 16 + mn, kk);
                    const v4i b_frag = unpack_u2_to_deint_v4i(bp);
                    acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag, false, b_frag, acc_i32, false);
                }
                if (valid_n) {
                    const float sc = __half2float(W_scale[sc_base + g]);
                    const float off = __half2float(W_offset[sc_base + g]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = i * 2 + half;
                        const float xs = (!CHECK_BOUNDS || m < M)
                                             ? static_cast<float>(x_sum[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + g])
                                             : 0.0f;
                        const float tmp = fmaf(off, xs, static_cast<float>(acc_i32[i]));
                        acc_f[i] = fmaf(tmp, sc, acc_f[i]);
                    }
                }
            }
        }

        if (has_next) {
            if constexpr (BUFS == 1) {
                __syncthreads();
            }
            commit_tile(nxt);
            __syncthreads();
        }
    }

    if (valid_n) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = i * 2 + half;
            if (!CHECK_BOUNDS || m < M) {
                if constexpr (SPLIT_K_MODE) {
                    y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(out_n)] =
                        acc_f[i];
                } else {
                    const float xsc = __half2float(x_scale[m]);
                    y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(out_n)] =
                        from_f32<OutT>(acc_f[i] * xsc);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused K4 M<=16 gate_proj + up_proj + SwiGLU (silu(gate)*up in FP32) -> BF16.
// Reads x_q ONCE per BK=256 tile for both W_gate and W_up, halves BF16 output
// writes, streams weights via ld_u4_nt, prefetches W_scale/W_offset, and
// optionally tracks per-row absmax of the BF16-rounded output into row_amax[M].
// -----------------------------------------------------------------------------
template <int BN, bool CHECK_BOUNDS>
__global__ __launch_bounds__(BN * 2, 1) void gemm_fq4_w4a8_m16_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ Wg_packed,
    const __half* __restrict__ Wg_scale,
    const __half* __restrict__ Wg_offset,
    const uint8_t* __restrict__ Wu_packed,
    const __half* __restrict__ Wu_scale,
    const __half* __restrict__ Wu_offset,
    const int8_t* __restrict__ x_q,
    const __half* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    __hip_bfloat16* __restrict__ d_swiglu,
    float* __restrict__ row_amax,  // nullable; must be 0.0f on entry
    int M,
    int N,
    int K,
    int wg_row_stride_bytes,
    int wu_row_stride_bytes,
    int n_groups) {
    constexpr int THREADS = BN * 2;
    constexpr int BK = 256;
    constexpr int K_TILE_BYTES = BK / 2;
    constexpr int A_TOTAL_VEC = 16 * (BK / 16);
    constexpr int B_TOTAL_VEC = BN * (K_TILE_BYTES / 16);
    constexpr int A_ITERS = A_TOTAL_VEC / THREADS;
    constexpr int B_ITERS = B_TOTAL_VEC / THREADS;

    __shared__ alignas(16) int8_t As[2][16][BK];
    __shared__ alignas(16) uint8_t Bs_g[2][BN * K_TILE_BYTES];
    __shared__ alignas(16) uint8_t Bs_u[2][BN * K_TILE_BYTES];

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int mn = lane & 15;
    const int half = lane >> 4;

    const int out_n = block_n + wave_id * 16 + mn;
    const bool valid_n = !CHECK_BOUNDS || (out_n < N);
    const int num_k = K >> 8;

    const int b_r = tid >> 3;
    const int b_col16 = tid & 7;
    const int b_row_step = THREADS >> 3;
    const int a_r = tid >> 4;
    const int a_c16 = tid & 15;
    const int a_c = a_c16 << 4;
    const int a_row_step = THREADS >> 4;

    uint4 a_buf[A_ITERS];
    uint4 bg_buf[B_ITERS];
    uint4 bu_buf[B_ITERS];

    auto prefetch_tile = [&](int kt) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int row = a_r + it * a_row_step;
            const int col = kt * BK + a_c;
            if constexpr (CHECK_BOUNDS) {
                a_buf[it] = (row < M && col < K)
                                ? *reinterpret_cast<const uint4*>(&x_q[static_cast<size_t>(row) * static_cast<size_t>(K) + col])
                                : make_uint4(0u, 0u, 0u, 0u);
            } else {
                a_buf[it] = *reinterpret_cast<const uint4*>(&x_q[static_cast<size_t>(row) * static_cast<size_t>(K) + col]);
            }
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int row = block_n + b_r + it * b_row_step;
            const int col_b = kt * K_TILE_BYTES + b_col16 * 16;
            if constexpr (CHECK_BOUNDS) {
                bg_buf[it] = (row < N)
                                 ? ld_u4_nt(reinterpret_cast<const uint4*>(&Wg_packed[static_cast<size_t>(row) * static_cast<size_t>(wg_row_stride_bytes) + col_b]))
                                 : make_uint4(0u, 0u, 0u, 0u);
                bu_buf[it] = (row < N)
                                 ? ld_u4_nt(reinterpret_cast<const uint4*>(&Wu_packed[static_cast<size_t>(row) * static_cast<size_t>(wu_row_stride_bytes) + col_b]))
                                 : make_uint4(0u, 0u, 0u, 0u);
            } else {
                bg_buf[it] = ld_u4_nt(reinterpret_cast<const uint4*>(&Wg_packed[static_cast<size_t>(row) * static_cast<size_t>(wg_row_stride_bytes) + col_b]));
                bu_buf[it] = ld_u4_nt(reinterpret_cast<const uint4*>(&Wu_packed[static_cast<size_t>(row) * static_cast<size_t>(wu_row_stride_bytes) + col_b]));
            }
        }
    };

    auto commit_tile = [&](int buf) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = a_r + it * a_row_step;
            *reinterpret_cast<uint4*>(&As[buf][r][as_swz_col_bytes<BK>(r, a_c16)]) =
                deinterleave_i8x16(a_buf[it]);
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int rl = b_r + it * b_row_step;
            store_bs_packed_u4<BK>(Bs_g[buf], rl, b_col16, bg_buf[it]);
            store_bs_packed_u4<BK>(Bs_u[buf], rl, b_col16, bu_buf[it]);
        }
    };

    float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const size_t sc_base = static_cast<size_t>(out_n) * static_cast<size_t>(n_groups);

    prefetch_tile(0);
    __half scg_p = __float2half(0.0f), offg_p = __float2half(0.0f);
    __half scu_p = __float2half(0.0f), offu_p = __float2half(0.0f);
    if (valid_n) {
        scg_p = Wg_scale[sc_base];
        offg_p = Wg_offset[sc_base];
        scu_p = Wu_scale[sc_base];
        offu_p = Wu_offset[sc_base];
    }
    commit_tile(0);
    __syncthreads();

    for (int kt = 0; kt < num_k; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k);
        const __half scg_c = scg_p, offg_c = offg_p;
        const __half scu_c = scu_p, offu_c = offu_p;
        if (has_next) {
            prefetch_tile(kt + 1);
            if (valid_n) {
                scg_p = Wg_scale[sc_base + kt + 1];
                offg_p = Wg_offset[sc_base + kt + 1];
                scu_p = Wu_scale[sc_base + kt + 1];
                offu_p = Wu_offset[sc_base + kt + 1];
            }
        }

        v8i gi = {0};
        v8i ui = {0};
        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            const v4i a_f = *reinterpret_cast<const v4i*>(&As[cur][mn][as_swz_col_bytes<BK>(mn, kk >> 4)]);
            const v4i bg = unpack_u2_to_deint_v4i(load_bs_packed_u2<BK>(Bs_g[cur], wave_id * 16 + mn, kk));
            const v4i bu = unpack_u2_to_deint_v4i(load_bs_packed_u2<BK>(Bs_u[cur], wave_id * 16 + mn, kk));
            gi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_f, false, bg, gi, false);
            ui = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_f, false, bu, ui, false);
        }

        if (valid_n) {
            const float scg = __half2float(scg_c), offg = __half2float(offg_c);
            const float scu = __half2float(scu_c), offu = __half2float(offu_c);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = i * 2 + half;
                const float xs = (!CHECK_BOUNDS || m < M)
                                     ? static_cast<float>(x_sum[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + kt])
                                     : 0.0f;
                g_acc[i] = fmaf(fmaf(offg, xs, static_cast<float>(gi[i])), scg, g_acc[i]);
                u_acc[i] = fmaf(fmaf(offu, xs, static_cast<float>(ui[i])), scu, u_acc[i]);
            }
        }

        if (has_next) {
            commit_tile(nxt);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = i * 2 + half;
        float av = 0.0f;
        if (valid_n && (!CHECK_BOUNDS || m < M)) {
            const float xsc = __half2float(x_scale[m]);
            const float gv = g_acc[i] * xsc;
            const float uv = u_acc[i] * xsc;
            const float sv = (gv / (1.0f + expf(-gv))) * uv;
            const __hip_bfloat16 sv_b = __float2bfloat16(sv);
            d_swiglu[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(out_n)] = sv_b;
            av = fabsf(__bfloat162float(sv_b));
        }
        if (row_amax != nullptr) {
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                av = fmaxf(av, __shfl_xor(av, off, 16));
            }
            if (mn == 0 && (!CHECK_BOUNDS || m < M) && av > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(&row_amax[m]), __float_as_uint(av));
            }
        }
    }
}

// Deterministic Split-K reduction: sums s = 0..split_k-1 in fixed order, applies x_scale[m].
template <typename OutT>
__global__ __launch_bounds__(256) void splitk_reduce_scale_kernel(
    const float* __restrict__ partial,  // [split_k, M, N]
    const __half* __restrict__ x_scale, // [M]
    OutT* __restrict__ y,               // [M, N]
    int M,
    int N,
    int split_k) {
    const size_t mn_size = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= mn_size) return;

    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += partial[static_cast<size_t>(s) * mn_size + idx];
    }
    const int m = static_cast<int>(idx / static_cast<size_t>(N));
    const float xsc = __half2float(x_scale[m]);
    y[idx] = from_f32<OutT>(acc * xsc);
}

template <int BN, typename OutT>
hipError_t launch_gemm_m16_bn(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    OutT* y,
    int M,
    int N,
    int K,
    int w_row_stride_bytes,
    int group_size,
    hipStream_t stream) {
    const int n_groups = K / group_size;
    const dim3 grid(static_cast<unsigned>((N + BN - 1) / BN));
    const dim3 block(static_cast<unsigned>(BN * 2));
    const bool aligned = (M == 16) && ((N & (BN - 1)) == 0) && ((K & 255) == 0);

    constexpr int BUFS_VAL = (BN == 32) ? 1 : 2;
    constexpr int MIN_BLKS_VAL = (BN == 32) ? 6 : 2;

    #define LAUNCH_M16(GS_VAL)                                                                    \
        if (aligned) {                                                                            \
            gemm_fq4_w4a8_m16_kernel<BN, GS_VAL, false, false, BUFS_VAL, MIN_BLKS_VAL, OutT><<<grid, block, 0, stream>>>( \
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, n_groups, 1); \
        } else {                                                                                  \
            gemm_fq4_w4a8_m16_kernel<BN, GS_VAL, true, false, BUFS_VAL, MIN_BLKS_VAL, OutT><<<grid, block, 0, stream>>>(  \
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, n_groups, 1); \
        }

    if (group_size == 256) {
        LAUNCH_M16(256);
    } else if (group_size == 64) {
        LAUNCH_M16(64);
    } else {
        LAUNCH_M16(32);
    }
    #undef LAUNCH_M16
    return hipGetLastError();
}

template <typename OutT>
hipError_t launch_gemm_m16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    OutT* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream,
    int packed_row_stride_bytes) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;
    int stride_bytes = 0;
    if (!resolve_packed_row_stride(K, packed_row_stride_bytes, stride_bytes)) {
        return hipErrorInvalidValue;
    }

    // Wire BN=32 (BUFS=1, 6 blocks/CU, NT_B) for tiny N (k/v_proj) and wave-tail
    // shapes (o_proj 6656x4096, down_proj 6656x19968); BN=64 (BUFS=2, NT_B) otherwise.
    if (N <= 512 || (N == 6656 && (K == 4096 || K == 19968))) {
        return launch_gemm_m16_bn<32, OutT>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, group_size, stream);
    }
    return launch_gemm_m16_bn<64, OutT>(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, group_size, stream);
}

template <typename OutT>
hipError_t launch_gemm_m16_splitk(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    OutT* y,
    int M,
    int N,
    int K,
    int group_size,
    int split_k,
    int bn,
    float* splitk_workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    int packed_row_stride_bytes) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;
    if (bn != 32 && bn != 64) return hipErrorInvalidValue;
    if (split_k <= 0) return hipErrorInvalidValue;
    int stride_bytes = 0;
    if (!resolve_packed_row_stride(K, packed_row_stride_bytes, stride_bytes)) {
        return hipErrorInvalidValue;
    }

    if (split_k == 1) {
        if (bn == 32) {
            return launch_gemm_m16_bn<32, OutT>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, group_size, stream);
        }
        return launch_gemm_m16_bn<64, OutT>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, group_size, stream);
    }

    const size_t need = gemm_fq4_w4a8_m16_splitk_workspace_bytes(M, N, split_k);
    if (splitk_workspace == nullptr || workspace_bytes < need ||
        (reinterpret_cast<uintptr_t>(splitk_workspace) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }

    const int n_groups = K / group_size;
    const dim3 block(static_cast<unsigned>(bn * 2));

    #define LAUNCH_M16_SK(BN_VAL, GS_VAL)                                                         \
        do {                                                                                      \
            constexpr int BUFS_VAL = ((BN_VAL) == 32) ? 1 : 2;                                    \
            constexpr int MIN_BLKS_VAL = ((BN_VAL) == 32) ? 6 : 2;                                \
            const dim3 grid(static_cast<unsigned>((N + BN_VAL - 1) / BN_VAL),                     \
                            static_cast<unsigned>(split_k));                                      \
            const bool aligned = (M == 16) && ((N & (BN_VAL - 1)) == 0) && ((K & 255) == 0);      \
            if (aligned) {                                                                        \
                gemm_fq4_w4a8_m16_kernel<BN_VAL, GS_VAL, false, true, BUFS_VAL, MIN_BLKS_VAL, float><<<grid, block, 0, stream>>>( \
                    W_packed, W_scale, W_offset, x_q, x_scale, x_sum, splitk_workspace,           \
                    M, N, K, stride_bytes, n_groups, split_k);                                    \
            } else {                                                                              \
                gemm_fq4_w4a8_m16_kernel<BN_VAL, GS_VAL, true, true, BUFS_VAL, MIN_BLKS_VAL, float><<<grid, block, 0, stream>>>(  \
                    W_packed, W_scale, W_offset, x_q, x_scale, x_sum, splitk_workspace,           \
                    M, N, K, stride_bytes, n_groups, split_k);                                    \
            }                                                                                     \
        } while (0)

    if (bn == 32) {
        if (group_size == 256) { LAUNCH_M16_SK(32, 256); }
        else if (group_size == 64) { LAUNCH_M16_SK(32, 64); }
        else { LAUNCH_M16_SK(32, 32); }
    } else {
        if (group_size == 256) { LAUNCH_M16_SK(64, 256); }
        else if (group_size == 64) { LAUNCH_M16_SK(64, 64); }
        else { LAUNCH_M16_SK(64, 32); }
    }
    #undef LAUNCH_M16_SK

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const size_t mn_size = static_cast<size_t>(M) * static_cast<size_t>(N);
    const dim3 rgrid(static_cast<unsigned>((mn_size + 255) / 256));
    splitk_reduce_scale_kernel<OutT><<<rgrid, 256, 0, stream>>>(
        splitk_workspace, x_scale, y, M, N, split_k);
    return hipGetLastError();
}

// -----------------------------------------------------------------------------
// K5: Prefill Tiled fractional_q4 W4A8 WMMA GEMM
//
// Key gfx1151 optimizations:
//   - Zero-padding XOR swizzle on As[BM][BK]: drops BM64_BN128_BK128_W8 from
//     34 KiB -> EXACT 32.0 KiB (2 blocks/CU = 16 waves/CU if VGPR <= 192!).
//   - MALL/L3-aware block_m-fastest grid order: concurrent blocks share W_packed
//     tiles inside the 32 MiB MALL cache.
//   - Packed uint4 B in LDS with bijective bank-conflict-free ds_write_b128/ds_read_b64
//     swizzle; de-interleaved A so B unpack is pure AND + SHR + AND (zero v_perm).
//   - For TM*TN <= 4: ping-pong a_cur/bp_cur <-> a_nxt/bp_nxt across kk.
//   - For TM*TN >  4: stream bp_cur/bp_nxt across tn (saves ~16 VGPRs vs holding
//     b_frag[TN] simultaneously AND overlaps ds_load_b64 with TM WMMAs!).
//   - Zero scratch spills (private_segment_fixed_size == 0) across ALL kernels.
// -----------------------------------------------------------------------------
template <int BM, int BN, int BK, int WM, int WN, int GS, bool DOUBLE_BUF, bool CHECK_BOUNDS, typename OutT>
__global__ __launch_bounds__(WM * WN * 32) void gemm_fq4_w4a8_prefill_kernel(
    const uint8_t* __restrict__ W_packed,   // [N, K/2]
    const __half* __restrict__ W_scale,     // [N, K/GS]
    const __half* __restrict__ W_offset,    // [N, K/GS]
    const int8_t* __restrict__ x_q,         // [M, K]
    const __half* __restrict__ x_scale,     // [M]
    const int32_t* __restrict__ x_sum,      // [M, K/GS]
    OutT* __restrict__ y,                   // [M, N]
    int M,
    int N,
    int K,
    int w_row_stride_bytes,
    int n_groups) {
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / (WM * 16);
    constexpr int TN = BN / (WN * 16);
    constexpr int K_TILE_BYTES = BK / 2;
    constexpr int LDS_BUFS = DOUBLE_BUF ? 2 : 1;

    constexpr int A_VEC_PER_ROW = BK / 16;
    constexpr int B_VEC_PER_ROW = BK / 32;
    constexpr int A_TOTAL_VEC = BM * A_VEC_PER_ROW;
    constexpr int B_TOTAL_VEC = BN * B_VEC_PER_ROW;
    constexpr int A_ITERS = (A_TOTAL_VEC + THREADS - 1) / THREADS;
    constexpr int B_ITERS = (B_TOTAL_VEC + THREADS - 1) / THREADS;

    // Zero-padding XOR-swizzled As[LDS_BUFS][BM][BK] + packed Bs_p[LDS_BUFS][BN * BK/2].
    __shared__ alignas(16) int8_t As[LDS_BUFS][BM][BK];
    __shared__ alignas(16) uint8_t Bs_p[LDS_BUFS][BN * K_TILE_BYTES];

    // MALL/L3-aware block_m-fastest mapping.
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int block_m = (lin % grid_m) * BM;
    const int block_n = (lin / grid_m) * BN;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int mn = lane & 15;
    const int half = lane >> 4;

    const int wave_m = (wave_id / WN) * (TM * 16);
    const int wave_n = (wave_id % WN) * (TN * 16);

    const int K_half = K / 2;
    const int num_k = (K + BK - 1) / BK;

    uint4 a_buf[A_ITERS];
    uint4 b_buf[B_ITERS];

    auto prefetch_tile = [&](int kt) {
        const int k_base = kt * BK;
        const int kb_base = kt * K_TILE_BYTES;
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            if (idx < A_TOTAL_VEC) {
                const int r = idx / A_VEC_PER_ROW;
                const int c16 = idx % A_VEC_PER_ROW;
                const int gm = block_m + r;
                const int gk = k_base + c16 * 16;
                if constexpr (CHECK_BOUNDS) {
                    a_buf[it] = (gm < M && gk < K)
                                    ? *reinterpret_cast<const uint4*>(&x_q[static_cast<size_t>(gm) * static_cast<size_t>(K) + gk])
                                    : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    a_buf[it] = *reinterpret_cast<const uint4*>(&x_q[static_cast<size_t>(gm) * static_cast<size_t>(K) + gk]);
                }
            }
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            if (idx < B_TOTAL_VEC) {
                const int r = idx / B_VEC_PER_ROW;
                const int c16 = idx % B_VEC_PER_ROW;
                const int gn = block_n + r;
                const int gkb = kb_base + c16 * 16;
                if constexpr (CHECK_BOUNDS) {
                    b_buf[it] = (gn < N && gkb < K_half)
                                    ? *reinterpret_cast<const uint4*>(&W_packed[static_cast<size_t>(gn) * static_cast<size_t>(w_row_stride_bytes) + gkb])
                                    : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    b_buf[it] = *reinterpret_cast<const uint4*>(&W_packed[static_cast<size_t>(gn) * static_cast<size_t>(w_row_stride_bytes) + gkb]);
                }
            }
        }
    };

    auto commit_tile = [&](int buf) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            if (idx < A_TOTAL_VEC) {
                const int r = idx / A_VEC_PER_ROW;
                const int c16 = idx % A_VEC_PER_ROW;
                *reinterpret_cast<uint4*>(&As[buf][r][as_swz_col_bytes<BK>(r, c16)]) =
                    deinterleave_i8x16(a_buf[it]);
            }
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            if (idx < B_TOTAL_VEC) {
                const int r = idx / B_VEC_PER_ROW;
                const int c16 = idx % B_VEC_PER_ROW;
                store_bs_packed_u4<BK>(Bs_p[buf], r, c16, b_buf[it]);
            }
        }
    };

    v8i acc_i32[TM][TN];
    float acc_f[TM][TN][8];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            acc_i32[tm][tn] = v8i{0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_f[tm][tn][i] = 0.0f;
        }
    }

    auto fold_group = [&](int g) {
        if constexpr (CHECK_BOUNDS) {
            if (g >= n_groups) return;
        }
        float sc[TN];
        float off[TN];
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int gn = block_n + wave_n + tn * 16 + mn;
            if (!CHECK_BOUNDS || gn < N) {
                const size_t idx = static_cast<size_t>(gn) * static_cast<size_t>(n_groups) + static_cast<size_t>(g);
                sc[tn] = __half2float(W_scale[idx]);
                off[tn] = __half2float(W_offset[idx]);
            } else {
                sc[tn] = 0.0f;
                off[tn] = 0.0f;
            }
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int m_base = block_m + wave_m + tm * 16 + half;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = m_base + i * 2;
                const float xs = (!CHECK_BOUNDS || gm < M)
                                     ? static_cast<float>(x_sum[static_cast<size_t>(gm) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)])
                                     : 0.0f;
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const float tmp = fmaf(off[tn], xs, static_cast<float>(acc_i32[tm][tn][i]));
                    acc_f[tm][tn][i] = fmaf(tmp, sc[tn], acc_f[tm][tn][i]);
                }
            }
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                acc_i32[tm][tn] = v8i{0};
            }
        }
    };

    auto run_kk_range = [&](int cur, int kk_start, int kk_end) {
        if constexpr (TM * TN <= 4) {
            v4i a_cur[TM];
            uint2 bp_cur[TN];
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int r = wave_m + tm * 16 + mn;
                a_cur[tm] = *reinterpret_cast<const v4i*>(&As[cur][r][as_swz_col_bytes<BK>(r, kk_start >> 4)]);
            }
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                bp_cur[tn] = load_bs_packed_u2<BK>(Bs_p[cur], wave_n + tn * 16 + mn, kk_start);
            }
            #pragma unroll 1
            for (int kk = kk_start; kk < kk_end; kk += 16) {
                v4i b_cur[TN];
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    b_cur[tn] = unpack_u2_to_deint_v4i(bp_cur[tn]);
                }
                v4i a_nxt[TM];
                uint2 bp_nxt[TN];
                if (kk + 16 < kk_end) {
                    const int c16_nxt = (kk + 16) >> 4;
                    #pragma unroll
                    for (int tm = 0; tm < TM; ++tm) {
                        const int r = wave_m + tm * 16 + mn;
                        a_nxt[tm] = *reinterpret_cast<const v4i*>(&As[cur][r][as_swz_col_bytes<BK>(r, c16_nxt)]);
                    }
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        bp_nxt[tn] = load_bs_packed_u2<BK>(Bs_p[cur], wave_n + tn * 16 + mn, kk + 16);
                    }
                }
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        acc_i32[tm][tn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a_cur[tm], false, b_cur[tn], acc_i32[tm][tn], false);
                    }
                }
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) a_cur[tm] = a_nxt[tm];
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) bp_cur[tn] = bp_nxt[tn];
            }
        } else {
            // Stream bp_cur/bp_nxt across tn: saves ~16 VGPRs vs b_frag[TN] AND overlaps
            // ds_load_b64 of tn+1 with TM v_wmma ops of tn (0 scratch spills!).
            #pragma unroll 1
            for (int kk = kk_start; kk < kk_end; kk += 16) {
                const int c16 = kk >> 4;
                v4i a_frag[TM];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const int r = wave_m + tm * 16 + mn;
                    a_frag[tm] = *reinterpret_cast<const v4i*>(&As[cur][r][as_swz_col_bytes<BK>(r, c16)]);
                }
                uint2 bp_cur = load_bs_packed_u2<BK>(Bs_p[cur], wave_n + mn, kk);
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    uint2 bp_nxt = {0u, 0u};
                    if (tn + 1 < TN) {
                        bp_nxt = load_bs_packed_u2<BK>(Bs_p[cur], wave_n + (tn + 1) * 16 + mn, kk);
                    }
                    const v4i b_cur = unpack_u2_to_deint_v4i(bp_cur);
                    #pragma unroll
                    for (int tm = 0; tm < TM; ++tm) {
                        acc_i32[tm][tn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a_frag[tm], false, b_cur, acc_i32[tm][tn], false);
                    }
                    bp_cur = bp_nxt;
                }
            }
        }
    };

    if constexpr (DOUBLE_BUF) {
        prefetch_tile(0);
        commit_tile(0);
        __syncthreads();

        for (int kt = 0; kt < num_k; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (kt + 1 < num_k);
            if (has_next) {
                prefetch_tile(kt + 1);
            }

            if constexpr (GS >= BK) {
                run_kk_range(cur, 0, BK);
                constexpr int TILES_PER_GRP = GS / BK;
                if (((kt + 1) % TILES_PER_GRP == 0) || (CHECK_BOUNDS && !has_next)) {
                    fold_group(kt / TILES_PER_GRP);
                }
            } else {
                #pragma unroll 1
                for (int sg = 0; sg < BK / GS; ++sg) {
                    run_kk_range(cur, sg * GS, (sg + 1) * GS);
                    fold_group(kt * (BK / GS) + sg);
                }
            }

            if (has_next) {
                commit_tile(nxt);
                __syncthreads();
            }
        }
    } else {
        for (int kt = 0; kt < num_k; ++kt) {
            prefetch_tile(kt);
            commit_tile(0);
            __syncthreads();

            if constexpr (GS >= BK) {
                run_kk_range(0, 0, BK);
                constexpr int TILES_PER_GRP = GS / BK;
                if (((kt + 1) % TILES_PER_GRP == 0) || (CHECK_BOUNDS && (kt + 1 == num_k))) {
                    fold_group(kt / TILES_PER_GRP);
                }
            } else {
                #pragma unroll 1
                for (int sg = 0; sg < BK / GS; ++sg) {
                    run_kk_range(0, sg * GS, (sg + 1) * GS);
                    fold_group(kt * (BK / GS) + sg);
                }
            }

            if (kt + 1 < num_k) {
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int m_base = block_m + wave_m + tm * 16 + half;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m_base + i * 2;
            if (!CHECK_BOUNDS || gm < M) {
                const float xsc = __half2float(x_scale[gm]);
                const size_t row_off = static_cast<size_t>(gm) * static_cast<size_t>(N);
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const int gn = block_n + wave_n + tn * 16 + mn;
                    if (!CHECK_BOUNDS || gn < N) {
                        y[row_off + static_cast<size_t>(gn)] = from_f32<OutT>(acc_f[tm][tn][i] * xsc);
                    }
                }
            }
        }
    }
}

template <int BM, int BN, int BK, int WM, int WN, int GS, bool DOUBLE_BUF, typename OutT>
hipError_t launch_prefill_cfg(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    OutT* y,
    int M,
    int N,
    int K,
    int w_row_stride_bytes,
    hipStream_t stream) {
    const int n_groups = K / GS;
    const dim3 grid(static_cast<unsigned>((N + BN - 1) / BN),
                    static_cast<unsigned>((M + BM - 1) / BM));
    const dim3 block(WM * WN * 32);
    const bool aligned = ((M % BM) == 0) && ((N % BN) == 0) && ((K % BK) == 0) && ((K % GS) == 0);
    if (aligned) {
        gemm_fq4_w4a8_prefill_kernel<BM, BN, BK, WM, WN, GS, DOUBLE_BUF, false, OutT><<<grid, block, 0, stream>>>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, n_groups);
    } else {
        gemm_fq4_w4a8_prefill_kernel<BM, BN, BK, WM, WN, GS, DOUBLE_BUF, true, OutT><<<grid, block, 0, stream>>>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, n_groups);
    }
    return hipGetLastError();
}

// Auto-dispatch: use BM=64 when M <= 64 (avoids >=50% zero-row waste!), BM=128 otherwise.
template <int GS, typename OutT>
hipError_t dispatch_prefill_auto(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    OutT* y,
    int M,
    int N,
    int K,
    int w_row_stride_bytes,
    hipStream_t stream) {
    if (M <= 64) {
        return launch_prefill_cfg<64, 256, 128, 2, 4, GS, true, OutT>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
    }
    return launch_prefill_cfg<128, 128, 128, 4, 2, GS, true, OutT>(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
}

// Full tuning config switch restricted to bf16 (avoids ~54 unused f32 instantiations).
template <int GS>
hipError_t dispatch_prefill_bf16_cfg(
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
    int w_row_stride_bytes,
    PrefillTileConfig cfg,
    hipStream_t stream) {
    switch (cfg) {
        case PrefillTileConfig::Auto:
            return dispatch_prefill_auto<GS, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM64_BN128_BK64_W8:
            return launch_prefill_cfg<64, 128, 64, 2, 4, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN128_BK64_W16:
            return launch_prefill_cfg<128, 128, 64, 4, 4, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN128_BK128_W16:
            return launch_prefill_cfg<128, 128, 128, 4, 4, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN64_BK64_W8:
            return launch_prefill_cfg<128, 64, 64, 4, 2, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN128_BK64_W8_4x2:
            return launch_prefill_cfg<128, 128, 64, 4, 2, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM64_BN128_BK128_W8:
            return launch_prefill_cfg<64, 128, 128, 2, 4, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN128_BK128_W8_4x2:
            return launch_prefill_cfg<128, 128, 128, 4, 2, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN256_BK64_W16_4x4:
            return launch_prefill_cfg<128, 256, 64, 4, 4, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM64_BN256_BK128_W8_2x4:
            return launch_prefill_cfg<64, 256, 128, 2, 4, GS, true, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
        case PrefillTileConfig::BM128_BN128_BK256_W16_SGL:
            return launch_prefill_cfg<128, 128, 256, 4, 4, GS, false, __hip_bfloat16>(
                W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, w_row_stride_bytes, stream);
    }
    return hipErrorInvalidValue;
}

}  // namespace

// -----------------------------------------------------------------------------
// Public API entry points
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
    hipStream_t stream,
    bool plus_one) {
    return launch_rmsnorm_quant<__hip_bfloat16>(
        x, weight, x_q, x_even, x_odd, x_scale, x_sum, M, K, group_size, eps, stream, plus_one);
}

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
    hipStream_t stream,
    bool plus_one) {
    return launch_rmsnorm_quant<float>(
        x, weight, x_q, x_even, x_odd, x_scale, x_sum, M, K, group_size, eps, stream, plus_one);
}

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
    bool post_plus_one,
    bool pre_plus_one,
    hipStream_t stream) {
    if (!proj || !residual || !w_post || !hidden_out || !x_scale || !x_sum) {
        return hipErrorInvalidValue;
    }
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || H <= 0 || (H % group_size) != 0) return hipErrorInvalidValue;

    const dim3 grid(static_cast<unsigned>(M));
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(proj) |
                                 reinterpret_cast<uintptr_t>(residual) |
                                 reinterpret_cast<uintptr_t>(w_post) |
                                 reinterpret_cast<uintptr_t>(w_pre) |
                                 reinterpret_cast<uintptr_t>(hidden_out);
    if (H == 6656 && group_size == 256 && w_pre != nullptr && (align_mask & 3u) == 0u) {
        post_norm_res_rmsnorm_quant_k6656_gs256_kernel<<<grid, 256, 0, stream>>>(
            proj, residual, w_post, w_pre, hidden_out, x_q, x_even, x_odd, x_scale, x_sum,
            post_eps, pre_eps, post_plus_one, pre_plus_one);
        return hipGetLastError();
    }

    const dim3 block(256);
    const bool use_smem = (H <= 8192);
    const size_t dyn_smem = use_smem ? static_cast<size_t>(H) * sizeof(float) : 0u;

    #define LAUNCH_FUSED_A4K1(GS_VAL)                                                             \
        if (use_smem) {                                                                           \
            post_norm_res_rmsnorm_quant_kernel<GS_VAL, true><<<grid, block, dyn_smem, stream>>>(  \
                proj, residual, w_post, w_pre, hidden_out, x_q, x_even, x_odd, x_scale, x_sum,    \
                H, post_eps, pre_eps, post_plus_one, pre_plus_one);                               \
        } else {                                                                                  \
            post_norm_res_rmsnorm_quant_kernel<GS_VAL, false><<<grid, block, 0, stream>>>(        \
                proj, residual, w_post, w_pre, hidden_out, x_q, x_even, x_odd, x_scale, x_sum,    \
                H, post_eps, pre_eps, post_plus_one, pre_plus_one);                               \
        }

    if (group_size == 256) {
        LAUNCH_FUSED_A4K1(256);
    } else if (group_size == 64) {
        LAUNCH_FUSED_A4K1(64);
    } else {
        LAUNCH_FUSED_A4K1(32);
    }
    #undef LAUNCH_FUSED_A4K1
    return hipGetLastError();
}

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
    hipStream_t stream) {
    if (!x || !row_amax || !x_scale || !x_sum) return hipErrorInvalidValue;
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;

    const dim3 grid(static_cast<unsigned>(M));
    if (group_size == 256) {
        quant_i8_from_bf16_amax_kernel<256><<<grid, 512, 0, stream>>>(
            x, row_amax, x_q, x_even, x_odd, x_scale, x_sum, K);
    } else if (group_size == 64) {
        quant_i8_from_bf16_amax_kernel<64><<<grid, 512, 0, stream>>>(
            x, row_amax, x_q, x_even, x_odd, x_scale, x_sum, K);
    } else {
        quant_i8_from_bf16_amax_kernel<32><<<grid, 512, 0, stream>>>(
            x, row_amax, x_q, x_even, x_odd, x_scale, x_sum, K);
    }
    return hipGetLastError();
}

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
    hipStream_t stream,
    int wg_row_stride_bytes,
    int wu_row_stride_bytes) {
    if (!Wg_packed || !Wg_scale || !Wg_offset ||
        !Wu_packed || !Wu_scale || !Wu_offset ||
        !x_q || !x_scale || !x_sum || !d_swiglu) {
        return hipErrorInvalidValue;
    }
    if (group_size != 256) return hipErrorInvalidValue;
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K % 256) != 0) return hipErrorInvalidValue;
    int wg_stride = 0, wu_stride = 0;
    if (!resolve_packed_row_stride(K, wg_row_stride_bytes, wg_stride) ||
        !resolve_packed_row_stride(K, wu_row_stride_bytes, wu_stride)) {
        return hipErrorInvalidValue;
    }

    const int n_groups = K / 256;
    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
    const dim3 block(128);
    const bool aligned = (M == 16) && ((N & 63) == 0) && ((K & 255) == 0);
    if (aligned) {
        gemm_fq4_w4a8_m16_gate_up_swiglu_kernel<64, false><<<grid, block, 0, stream>>>(
            Wg_packed, Wg_scale, Wg_offset, Wu_packed, Wu_scale, Wu_offset,
            x_q, x_scale, x_sum, d_swiglu, row_amax, M, N, K, wg_stride, wu_stride, n_groups);
    } else {
        gemm_fq4_w4a8_m16_gate_up_swiglu_kernel<64, true><<<grid, block, 0, stream>>>(
            Wg_packed, Wg_scale, Wg_offset, Wu_packed, Wu_scale, Wu_offset,
            x_q, x_scale, x_sum, d_swiglu, row_amax, M, N, K, wg_stride, wu_stride, n_groups);
    }
    return hipGetLastError();
}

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
    hipStream_t stream) {
    return launch_swiglu_quant<__hip_bfloat16>(
        gate, up, x_q, x_even, x_odd, x_scale, x_sum, M, K, group_size, stream);
}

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
    hipStream_t stream) {
    return launch_swiglu_quant<float>(
        gate, up, x_q, x_even, x_odd, x_scale, x_sum, M, K, group_size, stream);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return launch_gemv_fq4<__hip_bfloat16>(
        W_packed, W_scale, W_offset, x_even, x_odd, x_scale, x_sum, y, N, K, group_size,
        stream, packed_row_stride_bytes);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return launch_gemv_fq4<float>(
        W_packed, W_scale, W_offset, x_even, x_odd, x_scale, x_sum, y, N, K, group_size,
        stream, packed_row_stride_bytes);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return launch_gemm_m16<__hip_bfloat16>(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, group_size,
        stream, packed_row_stride_bytes);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return launch_gemm_m16<float>(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, group_size,
        stream, packed_row_stride_bytes);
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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return launch_gemm_m16_splitk<__hip_bfloat16>(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, group_size,
        split_k, bn, splitk_workspace, workspace_bytes, stream, packed_row_stride_bytes);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return launch_gemm_m16_splitk<float>(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, group_size,
        split_k, bn, splitk_workspace, workspace_bytes, stream, packed_row_stride_bytes);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    return gemm_fq4_w4a8_prefill_bf16_cfg(
        W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, group_size,
        PrefillTileConfig::Auto, stream, packed_row_stride_bytes);
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;
    int stride_bytes = 0;
    if (!resolve_packed_row_stride(K, packed_row_stride_bytes, stride_bytes)) {
        return hipErrorInvalidValue;
    }
    if (group_size == 256) {
        return dispatch_prefill_auto<256, float>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, stream);
    } else if (group_size == 64) {
        return dispatch_prefill_auto<64, float>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, stream);
    } else if (group_size == 32) {
        return dispatch_prefill_auto<32, float>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, stream);
    }
    return hipErrorInvalidValue;
}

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
    hipStream_t stream,
    int packed_row_stride_bytes) {
    if (group_size != 256 && group_size != 64 && group_size != 32) return hipErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (K % group_size) != 0) return hipErrorInvalidValue;
    int stride_bytes = 0;
    if (!resolve_packed_row_stride(K, packed_row_stride_bytes, stride_bytes)) {
        return hipErrorInvalidValue;
    }
    if (group_size == 256) {
        return dispatch_prefill_bf16_cfg<256>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, cfg, stream);
    } else if (group_size == 64) {
        return dispatch_prefill_bf16_cfg<64>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, cfg, stream);
    } else if (group_size == 32) {
        return dispatch_prefill_bf16_cfg<32>(
            W_packed, W_scale, W_offset, x_q, x_scale, x_sum, y, M, N, K, stride_bytes, cfg, stream);
    }
    return hipErrorInvalidValue;
}

}  // namespace glimmer385::gpu
