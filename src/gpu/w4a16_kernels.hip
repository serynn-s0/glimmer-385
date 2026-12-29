#include "glimmer385/w4a16_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace glimmer385::gpu {
namespace {

using w16_bf16x16 = short __attribute__((ext_vector_type(16)));
using w16_u32x8   = uint32_t __attribute__((ext_vector_type(8)));
using w16_f32x8   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float w16_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// Fast 11-op-per-dword unpack of 16 uint4 nibbles (8 B, low_nibble_even_col) directly into
// exact BF16 (128.0f + q) matching deinterleave_bf16x8() column order:
//   [0,4,1,5,2,6,3,7, 8,12,9,13,10,14,11,15]
// Verified 0.2% overhead vs no-unpack on gfx1151!
__device__ __forceinline__ w16_bf16x16 unpack_u2_deint_bf16_p128(uint32_t w0, uint32_t w1) {
    constexpr uint32_t M = 0x000F000Fu;
    constexpr uint32_t B = 0x43004300u;
    w16_u32x8 p;
    p[0] = (w0 & M) | B;
    p[1] = ((w0 >> 4) & M) | B;
    p[2] = ((w0 >> 8) & M) | B;
    p[3] = ((w0 >> 12) & M) | B;
    p[4] = (w1 & M) | B;
    p[5] = ((w1 >> 4) & M) | B;
    p[6] = ((w1 >> 8) & M) | B;
    p[7] = ((w1 >> 12) & M) | B;
    return reinterpret_cast<w16_bf16x16>(p);
}

// Permutes 8 packed BF16 values [x0,x1,x2,x3,x4,x5,x6,x7] -> [x0,x4,x1,x5,x2,x6,x3,x7]
__device__ __forceinline__ uint4 deinterleave_bf16x8(uint4 v) {
    return make_uint4(
        (v.x & 0xFFFFu) | (v.z << 16),
        (v.x >> 16)     | (v.z & 0xFFFF0000u),
        (v.y & 0xFFFFu) | (v.w << 16),
        (v.y >> 16)     | (v.w & 0xFFFF0000u));
}

__device__ __forceinline__ float sum_bf16_u4_one(uint4 a) {
    return (__uint_as_float(a.x << 16) + __uint_as_float(a.x & 0xFFFF0000u)) +
           (__uint_as_float(a.y << 16) + __uint_as_float(a.y & 0xFFFF0000u)) +
           (__uint_as_float(a.z << 16) + __uint_as_float(a.z & 0xFFFF0000u)) +
           (__uint_as_float(a.w << 16) + __uint_as_float(a.w & 0xFFFF0000u));
}

__device__ __forceinline__ float sum_bf16_u4(uint4 a0, uint4 a1) {
    return sum_bf16_u4_one(a0) + sum_bf16_u4_one(a1);
}

template <typename OutT>
__device__ __forceinline__ void store_out(OutT* p, float v) {
    if constexpr (std::is_same_v<OutT, __hip_bfloat16>) {
        *p = __float2bfloat16(v);
    } else {
        *p = v;
    }
}

// -----------------------------------------------------------------------------
// 1. Vectorized M=1 W4A16 BF16 GEMV (Wave32, 4 warps/block = 4 rows/block).
// -----------------------------------------------------------------------------
template <typename OutT, int GROUP_SIZE>
__global__ __launch_bounds__(128, 4) void gemv_fq4_w4a16_kernel(
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const __hip_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    int N,
    int K,
    int packed_row_stride_bytes) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n_groups = K / GROUP_SIZE;
    const uint8_t* w_row = W_packed + static_cast<int64_t>(row) * packed_row_stride_bytes;
    const __half* s_row = W_scale + static_cast<int64_t>(row) * n_groups;
    const __half* o_row = W_offset + static_cast<int64_t>(row) * n_groups;
    const bool vec_ok = (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);

    float acc = 0.0f;
    for (int k_base = lane * 32; k_base < K; k_base += 32 * 32) {
        const int g = k_base / GROUP_SIZE;
        const float sc = __half2float(s_row[g]);
        const float off = __half2float(o_row[g]);

        float sum_xq = 0.0f;
        float sum_x = 0.0f;
        if (vec_ok) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w_row + (k_base >> 1));
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + k_base + wi * 8);
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t w = words[wi];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x0 = __uint_as_float(xw[i] << 16);
                    const float x1 = __uint_as_float(xw[i] & 0xFFFF0000u);
                    sum_xq = fmaf(x0, static_cast<float>((w >> (8 * i)) & 0xFu), sum_xq);
                    sum_xq = fmaf(x1, static_cast<float>((w >> (8 * i + 4)) & 0xFu), sum_xq);
                    sum_x += x0 + x1;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t b = w_row[(k_base >> 1) + j];
                const float x0 = __bfloat162float(x[k_base + 2 * j]);
                const float x1 = __bfloat162float(x[k_base + 2 * j + 1]);
                sum_xq = fmaf(x0, static_cast<float>(b & 0xFu), sum_xq);
                sum_xq = fmaf(x1, static_cast<float>(b >> 4), sum_xq);
                sum_x += x0 + x1;
            }
        }
        acc = fmaf(sc, fmaf(off, sum_x, sum_xq), acc);
    }

    acc = w16_warp_sum(acc);
    if (lane == 0) {
        store_out(&y[row], acc);
    }
}

// -----------------------------------------------------------------------------
// 2a. Fast Direct-Global-uint4 Double-Buffered Skinny-GEMM (M <= 16, GS=256, K%256==0).
//     Eliminates the 20.5 KB 2-way bank-conflicted Bs_p LDS entirely!
//     - Zero-pad XOR-swizzled As[2][16 * 512] (16 KB) + s_xsum[2][16] (128 B) = 16.5 KB LDS.
//     - Direct global uint4 (16 B = 32 nibbles = 2 WMMA k-steps) with full 1-group overlap.
//     - Optional non-temporal W loads (NT_LOAD=true) keep X hot in L2 for >64 MB weights.
//     - 1 tile = 1 gs=256 group (eliminates xs_prev[8]).
// -----------------------------------------------------------------------------
__device__ __forceinline__ int w16_as_swz_256(int r, int col16) {
    return (col16 ^ (r & 7)) * 16;
}

__device__ __forceinline__ uint4 w16_load_nt_u4(const void* p) {
    using w16_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    w16_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w16_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <typename OutT, int NW_N, bool NT_LOAD, bool WRITE_PARTIAL, int MIN_BLK, bool APPLY_EPILOGUE = false>
__global__ __launch_bounds__(NW_N * 32, MIN_BLK) void gemm_fq4_w4a16_m16_u4_k256_kernel(
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const __hip_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    float* __restrict__ partial_out,
    int M,
    int N,
    int K,
    int packed_row_stride_bytes,
    int g256_per_split,
    float out_mul = 1.0f,
    float softcap = 0.0f) {
    constexpr int BN = NW_N * 16;
    constexpr int THREADS = NW_N * 32;
    constexpr int BK = 256;
    constexpr int A_ROW_STEP = THREADS >> 5;
    constexpr int A_ITERS = (16 + A_ROW_STEP - 1) / A_ROW_STEP;

    __shared__ alignas(16) uint8_t As[2][16 * 512];
    __shared__ float s_xsum[2][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int out_n = blockIdx.x * BN + warp * 16 + lm;
    const bool n_valid = (out_n < N);
    const int split_id = blockIdx.y;

    const int num_g = K / BK;
    const int g_start = split_id * g256_per_split;
    const int g_end = min(num_g, g_start + g256_per_split);
    if (g_start >= g_end) {
        if constexpr (WRITE_PARTIAL) {
            if (n_valid) {
                float* pbase = partial_out + static_cast<int64_t>(split_id) * M * N;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = lg + 2 * i;
                    if (m < M) pbase[static_cast<int64_t>(m) * N + out_n] = 0.0f;
                }
            }
        }
        return;
    }

    const uint8_t* w_row = n_valid ? (W_packed + static_cast<int64_t>(out_n) * packed_row_stride_bytes) : nullptr;
    const __half* s_row = n_valid ? (W_scale + static_cast<int64_t>(out_n) * num_g) : nullptr;
    const __half* o_row = n_valid ? (W_offset + static_cast<int64_t>(out_n) * num_g) : nullptr;

    const int a_r0 = tid >> 5;
    const int a_c16 = tid & 31;

    uint4 a_buf[A_ITERS];
    auto load_a = [&](int g) __attribute__((always_inline)) {
        const int k0 = g * BK;
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = a_r0 + it * A_ROW_STEP;
            if (r < 16) {
                a_buf[it] = (r < M)
                                ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * K + k0 + a_c16 * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto commit_a = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = a_r0 + it * A_ROW_STEP;
            if (r < 16) {
                *reinterpret_cast<uint4*>(&As[buf][r * 512 + w16_as_swz_256(r, a_c16)]) =
                    deinterleave_bf16x8(a_buf[it]);
                float s = sum_bf16_u4_one(a_buf[it]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
                if (lane == 0) s_xsum[buf][r] = s;
            }
        }
    };
    auto load_w8 = [&](int g, uint4 w[8]) __attribute__((always_inline)) {
        const uint8_t* wp = w_row + g * 128;
        if (n_valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = NT_LOAD ? w16_load_nt_u4(wp + i * 16)
                               : *reinterpret_cast<const uint4*>(wp + i * 16);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    w16_f32x8 acc{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 w_cur[8];

    load_a(g_start);
    commit_a(0);
    load_w8(g_start, w_cur);
    __syncthreads();

    for (int g = g_start; g < g_end; ++g) {
        const int cur = (g - g_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (g + 1 < g_end);
        if (has_next) load_a(g + 1);

        uint4 w_nxt[8];
        if (has_next) load_w8(g + 1, w_nxt);

        w16_f32x8 g_acc{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c0 = i * 4;
            const uint4 a0 = *reinterpret_cast<const uint4*>(&As[cur][lm * 512 + w16_as_swz_256(lm, c0)]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&As[cur][lm * 512 + w16_as_swz_256(lm, c0 + 1)]);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                reinterpret_cast<w16_bf16x16>(w16_u32x8{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}),
                unpack_u2_deint_bf16_p128(w_cur[i].x, w_cur[i].y), g_acc);

            const uint4 a2 = *reinterpret_cast<const uint4*>(&As[cur][lm * 512 + w16_as_swz_256(lm, c0 + 2)]);
            const uint4 a3 = *reinterpret_cast<const uint4*>(&As[cur][lm * 512 + w16_as_swz_256(lm, c0 + 3)]);
            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                reinterpret_cast<w16_bf16x16>(w16_u32x8{a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w}),
                unpack_u2_deint_bf16_p128(w_cur[i].z, w_cur[i].w), g_acc);
        }

        if (n_valid) {
            const float sc = __half2float(s_row[g]);
            const float ob = __half2float(o_row[g]) - 128.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(sc, fmaf(ob, s_xsum[cur][lg + 2 * i], g_acc[i]), acc[i]);
            }
        }
        if (has_next) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) w_cur[i] = w_nxt[i];
            commit_a(nxt);
            __syncthreads();
        }
    }

    if (n_valid) {
        if constexpr (WRITE_PARTIAL) {
            float* pbase = partial_out + static_cast<int64_t>(split_id) * M * N;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = lg + 2 * i;
                if (m < M) pbase[static_cast<int64_t>(m) * N + out_n] = acc[i];
            }
        } else {
            const float inv_cap = (APPLY_EPILOGUE && softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = lg + 2 * i;
                if (m < M) {
                    float v = acc[i];
                    if constexpr (APPLY_EPILOGUE && std::is_same_v<OutT, float>) {
                        v *= out_mul;
                        if (softcap > 0.0f) v = tanhf(v * inv_cap) * softcap;
                    }
                    store_out(&y[static_cast<int64_t>(m) * N + out_n], v);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2b. Double-Buffered Skinny-GEMM Fallback (M <= 16, GS in {32, 64} or K % 256 != 0).
// -----------------------------------------------------------------------------
template <typename OutT, int GROUP_SIZE, int NW_N, bool WRITE_PARTIAL>
__global__ __launch_bounds__(NW_N * 32, 2) void gemm_fq4_w4a16_m16_wmma_kernel(
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const __hip_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    float* __restrict__ partial_out,
    int M,
    int N,
    int K,
    int packed_row_stride_bytes,
    int g256_per_split) {
    constexpr int BN = NW_N * 16;                // 128, 64, or 32
    constexpr int THREADS = NW_N * 32;           // 256, 128, or 64
    constexpr int BK = 128;
    constexpr int K_TILE_BYTES = BK / 2;         // 64 B
    constexpr int A_STRIDE = BK + 8;             // 136 shorts = 272 B (zero bank conflicts)
    constexpr int B_STRIDE = K_TILE_BYTES + 16;  // 80 B (zero bank conflicts)
    constexpr int A_ITERS = (16 * (BK / 8)) / THREADS;         // 1 (NW=8), 2 (NW=4), 4 (NW=2)
    constexpr int B_ITERS = (BN * (K_TILE_BYTES / 16)) / THREADS;  // 2 for ALL NW_N!

    __shared__ alignas(16) short As[2][16][A_STRIDE];
    __shared__ alignas(16) uint8_t Bs_p[2][BN][B_STRIDE];
    __shared__ float s_xsum[2][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int n_tile_base = blockIdx.x * BN;
    const int split_id = blockIdx.y;
    const int out_n = n_tile_base + warp * 16 + lm;
    const bool n_valid = (out_n < N);

    const int num_kt = (K + BK - 1) / BK;
    const int kt_start = split_id * g256_per_split * 2;
    const int kt_end = min(num_kt, kt_start + g256_per_split * 2);
    if (kt_start >= kt_end) {
        if constexpr (WRITE_PARTIAL) {
            if (n_valid) {
                float* pbase = partial_out + static_cast<int64_t>(split_id) * M * N;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = lg + 2 * i;
                    if (m < M) pbase[static_cast<int64_t>(m) * N + out_n] = 0.0f;
                }
            }
        }
        return;
    }

    const int n_groups = K / GROUP_SIZE;
    const int K_half = K >> 1;
    const int a_r = tid >> 4;              // 16 lanes = 1 full row of BK=128 BF16
    const int a_c = (tid & 15) << 3;
    constexpr int A_ROW_STEP = THREADS >> 4;
    const int b_r = tid >> 2;              // 4 lanes = 1 full row of 64 B packed W
    const int b_c = (tid & 3) << 4;
    constexpr int B_ROW_STEP = THREADS >> 2;

    uint4 a_buf0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_buf1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_buf2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_buf3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_buf0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_buf1 = make_uint4(0u, 0u, 0u, 0u);
    static_assert(B_ITERS == 2, "B_ITERS must be 2");

    auto load_a = [&](int kt, int it) -> uint4 {
        const int r = a_r + it * A_ROW_STEP;
        const int c = kt * BK + a_c;
        return (r < M && c + 7 < K)
                   ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * K + c)
                   : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_b = [&](int kt, int it) -> uint4 {
        const int row = n_tile_base + b_r + it * B_ROW_STEP;
        const int cb = kt * K_TILE_BYTES + b_c;
        return (row < N && cb + 15 < K_half)
                   ? *reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row) * packed_row_stride_bytes + cb)
                   : make_uint4(0u, 0u, 0u, 0u);
    };

    auto half_warp_sum_store = [&](int buf, int r, uint4 v) __attribute__((always_inline)) {
        float s = sum_bf16_u4_one(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) s += __shfl_xor(s, off, 16);
        if ((tid & 15) == 0) s_xsum[buf][r] = s;
    };

    auto prefetch_tile = [&](int kt) __attribute__((always_inline)) {
        a_buf0 = load_a(kt, 0);
        if constexpr (A_ITERS >= 2) a_buf1 = load_a(kt, 1);
        if constexpr (A_ITERS >= 4) {
            a_buf2 = load_a(kt, 2);
            a_buf3 = load_a(kt, 3);
        }
        b_buf0 = load_b(kt, 0);
        b_buf1 = load_b(kt, 1);
    };

    auto commit_tile = [&](int buf) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(&As[buf][a_r + 0 * A_ROW_STEP][a_c]) = deinterleave_bf16x8(a_buf0);
        if constexpr (GROUP_SIZE == 256) half_warp_sum_store(buf, a_r + 0 * A_ROW_STEP, a_buf0);
        if constexpr (A_ITERS >= 2) {
            *reinterpret_cast<uint4*>(&As[buf][a_r + 1 * A_ROW_STEP][a_c]) = deinterleave_bf16x8(a_buf1);
            if constexpr (GROUP_SIZE == 256) half_warp_sum_store(buf, a_r + 1 * A_ROW_STEP, a_buf1);
        }
        if constexpr (A_ITERS >= 4) {
            *reinterpret_cast<uint4*>(&As[buf][a_r + 2 * A_ROW_STEP][a_c]) = deinterleave_bf16x8(a_buf2);
            if constexpr (GROUP_SIZE == 256) half_warp_sum_store(buf, a_r + 2 * A_ROW_STEP, a_buf2);
            *reinterpret_cast<uint4*>(&As[buf][a_r + 3 * A_ROW_STEP][a_c]) = deinterleave_bf16x8(a_buf3);
            if constexpr (GROUP_SIZE == 256) half_warp_sum_store(buf, a_r + 3 * A_ROW_STEP, a_buf3);
        }
        *reinterpret_cast<uint4*>(&Bs_p[buf][b_r + 0 * B_ROW_STEP][b_c]) = b_buf0;
        *reinterpret_cast<uint4*>(&Bs_p[buf][b_r + 1 * B_ROW_STEP][b_c]) = b_buf1;
    };

    const __half* s_row = n_valid ? (W_scale + static_cast<int64_t>(out_n) * n_groups) : nullptr;
    const __half* o_row = n_valid ? (W_offset + static_cast<int64_t>(out_n) * n_groups) : nullptr;
    w16_f32x8 acc{0, 0, 0, 0, 0, 0, 0, 0};
    w16_f32x8 grp_acc{0, 0, 0, 0, 0, 0, 0, 0};
    float xs_prev[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    prefetch_tile(kt_start);
    commit_tile(0);
    __syncthreads();

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur = (kt - kt_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < kt_end);
        if (has_next) prefetch_tile(kt + 1);

        const int k0 = kt * BK;
        const int b_row_l = warp * 16 + lm;

        if constexpr (GROUP_SIZE == 256) {
            // Read ONLY s_xsum[cur] (never s_xsum[nxt]) so commit_tile(nxt) is 100% race-free!
            float xs_cur[8];
            if (n_valid) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) xs_cur[i] = s_xsum[cur][lg + 2 * i];
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(&As[cur][lm][kk]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&As[cur][lm][kk + 8]);
                const w16_bf16x16 a = reinterpret_cast<w16_bf16x16>(
                    w16_u32x8{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w});
                const uint2 bp = *reinterpret_cast<const uint2*>(&Bs_p[cur][b_row_l][kk >> 1]);
                const w16_bf16x16 b = unpack_u2_deint_bf16_p128(bp.x, bp.y);
                grp_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, grp_acc);
            }
            if ((kt & 1) == 1 || (k0 + BK >= K)) {
                if (n_valid) {
                    const int g = k0 / 256;
                    const float sc = __half2float(s_row[g]);
                    const float off_b = __half2float(o_row[g]) - 128.0f;
                    const bool two_tiles = ((kt & 1) == 1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float xs = two_tiles ? (xs_prev[i] + xs_cur[i]) : xs_cur[i];
                        acc[i] = fmaf(sc, fmaf(off_b, xs, grp_acc[i]), acc[i]);
                    }
                }
                grp_acc = w16_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            } else if (n_valid) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) xs_prev[i] = xs_cur[i];
            }
        } else {
            constexpr int SUB_GROUPS = BK / GROUP_SIZE;
            constexpr int STEPS_PER_G = GROUP_SIZE / 16;
            #pragma unroll 1
            for (int sg = 0; sg < SUB_GROUPS; ++sg) {
                const int g = (k0 + sg * GROUP_SIZE) / GROUP_SIZE;
                if (k0 + sg * GROUP_SIZE >= K) break;
                w16_f32x8 s_acc{0, 0, 0, 0, 0, 0, 0, 0};
                float s_xsum_reg = 0.0f;
                #pragma unroll 1
                for (int st = 0; st < STEPS_PER_G; ++st) {
                    const int kk = sg * GROUP_SIZE + st * 16;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(&As[cur][lm][kk]);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(&As[cur][lm][kk + 8]);
                    const w16_bf16x16 a = reinterpret_cast<w16_bf16x16>(
                        w16_u32x8{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w});
                    const uint2 bp = *reinterpret_cast<const uint2*>(&Bs_p[cur][b_row_l][kk >> 1]);
                    const w16_bf16x16 b = unpack_u2_deint_bf16_p128(bp.x, bp.y);
                    s_xsum_reg += sum_bf16_u4(a0, a1);
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
                }
                // Hoist __shfl outside n_valid so all 32 lanes participate uniformly.
                float xs_buf[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xs_buf[i] = __shfl(s_xsum_reg, lg + 2 * i, 32);
                }
                if (n_valid) {
                    const float sc = __half2float(s_row[g]);
                    const float off_b = __half2float(o_row[g]) - 128.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = fmaf(sc, fmaf(off_b, xs_buf[i], s_acc[i]), acc[i]);
                    }
                }
            }
        }

        if (has_next) {
            commit_tile(nxt);
            __syncthreads();
        }
    }

    if (n_valid) {
        if constexpr (WRITE_PARTIAL) {
            float* pbase = partial_out + static_cast<int64_t>(split_id) * M * N;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = lg + 2 * i;
                if (m < M) pbase[static_cast<int64_t>(m) * N + out_n] = acc[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = lg + 2 * i;
                if (m < M) store_out(&y[static_cast<int64_t>(m) * N + out_n], acc[i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Deterministic Split-K reducer: sums [split_k, M, N] FP32 -> [M, N] OutT
// -----------------------------------------------------------------------------
template <typename OutT>
__global__ void w4a16_splitk_reduce_kernel(
    const float* __restrict__ partials,
    OutT* __restrict__ y,
    int total_elems,
    int split_k,
    float out_mul = 1.0f,
    float softcap = 0.0f) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += partials[static_cast<int64_t>(s) * total_elems + idx];
    }
    if constexpr (std::is_same_v<OutT, float>) {
        if (out_mul != 1.0f) acc *= out_mul;
        if (softcap > 0.0f) acc = tanhf(acc * (1.0f / softcap)) * softcap;
    }
    store_out(&y[idx], acc);
}

__global__ void w4a16_epilogue_f32_kernel(
    float* __restrict__ y,
    int64_t total_elems,
    float out_mul,
    float softcap) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float v = y[idx] * out_mul;
    if (softcap > 0.0f) v = tanhf(v * (1.0f / softcap)) * softcap;
    y[idx] = v;
}

// -----------------------------------------------------------------------------
// 4. Tiled M > 16 W4A16 BF16 WMMA Prefill GEMM (used by inject_dflash2_context).
//    BM = 64, BN = 64, BK = 64, 4 warps (2x2), deinterleaved fast 22-op unpack!
// -----------------------------------------------------------------------------
template <typename OutT, int GROUP_SIZE>
__global__ __launch_bounds__(128, 2) void gemm_fq4_w4a16_prefill_kernel(
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ W_offset,
    const __hip_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    int M,
    int N,
    int K,
    int packed_row_stride_bytes) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int K_TILE_BYTES = BK / 2;  // 32 B
    __shared__ alignas(16) short s_X[BM][BK + 8];
    __shared__ alignas(16) uint8_t s_W_p[BN][K_TILE_BYTES + 16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;

    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * BN;
    const int n_groups = K / GROUP_SIZE;
    const int K_half = K >> 1;

    w16_f32x8 acc[2][2];
    w16_f32x8 grp_acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = w16_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            grp_acc[im][in] = w16_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    float xsum_m0 = 0.0f;
    float xsum_m1 = 0.0f;

    const int x_r0 = tid >> 3;
    const int x_c = (tid & 7) << 3;
    const int w_r = tid >> 1;
    const int w_c = (tid & 1) << 4;

    auto flush_group = [&](int g) {
        const int nc0 = n_base + wn * 32 + lm;
        const int nc1 = nc0 + 16;
        const float sc0 = (nc0 < N) ? __half2float(W_scale[static_cast<int64_t>(nc0) * n_groups + g]) : 0.0f;
        const float ob0 = (nc0 < N) ? (__half2float(W_offset[static_cast<int64_t>(nc0) * n_groups + g]) - 128.0f) : 0.0f;
        const float sc1 = (nc1 < N) ? __half2float(W_scale[static_cast<int64_t>(nc1) * n_groups + g]) : 0.0f;
        const float ob1 = (nc1 < N) ? (__half2float(W_offset[static_cast<int64_t>(nc1) * n_groups + g]) - 128.0f) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xs0 = __shfl(xsum_m0, lg + 2 * i, 32);
            const float xs1 = __shfl(xsum_m1, lg + 2 * i, 32);
            acc[0][0][i] = fmaf(sc0, fmaf(ob0, xs0, grp_acc[0][0][i]), acc[0][0][i]);
            acc[0][1][i] = fmaf(sc1, fmaf(ob1, xs0, grp_acc[0][1][i]), acc[0][1][i]);
            acc[1][0][i] = fmaf(sc0, fmaf(ob0, xs1, grp_acc[1][0][i]), acc[1][0][i]);
            acc[1][1][i] = fmaf(sc1, fmaf(ob1, xs1, grp_acc[1][1][i]), acc[1][1][i]);
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                grp_acc[im][in] = w16_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        xsum_m0 = 0.0f;
        xsum_m1 = 0.0f;
    };

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = x_r0 + it * 16;
            const int mg = m_base + r;
            const int kg = k0 + x_c;
            if (mg < M && kg + 7 < K) {
                const uint4 q = *reinterpret_cast<const uint4*>(
                    x + static_cast<int64_t>(mg) * K + kg);
                *reinterpret_cast<uint4*>(&s_X[r][x_c]) = deinterleave_bf16x8(q);
            } else {
                *reinterpret_cast<uint4*>(&s_X[r][x_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const int ng = n_base + w_r;
            const int kb = (k0 >> 1) + w_c;
            if (ng < N && kb + 15 < K_half) {
                *reinterpret_cast<uint4*>(&s_W_p[w_r][w_c]) = *reinterpret_cast<const uint4*>(
                    W_packed + static_cast<int64_t>(ng) * packed_row_stride_bytes + kb);
            } else {
                *reinterpret_cast<uint4*>(&s_W_p[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const uint4 a0l = *reinterpret_cast<const uint4*>(&s_X[wm * 32 + lm][kk]);
            const uint4 a0h = *reinterpret_cast<const uint4*>(&s_X[wm * 32 + lm][kk + 8]);
            const uint4 a1l = *reinterpret_cast<const uint4*>(&s_X[wm * 32 + 16 + lm][kk]);
            const uint4 a1h = *reinterpret_cast<const uint4*>(&s_X[wm * 32 + 16 + lm][kk + 8]);
            const w16_bf16x16 a0 = reinterpret_cast<w16_bf16x16>(
                w16_u32x8{a0l.x, a0l.y, a0l.z, a0l.w, a0h.x, a0h.y, a0h.z, a0h.w});
            const w16_bf16x16 a1 = reinterpret_cast<w16_bf16x16>(
                w16_u32x8{a1l.x, a1l.y, a1l.z, a1l.w, a1h.x, a1h.y, a1h.z, a1h.w});

            const uint2 bp0 = *reinterpret_cast<const uint2*>(&s_W_p[wn * 32 + lm][kk >> 1]);
            const uint2 bp1 = *reinterpret_cast<const uint2*>(&s_W_p[wn * 32 + 16 + lm][kk >> 1]);
            const w16_bf16x16 b0 = unpack_u2_deint_bf16_p128(bp0.x, bp0.y);
            const w16_bf16x16 b1 = unpack_u2_deint_bf16_p128(bp1.x, bp1.y);

            xsum_m0 += sum_bf16_u4(a0l, a0h);
            xsum_m1 += sum_bf16_u4(a1l, a1h);

            grp_acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, grp_acc[0][0]);
            grp_acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, grp_acc[0][1]);
            grp_acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, grp_acc[1][0]);
            grp_acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, grp_acc[1][1]);

            if constexpr (GROUP_SIZE == 32) {
                if ((kk & 31) == 16 && (k0 + kk) < K) flush_group((k0 + kk) / 32);
            }
        }
        if constexpr (GROUP_SIZE == 64) {
            flush_group(k0 / 64);
        } else if constexpr (GROUP_SIZE == 256) {
            if (((k0 + BK) & 255) == 0 || (k0 + BK >= K)) {
                flush_group(k0 / 256);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int nc = n_base + wn * 32 + in * 16 + lm;
            if (nc >= N) continue;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int mg = m_base + wm * 32 + im * 16 + lg + 2 * i;
                if (mg < M) {
                    store_out(&y[static_cast<int64_t>(mg) * N + nc], acc[im][in][i]);
                }
            }
        }
    }
}

template <typename OutT, int GROUP_SIZE>
hipError_t launch_w4a16_typed(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const __hip_bfloat16* x,
    OutT* y,
    int M,
    int N,
    int K,
    int stride,
    int split_k,
    float* splitk_workspace,
    size_t workspace_bytes,
    float out_mul,
    float softcap,
    hipStream_t stream) {
    const bool has_epi = std::is_same_v<OutT, float> && (out_mul != 1.0f || softcap > 0.0f);
    auto maybe_apply_epi = [&]() -> hipError_t {
        if (!has_epi) return hipSuccess;
        if constexpr (std::is_same_v<OutT, float>) {
            const int64_t total = static_cast<int64_t>(M) * N;
            w4a16_epilogue_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                y, total, out_mul, softcap);
            return hipGetLastError();
        }
        return hipSuccess;
    };
    if (M == 1) {
        dim3 grid((N + 3) / 4);
        gemv_fq4_w4a16_kernel<OutT, GROUP_SIZE><<<grid, 128, 0, stream>>>(
            W_packed, W_scale, W_offset, x, y, N, K, stride);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
        return maybe_apply_epi();
    }

    if (M <= 16) {
        if constexpr (GROUP_SIZE == 256) {
            if ((K & 255) == 0 && (reinterpret_cast<uintptr_t>(W_packed) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (stride & 15) == 0) {
                const int num_g256 = K / 256;
                int sk = split_k;
                if (sk <= 0) {
                    // Use BN=128 (8 waves) across shapes; add Split-K for skinny N (kv_proj).
                    if (N <= 2048 && num_g256 >= 16 && splitk_workspace != nullptr) {
                        sk = 4;
                    } else if (N <= 2048 && num_g256 >= 8 && splitk_workspace != nullptr) {
                        sk = 2;
                    } else {
                        sk = 1;
                    }
                }
                sk = std::max(1, std::min(sk, num_g256));
                if (sk > 1) {
                    const size_t need = gemm_fq4_w4a16_splitk_workspace_bytes(M, N, sk);
                    if (!splitk_workspace || workspace_bytes < need) {
                        sk = 1;
                    }
                }
                const int g256_per_split = (num_g256 + sk - 1) / sk;
                const int actual_sk = (num_g256 + g256_per_split - 1) / g256_per_split;
                const int64_t w_bytes = static_cast<int64_t>(N) * static_cast<int64_t>(K / 2);
                const bool use_nt = (w_bytes >= 96ll * 1024 * 1024);
                const int nw_n = 8;
                const int bn = nw_n * 16;
                dim3 grid((N + bn - 1) / bn, actual_sk);
                if (actual_sk > 1) {
                    if (use_nt) {
                        gemm_fq4_w4a16_m16_u4_k256_kernel<OutT, 8, true, true, 2><<<grid, 256, 0, stream>>>(
                            W_packed, W_scale, W_offset, x, y, splitk_workspace,
                            M, N, K, stride, g256_per_split);
                    } else {
                        gemm_fq4_w4a16_m16_u4_k256_kernel<OutT, 8, false, true, 2><<<grid, 256, 0, stream>>>(
                            W_packed, W_scale, W_offset, x, y, splitk_workspace,
                            M, N, K, stride, g256_per_split);
                    }
                    hipError_t err = hipGetLastError();
                    if (err != hipSuccess) return err;
                    const int total = M * N;
                    w4a16_splitk_reduce_kernel<OutT><<<(total + 255) / 256, 256, 0, stream>>>(
                        splitk_workspace, y, total, actual_sk, out_mul, softcap);
                    return hipGetLastError();
                }
                if (has_epi) {
                    if (use_nt) {
                        gemm_fq4_w4a16_m16_u4_k256_kernel<OutT, 8, true, false, 2, true><<<grid, 256, 0, stream>>>(
                            W_packed, W_scale, W_offset, x, y, nullptr,
                            M, N, K, stride, g256_per_split, out_mul, softcap);
                    } else {
                        gemm_fq4_w4a16_m16_u4_k256_kernel<OutT, 8, false, false, 2, true><<<grid, 256, 0, stream>>>(
                            W_packed, W_scale, W_offset, x, y, nullptr,
                            M, N, K, stride, g256_per_split, out_mul, softcap);
                    }
                } else {
                    if (use_nt) {
                        gemm_fq4_w4a16_m16_u4_k256_kernel<OutT, 8, true, false, 2, false><<<grid, 256, 0, stream>>>(
                            W_packed, W_scale, W_offset, x, y, nullptr,
                            M, N, K, stride, g256_per_split);
                    } else {
                        gemm_fq4_w4a16_m16_u4_k256_kernel<OutT, 8, false, false, 2, false><<<grid, 256, 0, stream>>>(
                            W_packed, W_scale, W_offset, x, y, nullptr,
                            M, N, K, stride, g256_per_split);
                    }
                }
                return hipGetLastError();
            }
        }

        const int num_g256 = (K + 255) / 256;
        int nw_n = 8;
        int sk = split_k;
        if (sk <= 0) {
            if (N >= 16384) {
                nw_n = 8;
                sk = 1;
            } else if (N <= 2048 && num_g256 >= 8 && splitk_workspace != nullptr) {
                nw_n = 2;
                sk = 2;
            } else if (num_g256 >= 32 && splitk_workspace != nullptr) {
                nw_n = 4;
                sk = 2;
            } else {
                nw_n = 4;
                sk = 1;
            }
        } else if (N <= 6656) {
            nw_n = 4;
        }
        sk = std::max(1, std::min(sk, num_g256));
        if (sk > 1) {
            const size_t need = gemm_fq4_w4a16_splitk_workspace_bytes(M, N, sk);
            if (!splitk_workspace || workspace_bytes < need) {
                sk = 1;
            }
        }
        const int g256_per_split = (num_g256 + sk - 1) / sk;
        const int actual_sk = (num_g256 + g256_per_split - 1) / g256_per_split;

        const int bn = nw_n * 16;
        dim3 grid((N + bn - 1) / bn, actual_sk);
        if (actual_sk > 1) {
            if (nw_n == 2) {
                gemm_fq4_w4a16_m16_wmma_kernel<OutT, GROUP_SIZE, 2, true><<<grid, 64, 0, stream>>>(
                    W_packed, W_scale, W_offset, x, y, splitk_workspace,
                    M, N, K, stride, g256_per_split);
            } else if (nw_n == 4) {
                gemm_fq4_w4a16_m16_wmma_kernel<OutT, GROUP_SIZE, 4, true><<<grid, 128, 0, stream>>>(
                    W_packed, W_scale, W_offset, x, y, splitk_workspace,
                    M, N, K, stride, g256_per_split);
            } else {
                gemm_fq4_w4a16_m16_wmma_kernel<OutT, GROUP_SIZE, 8, true><<<grid, 256, 0, stream>>>(
                    W_packed, W_scale, W_offset, x, y, splitk_workspace,
                    M, N, K, stride, g256_per_split);
            }
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
            const int total = M * N;
            w4a16_splitk_reduce_kernel<OutT><<<(total + 255) / 256, 256, 0, stream>>>(
                splitk_workspace, y, total, actual_sk, out_mul, softcap);
            return hipGetLastError();
        }
        if (nw_n == 2) {
            gemm_fq4_w4a16_m16_wmma_kernel<OutT, GROUP_SIZE, 2, false><<<grid, 64, 0, stream>>>(
                W_packed, W_scale, W_offset, x, y, nullptr,
                M, N, K, stride, g256_per_split);
        } else if (nw_n == 4) {
            gemm_fq4_w4a16_m16_wmma_kernel<OutT, GROUP_SIZE, 4, false><<<grid, 128, 0, stream>>>(
                W_packed, W_scale, W_offset, x, y, nullptr,
                M, N, K, stride, g256_per_split);
        } else {
            gemm_fq4_w4a16_m16_wmma_kernel<OutT, GROUP_SIZE, 8, false><<<grid, 256, 0, stream>>>(
                W_packed, W_scale, W_offset, x, y, nullptr,
                M, N, K, stride, g256_per_split);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
        return maybe_apply_epi();
    }

    dim3 grid((N + 63) / 64, (M + 63) / 64);
    gemm_fq4_w4a16_prefill_kernel<OutT, GROUP_SIZE><<<grid, 128, 0, stream>>>(
        W_packed, W_scale, W_offset, x, y, M, N, K, stride);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    return maybe_apply_epi();
}

template <typename OutT>
hipError_t launch_w4a16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const __hip_bfloat16* x,
    OutT* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream,
    int packed_row_stride_bytes,
    int split_k,
    float* splitk_workspace,
    size_t workspace_bytes,
    float out_mul = 1.0f,
    float softcap = 0.0f) {
    if (!W_packed || !W_scale || !W_offset || !x || !y || M <= 0 || N <= 0 || K <= 0) {
        return hipErrorInvalidValue;
    }
    if ((group_size != 32 && group_size != 64 && group_size != 256) || (K % group_size) != 0) {
        return hipErrorInvalidValue;
    }
    const int min_stride = K / 2;
    const int stride = (packed_row_stride_bytes > 0) ? packed_row_stride_bytes : min_stride;
    if (stride < min_stride || (stride & 15) != 0) {
        return hipErrorInvalidValue;
    }
    if (M > 1 && (((reinterpret_cast<uintptr_t>(W_packed) & 15u) != 0u) ||
                  ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u))) {
        return hipErrorInvalidValue;
    }
    if (group_size == 32) {
        return launch_w4a16_typed<OutT, 32>(
            W_packed, W_scale, W_offset, x, y, M, N, K, stride, split_k, splitk_workspace, workspace_bytes, out_mul, softcap, stream);
    }
    if (group_size == 64) {
        return launch_w4a16_typed<OutT, 64>(
            W_packed, W_scale, W_offset, x, y, M, N, K, stride, split_k, splitk_workspace, workspace_bytes, out_mul, softcap, stream);
    }
    return launch_w4a16_typed<OutT, 256>(
        W_packed, W_scale, W_offset, x, y, M, N, K, stride, split_k, splitk_workspace, workspace_bytes, out_mul, softcap, stream);
}

}  // namespace

hipError_t gemm_fq4_w4a16_bf16(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream,
    int packed_row_stride_bytes,
    int split_k,
    float* splitk_workspace,
    size_t workspace_bytes) {
    return launch_w4a16(W_packed, W_scale, W_offset, x, y, M, N, K, group_size,
                        stream, packed_row_stride_bytes, split_k, splitk_workspace, workspace_bytes);
}

hipError_t gemm_fq4_w4a16_f32(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const __hip_bfloat16* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream,
    int packed_row_stride_bytes,
    int split_k,
    float* splitk_workspace,
    size_t workspace_bytes,
    float out_mul,
    float softcap) {
    return launch_w4a16(W_packed, W_scale, W_offset, x, y, M, N, K, group_size,
                        stream, packed_row_stride_bytes, split_k, splitk_workspace, workspace_bytes,
                        out_mul, softcap);
}

}  // namespace glimmer385::gpu
