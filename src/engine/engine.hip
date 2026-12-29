#include "glimmer385/engine.hpp"

#include "glimmer385/gpu_kernels.hpp"
#include "glimmer385/npu_hsa.hpp"
#include "glimmer385/w4a16_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace glimmer385 {
namespace {

inline void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
    }
}

template <typename T>
inline T* hip_alloc(std::size_t count, const char* name) {
    if (count == 0) return nullptr;
    T* ptr = nullptr;
    hip_check(hipMalloc(&ptr, count * sizeof(T)), name);
    return ptr;
}

template <typename T>
inline T* hip_alloc_pinned(std::size_t count, const char* name) {
    if (count == 0) return nullptr;
    T* ptr = nullptr;
    hip_check(hipHostMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T), hipHostMallocDefault), name);
    return ptr;
}

inline void* hip_alloc_bytes(std::size_t bytes, const char* name) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    hip_check(hipMalloc(&ptr, bytes), name);
    return ptr;
}

inline int next_pow2(int x) noexcept {
    int p = 1;
    while (p < x && p < (1 << 30)) p <<= 1;
    return p;
}

inline double next_uniform(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

using e_bf16x16 = short __attribute__((ext_vector_type(16)));
using e_f32x8   = float __attribute__((ext_vector_type(8)));

// -----------------------------------------------------------------------------
// Compact helper GPU kernels (zero spills, Wave32 gfx1151)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// BF16 RMSNorm outputting BF16 directly (used by DFlash-2 hidden/attn/ffn/final norms).
__global__ void rmsnorm_bf16_only_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ out,
    int K,
    float eps,
    bool plus_one) {
    __shared__ float smem[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    const __hip_bfloat16* xr = x + static_cast<int64_t>(m) * K;
    __hip_bfloat16* yr = out + static_cast<int64_t>(m) * K;

    float sq = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? smem[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) smem[0] = rsqrtf(w / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int i = tid; i < K; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_rms;
        if (weight) {
            float w = __bfloat162float(weight[i]);
            if (plus_one) w = __bfloat162float(__float2bfloat16(w + 1.0f));
            v *= w;
        }
        yr[i] = __float2bfloat16(v);
    }
}

// Elementwise BF16 SwiGLU (safe in-place: out == gate): out[i] = bf16(silu(gate[i]) * up[i]).
__global__ void swiglu_bf16_kernel(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    __hip_bfloat16* out,
    int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = __bfloat162float(gate[idx]);
        const float u = __bfloat162float(up[idx]);
        const float silu = g / (1.0f + __expf(-g));
        out[idx] = __float2bfloat16(silu * u);
    }
}

// Elementwise BF16 residual add (safe in-place: out == a or out == b).
__global__ void residual_add_bf16_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    __hip_bfloat16* out,
    int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

// Vectorized BF16 device-to-device copy kernel (keeps target verify inside ONE unbroken
// compute hipGraph with zero SDMA / L2 split barriers!).
__global__ void copy_bf16_vec4_kernel(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n8 = n >> 3;
    const bool vec_ok = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (vec_ok) {
        if (idx < n8) {
            reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src)[idx];
        } else if (idx == n8) {
            for (int64_t i = n8 << 3; i < n; ++i) dst[i] = src[i];
        }
    } else {
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        for (int64_t i = idx; i < n; i += stride) {
            dst[i] = src[i];
        }
    }
}

// RAII guard for hipStreamBeginCapture(hipStreamCaptureModeThreadLocal) so an exception
// during capture cleanly ends capture and destroys the partial graph.
struct StreamCaptureGuard {
    hipStream_t stream = nullptr;
    bool active = false;
    StreamCaptureGuard(hipStream_t s, const char* what) : stream(s) {
        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), what);
        active = true;
    }
    hipGraph_t finish(const char* what) {
        hipGraph_t g = nullptr;
        active = false;
        hip_check(hipStreamEndCapture(stream, &g), what);
        return g;
    }
    ~StreamCaptureGuard() noexcept {
        if (active && stream) {
            hipGraph_t g = nullptr;
            if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                (void)hipGraphDestroy(g);
            }
        }
    }
};

// Optimized BF16 TN WMMA GEMM for DFlash-2 conv projections: Y[M, N] = X[M, K] @ W[N, K]^T
// (M <= 16, N=1664, K=6656; BN=16, BK=128 double-buffered aligned s_X[2][16][BK+8],
//  4 warps Split-K across BK=128 -> 104 blocks saturating all 32 CUs with zero extra reduce!).
__global__ __launch_bounds__(128, 2) void gemm_bf16_tn_wmma_4w_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    __hip_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BN = 16;
    constexpr int BK = 128;
    __shared__ alignas(16) short s_X[2][16][BK + 8];
    __shared__ float s_acc[4][16][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 (Split-K quarters within BK=128, 32 K-elems each)
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int n_col = blockIdx.x * BN + lm;
    const bool w_valid = (n_col < N);
    const __hip_bfloat16* w_row = w_valid ? (W + static_cast<int64_t>(n_col) * K) : nullptr;
    const bool w_vec_ok = w_valid && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);
    const bool x_vec_ok = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && ((K & 7) == 0);

    // 128 threads x 2 iters x 8 bf16 = 2048 bf16 = [16, 128]
    const int xr0 = tid >> 4;         // 0..7
    const int xc = (tid & 15) * 8;    // 0..120
    uint4 x_buf0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x_buf1 = make_uint4(0u, 0u, 0u, 0u);

    auto load_x_pair = [&](int k0) __attribute__((always_inline)) {
        if (x_vec_ok && k0 + xc + 7 < K) {
            x_buf0 = (xr0 < M) ? *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr0) * K + k0 + xc)
                               : make_uint4(0u, 0u, 0u, 0u);
            x_buf1 = (xr0 + 8 < M) ? *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr0 + 8) * K + k0 + xc)
                                   : make_uint4(0u, 0u, 0u, 0u);
        } else {
            x_buf0 = make_uint4(0u, 0u, 0u, 0u);
            x_buf1 = make_uint4(0u, 0u, 0u, 0u);
            short* p0 = reinterpret_cast<short*>(&x_buf0);
            short* p1 = reinterpret_cast<short*>(&x_buf1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (xr0 < M && k0 + xc + i < K) __builtin_memcpy(&p0[i], &X[static_cast<int64_t>(xr0) * K + k0 + xc + i], 2);
                if (xr0 + 8 < M && k0 + xc + i < K) __builtin_memcpy(&p1[i], &X[static_cast<int64_t>(xr0 + 8) * K + k0 + xc + i], 2);
            }
        }
    };
    auto commit_x_pair = [&](int buf) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(&s_X[buf][xr0][xc]) = x_buf0;
        *reinterpret_cast<uint4*>(&s_X[buf][xr0 + 8][xc]) = x_buf1;
    };

    e_f32x8 acc{0, 0, 0, 0, 0, 0, 0, 0};
    load_x_pair(0);
    commit_x_pair(0);
    __syncthreads();

    const int num_kt = (K + BK - 1) / BK;
    for (int kt = 0; kt < num_kt; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const int k0 = kt * BK;
        const bool has_next = (kt + 1 < num_kt);
        if (has_next) load_x_pair(k0 + BK);

        // Each Split-K warp handles 2 x 16-element K-steps inside BK=128
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_loc = warp * 32 + ks * 16;
            const int k_abs = k0 + k_loc;
            if (k_abs >= K) break;

            const e_bf16x16 a = *reinterpret_cast<const e_bf16x16*>(&s_X[cur][lm][k_loc]);
            e_bf16x16 b;
            if (w_valid && k_abs + 15 < K && w_vec_ok) {
                const uint4 lo = *reinterpret_cast<const uint4*>(w_row + k_abs);
                const uint4 hi = *reinterpret_cast<const uint4*>(w_row + k_abs + 8);
                __builtin_memcpy(&b, &lo, 16);
                __builtin_memcpy(reinterpret_cast<uint8_t*>(&b) + 16, &hi, 16);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    short wb = 0;
                    if (w_valid && k_abs + i < K) __builtin_memcpy(&wb, &w_row[k_abs + i], 2);
                    b[i] = wb;
                }
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
        if (has_next) {
            commit_x_pair(nxt);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lg + 2 * i][lm] = acc[i];
    __syncthreads();

    if (warp == 0 && w_valid) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = lg + 2 * i;
            if (m < M) {
                const float v = (s_acc[0][m][lm] + s_acc[1][m][lm]) +
                                (s_acc[2][m][lm] + s_acc[3][m][lm]);
                Y[static_cast<int64_t>(m) * N + n_col] = __float2bfloat16(v);
            }
        }
    }
}

// Deterministic per-row FP32 argmax (tie-break: lowest token index wins).
__global__ void argmax_f32_rows_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int V) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    const float* r = logits + static_cast<int64_t>(row) * V;
    float best_v = -INFINITY;
    int32_t best_i = 0;

    for (int i = tid; i < V; i += blockDim.x) {
        const float v = r[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_id[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < n_warps) ? s_val[lane] : -INFINITY;
        int32_t wi = (lane < n_warps) ? s_id[lane] : INT32_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(wv, off, 8);
            const int32_t oi = __shfl_xor(wi, off, 8);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) out_ids[row] = wi;
    }
}

__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float apply_logit_transform(float x, float out_mul, float softcap, float inv_cap) {
    const float v = (softcap > 0.0f) ? (softcap * tanhf(x * out_mul * inv_cap)) : (x * out_mul);
    return isnan(v) ? -INFINITY : v;
}

// Stage 1: Exact register-sorted warp-ballot-filtered top-K per vocab chunk with fused
// output_multiplier + tanh softcap. Zero LDS traffic during the entire vocab scan!
// SLOTS * 32 is max top_k supported (SLOTS=2 -> top_k<=64, SLOTS=8 -> top_k<=256).
template <int SLOTS>
__global__ void topk_softcap_stage1_kernel(
    const float* __restrict__ logits,
    TopKEntry* __restrict__ chunk_out,
    int V,
    int top_k,
    int n_chunks,
    float out_mul,
    float softcap) {
    constexpr int MAX_K = SLOTS * 32;
    constexpr int NW = 8;
    __shared__ float s_vals[NW][MAX_K];
    __shared__ int32_t s_ids[NW][MAX_K];

    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int chunk_size = (V + n_chunks - 1) / n_chunks;
    const int start = chunk * chunk_size;
    const int end = min(V, start + chunk_size);
    if (start >= end) {
        if (warp == 0) {
            const int64_t out_off = (static_cast<int64_t>(row) * n_chunks + chunk) * top_k;
            for (int k = lane; k < top_k; k += 32) {
                chunk_out[out_off + k] = TopKEntry{INT32_MAX, -INFINITY};
            }
        }
        return;
    }

    const float* r = logits + static_cast<int64_t>(row) * V;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    // Each lane owns SLOTS sorted ranks: s*32 + lane.
    float my_v[SLOTS];
    int32_t my_id[SLOTS];
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        my_v[s] = -INFINITY;
        my_id[s] = INT32_MAX;
    }

    const int floor_slot = (top_k - 1) >> 5;
    const int floor_lane = (top_k - 1) & 31;
    float floor_v = -INFINITY;
    int32_t floor_id = INT32_MAX;

    auto warp_insert = [&](float lv, int32_t li) __attribute__((always_inline)) {
        int pos = MAX_K;
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const uint32_t m = static_cast<uint32_t>(__ballot(topk_better(lv, li, my_v[s], my_id[s])));
            if (pos == MAX_K && m != 0u) pos = s * 32 + (__ffs(m) - 1);
        }
        if (pos >= top_k) return;

        float prev_v[SLOTS];
        int32_t prev_id[SLOTS];
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            prev_v[s] = __shfl_up(my_v[s], 1, 32);
            prev_id[s] = __shfl_up(my_id[s], 1, 32);
        }
        float carry_v = -INFINITY;
        int32_t carry_id = INT32_MAX;
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const float next_carry_v = __shfl(my_v[s], 31, 32);
            const int32_t next_carry_id = __shfl(my_id[s], 31, 32);
            const int rank = s * 32 + lane;
            if (rank == pos) {
                my_v[s] = lv;
                my_id[s] = li;
            } else if (rank > pos) {
                my_v[s] = (lane == 0) ? carry_v : prev_v[s];
                my_id[s] = (lane == 0) ? carry_id : prev_id[s];
            }
            carry_v = next_carry_v;
            carry_id = next_carry_id;
        }
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            if (s == floor_slot) {
                floor_v = __shfl(my_v[s], floor_lane, 32);
                floor_id = __shfl(my_id[s], floor_lane, 32);
            }
        }
    };

    const bool aligned = ((reinterpret_cast<uintptr_t>(r) & 15u) == 0u);
    int cur = start;
    if (aligned) {
        const int head_end = min(end, (cur + 3) & ~3);
        for (int blk = cur; blk < head_end; blk += 256) {
            const int idx = blk + tid;
            const bool in_b = (idx < head_end);
            const float v = in_b ? apply_logit_transform(r[idx], out_mul, softcap, inv_cap) : -INFINITY;
            uint32_t mask = static_cast<uint32_t>(__ballot(in_b && topk_better(v, idx, floor_v, floor_id)));
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float lv = __shfl(v, src, 32);
                const int32_t li = __shfl(idx, src, 32);
                if (topk_better(lv, li, floor_v, floor_id)) warp_insert(lv, li);
            }
        }
        cur = head_end;

        const int vec_end = max(cur, end & ~3);
        for (int blk = cur; blk < vec_end; blk += 1024) {
            const int base = blk + tid * 4;
            const bool in_b = (base < vec_end);
            float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
            float mx = -INFINITY;
            if (in_b) {
                const float4 f4 = *reinterpret_cast<const float4*>(r + base);
                v0 = apply_logit_transform(f4.x, out_mul, softcap, inv_cap);
                v1 = apply_logit_transform(f4.y, out_mul, softcap, inv_cap);
                v2 = apply_logit_transform(f4.z, out_mul, softcap, inv_cap);
                v3 = apply_logit_transform(f4.w, out_mul, softcap, inv_cap);
                mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            }
            uint32_t mask = static_cast<uint32_t>(__ballot(in_b && (mx >= floor_v)));
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const int32_t li = __shfl(base, src, 32);
                const float lv0 = __shfl(v0, src, 32);
                const float lv1 = __shfl(v1, src, 32);
                const float lv2 = __shfl(v2, src, 32);
                const float lv3 = __shfl(v3, src, 32);
                if (topk_better(lv0, li + 0, floor_v, floor_id)) warp_insert(lv0, li + 0);
                if (topk_better(lv1, li + 1, floor_v, floor_id)) warp_insert(lv1, li + 1);
                if (topk_better(lv2, li + 2, floor_v, floor_id)) warp_insert(lv2, li + 2);
                if (topk_better(lv3, li + 3, floor_v, floor_id)) warp_insert(lv3, li + 3);
            }
        }
        cur = vec_end;
    }

    // Scalar tail (or unaligned fallback)
    for (int base = cur; base < end; base += 256) {
        const int idx = base + tid;
        const bool in_b = (idx < end);
        const float v = in_b ? apply_logit_transform(r[idx], out_mul, softcap, inv_cap) : -INFINITY;
        uint32_t mask = static_cast<uint32_t>(__ballot(in_b && topk_better(v, idx, floor_v, floor_id)));
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float lv = __shfl(v, src, 32);
            const int32_t li = __shfl(idx, src, 32);
            if (topk_better(lv, li, floor_v, floor_id)) warp_insert(lv, li);
        }
    }

    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int rank = s * 32 + lane;
        if (rank < top_k) {
            s_vals[warp][rank] = my_v[s];
            s_ids[warp][rank] = my_id[s];
        }
    }
    __syncthreads();

    if (warp == 0) {
        int head = 0;  // lane l in 0..7 owns warp l's sorted list head
        const int64_t out_off = (static_cast<int64_t>(row) * n_chunks + chunk) * top_k;
        for (int k = 0; k < top_k; ++k) {
            float v = (lane < NW && head < top_k) ? s_vals[lane][head] : -INFINITY;
            int32_t id = (lane < NW && head < top_k) ? s_ids[lane][head] : INT32_MAX;
            int src = lane;
            #pragma unroll
            for (int off = NW / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor(v, off, NW);
                const int32_t oi = __shfl_xor(id, off, NW);
                const int os = __shfl_xor(src, off, NW);
                if (topk_better(ov, oi, v, id)) {
                    v = ov;
                    id = oi;
                    src = os;
                }
            }
            const int win_w = __shfl(src, 0, NW);
            if (lane == 0) {
                chunk_out[out_off + k] = TopKEntry{id, v};
            }
            if (lane == win_w) ++head;
        }
    }
}

// Stage 2: Warp-parallel k-way merge across n_chunks (<= 32) sorted top-K lists.
__global__ void topk_softcap_stage2_kernel(
    const TopKEntry* __restrict__ chunk_in,
    TopKEntry* __restrict__ out,
    int top_k,
    int n_chunks) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * n_chunks * top_k;
    const int64_t out_base = static_cast<int64_t>(row) * top_k;

    int head = 0;
    for (int k = 0; k < top_k; ++k) {
        const bool active = (lane < n_chunks) && (head < top_k);
        TopKEntry e = active ? chunk_in[base + lane * top_k + head] : TopKEntry{INT32_MAX, -INFINITY};
        float v = e.logit;
        int32_t id = e.id;
        int src = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int32_t oi = __shfl_xor(id, off, 32);
            const int os = __shfl_xor(src, off, 32);
            if (topk_better(ov, oi, v, id)) {
                v = ov;
                id = oi;
                src = os;
            }
        }
        const int win_c = __shfl(src, 0, 32);
        if (lane == 0) {
            out[out_base + k] = TopKEntry{id, v};
        }
        if (lane == win_c) ++head;
    }
}

// Single-thread deterministic DFlash-2 greedy lattice walk (for graph-agnostic reuse).
__global__ void df_greedy_walk_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ scores,
    int32_t* __restrict__ draft_tokens,
    int block_size,
    int top_k) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int pred = 0;
    for (int pos = 1; pos < block_size; ++pos) {
        const float* row = scores + (static_cast<int64_t>(pos) * top_k + pred) * top_k;
        int best = 0;
        float best_val = row[0];
        for (int s = 1; s < top_k; ++s) {
            if (row[s] > best_val) {
                best_val = row[s];
                best = s;
            }
        }
        pred = best;
        draft_tokens[pos - 1] = cand_ids[static_cast<int64_t>(pos) * top_k + pred];
    }
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0,
                         std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

hipError_t extract_topk_softcap_rows(
    const float* logits,
    TopKEntry* out,
    int rows,
    int V,
    int top_k,
    float out_mul,
    float softcap,
    TopKEntry* chunk_ws,
    hipStream_t stream) {
    if (!logits || !out || !chunk_ws || rows <= 0 || V <= 0 ||
        top_k <= 0 || top_k > kMaxGpuTopK || top_k > V) {
        return hipErrorInvalidValue;
    }
    const int n_chunks = (rows == 1) ? 32 : 8;
    dim3 s1_grid(n_chunks, rows);
    if (top_k <= 64) {
        topk_softcap_stage1_kernel<2><<<s1_grid, 256, 0, stream>>>(
            logits, chunk_ws, V, top_k, n_chunks, out_mul, softcap);
    } else {
        topk_softcap_stage1_kernel<8><<<s1_grid, 256, 0, stream>>>(
            logits, chunk_ws, V, top_k, n_chunks, out_mul, softcap);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    topk_softcap_stage2_kernel<<<rows, 32, 0, stream>>>(chunk_ws, out, top_k, n_chunks);
    return hipGetLastError();
}

// -----------------------------------------------------------------------------
// Zero-drain async profiling event pool
// -----------------------------------------------------------------------------
std::size_t GlimmerEngine::profile_begin(double* accum) {
    const std::size_t idx = profile_events_used_;
    if (idx >= profile_events_.size()) {
        ProfileEventPair p{};
        hip_check(hipEventCreate(&p.e0), "hipEventCreate(e0)");
        try {
            hip_check(hipEventCreate(&p.e1), "hipEventCreate(e1)");
        } catch (...) {
            (void)hipEventDestroy(p.e0);
            throw;
        }
        profile_events_.push_back(p);
    }
    auto& ev = profile_events_[idx];
    ev.accum = accum;
    hip_check(hipEventRecord(ev.e0, stream_), "hipEventRecord(e0)");
    profile_events_used_ = idx + 1;
    return idx;
}

void GlimmerEngine::profile_end(std::size_t idx) {
    auto& ev = profile_events_[idx];
    hip_check(hipEventRecord(ev.e1, stream_), "hipEventRecord(e1)");
}

void GlimmerEngine::flush_profile_events() noexcept {
    for (std::size_t i = 0; i < profile_events_used_; ++i) {
        auto& ev = profile_events_[i];
        if (ev.accum && ev.e0 && ev.e1) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, ev.e0, ev.e1) == hipSuccess) {
                *ev.accum += static_cast<double>(ms);
            }
        }
        ev.accum = nullptr;
    }
    profile_events_used_ = 0;
}

// -----------------------------------------------------------------------------
// GlimmerEngine lifecycle
// -----------------------------------------------------------------------------
GlimmerEngine::GlimmerEngine(const G385Model& target,
                             const G385Model* draft,
                             EngineConfig cfg)
    : target_(target), draft_(draft), cfg_(cfg), stream_(cfg.stream) {
    target_v_ = target_.target_view();
    const auto& p = target_.params();

    H_ = static_cast<int>(p.hidden_size);
    I_ = static_cast<int>(p.intermediate_size);
    V_ = static_cast<int>(p.vocab_size);
    L_ = static_cast<int>(p.num_layers);
    n_q_ = static_cast<int>(p.num_q_heads);
    n_kv_ = static_cast<int>(p.num_kv_heads);
    head_dim_ = static_cast<int>(p.head_dim);
    q_dim_ = n_q_ * head_dim_;
    kv_dim_ = n_kv_ * head_dim_;
    qkv_gate_dim_ = q_dim_ + 2 * kv_dim_ + q_dim_;
    swa_window_ = static_cast<int>(p.sliding_window);
    group_size_ = static_cast<int>(target_v_.layers.at(0).qkv_gate_proj.group_size);
    if (cfg_.prefill_chunk_size <= 0) {
        throw std::invalid_argument("EngineConfig::prefill_chunk_size must be > 0");
    }
    max_m_ = std::max(16, cfg_.prefill_chunk_size);
    if (cfg_.max_ctx <= 0) throw std::invalid_argument("EngineConfig::max_ctx must be > 0");
    if (swa_window_ <= 0 || (swa_window_ & (swa_window_ - 1)) != 0) {
        throw std::invalid_argument("Target sliding_window must be a positive power of 2");
    }

    if (draft_ != nullptr) {
        draft_v_ = draft_->dflash2_view();
        const auto& dp = draft_->params();
        if (dp.hidden_size != static_cast<uint32_t>(H_)) {
            throw std::invalid_argument("DFlash-2 hidden_size must match target");
        }
        if (dp.intermediate_size != static_cast<uint32_t>(I_)) {
            throw std::invalid_argument("DFlash-2 intermediate_size must match target");
        }
        if (dp.head_dim != static_cast<uint32_t>(head_dim_)) {
            throw std::invalid_argument("DFlash-2 head_dim must match target");
        }
        if (dp.vocab_size != static_cast<uint32_t>(V_)) {
            throw std::invalid_argument("DFlash-2 vocab_size must match target");
        }
        df_L_ = static_cast<int>(dp.num_layers);
        df_n_q_ = static_cast<int>(dp.num_q_heads);
        df_n_kv_ = static_cast<int>(dp.num_kv_heads);
        df_q_dim_ = df_n_q_ * head_dim_;
        df_kv_dim_ = df_n_kv_ * head_dim_;
        df_qkv_dim_ = df_q_dim_ + 2 * df_kv_dim_;
        df_swa_window_ = static_cast<int>(dp.sliding_window);
        if (df_swa_window_ <= 0 || (df_swa_window_ & (df_swa_window_ - 1)) != 0) {
            throw std::invalid_argument("DFlash-2 sliding_window must be a positive power of 2");
        }
        df_block_size_ = static_cast<int>(dp.dflash_block_size);
        if (df_block_size_ <= 0 || df_block_size_ > gpu::kDFlash2BlockSize) {
            throw std::invalid_argument("DFlash-2 block_size out of supported range");
        }
        df_mask_token_ = static_cast<int>(dp.dflash_mask_token_id);
        df_conv_k_ = static_cast<int>(dp.conv_kernel_size);
        df_conv_g_ = static_cast<int>(dp.conv_group_size);
        if (df_conv_g_ <= 0 || (H_ % df_conv_g_) != 0) {
            throw std::invalid_argument("DFlash-2 conv_group_size must be > 0 and divide hidden_size");
        }
        df_n_groups_ = H_ / df_conv_g_;
        df_rank_ = static_cast<int>(dp.selector_rank);
        df_top_k_ = static_cast<int>(dp.selector_top_k);
        df_n_taps_ = static_cast<int>(dp.dflash_num_target_layers);
        df_group_size_ = static_cast<int>(draft_v_.layers.at(0).qkv_proj.group_size);
        df_fc_group_size_ = static_cast<int>(draft_v_.fc.group_size);

        if (df_n_taps_ != gpu::kDFlash2NumTargetTaps) {
            throw std::runtime_error("DFlash-2 runtime requires exactly 5 target tap layers");
        }
        if (df_mask_token_ < 0 || df_mask_token_ >= V_) {
            throw std::invalid_argument("DFlash-2 mask token ID out of vocab range");
        }
        for (int i = 0; i < df_n_taps_; ++i) {
            df_tap_layers_[i] = static_cast<int>(g385_dflash_target_input_layer(dp, static_cast<uint32_t>(i)));
            if (df_tap_layers_[i] < 0 || df_tap_layers_[i] >= L_) {
                throw std::invalid_argument("DFlash-2 tap layer index out of target range");
            }
            if (i > 0 && df_tap_layers_[i] <= df_tap_layers_[i - 1]) {
                throw std::invalid_argument("DFlash-2 tap layer indices must be strictly ascending");
            }
        }
        if (cfg_.use_dflash2 && cfg_.prefill_chunk_size > df_swa_window_) {
            throw std::invalid_argument("prefill_chunk_size must be <= DFlash-2 sliding_window");
        }
        max_m_ = std::max(max_m_, df_block_size_);
    }

    // Ring capacity strictly > swa_window + max_m prevents BOTH prefill self-overwrite
    // AND DFlash-2 rejected-draft clobbering across wraparound (pos >= 2033).
    swa_ring_capacity_ = next_pow2(swa_window_ + max_m_);
    max_logit_rows_ = draft_ ? std::max(1, df_block_size_) : 1;

    try {
        // Always ensure a non-default stream so hipStreamBeginCapture works cleanly.
        if (stream_ == nullptr) {
            hip_check(hipStreamCreate(&owned_stream_), "hipStreamCreate");
            stream_ = owned_stream_;
        }
        alloc_caches_and_scratch();
        reset_kv();
        if (cfg_.use_hip_graph && !cfg_.profile && draft_ != nullptr && df_block_size_ >= 2) {
            warmup_graphs();
        }
    } catch (...) {
        free_all();
        throw;
    }
}

GlimmerEngine::~GlimmerEngine() {
    free_all();
}

void GlimmerEngine::alloc_caches_and_scratch() {
    // 1. Target KV caches (sliding BF16 ring buffers + global NoPE FQ4_GS32 / Q8_GS32)
    int n_swa = 0;
    int n_glob = 0;
    layer_kv_idx_.resize(L_);
    for (int l = 0; l < L_; ++l) {
        if (target_v_.layers[l].is_global_nope) {
            layer_kv_idx_[l] = n_glob++;
        } else {
            layer_kv_idx_[l] = n_swa++;
        }
    }

    swa_caches_.resize(n_swa);
    if (n_swa > 0) {
        const std::size_t elems_per_layer = static_cast<std::size_t>(swa_ring_capacity_) * n_kv_ * head_dim_;
        swa_k_pool_ = hip_alloc<__hip_bfloat16>(elems_per_layer * n_swa, "swa_k_pool");
        swa_v_pool_ = hip_alloc<__hip_bfloat16>(elems_per_layer * n_swa, "swa_v_pool");
        for (int i = 0; i < n_swa; ++i) {
            swa_caches_[i].window = swa_window_;
            swa_caches_[i].ring_capacity = swa_ring_capacity_;
            swa_caches_[i].n_kv_heads = n_kv_;
            swa_caches_[i].k = swa_k_pool_ + elems_per_layer * i;
            swa_caches_[i].v = swa_v_pool_ + elems_per_layer * i;
        }
    }

    glob_caches_.resize(n_glob);
    if (n_glob > 0) {
        const bool is_fq4 = (cfg_.global_kv_format == gpu::GlobalKvFormat::FQ4_GS32);
        const std::size_t packed_per_head = is_fq4 ? 64u : 128u;
        const std::size_t n_groups_per_head = static_cast<std::size_t>(head_dim_) / 32u;
        const std::size_t p_per_layer = static_cast<std::size_t>(cfg_.max_ctx) * n_kv_ * packed_per_head;
        const std::size_t s_per_layer = static_cast<std::size_t>(cfg_.max_ctx) * n_kv_ * n_groups_per_head;
        glob_kp_pool_ = hip_alloc<uint8_t>(p_per_layer * n_glob, "glob_kp_pool");
        glob_vp_pool_ = hip_alloc<uint8_t>(p_per_layer * n_glob, "glob_vp_pool");
        glob_ks_pool_ = hip_alloc<__half>(s_per_layer * n_glob, "glob_ks_pool");
        glob_vs_pool_ = hip_alloc<__half>(s_per_layer * n_glob, "glob_vs_pool");
        if (is_fq4) {
            glob_ko_pool_ = hip_alloc<__half>(s_per_layer * n_glob, "glob_ko_pool");
            glob_vo_pool_ = hip_alloc<__half>(s_per_layer * n_glob, "glob_vo_pool");
        }
        for (int i = 0; i < n_glob; ++i) {
            auto& g = glob_caches_[i];
            g.format = cfg_.global_kv_format;
            g.capacity = cfg_.max_ctx;
            g.n_kv_heads = n_kv_;
            g.k_packed = glob_kp_pool_ + p_per_layer * i;
            g.v_packed = glob_vp_pool_ + p_per_layer * i;
            g.k_scale = glob_ks_pool_ + s_per_layer * i;
            g.v_scale = glob_vs_pool_ + s_per_layer * i;
            g.k_offset = is_fq4 ? (glob_ko_pool_ + s_per_layer * i) : nullptr;
            g.v_offset = is_fq4 ? (glob_vo_pool_ + s_per_layer * i) : nullptr;
        }
    }

    // 2. Target activation scratch buffers (optionally zero-copy HSA shared pool for M4).
    // Mutable NPU<->GPU scratch uses alloc_shared_coherent_buffer() (cpu_fine) for strict
    // hardware L2 coherency across {CPU, GPU, AIE}; read-only .g385 weights remain on
    // alloc_shared_buffer() (cpu_coarse) for full gfx1151 L2 caching.
    const int max_k = std::max({H_, I_, q_dim_, (draft_ ? (df_n_taps_ * H_) : 0)});
    const int max_gs_groups = max_k / group_size_;

    auto alloc_scratch_bytes = [&](std::size_t bytes, const char* name) -> void* {
        if (bytes == 0) return nullptr;
        if (cfg_.shared_scratch_ctx != nullptr) {
            npu::NpuBuffer buf = cfg_.shared_scratch_ctx->alloc_shared_coherent_buffer(bytes);
            void* p = buf.data();
            shared_scratch_bufs_.push_back(std::move(buf));
            return p;
        }
        return hip_alloc_bytes(bytes, name);
    };
    scratch_is_shared_ = (cfg_.shared_scratch_ctx != nullptr);

    d_tokens_ = hip_alloc<int32_t>(max_m_, "d_tokens");
    d_hidden_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(max_m_) * H_, "d_hidden");
    d_qkv_gate_ = reinterpret_cast<__hip_bfloat16*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * qkv_gate_dim_ * sizeof(__hip_bfloat16), "d_qkv_gate"));
    d_q_ready_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(max_m_) * q_dim_, "d_q_ready");
    d_proj_ = reinterpret_cast<__hip_bfloat16*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * H_ * sizeof(__hip_bfloat16), "d_proj"));
    d_gate_ = reinterpret_cast<__hip_bfloat16*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * I_ * sizeof(__hip_bfloat16), "d_gate"));
    d_up_ = reinterpret_cast<__hip_bfloat16*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * I_ * sizeof(__hip_bfloat16), "d_up"));
    d_xq_ = reinterpret_cast<int8_t*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * max_k * sizeof(int8_t), "d_xq"));
    d_xeven_ = hip_alloc<int8_t>(static_cast<std::size_t>(max_m_) * (max_k / 2), "d_xeven");
    d_xodd_ = hip_alloc<int8_t>(static_cast<std::size_t>(max_m_) * (max_k / 2), "d_xodd");
    d_xscale_ = reinterpret_cast<__half*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * sizeof(__half), "d_xscale"));
    d_xsum_ = reinterpret_cast<int32_t*>(
        alloc_scratch_bytes(static_cast<std::size_t>(max_m_) * max_gs_groups * sizeof(int32_t), "d_xsum"));
    d_logits_ = hip_alloc<float>(static_cast<std::size_t>(max_logit_rows_) * V_, "d_logits");
    d_argmax_ = hip_alloc<int32_t>(max_logit_rows_, "d_argmax");
    d_ffn_amax_ = hip_alloc<float>(max_m_, "d_ffn_amax");
    hip_check(hipMemset(d_ffn_amax_, 0, static_cast<std::size_t>(max_m_) * sizeof(float)), "zero d_ffn_amax");
    const std::size_t topk_max_row_chunks = std::max<std::size_t>(32u, static_cast<std::size_t>(max_logit_rows_) * 8u);
    d_topk_chunks_ = hip_alloc<TopKEntry>(topk_max_row_chunks * kMaxGpuTopK, "d_topk_chunks");
    d_topk_out_ = hip_alloc<TopKEntry>(static_cast<std::size_t>(max_logit_rows_) * kMaxGpuTopK, "d_topk_out");

    // Size attention workspace for worst-case decode/verify split-KV OR prefill
    const int max_glob_splits = gpu::flash_attn_default_num_splits(1, cfg_.max_ctx);
    const std::size_t ws_swa_1 = gpu::flash_attn_sliding_workspace_bytes(1, q_dim_, 32, head_dim_);
    const std::size_t ws_swa_v = gpu::flash_attn_sliding_workspace_bytes(std::max(16, max_logit_rows_), q_dim_, 8, head_dim_);
    const std::size_t ws_swa_p = gpu::flash_attn_sliding_workspace_bytes(max_m_, q_dim_, 1, head_dim_);
    const std::size_t ws_g_1 = gpu::flash_attn_global_workspace_bytes(1, n_q_, head_dim_, max_glob_splits);
    const std::size_t ws_g_v = gpu::flash_attn_global_workspace_bytes(std::max(16, max_logit_rows_), n_q_, head_dim_, max_glob_splits);
    attn_ws_bytes_ = std::max({ws_swa_1, ws_swa_v, ws_swa_p, ws_g_1, ws_g_v});
    d_attn_ws_ = hip_alloc_bytes(attn_ws_bytes_, "d_attn_ws");

    // Shared Split-K workspace (covers both K4 W4A8 and DFlash-2 W4A16 sk=2)
    const int sk_m = std::max(16, draft_ ? df_block_size_ : 16);
    const int sk_n = std::max(H_, draft_ ? df_qkv_dim_ : 0);
    splitk_ws_bytes_ = std::max(
        gpu::gemm_fq4_w4a8_m16_splitk_workspace_bytes(sk_m, sk_n, 2),
        gpu::gemm_fq4_w4a16_splitk_workspace_bytes(sk_m, sk_n, 2));
    d_splitk_ws_ = hip_alloc<float>(splitk_ws_bytes_ / sizeof(float), "d_splitk_ws");

    // Fixed split counts for steady-state verify & M=1 (guarantee graph == --no-graph bit-exactness).
    // Keep 1 split on tiny windows/contexts (< 512) so short runs and test_engine match M=1
    // reduction order bit-exact with zero empty-split overhead; use 4 SWA / 8 global splits on
    // real 512+ windows/contexts (Pass 2 measured global s8 beats s16/s32/s64 across ctx=128..32768).
    verify_swa_splits_ = (swa_window_ >= 512 && cfg_.max_ctx >= 512) ? 4 : 1;
    verify_glob_splits_ = (cfg_.max_ctx > 512) ? 8 : 1;
    m1_swa_splits_ = (swa_window_ >= 512 && cfg_.max_ctx >= 512) ? 4 : 1;
    m1_glob_splits_ = (cfg_.max_ctx > 512) ? 8 : 1;
    df_attn_splits_ = 4;

    // Pinned host scratch & preallocated sampling buffers
    h_argmax_ = hip_alloc_pinned<int32_t>(max_logit_rows_, "h_argmax");
    h_m1_tok_ = hip_alloc_pinned<int32_t>(1, "h_m1_tok");
    h_topk_out_ = hip_alloc_pinned<TopKEntry>(static_cast<std::size_t>(max_logit_rows_) * kMaxGpuTopK, "h_topk_out");
    h_logits_.resize(V_);
    h_probs_.resize(V_);
    h_top_idx_.resize(V_);

    // Device-side graph state struct + 2-slot pinned host ring (avoids back-to-back H2D races)
    d_graph_state_ = hip_alloc<DecodeGraphState>(1, "d_graph_state");
    h_graph_state_[0] = hip_alloc_pinned<DecodeGraphState>(1, "h_graph_state[0]");
    h_graph_state_[1] = hip_alloc_pinned<DecodeGraphState>(1, "h_graph_state[1]");

    // 3. DFlash-2 caches and scratch (BF16 W4A16 — zero INT8 quant buffers needed!)
    if (draft_ != nullptr) {
        const std::size_t df_elems = static_cast<std::size_t>(df_swa_window_) * df_n_kv_ * head_dim_;
        df_swa_k_pool_ = hip_alloc<__hip_bfloat16>(df_elems * df_L_, "df_swa_k_pool");
        df_swa_v_pool_ = hip_alloc<__hip_bfloat16>(df_elems * df_L_, "df_swa_v_pool");
        df_swa_caches_.resize(df_L_);
        for (int i = 0; i < df_L_; ++i) {
            df_swa_caches_[i].window = df_swa_window_;
            df_swa_caches_[i].ring_capacity = df_swa_window_;
            df_swa_caches_[i].n_kv_heads = df_n_kv_;
            df_swa_caches_[i].k = df_swa_k_pool_ + df_elems * i;
            df_swa_caches_[i].v = df_swa_v_pool_ + df_elems * i;
        }

        const int dyn_dim = 2 * df_conv_k_ * df_n_groups_;
        d_tap_pool_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_n_taps_) * max_m_ * H_, "d_tap_pool");
        d_df_concat_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(max_m_) * df_n_taps_ * H_, "d_df_concat");
        d_df_inp_g_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(max_m_) * H_, "d_df_inp_g");
        d_df_kv_inj_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(max_m_) * 2 * df_kv_dim_, "d_df_kv_inj");
        d_df_tokens_ = hip_alloc<int32_t>(df_block_size_, "d_df_tokens");
        d_df_hidden_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * H_, "d_df_hidden");
        d_df_norm_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * H_, "d_df_norm");
        d_df_dyn_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * dyn_dim, "d_df_dyn");
        d_df_conv_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * H_, "d_df_conv");
        d_df_qkv_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * df_qkv_dim_, "d_df_qkv");
        d_df_attn_out_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * df_q_dim_, "d_df_attn_out");
        d_df_proj_ = hip_alloc<__hip_bfloat16>(static_cast<std::size_t>(df_block_size_) * H_, "d_df_proj");
        df_attn_ws_bytes_ = gpu::dflash2_block_attn_workspace_bytes(df_block_size_, df_n_q_, df_n_kv_, head_dim_, df_attn_splits_);
        d_df_attn_ws_ = hip_alloc_bytes(df_attn_ws_bytes_, "d_df_attn_ws");
        d_df_logits_ = hip_alloc<float>(static_cast<std::size_t>(df_block_size_) * V_, "d_df_logits");
        d_df_cand_ids_ = hip_alloc<int32_t>(static_cast<std::size_t>(df_block_size_) * df_top_k_, "d_df_cand_ids");
        d_df_cand_unary_ = hip_alloc<float>(static_cast<std::size_t>(df_block_size_) * df_top_k_, "d_df_cand_unary");
        d_df_scores_ = hip_alloc<float>(static_cast<std::size_t>(df_block_size_) * df_top_k_ * df_top_k_, "d_df_scores");
        d_df_draft_ids_ = hip_alloc<int32_t>(std::max(1, df_block_size_ - 1), "d_df_draft_ids");
        df_sel_ws_bytes_ = gpu::dflash2_selector_workspace_bytes(df_block_size_, df_rank_, df_top_k_);
        d_df_sel_ws_ = hip_alloc_bytes(df_sel_ws_bytes_, "d_df_sel_ws");

        h_draft_ids_ = hip_alloc_pinned<int32_t>(std::max(1, df_block_size_ - 1), "h_draft_ids");
        h_blk_ = hip_alloc_pinned<int32_t>(df_block_size_, "h_blk");
        h_verify_ids_ = hip_alloc_pinned<int32_t>(df_block_size_, "h_verify_ids");
        h_cand_ids_ = hip_alloc_pinned<int32_t>(static_cast<std::size_t>(df_block_size_) * df_top_k_, "h_cand_ids");
        h_cand_scores_ = hip_alloc_pinned<float>(static_cast<std::size_t>(df_block_size_) * df_top_k_ * df_top_k_, "h_cand_scores");
        for (int i = 0; i < df_block_size_; ++i) h_blk_[i] = df_mask_token_;
        h_cand_probs_.resize(df_top_k_);
        h_sorted_k_.resize(df_top_k_);
    }

    // Pre-allocate async profile event pool (avoids per-layer create/sync/destroy drains)
    if (cfg_.profile) {
        profile_events_.reserve(128);
        for (int i = 0; i < 64; ++i) {
            ProfileEventPair p{};
            hip_check(hipEventCreate(&p.e0), "hipEventCreate(e0)");
            hip_check(hipEventCreate(&p.e1), "hipEventCreate(e1)");
            profile_events_.push_back(p);
        }
    }
}

void GlimmerEngine::free_all() noexcept {
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
    }
    if (verify_graph_exec_) {
        (void)hipGraphExecDestroy(verify_graph_exec_);
        verify_graph_exec_ = nullptr;
    }
    if (decode_m1_graph_exec_) {
        (void)hipGraphExecDestroy(decode_m1_graph_exec_);
        decode_m1_graph_exec_ = nullptr;
    }
    if (draft_graph_exec_) {
        (void)hipGraphExecDestroy(draft_graph_exec_);
        draft_graph_exec_ = nullptr;
    }
    for (auto& ev : profile_events_) {
        if (ev.e0) (void)hipEventDestroy(ev.e0);
        if (ev.e1) (void)hipEventDestroy(ev.e1);
    }
    profile_events_.clear();
    profile_events_used_ = 0;

    auto freep = [](auto*& p) {
        if (p) {
            (void)hipFree(p);
            p = nullptr;
        }
    };
    auto free_host = [](auto*& p) {
        if (p) {
            (void)hipHostFree(p);
            p = nullptr;
        }
    };

    freep(swa_k_pool_);
    freep(swa_v_pool_);
    freep(glob_kp_pool_);
    freep(glob_vp_pool_);
    freep(glob_ks_pool_);
    freep(glob_vs_pool_);
    freep(glob_ko_pool_);
    freep(glob_vo_pool_);
    freep(d_tokens_);
    freep(d_hidden_);
    freep(d_q_ready_);
    freep(d_xeven_);
    freep(d_xodd_);
    freep(d_logits_);
    freep(d_argmax_);
    freep(d_ffn_amax_);
    freep(d_topk_chunks_);
    freep(d_topk_out_);
    freep(d_attn_ws_);
    freep(d_splitk_ws_);
    freep(d_graph_state_);

    if (scratch_is_shared_) {
        shared_scratch_bufs_.clear();
        d_qkv_gate_ = nullptr;
        d_proj_ = nullptr;
        d_gate_ = nullptr;
        d_up_ = nullptr;
        d_xq_ = nullptr;
        d_xscale_ = nullptr;
        d_xsum_ = nullptr;
    } else {
        freep(d_qkv_gate_);
        freep(d_proj_);
        freep(d_gate_);
        freep(d_up_);
        freep(d_xq_);
        freep(d_xscale_);
        freep(d_xsum_);
    }

    freep(df_swa_k_pool_);
    freep(df_swa_v_pool_);
    freep(d_tap_pool_);
    freep(d_df_concat_);
    freep(d_df_inp_g_);
    freep(d_df_kv_inj_);
    freep(d_df_tokens_);
    freep(d_df_hidden_);
    freep(d_df_norm_);
    freep(d_df_dyn_);
    freep(d_df_conv_);
    freep(d_df_qkv_);
    freep(d_df_attn_out_);
    freep(d_df_proj_);
    freep(d_df_attn_ws_);
    freep(d_df_logits_);
    freep(d_df_cand_ids_);
    freep(d_df_cand_unary_);
    freep(d_df_scores_);
    freep(d_df_draft_ids_);
    freep(d_df_sel_ws_);

    free_host(h_draft_ids_);
    free_host(h_argmax_);
    free_host(h_m1_tok_);
    free_host(h_topk_out_);
    free_host(h_blk_);
    free_host(h_verify_ids_);
    free_host(h_cand_ids_);
    free_host(h_cand_scores_);
    free_host(h_verify_logits_);
    free_host(h_graph_state_[0]);
    free_host(h_graph_state_[1]);

    if (owned_stream_) {
        (void)hipStreamDestroy(owned_stream_);
        owned_stream_ = nullptr;
        stream_ = nullptr;
    }
}

void GlimmerEngine::warmup_graphs() {
    if (!cfg_.use_hip_graph || cfg_.profile || draft_ == nullptr || df_block_size_ < 2) return;
    if (!verify_graph_exec_) {
        StreamCaptureGuard guard(stream_, "verify begin capture");
        (void)run_target_forward_body(d_tokens_, df_block_size_, 0, &d_graph_state_->start_pos,
                                      true, false, verify_swa_splits_, verify_glob_splits_, nullptr);
        hipGraph_t graph = guard.finish("verify end capture");
        hipError_t err = hipGraphInstantiate(&verify_graph_exec_, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        hip_check(err, "verify graph instantiate");
    }
    if (!draft_graph_exec_) {
        StreamCaptureGuard guard(stream_, "draft begin capture");
        run_draft_body(0, d_df_tokens_, 0, &d_graph_state_->start_pos,
                       0, &d_graph_state_->df_ctx_len, false, nullptr);
        hipGraph_t graph = guard.finish("draft end capture");
        hipError_t err = hipGraphInstantiate(&draft_graph_exec_, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        hip_check(err, "draft graph instantiate");
    }
}

void GlimmerEngine::reset_kv() {
    cur_pos_ = 0;
    if (swa_k_pool_) {
        const std::size_t bytes = static_cast<std::size_t>(swa_ring_capacity_) * n_kv_ * head_dim_ *
                                  sizeof(__hip_bfloat16) * swa_caches_.size();
        hip_check(hipMemsetAsync(swa_k_pool_, 0, bytes, stream_), "reset swa_k");
        hip_check(hipMemsetAsync(swa_v_pool_, 0, bytes, stream_), "reset swa_v");
    }
    if (df_swa_k_pool_) {
        const std::size_t bytes = static_cast<std::size_t>(df_swa_window_) * df_n_kv_ * head_dim_ *
                                  sizeof(__hip_bfloat16) * df_swa_caches_.size();
        hip_check(hipMemsetAsync(df_swa_k_pool_, 0, bytes, stream_), "reset df_swa_k");
        hip_check(hipMemsetAsync(df_swa_v_pool_, 0, bytes, stream_), "reset df_swa_v");
    }
    if (d_ffn_amax_) {
        hip_check(hipMemsetAsync(d_ffn_amax_, 0, static_cast<std::size_t>(max_m_) * sizeof(float), stream_),
                  "reset d_ffn_amax");
    }
    hip_check(hipStreamSynchronize(stream_), "reset_kv sync");
    profile_events_used_ = 0;
}

// -----------------------------------------------------------------------------
// Linear dispatchers (Target W4A8 + DFlash-2 exact W4A16 BF16)
// -----------------------------------------------------------------------------
void GlimmerEngine::linear_fq4_bf16(const FQ4TensorView& W,
                                    const int8_t* x_q,
                                    const int8_t* x_even,
                                    const int8_t* x_odd,
                                    const __half* x_scale,
                                    const int32_t* x_sum,
                                    __hip_bfloat16* y,
                                    int M) {
    const int N = static_cast<int>(W.n);
    const int K = static_cast<int>(W.k);
    const int gs = static_cast<int>(W.group_size);
    const int stride = static_cast<int>(W.packed_row_stride_bytes);

    if (M == 1) {
        hip_check(gpu::gemv_fq4_w4a8_bf16(
                      W.weight_packed, W.weight_scale, W.weight_offset,
                      x_even, x_odd, x_scale, x_sum, y, N, K, gs, stream_, stride),
                  "gemv_fq4_w4a8_bf16");
        return;
    }
    if (M <= 16) {
        // At full 2000 MHz FCLK, down_proj (6656x19968) with BN=64 split_k=2 (208 blocks, 124 VGPR)
        // beats BN=32 split_k=1 (152 VGPR) by ~2.15 ms/52 layers; o_proj uses direct BN=32 sk=1.
        if (N == H_ && K == I_ && (K % 512) == 0 &&
            splitk_ws_bytes_ >= gpu::gemm_fq4_w4a8_m16_splitk_workspace_bytes(M, N, 2)) {
            hip_check(gpu::gemm_fq4_w4a8_m16_splitk_bf16(
                          W.weight_packed, W.weight_scale, W.weight_offset,
                          x_q, x_scale, x_sum, y, M, N, K, gs, 2, 64,
                          d_splitk_ws_, splitk_ws_bytes_, stream_, stride),
                      "gemm_fq4_w4a8_m16_splitk_bf16(down_proj)");
            return;
        }
        hip_check(gpu::gemm_fq4_w4a8_m16_bf16(
                      W.weight_packed, W.weight_scale, W.weight_offset,
                      x_q, x_scale, x_sum, y, M, N, K, gs, stream_, stride),
                  "gemm_fq4_w4a8_m16_bf16");
        return;
    }
    // See PrefillLinearFn contract in engine.hpp regarding stream_ sync for NPU DMA.
    if (prefill_hook_ && prefill_hook_(W, x_q, x_scale, x_sum, y, M, stream_)) {
        return;
    }
    hip_check(gpu::gemm_fq4_w4a8_prefill_bf16(
                  W.weight_packed, W.weight_scale, W.weight_offset,
                  x_q, x_scale, x_sum, y, M, N, K, gs, stream_, stride),
              "gemm_fq4_w4a8_prefill_bf16");
}

void GlimmerEngine::linear_fq4_f32(const FQ4TensorView& W,
                                   const int8_t* x_q,
                                   const int8_t* x_even,
                                   const int8_t* x_odd,
                                   const __half* x_scale,
                                   const int32_t* x_sum,
                                   float* y,
                                   int M) {
    const int N = static_cast<int>(W.n);
    const int K = static_cast<int>(W.k);
    const int gs = static_cast<int>(W.group_size);
    const int stride = static_cast<int>(W.packed_row_stride_bytes);

    if (M == 1) {
        hip_check(gpu::gemv_fq4_w4a8_f32(
                      W.weight_packed, W.weight_scale, W.weight_offset,
                      x_even, x_odd, x_scale, x_sum, y, N, K, gs, stream_, stride),
                  "gemv_fq4_w4a8_f32");
    } else if (M <= 16) {
        hip_check(gpu::gemm_fq4_w4a8_m16_f32(
                      W.weight_packed, W.weight_scale, W.weight_offset,
                      x_q, x_scale, x_sum, y, M, N, K, gs, stream_, stride),
                  "gemm_fq4_w4a8_m16_f32");
    } else {
        hip_check(gpu::gemm_fq4_w4a8_prefill_f32(
                      W.weight_packed, W.weight_scale, W.weight_offset,
                      x_q, x_scale, x_sum, y, M, N, K, gs, stream_, stride),
                  "gemm_fq4_w4a8_prefill_f32");
    }
}

void GlimmerEngine::linear_fq4_w4a16_bf16(const FQ4TensorView& W,
                                          const __hip_bfloat16* x,
                                          __hip_bfloat16* y,
                                          int M) {
    hip_check(gpu::gemm_fq4_w4a16_bf16(
                  W.weight_packed, W.weight_scale, W.weight_offset,
                  x, y, M, static_cast<int>(W.n), static_cast<int>(W.k),
                  static_cast<int>(W.group_size), stream_,
                  static_cast<int>(W.packed_row_stride_bytes),
                  /*split_k=*/0, d_splitk_ws_, splitk_ws_bytes_),
              "gemm_fq4_w4a16_bf16");
}

void GlimmerEngine::linear_fq4_w4a16_f32(const FQ4TensorView& W,
                                         const __hip_bfloat16* x,
                                         float* y,
                                         int M,
                                         float out_mul,
                                         float softcap) {
    hip_check(gpu::gemm_fq4_w4a16_f32(
                  W.weight_packed, W.weight_scale, W.weight_offset,
                  x, y, M, static_cast<int>(W.n), static_cast<int>(W.k),
                  static_cast<int>(W.group_size), stream_,
                  static_cast<int>(W.packed_row_stride_bytes),
                  /*split_k=*/1, nullptr, 0, out_mul, softcap),
              "gemm_fq4_w4a16_f32");
}

// -----------------------------------------------------------------------------
// Exact 52-layer Muse Glimmer 1.5 target forward (graph-capturable body)
// -----------------------------------------------------------------------------
const float* GlimmerEngine::run_target_forward_body(const int32_t* d_tokens,
                                                    int M,
                                                    int start_pos,
                                                    const int32_t* d_start_pos,
                                                    bool compute_all_logits,
                                                    bool apply_logit_softcap,
                                                    int forced_swa_splits,
                                                    int forced_glob_splits,
                                                    GenerationStats* stats) {
    const bool prof = cfg_.profile && stats != nullptr && d_start_pos == nullptr;
    const auto& p = target_.params();
    const float rms_eps = p.rms_norm_eps;
    const float post_eps = p.post_norm_eps;
    const float rope_theta = p.rope_theta;
    const float qk_scale = p.qk_scale_factor;
    const float out_mul = static_cast<float>(p.output_multiplier);
    const float softcap = p.final_logit_softcapping;
    const bool need_even_odd = (M == 1);
    const int n_lm_rows = compute_all_logits ? M : 1;
    const bool lm_eo = (n_lm_rows == 1);

    // A1: embed_tokens lookup + weightless embd_norm
    hip_check(gpu::embd_lookup_norm_bf16(
                  target_v_.embed_tokens.weight_packed,
                  target_v_.embed_tokens.weight_scale,
                  target_v_.embed_tokens.weight_offset,
                  d_tokens, d_hidden_, M, V_, H_,
                  static_cast<int>(target_v_.embed_tokens.group_size),
                  rms_eps, stream_, /*apply_rms_norm=*/true),
              "A1 embd_lookup_norm_bf16");

    int next_tap = 0;
    for (int l = 0; l < L_; ++l) {
        const auto& lv = target_v_.layers[l];

        // Capture DFlash-2 tap BEFORE layer's input_layernorm (g385_dflash_target_input_layer).
        // Uses a compute kernel instead of hipMemcpyAsync(D2D) so the 52-layer verify graph
        // remains ONE unbroken compute graph with zero SDMA / L2 split barriers.
        // For l > 0, the previous layer's fused post_ffn_norm + input_layernorm already wrote
        // exact BF16 d_hidden_ AND quantized d_xq_/d_xscale_/d_xsum_, so capturing d_hidden_ here
        // leaves the quantized pre-attn input intact!
        if (draft_ != nullptr && next_tap < df_n_taps_ && l == df_tap_layers_[next_tap]) {
            __hip_bfloat16* tap_dst = d_tap_pool_ + static_cast<std::size_t>(next_tap) * max_m_ * H_;
            const int64_t n_tap = static_cast<int64_t>(M) * H_;
            const int64_t n_threads = (n_tap >> 3) + 1;
            const unsigned grid = static_cast<unsigned>((n_threads + 255) / 256);
            copy_bf16_vec4_kernel<<<grid, 256, 0, stream_>>>(d_hidden_, tap_dst, n_tap);
            hip_check(hipGetLastError(), "capture DFlash-2 tap");
            ++next_tap;
        }

        // Layer 0 pre-attn RMSNorm (plus_one = true) + INT8 quant; layers 1..L-1 are fused
        // into the previous layer's post_ffn_norm via post_norm_residual_add_rmsnorm_quant_i8_bf16.
        if (l == 0) {
            hip_check(gpu::rmsnorm_quant_i8_bf16(
                          d_hidden_, lv.input_layernorm.data,
                          d_xq_, need_even_odd ? d_xeven_ : nullptr, need_even_odd ? d_xodd_ : nullptr,
                          d_xscale_, d_xsum_, M, H_, group_size_, rms_eps, stream_,
                          lv.input_layernorm.needs_plus_one()),
                      "K1 attn_norm");
        }

        // Stacked qkv_gate_proj [8704, 6656]
        linear_fq4_bf16(lv.qkv_gate_proj, d_xq_, d_xeven_, d_xodd_, d_xscale_, d_xsum_, d_qkv_gate_, M);

        {
            const std::size_t ev = prof ? profile_begin(&stats->attn_ms) : 0;
            const int kv_idx = layer_kv_idx_[l];
            hip_check(gpu::qk_norm_rope_kv_write_bf16(
                          d_qkv_gate_, d_q_ready_,
                          lv.is_global_nope ? nullptr : &swa_caches_[kv_idx],
                          lv.is_global_nope ? &glob_caches_[kv_idx] : nullptr,
                          M, start_pos, n_q_, n_kv_, head_dim_, lv.is_global_nope,
                          rope_theta, qk_scale, rms_eps, qkv_gate_dim_, stream_, d_start_pos),
                      "A2 qk_norm_rope_kv_write");

            const __hip_bfloat16* gate_ptr = d_qkv_gate_ + q_dim_ + 2 * kv_dim_;
            if (lv.is_global_nope) {
                hip_check(gpu::flash_attn_global_gated_quant_i8(
                              d_q_ready_, glob_caches_[kv_idx], gate_ptr, qkv_gate_dim_,
                              d_xq_, need_even_odd ? d_xeven_ : nullptr, need_even_odd ? d_xodd_ : nullptr,
                              d_xscale_, d_xsum_, d_attn_ws_, attn_ws_bytes_,
                              M, start_pos, n_q_, head_dim_, group_size_, forced_glob_splits,
                              gpu::kGlimmerKqScale, nullptr, stream_, d_start_pos),
                          "A3 flash_attn_global");
            } else {
                hip_check(gpu::flash_attn_sliding_gated_quant_i8(
                              d_q_ready_, swa_caches_[kv_idx], gate_ptr, qkv_gate_dim_,
                              d_xq_, need_even_odd ? d_xeven_ : nullptr, need_even_odd ? d_xodd_ : nullptr,
                              d_xscale_, d_xsum_, d_attn_ws_, attn_ws_bytes_,
                              M, start_pos, n_q_, head_dim_, group_size_,
                              gpu::kGlimmerKqScale, nullptr, stream_, forced_swa_splits, d_start_pos),
                          "A3 flash_attn_sliding");
            }
            if (prof) profile_end(ev);
        }

        // o_proj [6656, 4096] (padded stride 2176 B)
        linear_fq4_bf16(lv.o_proj, d_xq_, d_xeven_, d_xodd_, d_xscale_, d_xsum_, d_proj_, M);

        // Fused A4 + K1: Post-attention RMSNorm (eps=1e-8) + residual add -> BF16 d_hidden_
        // followed by Pre-FFN RMSNorm (eps=1e-5) + dynamic INT8 quant.
        hip_check(gpu::post_norm_residual_add_rmsnorm_quant_i8_bf16(
                      d_proj_, d_hidden_,
                      lv.post_attention_layernorm.data,
                      lv.pre_feedforward_layernorm.data,
                      d_hidden_,
                      d_xq_, need_even_odd ? d_xeven_ : nullptr, need_even_odd ? d_xodd_ : nullptr,
                      d_xscale_, d_xsum_, M, H_, group_size_, post_eps, rms_eps,
                      lv.post_attention_layernorm.needs_plus_one(),
                      lv.pre_feedforward_layernorm.needs_plus_one(),
                      stream_),
                  "A4+K1 post_attn_ffn_norm");

        // FFN: separate K4 (124 VGPR, 227 GB/s at 2000 MHz FCLK) + K2 matches fused speed
        // while preserving exact BF16 intermediate rounding before SiLU (100% DFlash-2 == M=1 parity).
        linear_fq4_bf16(lv.mlp_gate_proj, d_xq_, d_xeven_, d_xodd_, d_xscale_, d_xsum_, d_gate_, M);
        linear_fq4_bf16(lv.mlp_up_proj,   d_xq_, d_xeven_, d_xodd_, d_xscale_, d_xsum_, d_up_,   M);

        // K2: Fused SwiGLU + INT8 quant
        hip_check(gpu::swiglu_quant_i8_bf16(
                      d_gate_, d_up_,
                      d_xq_, need_even_odd ? d_xeven_ : nullptr, need_even_odd ? d_xodd_ : nullptr,
                      d_xscale_, d_xsum_, M, I_, group_size_, stream_),
                  "K2 swiglu_quant");

        // mlp.down_proj [6656, 19968]
        linear_fq4_bf16(lv.mlp_down_proj, d_xq_, d_xeven_, d_xodd_, d_xscale_, d_xsum_, d_proj_, M);

        // Fused A4 + K1: Post-FFN RMSNorm + residual add fused with next layer's pre-attn norm
        // (or final_norm on last layer when compute_all_logits || M == 1).
        if (l + 1 < L_) {
            const auto& next_lv = target_v_.layers[l + 1];
            hip_check(gpu::post_norm_residual_add_rmsnorm_quant_i8_bf16(
                          d_proj_, d_hidden_,
                          lv.post_feedforward_layernorm.data,
                          next_lv.input_layernorm.data,
                          d_hidden_,
                          d_xq_, need_even_odd ? d_xeven_ : nullptr, need_even_odd ? d_xodd_ : nullptr,
                          d_xscale_, d_xsum_, M, H_, group_size_, post_eps, rms_eps,
                          lv.post_feedforward_layernorm.needs_plus_one(),
                          next_lv.input_layernorm.needs_plus_one(),
                          stream_),
                      "A4+K1 post_ffn_next_attn_norm");
        } else if (compute_all_logits || M == 1) {
            hip_check(gpu::post_norm_residual_add_rmsnorm_quant_i8_bf16(
                          d_proj_, d_hidden_,
                          lv.post_feedforward_layernorm.data,
                          target_v_.final_norm.data,
                          d_hidden_,
                          d_xq_, lm_eo ? d_xeven_ : nullptr, lm_eo ? d_xodd_ : nullptr,
                          d_xscale_, d_xsum_, M, H_, group_size_, post_eps, rms_eps,
                          lv.post_feedforward_layernorm.needs_plus_one(),
                          target_v_.final_norm.needs_plus_one(),
                          stream_),
                      "A4+K1 post_ffn_final_norm");
        } else {
            hip_check(gpu::post_norm_residual_add_bf16(
                          d_proj_, d_hidden_, lv.post_feedforward_layernorm.data, d_hidden_,
                          M, H_, post_eps, lv.post_feedforward_layernorm.needs_plus_one(), stream_),
                      "A4 post_ffn_norm");
            hip_check(gpu::rmsnorm_quant_i8_bf16(
                          d_hidden_ + static_cast<std::size_t>(M - 1) * H_,
                          target_v_.final_norm.data,
                          d_xq_, d_xeven_, d_xodd_,
                          d_xscale_, d_xsum_, 1, H_, group_size_, rms_eps, stream_,
                          target_v_.final_norm.needs_plus_one()),
                      "K1 final_norm");
        }
    }

    {
        const std::size_t ev = prof ? profile_begin(&stats->lm_head_ms) : 0;
        linear_fq4_f32(target_v_.lm_head, d_xq_, d_xeven_, d_xodd_, d_xscale_, d_xsum_, d_logits_, n_lm_rows);
        if (apply_logit_softcap) {
            hip_check(gpu::logit_scale_softcap_f32(
                          d_logits_, d_logits_, static_cast<int64_t>(n_lm_rows) * V_,
                          out_mul, softcap, stream_),
                      "A5 logit_scale_softcap");
        }
        if (prof) profile_end(ev);
    }

    return d_logits_;
}

const float* GlimmerEngine::forward_target_internal(const int32_t* d_tokens,
                                                    int M,
                                                    int start_pos,
                                                    bool compute_all_logits,
                                                    bool apply_logit_softcap,
                                                    GenerationStats* stats) {
    if (M <= 0 || M > max_m_) throw std::invalid_argument("forward_target: invalid M");
    if (compute_all_logits && M > max_logit_rows_) {
        throw std::invalid_argument("forward_target: compute_all_logits with M > max_logit_rows_");
    }
    if (start_pos < 0 || start_pos + M > cfg_.max_ctx) {
        throw std::runtime_error("Context length exceeded max_ctx=" + std::to_string(cfg_.max_ctx));
    }

    // Use consistent split counts for verify & M=1 shapes so hipGraph == --no-graph bit-exact!
    const bool is_verify_shape = (draft_ != nullptr && df_block_size_ >= 2 &&
                                  M == df_block_size_ && compute_all_logits);
    const bool is_m1_shape = (M == 1 && compute_all_logits);
    const int forced_swa = is_verify_shape ? verify_swa_splits_ : (is_m1_shape ? m1_swa_splits_ : 0);
    const int forced_glob = is_verify_shape ? verify_glob_splits_ : (is_m1_shape ? m1_glob_splits_ : 0);

    if ((is_verify_shape || is_m1_shape) && cfg_.use_hip_graph && !cfg_.profile && d_tokens == d_tokens_) {
        DecodeGraphState* h_gs = h_graph_state_[graph_state_slot_];
        graph_state_slot_ ^= 1;
        h_gs->start_pos = start_pos;
        hip_check(hipMemcpyAsync(d_graph_state_, h_gs, sizeof(DecodeGraphState),
                                 hipMemcpyHostToDevice, stream_),
                  is_verify_shape ? "H2D verify graph state" : "H2D m1 graph state");

        hipGraphExec_t& g_exec = is_verify_shape ? verify_graph_exec_ : decode_m1_graph_exec_;
        if (!g_exec) {
            StreamCaptureGuard guard(stream_, is_verify_shape ? "verify begin capture" : "m1 begin capture");
            (void)run_target_forward_body(d_tokens_, M, 0, &d_graph_state_->start_pos,
                                          true, false, forced_swa, forced_glob, nullptr);
            hipGraph_t graph = guard.finish(is_verify_shape ? "verify end capture" : "m1 end capture");
            hipError_t err = hipGraphInstantiate(&g_exec, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            hip_check(err, is_verify_shape ? "verify graph instantiate" : "m1 graph instantiate");
        }
        hip_check(hipGraphLaunch(g_exec, stream_),
                  is_verify_shape ? "verify graph launch" : "m1 graph launch");
        if (apply_logit_softcap) {
            const auto& p = target_.params();
            hip_check(gpu::logit_scale_softcap_f32(
                          d_logits_, d_logits_, static_cast<int64_t>(M) * V_,
                          static_cast<float>(p.output_multiplier),
                          p.final_logit_softcapping, stream_),
                      "A5 logit_scale_softcap (post-graph)");
        }
        cur_pos_ = start_pos + M;
        return d_logits_;
    }

    const float* res = run_target_forward_body(
        d_tokens, M, start_pos, nullptr, compute_all_logits, apply_logit_softcap,
        forced_swa, forced_glob, stats);
    cur_pos_ = start_pos + M;
    return res;
}

const float* GlimmerEngine::forward_target(const int32_t* d_tokens,
                                           int M,
                                           int start_pos,
                                           bool compute_all_logits,
                                           GenerationStats* stats) {
    return forward_target_internal(d_tokens, M, start_pos, compute_all_logits,
                                   /*apply_logit_softcap=*/true, stats);
}

// -----------------------------------------------------------------------------
// DFlash-2 context KV injection (EXACT W4A16 BF16 + fused kv_proj!)
// -----------------------------------------------------------------------------
void GlimmerEngine::inject_dflash2_context(int start_pos, int M, GenerationStats* stats) {
    if (!draft_ || M <= 0) return;
    if (M > max_m_) throw std::invalid_argument("inject_dflash2_context: M > max_m_");

    const bool prof = cfg_.profile && stats != nullptr;
    const std::size_t ev = prof ? profile_begin(&stats->inject_ms) : 0;
    const float rms_eps = draft_->params().rms_norm_eps;
    const float rope_theta = draft_->params().rope_theta;

    gpu::DFlash2TapPointers taps{};
    for (int i = 0; i < df_n_taps_; ++i) {
        taps.tap[i] = d_tap_pool_ + static_cast<std::size_t>(i) * max_m_ * H_;
    }

    // D1: Concat 5 target hidden states [M, 6656] -> [M, 33280]
    hip_check(gpu::dflash2_extract_concat_bf16(taps, d_df_concat_, M, H_, stream_),
              "D1 dflash2_extract_concat");

    // fc [6656, 33280] — EXACT W4A16 BF16 (no INT8 quant!)
    linear_fq4_w4a16_bf16(draft_v_.fc, d_df_concat_, d_proj_, M);

    // hidden_norm (plus_one = false) -> d_df_inp_g_
    rmsnorm_bf16_only_kernel<<<M, 256, 0, stream_>>>(
        d_proj_, draft_v_.hidden_norm.data, d_df_inp_g_, H_, rms_eps, false);
    hip_check(hipGetLastError(), "df hidden_norm");

    // Fused kv_proj [2048, 6656] (contiguous rows [df_q_dim_ .. df_q_dim_ + 2*df_kv_dim_) of qkv_proj)
    for (int l = 0; l < df_L_; ++l) {
        const auto& lv = draft_v_.layers[l];
        const FQ4TensorView w_kv = lv.qkv_proj.slice_rows(
            static_cast<uint64_t>(df_q_dim_), static_cast<uint64_t>(2 * df_kv_dim_));
        linear_fq4_w4a16_bf16(w_kv, d_df_inp_g_, d_df_kv_inj_, M);

        hip_check(gpu::dflash2_inject_kv_bf16(
                      d_df_kv_inj_, d_df_kv_inj_ + df_kv_dim_,
                      lv.k_norm.data, df_swa_caches_[l],
                      M, start_pos, df_n_kv_, head_dim_, rope_theta, rms_eps, stream_,
                      /*k_stride=*/2 * df_kv_dim_, /*v_stride=*/2 * df_kv_dim_),
                  "D3a dflash2_inject_kv");
    }
    if (prof) profile_end(ev);
}

// -----------------------------------------------------------------------------
// DFlash-2 5-layer block forward (EXACT W4A16 BF16 + fused qkv_proj + graph-capturable)
// -----------------------------------------------------------------------------
void GlimmerEngine::run_draft_body(int32_t anchor_token,
                                   const int32_t* d_anchor_ptr,
                                   int start_pos,
                                   const int32_t* d_start_pos,
                                   int ctx_len,
                                   const int32_t* d_ctx_len,
                                   bool run_greedy_walk,
                                   GenerationStats* stats) {
    (void)stats;
    const auto& dp = draft_->params();
    const int B = df_block_size_;
    const float rms_eps = dp.rms_norm_eps;
    const float rope_theta = dp.rope_theta;
    const float df_out_mul = (cfg_.dflash_logit_scale_override >= 0.0f)
        ? cfg_.dflash_logit_scale_override
        : static_cast<float>(dp.output_multiplier);
    const float df_softcap = (cfg_.dflash_softcap_override >= 0.0f)
        ? cfg_.dflash_softcap_override
        : dp.final_logit_softcapping;
    const int dyn_dim = 2 * df_conv_k_ * df_n_groups_;
    const int64_t nh = static_cast<int64_t>(B) * H_;
    const int64_t ni = static_cast<int64_t>(B) * I_;

    // Reuse target embed_tokens WITHOUT embd_norm (apply_rms_norm = false)
    hip_check(gpu::embd_lookup_norm_bf16(
                  target_v_.embed_tokens.weight_packed,
                  target_v_.embed_tokens.weight_scale,
                  target_v_.embed_tokens.weight_offset,
                  d_df_tokens_, d_df_hidden_, B, V_, H_,
                  static_cast<int>(target_v_.embed_tokens.group_size),
                  rms_eps, stream_, /*apply_rms_norm=*/false),
              "A1 df embd_lookup (no norm)");

    for (int l = 0; l < df_L_; ++l) {
        const auto& lv = draft_v_.layers[l];

        // 1. Pre-attention norm (plus_one = false)
        rmsnorm_bf16_only_kernel<<<B, 256, 0, stream_>>>(
            d_df_hidden_, lv.input_layernorm.data, d_df_norm_, H_, rms_eps, false);
        hip_check(hipGetLastError(), "df attn_norm");

        // 2. Dynamic attention conv projection (BF16, double-buffered BN=16 BK=128) + side=0 conv
        gemm_bf16_tn_wmma_4w_kernel<<<(dyn_dim + 15) / 16, 128, 0, stream_>>>(
            d_df_norm_, lv.attention_conv_proj.data, d_df_dyn_, B, dyn_dim, H_);
        hip_check(hipGetLastError(), "df attn_conv_proj");
        hip_check(gpu::dflash2_conv_bf16(
                      d_df_norm_, d_df_dyn_, lv.attention_conv_base.data, d_df_conv_,
                      1, B, H_, df_conv_k_, df_conv_g_, /*side=*/0, stream_),
                  "D2 attn_conv_in");

        // 3. Fused QKV projection [6144, 6656] — ONE W4A16 BF16 launch!
        linear_fq4_w4a16_bf16(lv.qkv_proj, d_df_conv_, d_df_qkv_, B);

        // 4. Bidirectional block attention reading strided Q|K|V directly (write_block_kv = false!)
        hip_check(gpu::dflash2_block_attn_bf16(
                      d_df_qkv_,
                      d_df_qkv_ + df_q_dim_,
                      d_df_qkv_ + df_q_dim_ + df_kv_dim_,
                      lv.q_norm.data, lv.k_norm.data,
                      df_swa_caches_[l], d_df_attn_out_, d_df_attn_ws_, df_attn_ws_bytes_,
                      B, start_pos, ctx_len, df_n_q_, df_n_kv_, head_dim_,
                      rope_theta, gpu::kGlimmerKqScale, rms_eps, /*write_block_kv=*/false, stream_,
                      /*q_stride=*/df_qkv_dim_, /*k_stride=*/df_qkv_dim_, /*v_stride=*/df_qkv_dim_,
                      /*num_splits=*/df_attn_splits_, d_start_pos, d_ctx_len),
                  "D3 dflash2_block_attn");

        // 5. o_proj [6656, 4096] — W4A16 BF16 (padded stride 2176 B)
        linear_fq4_w4a16_bf16(lv.o_proj, d_df_attn_out_, d_df_proj_, B);

        // 6. side=1 attention conv AFTER o_proj + residual
        hip_check(gpu::dflash2_conv_bf16(
                      d_df_proj_, d_df_dyn_, lv.attention_conv_base.data, d_df_conv_,
                      1, B, H_, df_conv_k_, df_conv_g_, /*side=*/1, stream_),
                  "D2 attn_conv_out");
        residual_add_bf16_kernel<<<(nh + 255) / 256, 256, 0, stream_>>>(
            d_df_hidden_, d_df_conv_, d_df_hidden_, nh);
        hip_check(hipGetLastError(), "df attn residual");

        // 7. Pre-FFN norm (stored as post_attention_layernorm in Qwen3 DFlash-2, plus_one = false)
        rmsnorm_bf16_only_kernel<<<B, 256, 0, stream_>>>(
            d_df_hidden_, lv.post_attention_layernorm.data, d_df_norm_, H_, rms_eps, false);
        hip_check(hipGetLastError(), "df ffn_norm");

        // 8. Dynamic MLP conv projection (BF16, double-buffered BN=16 BK=128) + side=0 conv
        gemm_bf16_tn_wmma_4w_kernel<<<(dyn_dim + 15) / 16, 128, 0, stream_>>>(
            d_df_norm_, lv.mlp_conv_proj.data, d_df_dyn_, B, dyn_dim, H_);
        hip_check(hipGetLastError(), "df mlp_conv_proj");
        hip_check(gpu::dflash2_conv_bf16(
                      d_df_norm_, d_df_dyn_, lv.mlp_conv_base.data, d_df_conv_,
                      1, B, H_, df_conv_k_, df_conv_g_, /*side=*/0, stream_),
                  "D2 mlp_conv_in");

        // 9. Exact W4A16 BF16 SwiGLU MLP (zero INT8 quant!)
        linear_fq4_w4a16_bf16(lv.mlp_gate_proj, d_df_conv_, d_gate_, B);
        linear_fq4_w4a16_bf16(lv.mlp_up_proj,   d_df_conv_, d_up_,   B);
        swiglu_bf16_kernel<<<(ni + 255) / 256, 256, 0, stream_>>>(d_gate_, d_up_, d_gate_, ni);
        hip_check(hipGetLastError(), "df swiglu_bf16");
        linear_fq4_w4a16_bf16(lv.mlp_down_proj, d_gate_, d_df_proj_, B);

        // 10. side=1 MLP conv AFTER down_proj + residual
        hip_check(gpu::dflash2_conv_bf16(
                      d_df_proj_, d_df_dyn_, lv.mlp_conv_base.data, d_df_conv_,
                      1, B, H_, df_conv_k_, df_conv_g_, /*side=*/1, stream_),
                  "D2 mlp_conv_out");
        residual_add_bf16_kernel<<<(nh + 255) / 256, 256, 0, stream_>>>(
            d_df_hidden_, d_df_conv_, d_df_hidden_, nh);
        hip_check(hipGetLastError(), "df ffn residual");
    }

    // Final norm (plus_one = false) + shared target lm_head in W4A16 BF16!
    rmsnorm_bf16_only_kernel<<<B, 256, 0, stream_>>>(
        d_df_hidden_, draft_v_.final_norm.data, d_df_norm_, H_, rms_eps, false);
    hip_check(hipGetLastError(), "df final_norm");

    // Selector only reads positions 1..B-1 (row 0 is never read): run M=B-1 with fused softcap!
    if (B > 1) {
        linear_fq4_w4a16_f32(target_v_.lm_head, d_df_norm_ + H_, d_df_logits_ + V_,
                             B - 1, df_out_mul, df_softcap);
    }

    // D4: Selector lattice (keep greedy walk outside graph so one graph serves greedy & stochastic!)
    hip_check(gpu::dflash2_selector_lattice(
                  d_df_logits_, d_df_norm_,
                  draft_v_.selector_hidden_proj.data,
                  draft_v_.selector_prev_codebook.data,
                  draft_v_.selector_next_codebook.data,
                  anchor_token,
                  d_df_cand_ids_, d_df_cand_unary_, d_df_scores_,
                  run_greedy_walk ? d_df_draft_ids_ : nullptr,
                  d_df_sel_ws_, df_sel_ws_bytes_,
                  B, V_, H_, df_rank_, df_top_k_, false, 0.0f, stream_, d_anchor_ptr),
              "D4 dflash2_selector_lattice");
}

void GlimmerEngine::draft_dflash2_block(int32_t anchor_token,
                                        int start_pos,
                                        int ctx_len,
                                        std::vector<int32_t>& out_draft_ids,
                                        GenerationStats* stats) {
    if (!draft_) return;
    if (anchor_token < 0 || anchor_token >= V_) {
        throw std::invalid_argument("draft_dflash2_block: anchor_token out of vocab range");
    }
    if (start_pos < 0) {
        throw std::invalid_argument("draft_dflash2_block: start_pos must be >= 0");
    }
    if (ctx_len < 0) {
        throw std::invalid_argument("draft_dflash2_block: ctx_len must be >= 0");
    }
    const bool prof = cfg_.profile && stats != nullptr;
    const std::size_t ev = prof ? profile_begin(&stats->draft_ms) : 0;

    const int B = df_block_size_;
    const int clamped_ctx = std::min(ctx_len, std::min(start_pos, df_swa_window_));

    // Reuse pinned h_blk_ (mask tokens already initialized in ctor)
    h_blk_[0] = anchor_token;
    hip_check(hipMemcpyAsync(d_df_tokens_, h_blk_, static_cast<std::size_t>(B) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_),
              "H2D df_tokens");

    if (cfg_.use_hip_graph && !cfg_.profile) {
        DecodeGraphState* h_gs = h_graph_state_[graph_state_slot_];
        graph_state_slot_ ^= 1;
        h_gs->start_pos = start_pos;
        h_gs->df_ctx_len = clamped_ctx;
        hip_check(hipMemcpyAsync(d_graph_state_, h_gs, sizeof(DecodeGraphState),
                                 hipMemcpyHostToDevice, stream_),
                  "H2D draft graph state");
        if (!draft_graph_exec_) {
            StreamCaptureGuard guard(stream_, "draft begin capture");
            run_draft_body(0, d_df_tokens_, 0, &d_graph_state_->start_pos,
                           0, &d_graph_state_->df_ctx_len, false, nullptr);
            hipGraph_t graph = guard.finish("draft end capture");
            hipError_t err = hipGraphInstantiate(&draft_graph_exec_, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            hip_check(err, "draft graph instantiate");
        }
        hip_check(hipGraphLaunch(draft_graph_exec_, stream_), "draft graph launch");
        if (B > 1) {
            df_greedy_walk_kernel<<<1, 32, 0, stream_>>>(
                d_df_cand_ids_, d_df_scores_, d_df_draft_ids_, B, df_top_k_);
            hip_check(hipGetLastError(), "df_greedy_walk");
        }
    } else {
        run_draft_body(anchor_token, nullptr, start_pos, nullptr, clamped_ctx, nullptr, true, stats);
    }

    if (prof) profile_end(ev);

    out_draft_ids.resize(std::max(0, B - 1));
    if (B > 1) {
        hip_check(hipMemcpyAsync(h_draft_ids_, d_df_draft_ids_,
                                 static_cast<std::size_t>(B - 1) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream_),
                  "D2H draft_ids");
        hip_check(hipStreamSynchronize(stream_), "draft_dflash2_block sync");
        if (prof) flush_profile_events();
        std::copy(h_draft_ids_, h_draft_ids_ + (B - 1), out_draft_ids.begin());
    }
}

// -----------------------------------------------------------------------------
// Sampling (preallocated buffers + fast threshold top-p avoiding O(V log V) sort)
// -----------------------------------------------------------------------------
void GlimmerEngine::compute_target_probs(const float* h_logits,
                                         const SamplingParams& sp,
                                         std::vector<double>& probs_out,
                                         std::vector<int32_t>& keep_idx_out) {
    probs_out.clear();
    keep_idx_out.clear();

    const int V = V_;
    const double inv_t = 1.0 / static_cast<double>(sp.temperature);

    // Find global max logit
    float max_l = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) max_l = std::max(max_l, h_logits[i]);

    if (sp.top_k > 0 && sp.top_k < V) {
        const int k = sp.top_k;
        h_top_idx_.resize(V);
        std::iota(h_top_idx_.begin(), h_top_idx_.end(), 0);
        std::partial_sort(h_top_idx_.begin(), h_top_idx_.begin() + k, h_top_idx_.end(),
                          [&](int32_t a, int32_t b) {
                              return (h_logits[a] != h_logits[b]) ? (h_logits[a] > h_logits[b]) : (a < b);
                          });
        probs_out.resize(k);
        keep_idx_out.resize(k);
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            const int32_t id = h_top_idx_[i];
            keep_idx_out[i] = id;
            const double e = std::exp(static_cast<double>(h_logits[id] - max_l) * inv_t);
            probs_out[i] = e;
            sum += e;
        }
        const double inv_s = 1.0 / sum;
        for (double& pr : probs_out) pr *= inv_s;

        if (sp.top_p < 1.0f) {
            const double target_p = std::max(0.0, static_cast<double>(sp.top_p));
            double cdf = 0.0;
            std::size_t n_keep = probs_out.size();
            for (std::size_t i = 0; i < probs_out.size(); ++i) {
                cdf += probs_out[i];
                if (cdf >= target_p) {
                    n_keep = i + 1;
                    break;
                }
            }
            n_keep = std::max<std::size_t>(1, n_keep);
            probs_out.resize(n_keep);
            keep_idx_out.resize(n_keep);
            double ren = 0.0;
            for (double pr : probs_out) ren += pr;
            const double inv_r = 1.0 / ren;
            for (double& pr : probs_out) pr *= inv_r;
        }
        return;
    }

    // No top_k: compute full softmax probabilities once in O(V)
    h_probs_.resize(V);
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        const double e = std::exp(static_cast<double>(h_logits[i] - max_l) * inv_t);
        h_probs_[i] = e;
        sum += e;
    }
    const double inv_s = 1.0 / sum;
    for (int i = 0; i < V; ++i) h_probs_[i] *= inv_s;

    if (sp.top_p >= 1.0f) {
        probs_out = h_probs_;
        keep_idx_out.resize(V);
        std::iota(keep_idx_out.begin(), keep_idx_out.end(), 0);
        return;
    }

    // Fast exact threshold selection for top_p: avoids O(V log V) full sort!
    const double target_p = std::max(0.0, static_cast<double>(sp.top_p));
    static constexpr double kThresholds[3] = {1e-3, 1e-5, 0.0};
    for (double thr : kThresholds) {
        keep_idx_out.clear();
        double mass = 0.0;
        for (int i = 0; i < V; ++i) {
            if (h_probs_[i] >= thr) {
                keep_idx_out.push_back(i);
                mass += h_probs_[i];
            }
        }
        if ((!keep_idx_out.empty() && mass >= target_p + 1e-12) || thr == 0.0) {
            std::sort(keep_idx_out.begin(), keep_idx_out.end(),
                      [&](int32_t a, int32_t b) {
                          return (h_probs_[a] != h_probs_[b]) ? (h_probs_[a] > h_probs_[b]) : (a < b);
                      });
            double cdf = 0.0;
            std::size_t n_keep = keep_idx_out.size();
            for (std::size_t i = 0; i < keep_idx_out.size(); ++i) {
                cdf += h_probs_[keep_idx_out[i]];
                if (cdf >= target_p) {
                    n_keep = i + 1;
                    break;
                }
            }
            n_keep = std::max<std::size_t>(1, n_keep);
            keep_idx_out.resize(n_keep);
            probs_out.resize(n_keep);
            double ren = 0.0;
            for (std::size_t i = 0; i < n_keep; ++i) {
                probs_out[i] = h_probs_[keep_idx_out[i]];
                ren += probs_out[i];
            }
            const double inv_r = 1.0 / ren;
            for (double& pr : probs_out) pr *= inv_r;
            return;
        }
    }
}

void GlimmerEngine::compute_target_probs_from_topk(const TopKEntry* topk,
                                                   int k,
                                                   const SamplingParams& sp,
                                                   std::vector<double>& probs_out,
                                                   std::vector<int32_t>& keep_idx_out) {
    probs_out.clear();
    keep_idx_out.clear();
    probs_out.reserve(k);
    keep_idx_out.reserve(k);
    for (int i = 0; i < k; ++i) {
        if (topk[i].id < 0 || topk[i].id >= V_ || !std::isfinite(topk[i].logit)) continue;
        keep_idx_out.push_back(topk[i].id);
        probs_out.push_back(static_cast<double>(topk[i].logit));
    }
    if (keep_idx_out.empty()) {
        keep_idx_out.push_back(0);
        probs_out.push_back(1.0);
        return;
    }
    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    const double max_l = probs_out[0];
    double sum = 0.0;
    for (double& pr : probs_out) {
        const double e = std::exp((pr - max_l) * inv_t);
        pr = e;
        sum += e;
    }
    const double inv_s = 1.0 / sum;
    for (double& pr : probs_out) pr *= inv_s;

    if (sp.top_p < 1.0f) {
        const double target_p = std::max(0.0, static_cast<double>(sp.top_p));
        double cdf = 0.0;
        std::size_t n_keep = probs_out.size();
        for (std::size_t i = 0; i < probs_out.size(); ++i) {
            cdf += probs_out[i];
            if (cdf >= target_p) {
                n_keep = i + 1;
                break;
            }
        }
        n_keep = std::max<std::size_t>(1, n_keep);
        probs_out.resize(n_keep);
        keep_idx_out.resize(n_keep);
        double ren = 0.0;
        for (double pr : probs_out) ren += pr;
        const double inv_r = 1.0 / ren;
        for (double& pr : probs_out) pr *= inv_r;
    }
}

int32_t GlimmerEngine::sample_from_probs(const std::vector<double>& probs,
                                         const std::vector<int32_t>& keep_idx,
                                         uint64_t& rng) {
    const double u = next_uniform(rng);
    double acc = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u < acc) return keep_idx[i];
    }
    return keep_idx.back();
}

int32_t GlimmerEngine::sample_token(const float* h_logits,
                                    const SamplingParams& sp) {
    if (sp.temperature <= 0.0f) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = 0;
        for (int i = 0; i < V_; ++i) {
            if (h_logits[i] > best_v) {
                best_v = h_logits[i];
                best_i = i;
            }
        }
        return best_i;
    }
    std::vector<double> probs;
    std::vector<int32_t> keep_idx;
    compute_target_probs(h_logits, sp, probs, keep_idx);
    return sample_from_probs(probs, keep_idx, rng_state_);
}

// -----------------------------------------------------------------------------
// End-to-end generation loop (prefill + unassisted OR lossless DFlash-2 decode)
// -----------------------------------------------------------------------------
std::vector<int32_t> GlimmerEngine::generate(const std::vector<int32_t>& prompt_ids,
                                             int max_new_tokens,
                                             const SamplingParams& sp,
                                             const std::vector<int32_t>& stop_tokens,
                                             GenerationStats* stats,
                                             std::function<bool(int32_t)> token_cb) {
    if (prompt_ids.empty()) throw std::invalid_argument("generate: prompt_ids is empty");
    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= V_) {
            throw std::invalid_argument("generate: prompt token ID out of vocab range: " + std::to_string(id));
        }
    }
    if (stats) *stats = GenerationStats{};
    if (max_new_tokens <= 0) return {};

    reset_kv();
    rng_state_ = sp.seed;
    df_rng_state_ = sp.seed ^ 0x85ebca6bull;
    if (stats) stats->prompt_tokens = static_cast<int>(prompt_ids.size());

    auto is_stop = [&](int32_t id) {
        return std::find(stop_tokens.begin(), stop_tokens.end(), id) != stop_tokens.end();
    };

    const bool greedy = (sp.temperature <= 0.0f);
    const bool use_df = has_dflash2() && (df_block_size_ >= 2);
    const float out_mul = static_cast<float>(target_.params().output_multiplier);
    const float softcap = target_.params().final_logit_softcapping;
    const bool greedy_skip_softcap = (out_mul > 0.0f && softcap >= 0.0f);
    const bool use_gpu_topk = (!greedy && sp.top_k > 0 && sp.top_k <= kMaxGpuTopK && sp.top_k <= V_);
    const bool skip_softcap_in_fwd = (greedy && greedy_skip_softcap) || use_gpu_topk;

    // 1. Chunked Prefill
    const auto t_pf0 = std::chrono::steady_clock::now();
    const int P = static_cast<int>(prompt_ids.size());
    int pos = 0;
    const float* last_logits = nullptr;
    while (pos < P) {
        const int chunk = std::min(cfg_.prefill_chunk_size, P - pos);
        const bool is_last_chunk = (pos + chunk == P);
        hip_check(hipMemcpyAsync(d_tokens_, prompt_ids.data() + pos,
                                 static_cast<std::size_t>(chunk) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_),
                  "H2D prefill chunk");
        const bool apply_sc = is_last_chunk ? !skip_softcap_in_fwd : false;
        last_logits = forward_target_internal(d_tokens_, chunk, pos,
                                              /*compute_all_logits=*/false, apply_sc, stats);
        if (use_df) {
            inject_dflash2_context(pos, chunk, stats);
        }
        pos += chunk;
        if (!is_last_chunk) last_logits = nullptr;
    }

    int32_t next_tok = 0;
    std::vector<double> target_probs;
    std::vector<int32_t> target_keep;
    if (greedy) {
        argmax_f32_rows_kernel<<<1, 256, 0, stream_>>>(last_logits, d_argmax_, V_);
        hip_check(hipGetLastError(), "argmax prefill");
        hip_check(hipMemcpyAsync(h_argmax_, d_argmax_, sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream_),
                  "D2H argmax prefill");
        hip_check(hipStreamSynchronize(stream_), "prefill sync");
        next_tok = h_argmax_[0];
    } else if (use_gpu_topk) {
        hip_check(extract_topk_softcap_rows(last_logits, d_topk_out_, 1, V_, sp.top_k,
                                            out_mul, softcap, d_topk_chunks_, stream_),
                  "extract_topk prefill");
        hip_check(hipMemcpyAsync(h_topk_out_, d_topk_out_,
                                 static_cast<std::size_t>(sp.top_k) * sizeof(TopKEntry),
                                 hipMemcpyDeviceToHost, stream_),
                  "D2H topk prefill");
        hip_check(hipStreamSynchronize(stream_), "prefill sync");
        compute_target_probs_from_topk(h_topk_out_, sp.top_k, sp, target_probs, target_keep);
        next_tok = sample_from_probs(target_probs, target_keep, rng_state_);
    } else {
        hip_check(hipMemcpyAsync(h_logits_.data(), last_logits, static_cast<std::size_t>(V_) * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_),
                  "D2H prefill logits");
        hip_check(hipStreamSynchronize(stream_), "prefill sync");
        next_tok = sample_token(h_logits_.data(), sp);
    }
    if (cfg_.profile && stats) flush_profile_events();
    const auto t_pf1 = std::chrono::steady_clock::now();
    if (stats) stats->prefill_ms += elapsed_ms(t_pf0, t_pf1);

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    generated.push_back(next_tok);
    if (stats) stats->generated_tokens = 1;
    if (token_cb && !token_cb(next_tok)) return generated;
    if (is_stop(next_tok) || static_cast<int>(generated.size()) >= max_new_tokens) return generated;

    // 2. Decode loop
    const auto t_dec0 = std::chrono::steady_clock::now();
    int32_t anchor = next_tok;
    std::vector<int32_t> draft_ids;
    std::vector<std::vector<CandidateDistEntry>> draft_q;

    while (static_cast<int>(generated.size()) < max_new_tokens && pos < cfg_.max_ctx) {
        if (use_df && pos + df_block_size_ <= cfg_.max_ctx) {
            if (stats) stats->draft_cycles++;
            const int B = df_block_size_;
            const int n_draft = B - 1;
            const int clamped_ctx = std::min(pos, df_swa_window_);

            if (greedy) {
                // Fast deterministic greedy draft + verify (skips monotonic softcap!)
                draft_dflash2_block(anchor, pos, pos, draft_ids, stats);
                if (stats) stats->total_drafted += n_draft;

                h_verify_ids_[0] = anchor;
                for (int i = 0; i < n_draft; ++i) h_verify_ids_[i + 1] = draft_ids[i];
                hip_check(hipMemcpyAsync(d_tokens_, h_verify_ids_,
                                         static_cast<std::size_t>(B) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream_),
                          "H2D verify block");

                const bool prof = cfg_.profile && stats != nullptr;
                const std::size_t vev = prof ? profile_begin(&stats->target_verify_ms) : 0;
                const float* v_logits = forward_target_internal(
                    d_tokens_, B, pos, /*compute_all_logits=*/true,
                    /*apply_logit_softcap=*/!greedy_skip_softcap, stats);
                argmax_f32_rows_kernel<<<B, 256, 0, stream_>>>(v_logits, d_argmax_, V_);
                hip_check(hipGetLastError(), "argmax verify");
                hip_check(hipMemcpyAsync(h_argmax_, d_argmax_,
                                         static_cast<std::size_t>(B) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_),
                          "D2H argmax verify");
                if (prof) profile_end(vev);
                hip_check(hipStreamSynchronize(stream_), "verify sync");
                if (prof) flush_profile_events();

                int n_accepted = 0;
                int n_committed = 0;
                bool stopped = false;
                int32_t new_anchor = anchor;
                for (int i = 0; i < n_draft; ++i) {
                    const int32_t pred = h_argmax_[i];
                    generated.push_back(pred);
                    if (stats) { stats->generated_tokens++; stats->decode_tokens++; }
                    if (token_cb && !token_cb(pred)) { stopped = true; n_committed = i + 1; break; }
                    if (is_stop(pred) || static_cast<int>(generated.size()) >= max_new_tokens) {
                        stopped = true;
                        n_committed = i + 1;
                        break;
                    }
                    if (pred == draft_ids[i]) {
                        ++n_accepted;
                    } else {
                        new_anchor = pred;
                        n_committed = i + 1;
                        break;
                    }
                }
                if (!stopped && n_accepted == n_draft) {
                    const int32_t bonus = h_argmax_[B - 1];
                    generated.push_back(bonus);
                    if (stats) { stats->generated_tokens++; stats->decode_tokens++; }
                    if (token_cb && !token_cb(bonus)) stopped = true;
                    if (is_stop(bonus) || static_cast<int>(generated.size()) >= max_new_tokens) stopped = true;
                    new_anchor = bonus;
                    n_committed = B;
                }
                if (stats) stats->total_accepted += n_accepted;

                if (!stopped && n_committed > 0 &&
                    static_cast<int>(generated.size()) < max_new_tokens &&
                    pos + n_committed + df_block_size_ <= cfg_.max_ctx) {
                    inject_dflash2_context(pos, n_committed, stats);
                }
                pos += n_committed;
                cur_pos_ = pos;
                anchor = new_anchor;
                if (stopped) break;
            } else {
                // Lossless stochastic speculative decoding (llama.cpp speculative.cpp:1778-1841)
                if (!use_gpu_topk && !h_verify_logits_) {
                    h_verify_logits_ = hip_alloc_pinned<float>(
                        static_cast<std::size_t>(B) * V_, "h_verify_logits");
                }

                const bool prof = cfg_.profile && stats != nullptr;
                const std::size_t dev = prof ? profile_begin(&stats->draft_ms) : 0;
                h_blk_[0] = anchor;
                hip_check(hipMemcpyAsync(d_df_tokens_, h_blk_, static_cast<std::size_t>(B) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream_),
                          "H2D df_tokens (stoch)");

                if (cfg_.use_hip_graph && !cfg_.profile) {
                    DecodeGraphState* h_gs = h_graph_state_[graph_state_slot_];
                    graph_state_slot_ ^= 1;
                    h_gs->start_pos = pos;
                    h_gs->df_ctx_len = clamped_ctx;
                    hip_check(hipMemcpyAsync(d_graph_state_, h_gs, sizeof(DecodeGraphState),
                                             hipMemcpyHostToDevice, stream_),
                              "H2D draft graph state");
                    if (!draft_graph_exec_) {
                        StreamCaptureGuard guard(stream_, "draft begin capture");
                        run_draft_body(0, d_df_tokens_, 0, &d_graph_state_->start_pos,
                                       0, &d_graph_state_->df_ctx_len, false, nullptr);
                        hipGraph_t graph = guard.finish("draft end capture");
                        hipError_t err = hipGraphInstantiate(&draft_graph_exec_, graph, nullptr, nullptr, 0);
                        (void)hipGraphDestroy(graph);
                        hip_check(err, "draft graph instantiate");
                    }
                    hip_check(hipGraphLaunch(draft_graph_exec_, stream_), "draft graph launch");
                } else {
                    run_draft_body(anchor, nullptr, pos, nullptr, clamped_ctx, nullptr, false, stats);
                }
                if (prof) profile_end(dev);

                hip_check(hipMemcpyAsync(h_cand_ids_, d_df_cand_ids_,
                                         static_cast<std::size_t>(B) * df_top_k_ * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_),
                          "D2H cand_ids");
                hip_check(hipMemcpyAsync(h_cand_scores_, d_df_scores_,
                                         static_cast<std::size_t>(B) * df_top_k_ * df_top_k_ * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_),
                          "D2H cand_scores");
                hip_check(hipStreamSynchronize(stream_), "draft stoch sync");
                if (prof) flush_profile_events();

                // Sample draft token chain + candidate proposal distributions q_i sorted by token ID
                draft_ids.resize(n_draft);
                draft_q.resize(n_draft);
                int pred_slot = 0;
                const double inv_t = 1.0 / static_cast<double>(sp.temperature);
                for (int step = 1; step < B; ++step) {
                    const int32_t* row_ids = h_cand_ids_ + step * df_top_k_;
                    const float* row_scores = h_cand_scores_ + (step * df_top_k_ + pred_slot) * df_top_k_;

                    int argmax_k = 0;
                    for (int k = 1; k < df_top_k_; ++k) {
                        if (row_scores[k] > row_scores[argmax_k]) argmax_k = k;
                    }
                    double sum_q = 0.0;
                    for (int k = 0; k < df_top_k_; ++k) {
                        h_cand_probs_[k] = std::exp(static_cast<double>(row_scores[k] - row_scores[argmax_k]) * inv_t);
                        sum_q += h_cand_probs_[k];
                    }
                    const double inv_q = 1.0 / sum_q;
                    for (int k = 0; k < df_top_k_; ++k) h_cand_probs_[k] *= inv_q;

                    for (int k = 0; k < df_top_k_; ++k) h_sorted_k_[k] = k;
                    std::sort(h_sorted_k_.begin(), h_sorted_k_.end(),
                              [row_ids](int32_t a, int32_t b) { return row_ids[a] < row_ids[b]; });

                    double u = next_uniform(df_rng_state_);
                    pred_slot = argmax_k;
                    for (int32_t k : h_sorted_k_) {
                        u -= h_cand_probs_[k];
                        if (u < 0.0) {
                            pred_slot = k;
                            break;
                        }
                    }

                    auto& q_vec = draft_q[step - 1];
                    q_vec.resize(df_top_k_);
                    for (int k = 0; k < df_top_k_; ++k) {
                        q_vec[k] = {row_ids[k], h_cand_probs_[k]};
                    }
                    draft_ids[step - 1] = row_ids[pred_slot];
                }
                if (stats) stats->total_drafted += n_draft;

                // Target verify forward (M = B): GPU top-k (8 KB D2H) or full-vocab fallback (12.9 MB D2H)
                h_verify_ids_[0] = anchor;
                for (int i = 0; i < n_draft; ++i) h_verify_ids_[i + 1] = draft_ids[i];
                hip_check(hipMemcpyAsync(d_tokens_, h_verify_ids_,
                                         static_cast<std::size_t>(B) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream_),
                          "H2D verify block (stoch)");

                const std::size_t vev = prof ? profile_begin(&stats->target_verify_ms) : 0;
                const float* v_logits = forward_target_internal(
                    d_tokens_, B, pos, /*compute_all_logits=*/true,
                    /*apply_logit_softcap=*/!use_gpu_topk, stats);
                if (use_gpu_topk) {
                    hip_check(extract_topk_softcap_rows(v_logits, d_topk_out_, B, V_, sp.top_k,
                                                        out_mul, softcap, d_topk_chunks_, stream_),
                              "extract_topk verify");
                    hip_check(hipMemcpyAsync(h_topk_out_, d_topk_out_,
                                             static_cast<std::size_t>(B) * sp.top_k * sizeof(TopKEntry),
                                             hipMemcpyDeviceToHost, stream_),
                              "D2H verify topk");
                } else {
                    hip_check(hipMemcpyAsync(h_verify_logits_, v_logits,
                                             static_cast<std::size_t>(B) * V_ * sizeof(float),
                                             hipMemcpyDeviceToHost, stream_),
                              "D2H verify logits");
                }
                if (prof) profile_end(vev);
                hip_check(hipStreamSynchronize(stream_), "verify stoch sync");
                if (prof) flush_profile_events();

                // Exact rejection sampling: accept w.p. min(1, p_i(d_i) / q_i(d_i)),
                // else resample from normalized residual max(0, p_i - q_i).
                int n_accepted = 0;
                int n_committed = 0;
                bool stopped = false;
                int32_t new_anchor = anchor;

                for (int i = 0; i < n_draft; ++i) {
                    if (use_gpu_topk) {
                        compute_target_probs_from_topk(
                            h_topk_out_ + static_cast<std::size_t>(i) * sp.top_k,
                            sp.top_k, sp, target_probs, target_keep);
                    } else {
                        const float* row_l = h_verify_logits_ + static_cast<std::size_t>(i) * V_;
                        compute_target_probs(row_l, sp, target_probs, target_keep);
                    }

                    const int32_t d_tok = draft_ids[i];
                    double p_d = 0.0;
                    for (std::size_t j = 0; j < target_keep.size(); ++j) {
                        if (target_keep[j] == d_tok) {
                            p_d = target_probs[j];
                            break;
                        }
                    }
                    double q_d = 0.0;
                    for (const auto& entry : draft_q[i]) {
                        if (entry.id == d_tok) {
                            q_d = entry.prob;
                            break;
                        }
                    }

                    const double r = next_uniform(rng_state_);
                    if (q_d > 0.0 && r < std::min(1.0, p_d / q_d)) {
                        // Accept drafted token!
                        ++n_accepted;
                        generated.push_back(d_tok);
                        if (stats) { stats->generated_tokens++; stats->decode_tokens++; }
                        if (token_cb && !token_cb(d_tok)) { stopped = true; n_committed = i + 1; break; }
                        if (is_stop(d_tok) || static_cast<int>(generated.size()) >= max_new_tokens) {
                            stopped = true;
                            n_committed = i + 1;
                            break;
                        }
                    } else {
                        // Reject: sample from normalized max(0, p_i - q_i)
                        h_res_probs_.resize(target_probs.size());
                        h_res_idx_ = target_keep;
                        double res_sum = 0.0;
                        for (std::size_t j = 0; j < target_keep.size(); ++j) {
                            double qv = 0.0;
                            const int32_t tid = target_keep[j];
                            for (const auto& entry : draft_q[i]) {
                                if (entry.id == tid) {
                                    qv = entry.prob;
                                    break;
                                }
                            }
                            const double diff = std::max(0.0, target_probs[j] - qv);
                            h_res_probs_[j] = diff;
                            res_sum += diff;
                        }
                        int32_t corr = 0;
                        if (res_sum > 0.0) {
                            const double inv_r = 1.0 / res_sum;
                            for (double& v : h_res_probs_) v *= inv_r;
                            corr = sample_from_probs(h_res_probs_, h_res_idx_, rng_state_);
                        } else {
                            corr = sample_from_probs(target_probs, target_keep, rng_state_);
                        }
                        generated.push_back(corr);
                        if (stats) { stats->generated_tokens++; stats->decode_tokens++; }
                        if (token_cb && !token_cb(corr)) stopped = true;
                        if (is_stop(corr) || static_cast<int>(generated.size()) >= max_new_tokens) stopped = true;
                        new_anchor = corr;
                        n_committed = i + 1;
                        break;
                    }
                }

                if (!stopped && n_accepted == n_draft) {
                    if (use_gpu_topk) {
                        compute_target_probs_from_topk(
                            h_topk_out_ + static_cast<std::size_t>(B - 1) * sp.top_k,
                            sp.top_k, sp, target_probs, target_keep);
                    } else {
                        const float* bonus_l = h_verify_logits_ + static_cast<std::size_t>(B - 1) * V_;
                        compute_target_probs(bonus_l, sp, target_probs, target_keep);
                    }
                    const int32_t bonus = sample_from_probs(target_probs, target_keep, rng_state_);
                    generated.push_back(bonus);
                    if (stats) { stats->generated_tokens++; stats->decode_tokens++; }
                    if (token_cb && !token_cb(bonus)) stopped = true;
                    if (is_stop(bonus) || static_cast<int>(generated.size()) >= max_new_tokens) stopped = true;
                    new_anchor = bonus;
                    n_committed = B;
                }
                if (stats) stats->total_accepted += n_accepted;

                if (!stopped && n_committed > 0 &&
                    static_cast<int>(generated.size()) < max_new_tokens &&
                    pos + n_committed + df_block_size_ <= cfg_.max_ctx) {
                    inject_dflash2_context(pos, n_committed, stats);
                }
                pos += n_committed;
                cur_pos_ = pos;
                anchor = new_anchor;
                if (stopped) break;
            }
        } else {
            // Unassisted M=1 target decode step (hipGraph-captured when use_hip_graph && !profile!)
            *h_m1_tok_ = anchor;
            hip_check(hipMemcpyAsync(d_tokens_, h_m1_tok_, sizeof(int32_t), hipMemcpyHostToDevice, stream_),
                      "H2D decode tok");
            const float* d_log = forward_target_internal(
                d_tokens_, 1, pos, /*compute_all_logits=*/true,
                /*apply_logit_softcap=*/!skip_softcap_in_fwd, stats);
            int32_t emitted = 0;
            if (greedy) {
                argmax_f32_rows_kernel<<<1, 256, 0, stream_>>>(d_log, d_argmax_, V_);
                hip_check(hipGetLastError(), "argmax decode");
                hip_check(hipMemcpyAsync(h_argmax_, d_argmax_, sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_),
                          "D2H argmax decode");
                hip_check(hipStreamSynchronize(stream_), "decode sync");
                emitted = h_argmax_[0];
            } else if (use_gpu_topk) {
                hip_check(extract_topk_softcap_rows(d_log, d_topk_out_, 1, V_, sp.top_k,
                                                    out_mul, softcap, d_topk_chunks_, stream_),
                          "extract_topk decode");
                hip_check(hipMemcpyAsync(h_topk_out_, d_topk_out_,
                                         static_cast<std::size_t>(sp.top_k) * sizeof(TopKEntry),
                                         hipMemcpyDeviceToHost, stream_),
                          "D2H topk decode");
                hip_check(hipStreamSynchronize(stream_), "decode sync");
                compute_target_probs_from_topk(h_topk_out_, sp.top_k, sp, target_probs, target_keep);
                emitted = sample_from_probs(target_probs, target_keep, rng_state_);
            } else {
                hip_check(hipMemcpyAsync(h_logits_.data(), d_log, static_cast<std::size_t>(V_) * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_),
                          "D2H decode logits");
                hip_check(hipStreamSynchronize(stream_), "decode sync");
                emitted = sample_token(h_logits_.data(), sp);
            }
            if (cfg_.profile && stats) flush_profile_events();
            pos += 1;
            generated.push_back(emitted);
            if (stats) { stats->generated_tokens++; stats->decode_tokens++; }
            if (token_cb && !token_cb(emitted)) break;
            if (is_stop(emitted)) break;
            anchor = emitted;
        }
    }
    if (stream_) {
        hip_check(hipStreamSynchronize(stream_), "generate exit sync");
    }
    if (cfg_.profile && stats && profile_events_used_ > 0) {
        flush_profile_events();
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    if (stats) stats->decode_ms += elapsed_ms(t_dec0, t_dec1);
    return generated;
}

}  // namespace glimmer385
