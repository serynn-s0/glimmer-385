// Milestone M1 Part A: gfx1151 (Radeon 8050S) Hardware Roofline Benchmarks
//
// Measures on-device baselines against theoretical peaks:
//   1. Cache-flushed LPDDR5X-8000 read, copy (R+W), and write bandwidth
//      (512 MiB working set = 16x 32 MiB L3/MALL, after explicit ~250 ms GPU+fabric burn-in)
//   2. v_wmma_i32_16x16x16_iu8 correctness (Glimmer 1.5 sign convention: signed int8 A x
//      unsigned uint8 B -> int32 D, full [0..255] & -128 edge cases), pure in-register peak
//      TOPS (distinct non-cancelling accumulators), and tiled Glimmer 1.5 GEMMs:
//        - M=512, N=19968, K=6656 (double-buffered VGPR-prefetched BM64xBN128xBK128)
//        - M= 16, N=19968, K=6656 (coalesced-B LDS-tiled double-buffered BM16xBN64xBK128)
//   3. v_dot4_i32_iu8 (__builtin_amdgcn_sudot4) correctness, pure in-register peak TOPS,
//      and cold-L3 packed-nibble W4A8 M=1 GEMV baseline (N=19968, K=6656, Meta
//      low_nibble_even_col layout, 128-bit int4 activation loads).
//
// Target: exclusively AMD Radeon 8050S (gfx1151, 16 WGPs = 32 CUs, Wave32, 32 MiB L3/MALL).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define HIP_CHECK(call)                                                                     \
    do {                                                                                    \
        hipError_t err__ = (call);                                                          \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error %s:%d: %s (%d)\n", __FILE__, __LINE__,          \
                         hipGetErrorString(err__), static_cast<int>(err__));                \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

// RDNA3 / RDNA3.5 (gfx1151) Wave32 vector types for WMMA & nontemporal builtins.
using v4i = int __attribute__((ext_vector_type(4)));
using v4u = uint32_t __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

// Best-effort sysfs clock snapshot (non-fatal if permissions/path differ).
static void print_gpu_clocks(const char* label) {
    long long freq_hz = -1;
    long long power_uw = -1;
    long long temp_mc = -1;
    if (FILE* f = std::fopen("/sys/class/drm/card1/device/hwmon/hwmon4/freq1_input", "r")) {
        if (std::fscanf(f, "%lld", &freq_hz) != 1) freq_hz = -1;
        std::fclose(f);
    }
    if (FILE* f = std::fopen("/sys/class/drm/card1/device/hwmon/hwmon4/power1_average", "r")) {
        if (std::fscanf(f, "%lld", &power_uw) != 1) power_uw = -1;
        std::fclose(f);
    }
    if (FILE* f = std::fopen("/sys/class/drm/card1/device/hwmon/hwmon4/temp1_input", "r")) {
        if (std::fscanf(f, "%lld", &temp_mc) != 1) temp_mc = -1;
        std::fclose(f);
    }
    char fclk_line[128] = "n/a";
    if (FILE* f = std::fopen("/sys/class/drm/card1/device/pp_dpm_fclk", "r")) {
        char buf[128];
        while (std::fgets(buf, sizeof(buf), f)) {
            if (std::strchr(buf, '*')) {
                buf[std::strcspn(buf, "\n")] = '\0';
                std::strncpy(fclk_line, buf, sizeof(fclk_line) - 1);
                break;
            }
        }
        std::fclose(f);
    }
    std::printf("  [clocks %s] sclk=%.0f MHz, fclk=[%s], power=%.1f W, temp=%.1f C\n",
                label,
                freq_hz >= 0 ? freq_hz / 1e6 : -1.0,
                fclk_line,
                power_uw >= 0 ? power_uw / 1e6 : -1.0,
                temp_mc >= 0 ? temp_mc / 1e3 : -1.0);
}

// -----------------------------------------------------------------------------
// Timing helper: reports back-to-back batched avg + per-iter median/min/max
// -----------------------------------------------------------------------------
struct TimingStats {
    double batched_ms;
    double median_ms;
    double min_ms;
    double max_ms;
};

template <typename LaunchFn>
TimingStats benchmark_kernel(LaunchFn&& launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        launch(i);
        HIP_CHECK(hipGetLastError());
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // Back-to-back batched pass (keeps queue full & clocks/fabric hot, zero per-iter host gap).
    HIP_CHECK(hipEventRecord(start, nullptr));
    for (int i = 0; i < iters; ++i) {
        launch(warmup + i);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(stop, nullptr));
    HIP_CHECK(hipEventSynchronize(stop));
    float batched_total_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&batched_total_ms, start, stop));

    // Per-iteration pass to capture variance (median / min / max).
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(start, nullptr));
        launch(warmup + iters + i);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipEventRecord(stop, nullptr));
        HIP_CHECK(hipEventSynchronize(stop));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        samples.push_back(static_cast<double>(ms));
    }

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    std::sort(samples.begin(), samples.end());
    return TimingStats{
        .batched_ms = static_cast<double>(batched_total_ms) / static_cast<double>(iters),
        .median_ms = samples[iters / 2],
        .min_ms = samples.front(),
        .max_ms = samples.back(),
    };
}

// -----------------------------------------------------------------------------
// 1. Cache-Flushed LPDDR5X Bandwidth Kernels (512 MiB working set = 16x 32 MiB L3)
// -----------------------------------------------------------------------------
template <bool USE_NONTEMPORAL>
__device__ __forceinline__ uint4 load_u4(const uint4* ptr, const v4u* ptr_v) {
    if constexpr (USE_NONTEMPORAL) {
        v4u t = __builtin_nontemporal_load(ptr_v);
        return make_uint4(t[0], t[1], t[2], t[3]);
    } else {
        (void)ptr_v;
        return *ptr;
    }
}

template <bool USE_NONTEMPORAL>
__global__ __launch_bounds__(256) void bw_read_uint4_kernel(const uint4* __restrict__ src,
                                                            size_t n_vec,
                                                            uint32_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const v4u* src_v = reinterpret_cast<const v4u*>(src);
    uint4 acc0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc3 = make_uint4(0u, 0u, 0u, 0u);

    size_t i = tid;
    size_t vec4_stride = stride * 4;
    for (; i + stride * 3 < n_vec; i += vec4_stride) {
        uint4 v0 = load_u4<USE_NONTEMPORAL>(&src[i], &src_v[i]);
        uint4 v1 = load_u4<USE_NONTEMPORAL>(&src[i + stride], &src_v[i + stride]);
        uint4 v2 = load_u4<USE_NONTEMPORAL>(&src[i + stride * 2], &src_v[i + stride * 2]);
        uint4 v3 = load_u4<USE_NONTEMPORAL>(&src[i + stride * 3], &src_v[i + stride * 3]);
        acc0.x ^= v0.x; acc0.y ^= v0.y; acc0.z ^= v0.z; acc0.w ^= v0.w;
        acc1.x ^= v1.x; acc1.y ^= v1.y; acc1.z ^= v1.z; acc1.w ^= v1.w;
        acc2.x ^= v2.x; acc2.y ^= v2.y; acc2.z ^= v2.z; acc2.w ^= v2.w;
        acc3.x ^= v3.x; acc3.y ^= v3.y; acc3.z ^= v3.z; acc3.w ^= v3.w;
    }
    for (; i < n_vec; i += stride) {
        uint4 v = load_u4<USE_NONTEMPORAL>(&src[i], &src_v[i]);
        acc0.x ^= v.x; acc0.y ^= v.y; acc0.z ^= v.z; acc0.w ^= v.w;
    }

    uint4 acc = make_uint4(acc0.x ^ acc1.x ^ acc2.x ^ acc3.x,
                           acc0.y ^ acc1.y ^ acc2.y ^ acc3.y,
                           acc0.z ^ acc1.z ^ acc2.z ^ acc3.z,
                           acc0.w ^ acc1.w ^ acc2.w ^ acc3.w);
    uint32_t val = acc.x ^ acc.y ^ acc.z ^ acc.w;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val ^= __shfl_xor(val, offset, 32);
    }

    __shared__ uint32_t smem[8];
    uint32_t lane = threadIdx.x & 31;
    uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        uint32_t block_xor = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) block_xor ^= smem[w];
        out[blockIdx.x] = block_xor;
    }
}

// Contiguous-per-block streaming read kernel with 8x uint4 unroll and 4 independent XOR
// accumulators to maximize MLP and avoid s_waitcnt serialization across loads.
// Chunk boundaries are aligned to 2048 uint4 (32 KiB = 8 * 256 * 16 B).
template <bool USE_NONTEMPORAL>
__global__ __launch_bounds__(256) void bw_read_contig_kernel(const uint4* __restrict__ src,
                                                             size_t n_vec,
                                                             uint32_t* __restrict__ out) {
    constexpr size_t ALIGN = 2048;  // 8 unrolled rounds * 256 threads = 32 KiB
    size_t n_chunks = (n_vec + ALIGN - 1) / ALIGN;
    size_t chunks_per_block = (n_chunks + gridDim.x - 1) / gridDim.x;
    size_t start = static_cast<size_t>(blockIdx.x) * chunks_per_block * ALIGN;
    size_t end = min(start + chunks_per_block * ALIGN, n_vec);
    const v4u* src_v = reinterpret_cast<const v4u*>(src);

    uint4 acc0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc3 = make_uint4(0u, 0u, 0u, 0u);

    size_t i = start + threadIdx.x;
    for (; i + 1792 < end; i += ALIGN) {
        uint4 v0 = load_u4<USE_NONTEMPORAL>(&src[i],        &src_v[i]);
        uint4 v1 = load_u4<USE_NONTEMPORAL>(&src[i + 256],  &src_v[i + 256]);
        uint4 v2 = load_u4<USE_NONTEMPORAL>(&src[i + 512],  &src_v[i + 512]);
        uint4 v3 = load_u4<USE_NONTEMPORAL>(&src[i + 768],  &src_v[i + 768]);
        uint4 v4 = load_u4<USE_NONTEMPORAL>(&src[i + 1024], &src_v[i + 1024]);
        uint4 v5 = load_u4<USE_NONTEMPORAL>(&src[i + 1280], &src_v[i + 1280]);
        uint4 v6 = load_u4<USE_NONTEMPORAL>(&src[i + 1536], &src_v[i + 1536]);
        uint4 v7 = load_u4<USE_NONTEMPORAL>(&src[i + 1792], &src_v[i + 1792]);

        acc0.x ^= v0.x ^ v4.x; acc0.y ^= v0.y ^ v4.y; acc0.z ^= v0.z ^ v4.z; acc0.w ^= v0.w ^ v4.w;
        acc1.x ^= v1.x ^ v5.x; acc1.y ^= v1.y ^ v5.y; acc1.z ^= v1.z ^ v5.z; acc1.w ^= v1.w ^ v5.w;
        acc2.x ^= v2.x ^ v6.x; acc2.y ^= v2.y ^ v6.y; acc2.z ^= v2.z ^ v6.z; acc2.w ^= v2.w ^ v6.w;
        acc3.x ^= v3.x ^ v7.x; acc3.y ^= v3.y ^ v7.y; acc3.z ^= v3.z ^ v7.z; acc3.w ^= v3.w ^ v7.w;
    }
    for (; i < end; i += 256) {
        uint4 v = load_u4<USE_NONTEMPORAL>(&src[i], &src_v[i]);
        acc0.x ^= v.x; acc0.y ^= v.y; acc0.z ^= v.z; acc0.w ^= v.w;
    }

    uint4 acc = make_uint4(acc0.x ^ acc1.x ^ acc2.x ^ acc3.x,
                           acc0.y ^ acc1.y ^ acc2.y ^ acc3.y,
                           acc0.z ^ acc1.z ^ acc2.z ^ acc3.z,
                           acc0.w ^ acc1.w ^ acc2.w ^ acc3.w);
    uint32_t val = acc.x ^ acc.y ^ acc.z ^ acc.w;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val ^= __shfl_xor(val, offset, 32);
    }
    __shared__ uint32_t smem[8];
    uint32_t lane = threadIdx.x & 31;
    uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        uint32_t block_xor = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) block_xor ^= smem[w];
        out[blockIdx.x] = block_xor;
    }
}

// 256-byte sub-row streaming read kernel matching LLM GEMV access geometry (16 lanes x 16 B
// = 256 B coalesced row segment, sequential along K) over the full 512 MiB working set.
// 1280 blocks x 256 threads = 20480 half-warps; 512 MiB / 3328 B = 161,319 rows (or exact
// 512 MiB / 2048 B chunks).
__global__ __launch_bounds__(256) void bw_read_wave_seq_kernel(const uint4* __restrict__ src,
                                                               size_t n_vec,
                                                               uint32_t* __restrict__ out) {
    constexpr size_t HALF_WARP_VEC = 16 * 16;  // 16 lanes * 16 uint4 = 256 uint4 (4 KiB/chunk)
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t sub = lane & 15;
    const uint32_t hw_in_block = threadIdx.x >> 4;  // 16 half-warps/block
    const size_t hw_id = static_cast<size_t>(blockIdx.x) * 16 + hw_in_block;
    const size_t hw_stride = static_cast<size_t>(gridDim.x) * 16;

    uint4 acc0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc1 = make_uint4(0u, 0u, 0u, 0u);

    const size_t n_chunks = n_vec / HALF_WARP_VEC;
    for (size_t c = hw_id; c < n_chunks; c += hw_stride) {
        const uint4* p = src + c * HALF_WARP_VEC + sub;
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            uint4 v0 = p[j * 16];
            uint4 v1 = p[(j + 1) * 16];
            acc0.x ^= v0.x; acc0.y ^= v0.y; acc0.z ^= v0.z; acc0.w ^= v0.w;
            acc1.x ^= v1.x; acc1.y ^= v1.y; acc1.z ^= v1.z; acc1.w ^= v1.w;
        }
    }
    // Tail (0 for 512 MiB since 512 MiB % 4 KiB == 0)
    size_t tail_base = n_chunks * HALF_WARP_VEC;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tail_base + tid; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc0.x ^= v.x; acc0.y ^= v.y; acc0.z ^= v.z; acc0.w ^= v.w;
    }

    uint32_t val = (acc0.x ^ acc1.x) ^ (acc0.y ^ acc1.y) ^ (acc0.z ^ acc1.z) ^ (acc0.w ^ acc1.w);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val ^= __shfl_xor(val, offset, 32);
    }
    __shared__ uint32_t smem[8];
    uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        uint32_t block_xor = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) block_xor ^= smem[w];
        out[blockIdx.x] = block_xor;
    }
}

template <bool USE_NONTEMPORAL>
__global__ __launch_bounds__(256) void bw_copy_uint4_kernel(const uint4* __restrict__ src,
                                                            uint4* __restrict__ dst,
                                                            size_t n_vec) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t i = tid;
    size_t vec4_stride = stride * 4;
    const v4u* src_v = reinterpret_cast<const v4u*>(src);
    v4u* dst_v = reinterpret_cast<v4u*>(dst);
    for (; i + stride * 3 < n_vec; i += vec4_stride) {
        if constexpr (USE_NONTEMPORAL) {
            v4u v0 = __builtin_nontemporal_load(&src_v[i]);
            v4u v1 = __builtin_nontemporal_load(&src_v[i + stride]);
            v4u v2 = __builtin_nontemporal_load(&src_v[i + stride * 2]);
            v4u v3 = __builtin_nontemporal_load(&src_v[i + stride * 3]);
            __builtin_nontemporal_store(v0, &dst_v[i]);
            __builtin_nontemporal_store(v1, &dst_v[i + stride]);
            __builtin_nontemporal_store(v2, &dst_v[i + stride * 2]);
            __builtin_nontemporal_store(v3, &dst_v[i + stride * 3]);
        } else {
            uint4 v0 = src[i];
            uint4 v1 = src[i + stride];
            uint4 v2 = src[i + stride * 2];
            uint4 v3 = src[i + stride * 3];
            dst[i] = v0;
            dst[i + stride] = v1;
            dst[i + stride * 2] = v2;
            dst[i + stride * 3] = v3;
        }
    }
    for (; i < n_vec; i += stride) {
        if constexpr (USE_NONTEMPORAL) {
            __builtin_nontemporal_store(__builtin_nontemporal_load(&src_v[i]), &dst_v[i]);
        } else {
            dst[i] = src[i];
        }
    }
}

template <bool USE_NONTEMPORAL>
__global__ __launch_bounds__(256) void bw_copy_contig_kernel(const uint4* __restrict__ src,
                                                             uint4* __restrict__ dst,
                                                             size_t n_vec) {
    constexpr size_t ALIGN = 1024;  // 4 unrolled rounds * 256 threads = 16 KiB
    size_t n_chunks = (n_vec + ALIGN - 1) / ALIGN;
    size_t chunks_per_block = (n_chunks + gridDim.x - 1) / gridDim.x;
    size_t start = static_cast<size_t>(blockIdx.x) * chunks_per_block * ALIGN;
    size_t end = min(start + chunks_per_block * ALIGN, n_vec);
    const v4u* src_v = reinterpret_cast<const v4u*>(src);
    v4u* dst_v = reinterpret_cast<v4u*>(dst);

    size_t i = start + threadIdx.x;
    for (; i + 768 < end; i += ALIGN) {
        if constexpr (USE_NONTEMPORAL) {
            v4u v0 = __builtin_nontemporal_load(&src_v[i]);
            v4u v1 = __builtin_nontemporal_load(&src_v[i + 256]);
            v4u v2 = __builtin_nontemporal_load(&src_v[i + 512]);
            v4u v3 = __builtin_nontemporal_load(&src_v[i + 768]);
            __builtin_nontemporal_store(v0, &dst_v[i]);
            __builtin_nontemporal_store(v1, &dst_v[i + 256]);
            __builtin_nontemporal_store(v2, &dst_v[i + 512]);
            __builtin_nontemporal_store(v3, &dst_v[i + 768]);
        } else {
            uint4 v0 = src[i];
            uint4 v1 = src[i + 256];
            uint4 v2 = src[i + 512];
            uint4 v3 = src[i + 768];
            dst[i] = v0;
            dst[i + 256] = v1;
            dst[i + 512] = v2;
            dst[i + 768] = v3;
        }
    }
    for (; i < end; i += 256) {
        if constexpr (USE_NONTEMPORAL) {
            __builtin_nontemporal_store(__builtin_nontemporal_load(&src_v[i]), &dst_v[i]);
        } else {
            dst[i] = src[i];
        }
    }
}

__global__ __launch_bounds__(256) void bw_write_uint4_kernel(uint4* __restrict__ dst,
                                                             size_t n_vec,
                                                             uint32_t seed) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 0x55555555u, seed ^ 0xAAAAAAAAu, ~seed);
    size_t i = tid;
    size_t vec4_stride = stride * 4;
    for (; i + stride * 3 < n_vec; i += vec4_stride) {
        dst[i] = v;
        dst[i + stride] = v;
        dst[i + stride * 2] = v;
        dst[i + stride * 3] = v;
    }
    for (; i < n_vec; i += stride) {
        dst[i] = v;
    }
}

// Verify every uint4 in dst matches the expected constant fill pattern.
__global__ __launch_bounds__(256) void verify_fill_kernel(const uint4* __restrict__ dst,
                                                          size_t n_vec,
                                                          uint32_t seed,
                                                          uint32_t* __restrict__ mismatches) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 exp = make_uint4(seed, seed ^ 0x55555555u, seed ^ 0xAAAAAAAAu, ~seed);
    uint32_t local_err = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v = dst[i];
        if (v.x != exp.x || v.y != exp.y || v.z != exp.z || v.w != exp.w) {
            ++local_err;
        }
    }
    if (local_err != 0) atomicAdd(mismatches, local_err);
}

__global__ void init_pattern_kernel(uint32_t* __restrict__ buf, size_t n_words) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        uint32_t x = static_cast<uint32_t>(i);
        buf[i] = (x * 2654435761u) ^ (x >> 13);
    }
}

// -----------------------------------------------------------------------------
// 2. v_wmma_i32_16x16x16_iu8 Correctness, Peak & Tiled GEMM Kernels
//    Exact Glimmer 1.5 sign convention:
//      A[M, K]   = signed int8 activations  (signA = true)
//      B_nk[N,K] = unsigned uint8 weights   (signB = false; values 0..15 for W4A8)
//      D[M, N]   = int32 accumulator
// -----------------------------------------------------------------------------
// gfx1151 Wave32 layout for v_wmma_i32_16x16x16_iu8 (signA=true/i8, signB=false/u8):
//   - A (16x16 row-major, int8): lane l holds row m = (l & 15), K=0..15 in 4 x i32.
//     Lanes 0..15 and 16..31 carry replicated copies of the same row.
//   - B (16x16 col-major KxN == row-major NxK, uint8): lane l holds col n = (l & 15),
//     K=0..15 in 4 x i32. Lanes 0..15 and 16..31 carry replicated copies.
//   - C/D (16x16 row-major, int32): lane l holds 8 ints d[0..7] where
//     row m = 2*i + (l >> 4), col n = (l & 15).
__global__ __launch_bounds__(32) void test_wmma_iu8_kernel(const int8_t* __restrict__ A,
                                                           const uint8_t* __restrict__ B_nk,
                                                           const int32_t* __restrict__ C,
                                                           int32_t* __restrict__ D,
                                                           int K) {
    uint32_t lane = threadIdx.x & 31;
    uint32_t mn = lane & 15;
    uint32_t half = lane >> 4;

    v8i acc;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = C[(i * 2 + half) * 16 + mn];
    }

    for (int k = 0; k < K; k += 16) {
        v4i a_frag = *reinterpret_cast<const v4i*>(&A[static_cast<size_t>(mn) * K + k]);
        v4i b_frag = *reinterpret_cast<const v4i*>(&B_nk[static_cast<size_t>(mn) * K + k]);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, false, b_frag, acc, false);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        D[(i * 2 + half) * 16 + mn] = acc[i];
    }
}

// Pure in-register peak throughput kernel for v_wmma_i32_16x16x16_iu8.
// Uses 8 independent, distinctly initialized v8i32 accumulators (64 VGPRs) folded with
// non-cancelling rotate+add so CSE/DCE cannot collapse or cancel any accumulator.
template <int ITERS>
__global__ __launch_bounds__(256) void peak_wmma_iu8_kernel(const uint32_t* __restrict__ seed,
                                                            int32_t* __restrict__ out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = seed[tid & 255];

    v4i a0 = {static_cast<int>(s ^ 0x13579BDFu),
              static_cast<int>(s ^ 0x2468ACE0u),
              static_cast<int>(s ^ 0x369CF258u),
              static_cast<int>(s ^ 0x7F1E2D3Cu)};
    v4i a1 = {static_cast<int>((s + 17u) ^ 0x11223344u),
              static_cast<int>((s + 31u) ^ 0x55667788u),
              static_cast<int>((s + 47u) ^ 0x19283746u),
              static_cast<int>((s + 61u) ^ 0x64738291u)};
    v4i b0 = {static_cast<int>(s & 0x0F0F0F0Fu),
              static_cast<int>((s >> 1) & 0x0F0F0F0Fu),
              static_cast<int>((s >> 2) & 0x0F0F0F0Fu),
              static_cast<int>((s >> 3) & 0x0F0F0F0Fu)};
    v4i b1 = {static_cast<int>((s ^ 0x05050505u) & 0x0F0F0F0Fu),
              static_cast<int>((s ^ 0x0A0A0A0Au) & 0x0F0F0F0Fu),
              static_cast<int>((s ^ 0x03030303u) & 0x0F0F0F0Fu),
              static_cast<int>((s ^ 0x0C0C0C0Cu) & 0x0F0F0F0Fu)};

    auto init_acc = [&](int base) -> v8i {
        v8i r;
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = static_cast<int>(s + static_cast<uint32_t>(base + i * 13));
        return r;
    };
    v8i c0 = init_acc(1),  c1 = init_acc(2),  c2 = init_acc(3),  c3 = init_acc(5);
    v8i c4 = init_acc(7),  c5 = init_acc(11), c6 = init_acc(17), c7 = init_acc(19);

    #pragma unroll 4
    for (int i = 0; i < ITERS; ++i) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b1, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b0, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b1, c3, false);
        c4 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b0, c4, false);
        c5 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b1, c5, false);
        c6 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b0, c6, false);
        c7 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b1, c7, false);
    }

    uint32_t h = s;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c0[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c1[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c2[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c3[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c4[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c5[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c6[i]);
        h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c7[i]);
    }
    out[tid] = static_cast<int32_t>(h);
}

// Tiled dense INT8 GEMM (Glimmer 1.5 sign convention):
//   D[M, N] = A[M, K] (signed int8) * B_nk[N, K]^T (unsigned uint8)
// Block tile: BM=64, BN=128, BK=128. Threads: 256 (8 waves in 2x4 layout).
//   Each wave computes 32x32 = 2x2 = 4 WMMA 16x16x16 tiles (only 32 accum VGPRs!).
//   100% coalesced 128-byte cache-line loads: 8 consecutive threads load one contiguous
//   128 B row (A: 2 rounds x 32 rows = 64 rows; B: 4 rounds x 32 rows = 128 rows).
//   Double-buffered LDS with scalar VGPR prefetch (NO array-to-lambda -> zero spill):
//   LDS = 2 * (64*144 + 128*144) = 55,296 B (stride 144 B = 36 banks = 4 mod 32 ->
//   bijective conflict-free ds_read_b128; 1 block/CU = 8 waves/CU).
// Requires M % 64 == 0, N % 128 == 0, K % 128 == 0.
__global__ __launch_bounds__(256) void wmma_gemm_bm64_bn128_bk128(const int8_t* __restrict__ A,
                                                                  const uint8_t* __restrict__ B_nk,
                                                                  int32_t* __restrict__ D,
                                                                  int /*M*/, int N, int K) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int PAD = 16;
    constexpr int STRIDE = BK + PAD;  // 144 bytes (36 banks)

    __shared__ alignas(16) int8_t As[2][BM][STRIDE];
    __shared__ alignas(16) uint8_t Bs[2][BN][STRIDE];

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int mn = lane & 15;
    const int half = lane >> 4;

    const int wave_m = (wave_id >> 2) * 32;  // 0 or 32
    const int wave_n = (wave_id & 3) * 32;   // 0, 32, 64, 96

    // 256 threads / 8 lanes-per-row = 32 rows/round, 128 B contiguous per row.
    const int load_r = tid >> 3;        // 0..31
    const int load_c = (tid & 7) << 4;  // 0,16,...,112
    const size_t a_r0_off = static_cast<size_t>(block_m + load_r) * K + load_c;
    const size_t a_r1_off = static_cast<size_t>(block_m + load_r + 32) * K + load_c;
    const size_t b_r0_off = static_cast<size_t>(block_n + load_r) * K + load_c;
    const size_t b_r1_off = static_cast<size_t>(block_n + load_r + 32) * K + load_c;
    const size_t b_r2_off = static_cast<size_t>(block_n + load_r + 64) * K + load_c;
    const size_t b_r3_off = static_cast<size_t>(block_n + load_r + 96) * K + load_c;

    v8i acc00 = {0}, acc01 = {0}, acc10 = {0}, acc11 = {0};

    const int num_k = K / BK;
    uint4 a_r0 = *reinterpret_cast<const uint4*>(&A[a_r0_off]);
    uint4 a_r1 = *reinterpret_cast<const uint4*>(&A[a_r1_off]);
    uint4 b_r0 = *reinterpret_cast<const uint4*>(&B_nk[b_r0_off]);
    uint4 b_r1 = *reinterpret_cast<const uint4*>(&B_nk[b_r1_off]);
    uint4 b_r2 = *reinterpret_cast<const uint4*>(&B_nk[b_r2_off]);
    uint4 b_r3 = *reinterpret_cast<const uint4*>(&B_nk[b_r3_off]);
    *reinterpret_cast<uint4*>(&As[0][load_r][load_c]) = a_r0;
    *reinterpret_cast<uint4*>(&As[0][load_r + 32][load_c]) = a_r1;
    *reinterpret_cast<uint4*>(&Bs[0][load_r][load_c]) = b_r0;
    *reinterpret_cast<uint4*>(&Bs[0][load_r + 32][load_c]) = b_r1;
    *reinterpret_cast<uint4*>(&Bs[0][load_r + 64][load_c]) = b_r2;
    *reinterpret_cast<uint4*>(&Bs[0][load_r + 96][load_c]) = b_r3;
    __syncthreads();

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k);
        if (has_next) {
            int k_next = (kt + 1) * BK;
            a_r0 = *reinterpret_cast<const uint4*>(&A[a_r0_off + k_next]);
            a_r1 = *reinterpret_cast<const uint4*>(&A[a_r1_off + k_next]);
            b_r0 = *reinterpret_cast<const uint4*>(&B_nk[b_r0_off + k_next]);
            b_r1 = *reinterpret_cast<const uint4*>(&B_nk[b_r1_off + k_next]);
            b_r2 = *reinterpret_cast<const uint4*>(&B_nk[b_r2_off + k_next]);
            b_r3 = *reinterpret_cast<const uint4*>(&B_nk[b_r3_off + k_next]);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v4i a_f0 = *reinterpret_cast<const v4i*>(&As[cur][wave_m + mn][kk]);
            v4i a_f1 = *reinterpret_cast<const v4i*>(&As[cur][wave_m + 16 + mn][kk]);
            v4i b_f0 = *reinterpret_cast<const v4i*>(&Bs[cur][wave_n + mn][kk]);
            v4i b_f1 = *reinterpret_cast<const v4i*>(&Bs[cur][wave_n + 16 + mn][kk]);

            acc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_f0, false, b_f0, acc00, false);
            acc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_f0, false, b_f1, acc01, false);
            acc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_f1, false, b_f0, acc10, false);
            acc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_f1, false, b_f1, acc11, false);
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&As[nxt][load_r][load_c]) = a_r0;
            *reinterpret_cast<uint4*>(&As[nxt][load_r + 32][load_c]) = a_r1;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r][load_c]) = b_r0;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r + 32][load_c]) = b_r1;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r + 64][load_c]) = b_r2;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r + 96][load_c]) = b_r3;
            __syncthreads();
        }
    }

    int out_n0 = block_n + wave_n + mn;
    int out_n1 = out_n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t m0 = static_cast<size_t>(block_m + wave_m + i * 2 + half) * N;
        size_t m1 = static_cast<size_t>(block_m + wave_m + 16 + i * 2 + half) * N;
        D[m0 + out_n0] = acc00[i];
        D[m0 + out_n1] = acc01[i];
        D[m1 + out_n0] = acc10[i];
        D[m1 + out_n1] = acc11[i];
    }
}

// Coalesced skinny M=16 WMMA GEMM (Glimmer 1.5 sign convention):
//   D[16, N] = A[16, K] (signed int8) * B_nk[N, K]^T (unsigned uint8)
// Matches DFlash-2 block_size=16 with ZERO padding waste in M.
// Block tile: BM=16, BN=64, BK=128. Threads: 128 (4 waves, 1 wave per 16x16 N-tile).
//   Coalesced B loads: 8 consecutive threads read one contiguous 128-byte cache line
//   (4 rounds x 16 rows = 64 rows), double-buffered via scalar VGPR registers (NO array-
//   to-lambda -> zero scratch spill!) + LDS with stride 144 bytes (36 banks = 4 mod 32 ->
//   bijective conflict-free ds_read_b128).
// Requires N % 64 == 0, K % 128 == 0.
__global__ __launch_bounds__(128) void wmma_gemm_m16_bn64(const int8_t* __restrict__ A,
                                                          const uint8_t* __restrict__ B_nk,
                                                          int32_t* __restrict__ D,
                                                          int N, int K) {
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int PAD = 16;
    constexpr int STRIDE = BK + PAD;  // 144 bytes (36 banks)

    __shared__ alignas(16) int8_t As[2][16][STRIDE];
    __shared__ alignas(16) uint8_t Bs[2][BN][STRIDE];

    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int mn = lane & 15;
    const int half = lane >> 4;

    const int load_r = tid >> 3;        // 0..15 (16 rows/round, 8 lanes/row)
    const int load_c = (tid & 7) << 4;  // 0,16,...,112 (128 B contiguous cache line)
    const size_t a_row_off = static_cast<size_t>(load_r) * K + load_c;
    const size_t b_r0_off = static_cast<size_t>(block_n + load_r) * K + load_c;
    const size_t b_r1_off = static_cast<size_t>(block_n + load_r + 16) * K + load_c;
    const size_t b_r2_off = static_cast<size_t>(block_n + load_r + 32) * K + load_c;
    const size_t b_r3_off = static_cast<size_t>(block_n + load_r + 48) * K + load_c;

    v8i acc = {0};

    const int num_k = K / BK;
    uint4 a_r0 = *reinterpret_cast<const uint4*>(&A[a_row_off]);
    uint4 b_r0 = *reinterpret_cast<const uint4*>(&B_nk[b_r0_off]);
    uint4 b_r1 = *reinterpret_cast<const uint4*>(&B_nk[b_r1_off]);
    uint4 b_r2 = *reinterpret_cast<const uint4*>(&B_nk[b_r2_off]);
    uint4 b_r3 = *reinterpret_cast<const uint4*>(&B_nk[b_r3_off]);
    *reinterpret_cast<uint4*>(&As[0][load_r][load_c]) = a_r0;
    *reinterpret_cast<uint4*>(&Bs[0][load_r][load_c]) = b_r0;
    *reinterpret_cast<uint4*>(&Bs[0][load_r + 16][load_c]) = b_r1;
    *reinterpret_cast<uint4*>(&Bs[0][load_r + 32][load_c]) = b_r2;
    *reinterpret_cast<uint4*>(&Bs[0][load_r + 48][load_c]) = b_r3;
    __syncthreads();

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k);
        if (has_next) {
            int k_next = (kt + 1) * BK;
            a_r0 = *reinterpret_cast<const uint4*>(&A[a_row_off + k_next]);
            b_r0 = *reinterpret_cast<const uint4*>(&B_nk[b_r0_off + k_next]);
            b_r1 = *reinterpret_cast<const uint4*>(&B_nk[b_r1_off + k_next]);
            b_r2 = *reinterpret_cast<const uint4*>(&B_nk[b_r2_off + k_next]);
            b_r3 = *reinterpret_cast<const uint4*>(&B_nk[b_r3_off + k_next]);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v4i a_frag = *reinterpret_cast<const v4i*>(&As[cur][mn][kk]);
            v4i b_frag = *reinterpret_cast<const v4i*>(&Bs[cur][wave_id * 16 + mn][kk]);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, a_frag, false, b_frag, acc, false);
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&As[nxt][load_r][load_c]) = a_r0;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r][load_c]) = b_r0;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r + 16][load_c]) = b_r1;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r + 32][load_c]) = b_r2;
            *reinterpret_cast<uint4*>(&Bs[nxt][load_r + 48][load_c]) = b_r3;
            __syncthreads();
        }
    }

    int out_n = block_n + wave_id * 16 + mn;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int out_m = i * 2 + half;
        D[static_cast<size_t>(out_m) * N + out_n] = acc[i];
    }
}

// -----------------------------------------------------------------------------
// 3. v_dot4_i32_iu8 (__builtin_amdgcn_sudot4) Correctness, Peak & M=1 GEMV
// -----------------------------------------------------------------------------
__global__ void test_sudot4_kernel(const uint32_t* __restrict__ a_u8x4,
                                   const uint32_t* __restrict__ b_i8x4,
                                   const int32_t* __restrict__ c_in,
                                   int32_t* __restrict__ out,
                                   int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __builtin_amdgcn_sudot4(false, static_cast<int>(a_u8x4[idx]),
                                           true, static_cast<int>(b_i8x4[idx]),
                                           c_in[idx], false);
    }
}

template <int ITERS>
__global__ __launch_bounds__(256) void peak_sudot4_kernel(const uint32_t* __restrict__ seed,
                                                          int32_t* __restrict__ out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = seed[tid & 255];

    int a0 = static_cast<int>(s & 0x0F0F0F0Fu);
    int a1 = static_cast<int>((s ^ 0x05050505u) & 0x0F0F0F0Fu);
    int b0 = static_cast<int>(s ^ 0x13579BDFu);
    int b1 = static_cast<int>(s ^ 0x2468ACE0u);

    int c0 = static_cast<int>(s + 1u),  c1 = static_cast<int>(s + 2u);
    int c2 = static_cast<int>(s + 3u),  c3 = static_cast<int>(s + 5u);
    int c4 = static_cast<int>(s + 7u),  c5 = static_cast<int>(s + 11u);
    int c6 = static_cast<int>(s + 13u), c7 = static_cast<int>(s + 17u);

    #pragma unroll 4
    for (int i = 0; i < ITERS; ++i) {
        c0 = __builtin_amdgcn_sudot4(false, a0, true, b0, c0, false);
        c1 = __builtin_amdgcn_sudot4(false, a0, true, b1, c1, false);
        c2 = __builtin_amdgcn_sudot4(false, a1, true, b0, c2, false);
        c3 = __builtin_amdgcn_sudot4(false, a1, true, b1, c3, false);
        c4 = __builtin_amdgcn_sudot4(false, a0, true, b0, c4, false);
        c5 = __builtin_amdgcn_sudot4(false, a0, true, b1, c5, false);
        c6 = __builtin_amdgcn_sudot4(false, a1, true, b0, c6, false);
        c7 = __builtin_amdgcn_sudot4(false, a1, true, b1, c7, false);
    }

    uint32_t h = s;
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c0);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c1);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c2);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c3);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c4);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c5);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c6);
    h = ((h << 3) | (h >> 29)) + static_cast<uint32_t>(c7);
    out[tid] = static_cast<int32_t>(h);
}

// Memory-streaming M=1 W4A8 GEMV baseline (N=19968, K=6656):
// Directly matches Meta's low_nibble_even_col packing layout:
//   low  nibbles (bits 0..3 of each byte):  q0, q2, q4, q6 -> matches x_even[k/8]
//   high nibbles (bits 4..7 of each byte):  q1, q3, q5, q7 -> matches x_odd[k/8]
// Unpacking takes 1 AND + 1 SHR+AND per 8 weights (2x v_dot4_i32_iu8, zero shuffles!).
// Activations x_even / x_odd are loaded with 128-bit int4 vector loads.
//
// For K=6656: K/2 = 3328 bytes/row = 208 uint4/row = 16 lanes * 13 uint4/lane (EXACT!).
// Wave32 runs 2 rows per wave (lanes 0..15 and 16..31).
// Block = 256 threads (8 waves = 16 rows/block). For N=19968: 19968 / 16 = 1248 blocks.
__global__ __launch_bounds__(256) void gemv_w4a8_sudot4_kernel(
    const uint4* __restrict__ W_packed,   // [N, K/32] uint4 (K/2 bytes/row)
    const int4* __restrict__ x_even,      // [K/32] int4 (each holds 4x packed even int8x4)
    const int4* __restrict__ x_odd,       // [K/32] int4 (each holds 4x packed odd  int8x4)
    int32_t* __restrict__ y,              // [N] exact int32 dot(q, x_q)
    int N, int K_vec) {                   // K_vec = K / 32 (208 for K=6656)
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t sub = lane & 15;       // 0..15 within row
    const uint32_t row_in_wave = lane >> 4;
    const uint32_t wave_in_block = threadIdx.x >> 5;
    const int row = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(wave_in_block) * 2 +
                    static_cast<int>(row_in_wave);
    if (row >= N) return;

    const uint4* w_row = W_packed + static_cast<size_t>(row) * K_vec;
    int32_t acc0 = 0, acc1 = 0;

    for (int kv = static_cast<int>(sub); kv < K_vec; kv += 16) {
        uint4 wv = w_row[kv];
        int4 xe = x_even[kv];
        int4 xo = x_odd[kv];

        acc0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.x & 0x0F0F0F0Fu), true, xe.x, acc0, false);
        acc1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.x >> 4) & 0x0F0F0F0Fu), true, xo.x, acc1, false);
        acc0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.y & 0x0F0F0F0Fu), true, xe.y, acc0, false);
        acc1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.y >> 4) & 0x0F0F0F0Fu), true, xo.y, acc1, false);
        acc0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.z & 0x0F0F0F0Fu), true, xe.z, acc0, false);
        acc1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.z >> 4) & 0x0F0F0F0Fu), true, xo.z, acc1, false);
        acc0 = __builtin_amdgcn_sudot4(false, static_cast<int>(wv.w & 0x0F0F0F0Fu), true, xe.w, acc0, false);
        acc1 = __builtin_amdgcn_sudot4(false, static_cast<int>((wv.w >> 4) & 0x0F0F0F0Fu), true, xo.w, acc1, false);
    }

    int32_t acc = acc0 + acc1;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 16);
    }
    if (sub == 0) {
        y[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// Host-side CPU reference helpers
// -----------------------------------------------------------------------------
static void cpu_gemm_ref_iu8(const int8_t* A, const uint8_t* B_nk, int32_t* D,
                             int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int64_t>(A[static_cast<size_t>(m) * K + k]) *
                       static_cast<int64_t>(B_nk[static_cast<size_t>(n) * K + k]);
            }
            D[static_cast<size_t>(m) * N + n] = static_cast<int32_t>(acc);
        }
    }
}

static uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(b0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const int num_wgps = prop.multiProcessorCount;
    // RDNA3 / RDNA3.5 (gfx1151) pairs 2 CUs per WGP (hipGetDeviceProperties reports WGPs).
    const int num_cus = num_wgps * 2;
    const double nom_clk_hz = static_cast<double>(prop.clockRate) * 1e3;
    const double nom_clk_ghz = nom_clk_hz / 1e9;

    std::printf("=== glimmer-385 M1 Part A: gfx1151 Hardware Roofline ===\n");
    std::printf("Device:      %s (%s)\n", prop.name, prop.gcnArchName);
    std::printf("WGPs / CUs:  %d WGPs (%d CUs, 2 CUs/WGP on gfx1151), Wave%d, maxClock=%.0f MHz, L2=%d KiB\n",
                num_wgps, num_cus, prop.warpSize, nom_clk_ghz * 1e3, prop.l2CacheSize / 1024);
    std::printf("Bus:         LPDDR5X-8000 (256-bit, theoretical peak = 256.00 GB/s)\n\n");

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> u4_dist(0, 15);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_int_distribution<int> i8_dist(-127, 127);

    bool all_pass = true;
    auto record = [&](bool ok) {
        if (!ok) all_pass = false;
        return ok ? "PASS" : "FAIL";
    };

    // =========================================================================
    // 1. LPDDR5X Bandwidth (512 MiB working set, 16x 32 MiB L3/MALL cache)
    // =========================================================================
    std::printf("--- [1] Cache-Flushed LPDDR5X Bandwidth (512 MiB working set) ---\n");
    constexpr size_t BW_BYTES = 512ULL * 1024 * 1024;  // 536,870,912 bytes
    constexpr size_t BW_VEC = BW_BYTES / sizeof(uint4);
    constexpr size_t BW_WORDS = BW_BYTES / sizeof(uint32_t);

    // Compute exact expected XOR on CPU BEFORE GPU burn-in so GPU stays hot into Section [1].
    uint32_t expected_xor = 0;
    for (size_t i = 0; i < BW_WORDS; ++i) {
        uint32_t x = static_cast<uint32_t>(i);
        expected_xor ^= (x * 2654435761u) ^ (x >> 13);
    }

    uint4* d_src = nullptr;
    uint4* d_dst = nullptr;
    uint32_t* d_out = nullptr;
    uint32_t* d_err = nullptr;
    HIP_CHECK(hipMalloc(&d_src, BW_BYTES));
    HIP_CHECK(hipMalloc(&d_dst, BW_BYTES));
    HIP_CHECK(hipMalloc(&d_out, 4096 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_err, sizeof(uint32_t)));

    init_pattern_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d_src), BW_WORDS);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // Explicit ~250 ms GPU + LPDDR5X memory-fabric burn-in to pin fclk=2000 MHz / boost sclk.
    {
        auto t0 = std::chrono::steady_clock::now();
        int burn_iters = 0;
        do {
            bw_read_contig_kernel<false><<<1024, 256>>>(d_src, BW_VEC, d_out);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
            ++burn_iters;
        } while (std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count() < 250.0);
        double burn_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("  Fabric burn-in: %d x 512 MiB reads in %.1f ms\n", burn_iters, burn_ms);
        print_gpu_clocks("post-burn");
    }

    auto verify_xor = [&](int blocks) -> bool {
        std::vector<uint32_t> h_out(blocks);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, blocks * sizeof(uint32_t), hipMemcpyDeviceToHost));
        uint32_t got = 0;
        for (uint32_t v : h_out) got ^= v;
        if (got != expected_xor) {
            std::printf("  [FAIL] XOR mismatch: got=0x%08x expected=0x%08x\n", got, expected_xor);
            return false;
        }
        return true;
    };

    auto print_bw = [&](const char* label, int blocks, double total_bytes,
                        const TimingStats& st, bool ok) {
        double bat_gbs = total_bytes / 1e9 / (st.batched_ms / 1e3);
        double med_gbs = total_bytes / 1e9 / (st.median_ms / 1e3);
        double min_gbs = total_bytes / 1e9 / (st.min_ms / 1e3);
        std::printf("  %-14s (grid=%4d): bat=%6.3f ms (%6.2f GB/s, %5.1f%%) | med=%6.3f (%6.2f) min=%6.3f (%6.2f) max=%6.3f [%s]\n",
                    label, blocks, st.batched_ms, bat_gbs, 100.0 * bat_gbs / 256.0,
                    st.median_ms, med_gbs, st.min_ms, min_gbs, st.max_ms, record(ok));
        return bat_gbs;
    };

    double best_read_bat_gbs = 0.0;
    double best_read_min_gbs = 0.0;
    for (int blocks : {256, 512, 1024, 1280}) {
        HIP_CHECK(hipMemset(d_out, 0, blocks * sizeof(uint32_t)));
        auto st = benchmark_kernel(
            [&](int) { bw_read_uint4_kernel<false><<<blocks, 256>>>(d_src, BW_VEC, d_out); },
            5, 25);
        double gbs = print_bw("Read  stride", blocks, static_cast<double>(BW_BYTES), st, verify_xor(blocks));
        best_read_bat_gbs = std::max(best_read_bat_gbs, gbs);
        best_read_min_gbs = std::max(best_read_min_gbs, static_cast<double>(BW_BYTES) / 1e9 / (st.min_ms / 1e3));
    }
    for (int blocks : {512, 1024, 1280}) {
        HIP_CHECK(hipMemset(d_out, 0, blocks * sizeof(uint32_t)));
        auto st = benchmark_kernel(
            [&](int) { bw_read_uint4_kernel<true><<<blocks, 256>>>(d_src, BW_VEC, d_out); },
            5, 25);
        double gbs = print_bw("Read  strideNT", blocks, static_cast<double>(BW_BYTES), st, verify_xor(blocks));
        best_read_bat_gbs = std::max(best_read_bat_gbs, gbs);
        best_read_min_gbs = std::max(best_read_min_gbs, static_cast<double>(BW_BYTES) / 1e9 / (st.min_ms / 1e3));
    }
    for (int blocks : {128, 256, 512, 1024, 1280}) {
        HIP_CHECK(hipMemset(d_out, 0, blocks * sizeof(uint32_t)));
        auto st = benchmark_kernel(
            [&](int) { bw_read_contig_kernel<false><<<blocks, 256>>>(d_src, BW_VEC, d_out); },
            5, 25);
        double gbs = print_bw("Read  contig8", blocks, static_cast<double>(BW_BYTES), st, verify_xor(blocks));
        best_read_bat_gbs = std::max(best_read_bat_gbs, gbs);
        best_read_min_gbs = std::max(best_read_min_gbs, static_cast<double>(BW_BYTES) / 1e9 / (st.min_ms / 1e3));
    }
    for (int blocks : {128, 256, 512, 1024, 1280}) {
        HIP_CHECK(hipMemset(d_out, 0, blocks * sizeof(uint32_t)));
        auto st = benchmark_kernel(
            [&](int) { bw_read_contig_kernel<true><<<blocks, 256>>>(d_src, BW_VEC, d_out); },
            5, 25);
        double gbs = print_bw("Read  contigNT", blocks, static_cast<double>(BW_BYTES), st, verify_xor(blocks));
        best_read_bat_gbs = std::max(best_read_bat_gbs, gbs);
        best_read_min_gbs = std::max(best_read_min_gbs, static_cast<double>(BW_BYTES) / 1e9 / (st.min_ms / 1e3));
    }
    for (int blocks : {512, 1024, 1280}) {
        HIP_CHECK(hipMemset(d_out, 0, blocks * sizeof(uint32_t)));
        auto st = benchmark_kernel(
            [&](int) { bw_read_wave_seq_kernel<<<blocks, 256>>>(d_src, BW_VEC, d_out); },
            5, 25);
        double gbs = print_bw("Read  waveSeq", blocks, static_cast<double>(BW_BYTES), st, verify_xor(blocks));
        best_read_bat_gbs = std::max(best_read_bat_gbs, gbs);
        best_read_min_gbs = std::max(best_read_min_gbs, static_cast<double>(BW_BYTES) / 1e9 / (st.min_ms / 1e3));
    }

    auto verify_copy = [&]() -> bool {
        HIP_CHECK(hipMemset(d_out, 0, 1024 * sizeof(uint32_t)));
        bw_read_uint4_kernel<false><<<1024, 256>>>(d_dst, BW_VEC, d_out);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        return verify_xor(1024);
    };

    double best_copy_bat_gbs = 0.0;
    for (int blocks : {512, 1024}) {
        HIP_CHECK(hipMemset(d_dst, 0xCC, BW_BYTES));
        auto st = benchmark_kernel(
            [&](int) { bw_copy_uint4_kernel<false><<<blocks, 256>>>(d_src, d_dst, BW_VEC); },
            5, 20);
        best_copy_bat_gbs = std::max(
            best_copy_bat_gbs, print_bw("Copy  stride", blocks, BW_BYTES * 2.0, st, verify_copy()));
    }
    for (int blocks : {512, 1024}) {
        HIP_CHECK(hipMemset(d_dst, 0xCC, BW_BYTES));
        auto st = benchmark_kernel(
            [&](int) { bw_copy_uint4_kernel<true><<<blocks, 256>>>(d_src, d_dst, BW_VEC); },
            5, 20);
        best_copy_bat_gbs = std::max(
            best_copy_bat_gbs, print_bw("Copy  strideNT", blocks, BW_BYTES * 2.0, st, verify_copy()));
    }
    for (int blocks : {256, 512, 1024}) {
        HIP_CHECK(hipMemset(d_dst, 0xCC, BW_BYTES));
        auto st = benchmark_kernel(
            [&](int) { bw_copy_contig_kernel<false><<<blocks, 256>>>(d_src, d_dst, BW_VEC); },
            5, 20);
        best_copy_bat_gbs = std::max(
            best_copy_bat_gbs, print_bw("Copy  contig", blocks, BW_BYTES * 2.0, st, verify_copy()));
    }
    {
        constexpr int W_WARMUP = 5, W_ITERS = 20;
        const uint32_t last_seed = 0x12345678u + static_cast<uint32_t>(W_WARMUP + 2 * W_ITERS - 1);
        HIP_CHECK(hipMemset(d_dst, 0xCC, BW_BYTES));
        auto st = benchmark_kernel(
            [&](int i) { bw_write_uint4_kernel<<<1024, 256>>>(d_dst, BW_VEC, 0x12345678u + static_cast<uint32_t>(i)); },
            W_WARMUP, W_ITERS);
        HIP_CHECK(hipMemset(d_err, 0, sizeof(uint32_t)));
        verify_fill_kernel<<<1024, 256>>>(d_dst, BW_VEC, last_seed, d_err);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        uint32_t h_err = 1;
        HIP_CHECK(hipMemcpy(&h_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost));
        print_bw("Write uint4", 1024, static_cast<double>(BW_BYTES), st, h_err == 0);
    }

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_err));
    std::printf("  >> Best Read Roofline (batched): %.2f GB/s (%.1f%% of 256.0 GB/s) | min-iter best: %.2f GB/s\n",
                best_read_bat_gbs, 100.0 * best_read_bat_gbs / 256.0, best_read_min_gbs);
    std::printf("  >> Best Copy Roofline (batched): %.2f GB/s (%.1f%% of 256.0 GB/s)\n",
                best_copy_bat_gbs, 100.0 * best_copy_bat_gbs / 256.0);
    print_gpu_clocks("post-bw");
    std::printf("\n");

    // =========================================================================
    // 2. v_wmma_i32_16x16x16_iu8 Correctness, Peak & Glimmer 1.5 Tiled GEMMs
    // =========================================================================
    std::printf("--- [2] v_wmma_i32_16x16x16_iu8 (Glimmer 1.5: signed int8 A x unsigned uint8 B -> int32 D) ---\n");
    {
        constexpr int M = 16, N = 16, K = 64;
        std::vector<int8_t> hA(M * K);
        std::vector<uint8_t> hB(N * K);
        std::vector<int32_t> hC(M * N), hD_gpu(M * N), hD_ref(M * N);
        for (auto& v : hA) v = static_cast<int8_t>(i8_dist(rng));
        for (auto& v : hB) v = static_cast<uint8_t>(u8_dist(rng));  // full [0, 255] tests bit-7!
        for (auto& v : hC) v = i8_dist(rng) * 3;
        // Inject explicit (-128 * 255) and (127 * 255) edge cases across lanes
        hA[0] = -128; hB[0] = 255;
        hA[15 * K + 15] = -128; hB[15 * K + 15] = 255;
        hA[7 * K + 63] = 127; hB[9 * K + 63] = 255;

        cpu_gemm_ref_iu8(hA.data(), hB.data(), hD_ref.data(), M, N, K);
        for (int i = 0; i < M * N; ++i) hD_ref[i] += hC[i];

        int8_t* dA;
        uint8_t* dB;
        int32_t *dC, *dD;
        HIP_CHECK(hipMalloc(&dA, hA.size()));
        HIP_CHECK(hipMalloc(&dB, hB.size()));
        HIP_CHECK(hipMalloc(&dC, hC.size() * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&dD, hD_gpu.size() * sizeof(int32_t)));
        HIP_CHECK(hipMemset(dD, 0xCC, hD_gpu.size() * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dC, hC.data(), hC.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        test_wmma_iu8_kernel<<<1, 32>>>(dA, dB, dC, dD, K);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hD_gpu.data(), dD, hD_gpu.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        int mismatches = 0;
        for (int i = 0; i < M * N; ++i) {
            if (hD_gpu[i] != hD_ref[i]) ++mismatches;
        }
        std::printf("  Correctness (16x16x64, u8[0..255] & -128 edge cases, non-zero C): %d / %d [%s]\n",
                    mismatches, M * N, record(mismatches == 0));
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dC));
        HIP_CHECK(hipFree(dD));
    }

    // Pure in-register peak throughput
    {
        constexpr int ITERS = 4096;
        constexpr int BLOCK = 256;  // 8 waves/block
        std::vector<uint32_t> h_seed(256);
        for (auto& v : h_seed) v = rng();
        uint32_t* d_seed;
        HIP_CHECK(hipMalloc(&d_seed, 256 * sizeof(uint32_t)));
        HIP_CHECK(hipMemcpy(d_seed, h_seed.data(), 256 * sizeof(uint32_t), hipMemcpyHostToDevice));

        int max_grid = 256;  // 2048 waves total (64 waves/CU)
        int32_t* d_wout;
        HIP_CHECK(hipMalloc(&d_wout, max_grid * BLOCK * sizeof(int32_t)));

        print_gpu_clocks("pre-wmma-peak");
        for (int grid : {64, 128, 256}) {  // 512, 1024, 2048 waves (16, 32, 64 waves/CU)
            int total_waves = grid * (BLOCK / 32);
            double total_ops = static_cast<double>(total_waves) * ITERS * 8.0 * 8192.0;
            HIP_CHECK(hipMemset(d_wout, 0xCC, grid * BLOCK * sizeof(int32_t)));
            auto st = benchmark_kernel(
                [&](int) { peak_wmma_iu8_kernel<ITERS><<<grid, BLOCK>>>(d_seed, d_wout); },
                3, 15);
            double bat_tops = total_ops / 1e12 / (st.batched_ms / 1e3);
            double med_tops = total_ops / 1e12 / (st.median_ms / 1e3);
            double min_tops = total_ops / 1e12 / (st.min_ms / 1e3);
            double ops_cyc_cu_norm = bat_tops * 1e12 / (static_cast<double>(num_cus) * nom_clk_hz);
            std::printf("  Peak in-reg (%4d waves, %2d/CU): bat=%6.3f ms (%5.2f TOPS) | med=%6.3f (%5.2f) min=%6.3f (%5.2f) max=%6.3f (%.0f OPs/cyc/CU norm@%.0fMHz)\n",
                        total_waves, total_waves / num_cus, st.batched_ms, bat_tops,
                        st.median_ms, med_tops, st.min_ms, min_tops, st.max_ms,
                        ops_cyc_cu_norm, nom_clk_ghz * 1e3);
        }
        print_gpu_clocks("post-wmma-peak");
        HIP_CHECK(hipFree(d_seed));
        HIP_CHECK(hipFree(d_wout));
    }

    // Full unit test for BOTH tiled GEMM kernels with full [0..255] & -128 edge cases
    {
        constexpr int M = 128, N = 256, K = 256;
        std::vector<int8_t> hA(M * K);
        std::vector<uint8_t> hB(N * K);
        std::vector<int32_t> hD_ref(M * N), hD_gpu(M * N);
        for (auto& v : hA) v = static_cast<int8_t>(i8_dist(rng));
        for (auto& v : hB) v = static_cast<uint8_t>(u8_dist(rng));
        hA[0] = -128; hB[0] = 255;
        hA[15 * K + 127] = -128; hB[63 * K + 127] = 255;
        cpu_gemm_ref_iu8(hA.data(), hB.data(), hD_ref.data(), M, N, K);

        int8_t* dA;
        uint8_t* dB;
        int32_t* dD;
        HIP_CHECK(hipMalloc(&dA, hA.size()));
        HIP_CHECK(hipMalloc(&dB, hB.size()));
        HIP_CHECK(hipMalloc(&dD, hD_gpu.size() * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));

        // Test BM64xBN128xBK128
        HIP_CHECK(hipMemset(dD, 0xCC, hD_gpu.size() * sizeof(int32_t)));
        wmma_gemm_bm64_bn128_bk128<<<dim3(N / 128, M / 64), 256>>>(dA, dB, dD, M, N, K);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hD_gpu.data(), dD, hD_gpu.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        int mm1 = 0;
        for (int i = 0; i < M * N; ++i) if (hD_gpu[i] != hD_ref[i]) ++mm1;
        std::printf("  Tiled GEMM M=64+ correctness (128x256x256, u8[0..255] & -128): %d / %d [%s]\n",
                    mm1, M * N, record(mm1 == 0));

        // Test M=16 coalesced BN64xBK128
        HIP_CHECK(hipMemset(dD, 0xCC, 16 * N * sizeof(int32_t)));
        wmma_gemm_m16_bn64<<<dim3(N / 64), 128>>>(dA, dB, dD, N, K);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hD_gpu.data(), dD, 16 * N * sizeof(int32_t), hipMemcpyDeviceToHost));
        int mm2 = 0;
        for (int i = 0; i < 16 * N; ++i) if (hD_gpu[i] != hD_ref[i]) ++mm2;
        std::printf("  Tiled GEMM M=16  correctness ( 16x256x256, u8[0..255] & -128): %d / %d [%s]\n",
                    mm2, 16 * N, record(mm2 == 0));

        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dD));
    }

    // Glimmer 1.5 dense INT8 GEMM shapes: M=512 and M=16, N=19968, K=6656
    {
        constexpr int N = 19968;
        constexpr int K = 6656;
        constexpr int M_PREFILL = 512;
        constexpr int M_VERIFY = 16;

        std::vector<int8_t> hA(static_cast<size_t>(M_PREFILL) * K);
        std::vector<uint8_t> hB(static_cast<size_t>(N) * K);
        for (auto& v : hA) v = static_cast<int8_t>(i8_dist(rng));
        for (auto& v : hB) v = static_cast<uint8_t>(u4_dist(rng));  // exact QAT unsigned 4-bit range

        int8_t* dA;
        uint8_t* dB;
        int32_t* dD;
        HIP_CHECK(hipMalloc(&dA, hA.size()));
        HIP_CHECK(hipMalloc(&dB, hB.size()));
        HIP_CHECK(hipMalloc(&dD, static_cast<size_t>(M_PREFILL) * N * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));

        // M=512, N=19968, K=6656
        {
            dim3 grid(N / 128, M_PREFILL / 64);
            double ops = 2.0 * M_PREFILL * N * K;
            HIP_CHECK(hipMemset(dD, 0xCC, static_cast<size_t>(M_PREFILL) * N * sizeof(int32_t)));
            auto st = benchmark_kernel(
                [&](int) { wmma_gemm_bm64_bn128_bk128<<<grid, 256>>>(dA, dB, dD, M_PREFILL, N, K); },
                5, 20);
            std::vector<int32_t> hD_chk(static_cast<size_t>(M_PREFILL) * N);
            HIP_CHECK(hipMemcpy(hD_chk.data(), dD, hD_chk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            int mm = 0;
            for (int t = 0; t < 256; ++t) {
                int m = rng() % M_PREFILL;
                int n = rng() % N;
                int64_t ref = 0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<int64_t>(hA[static_cast<size_t>(m) * K + k]) *
                           static_cast<int64_t>(hB[static_cast<size_t>(n) * K + k]);
                }
                if (hD_chk[static_cast<size_t>(m) * N + n] != static_cast<int32_t>(ref)) ++mm;
            }
            double bat_tops = ops / 1e12 / (st.batched_ms / 1e3);
            double med_tops = ops / 1e12 / (st.median_ms / 1e3);
            double min_tops = ops / 1e12 / (st.min_ms / 1e3);
            std::printf("  Tiled GEMM (M=512, N=19968, K=6656): bat=%6.3f ms (%5.2f TOPS) | med=%6.3f (%5.2f) min=%6.3f (%5.2f) max=%6.3f [chk=%d/256 %s]\n",
                        st.batched_ms, bat_tops, st.median_ms, med_tops, st.min_ms, min_tops, st.max_ms,
                        mm, record(mm == 0));
        }

        // M=16, N=19968, K=6656 (DFlash-2 block_size=16; coalesced B, double-buffered BK=128)
        {
            dim3 grid(N / 64);
            double ops = 2.0 * M_VERIFY * N * K;
            double bytes = static_cast<double>(N) * K + static_cast<double>(M_VERIFY) * K +
                           static_cast<double>(M_VERIFY) * N * sizeof(int32_t);
            HIP_CHECK(hipMemset(dD, 0xCC, static_cast<size_t>(M_VERIFY) * N * sizeof(int32_t)));
            auto st = benchmark_kernel(
                [&](int) { wmma_gemm_m16_bn64<<<grid, 128>>>(dA, dB, dD, N, K); },
                5, 25);
            std::vector<int32_t> hD_chk(static_cast<size_t>(M_VERIFY) * N);
            HIP_CHECK(hipMemcpy(hD_chk.data(), dD, hD_chk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            int mm = 0;
            for (int t = 0; t < 256; ++t) {
                int m = rng() % M_VERIFY;
                int n = rng() % N;
                int64_t ref = 0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<int64_t>(hA[static_cast<size_t>(m) * K + k]) *
                           static_cast<int64_t>(hB[static_cast<size_t>(n) * K + k]);
                }
                if (hD_chk[static_cast<size_t>(m) * N + n] != static_cast<int32_t>(ref)) ++mm;
            }
            double bat_tops = ops / 1e12 / (st.batched_ms / 1e3);
            double bat_gbs = bytes / 1e9 / (st.batched_ms / 1e3);
            double med_gbs = bytes / 1e9 / (st.median_ms / 1e3);
            double min_gbs = bytes / 1e9 / (st.min_ms / 1e3);
            std::printf("  Tiled GEMM (M= 16, N=19968, K=6656): bat=%6.3f ms (%5.2f TOPS, %6.2f GB/s = %4.1f%% BW) | med=%6.3f (%6.2f) min=%6.3f (%6.2f) max=%6.3f [chk=%d/256 %s]\n",
                        st.batched_ms, bat_tops, bat_gbs, 100.0 * bat_gbs / best_read_bat_gbs,
                        st.median_ms, med_gbs, st.min_ms, min_gbs, st.max_ms,
                        mm, record(mm == 0));
        }

        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dD));
    }
    std::printf("\n");

    // =========================================================================
    // 3. v_dot4_i32_iu8 (__builtin_amdgcn_sudot4) Correctness, Peak & M=1 GEMV
    // =========================================================================
    std::printf("--- [3] v_dot4_i32_iu8 (__builtin_amdgcn_sudot4) ---\n");
    {
        constexpr int CNT = 1024;
        std::vector<uint32_t> ha(CNT), hb(CNT);
        std::vector<int32_t> hc(CNT), h_out(CNT), h_ref(CNT);
        for (int i = 0; i < CNT; ++i) {
            uint8_t a0 = (i == 0) ? 255 : static_cast<uint8_t>(u8_dist(rng));
            uint8_t a1 = (i == 0) ? 15  : static_cast<uint8_t>(u4_dist(rng));
            uint8_t a2 = static_cast<uint8_t>(u8_dist(rng));
            uint8_t a3 = static_cast<uint8_t>(u4_dist(rng));
            int8_t b0 = (i == 0) ? -128 : static_cast<int8_t>(i8_dist(rng));
            int8_t b1 = (i == 0) ? 127  : static_cast<int8_t>(i8_dist(rng));
            int8_t b2 = static_cast<int8_t>(i8_dist(rng));
            int8_t b3 = static_cast<int8_t>(i8_dist(rng));
            ha[i] = pack_i8x4(static_cast<int8_t>(a0), static_cast<int8_t>(a1),
                              static_cast<int8_t>(a2), static_cast<int8_t>(a3));
            hb[i] = pack_i8x4(b0, b1, b2, b3);
            hc[i] = i8_dist(rng) * 11;
            h_ref[i] = hc[i] + static_cast<int>(a0) * b0 + static_cast<int>(a1) * b1 +
                       static_cast<int>(a2) * b2 + static_cast<int>(a3) * b3;
        }
        uint32_t *da, *db;
        int32_t *dc, *dout;
        HIP_CHECK(hipMalloc(&da, CNT * 4));
        HIP_CHECK(hipMalloc(&db, CNT * 4));
        HIP_CHECK(hipMalloc(&dc, CNT * 4));
        HIP_CHECK(hipMalloc(&dout, CNT * 4));
        HIP_CHECK(hipMemset(dout, 0xCC, CNT * 4));
        HIP_CHECK(hipMemcpy(da, ha.data(), CNT * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db, hb.data(), CNT * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dc, hc.data(), CNT * 4, hipMemcpyHostToDevice));
        test_sudot4_kernel<<<CNT / 256, 256>>>(da, db, dc, dout, CNT);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_out.data(), dout, CNT * 4, hipMemcpyDeviceToHost));
        int mm = 0;
        for (int i = 0; i < CNT; ++i) if (h_out[i] != h_ref[i]) ++mm;
        std::printf("  Correctness (incl. 255*-128 edge case): %d / %d [%s]\n",
                    mm, CNT, record(mm == 0));
        HIP_CHECK(hipFree(da));
        HIP_CHECK(hipFree(db));
        HIP_CHECK(hipFree(dc));
        HIP_CHECK(hipFree(dout));
    }

    // Peak in-register throughput for v_dot4_i32_iu8
    {
        constexpr int ITERS = 16384;
        constexpr int BLOCK = 256;
        std::vector<uint32_t> h_seed(256);
        for (auto& v : h_seed) v = rng();
        uint32_t* d_seed;
        HIP_CHECK(hipMalloc(&d_seed, 256 * sizeof(uint32_t)));
        HIP_CHECK(hipMemcpy(d_seed, h_seed.data(), 256 * sizeof(uint32_t), hipMemcpyHostToDevice));
        int32_t* d_out;
        HIP_CHECK(hipMalloc(&d_out, 256 * BLOCK * sizeof(int32_t)));

        for (int grid : {64, 128, 256}) {  // 512, 1024, 2048 waves
            int total_threads = grid * BLOCK;
            double total_ops = static_cast<double>(total_threads) * ITERS * 8.0 * 8.0;
            HIP_CHECK(hipMemset(d_out, 0xCC, total_threads * sizeof(int32_t)));
            auto st = benchmark_kernel(
                [&](int) { peak_sudot4_kernel<ITERS><<<grid, BLOCK>>>(d_seed, d_out); },
                3, 15);
            double bat_tops = total_ops / 1e12 / (st.batched_ms / 1e3);
            double med_tops = total_ops / 1e12 / (st.median_ms / 1e3);
            double min_tops = total_ops / 1e12 / (st.min_ms / 1e3);
            double ops_cyc_cu_norm = bat_tops * 1e12 / (static_cast<double>(num_cus) * nom_clk_hz);
            std::printf("  Peak in-reg (%4d waves, %2d/CU): bat=%6.3f ms (%5.2f TOPS) | med=%6.3f (%5.2f) min=%6.3f (%5.2f) max=%6.3f (%.0f OPs/cyc/CU norm@%.0fMHz)\n",
                        grid * (BLOCK / 32), (grid * (BLOCK / 32)) / num_cus,
                        st.batched_ms, bat_tops, st.median_ms, med_tops, st.min_ms, min_tops, st.max_ms,
                        ops_cyc_cu_norm, nom_clk_ghz * 1e3);
        }
        HIP_CHECK(hipFree(d_seed));
        HIP_CHECK(hipFree(d_out));
    }

    // Cold-L3 W4A8 M=1 GEMV baseline (N=19968, K=6656, Meta low_nibble_even_col layout)
    // Rotates across 8 independent allocations (8 * 66.45 MB = 531.6 MB > 16x 32 MiB L3).
    {
        constexpr int N = 19968;
        constexpr int K = 6656;
        constexpr int K_VEC = K / 32;  // 208 uint4 per row
        constexpr int K_GRP = K / 8;   // 832 groups of 8 elements
        constexpr size_t W_BYTES_40 = static_cast<size_t>(N) * (K / 2);  // 66,453,504 B (4.0 bpw raw)
        constexpr size_t W_META_GS256 = (static_cast<size_t>(N) * (K / 256)) * 4;  // FP16 scale + offset
        constexpr size_t W_BYTES_4125 = W_BYTES_40 + W_META_GS256;  // 68,530,176 B (4.125 bpw)
        constexpr int NUM_BUFS = 8;

        std::vector<uint8_t> hW_base(W_BYTES_40);
        std::vector<int8_t> hx(K);
        std::vector<int32_t> hx_even(K_GRP), hx_odd(K_GRP), hy_ref(N, 0), hy_gpu(N, 0);

        for (auto& b : hW_base) b = static_cast<uint8_t>(u8_dist(rng));
        for (auto& x : hx) x = static_cast<int8_t>(i8_dist(rng));

        for (int g = 0; g < K_GRP; ++g) {
            hx_even[g] = static_cast<int32_t>(pack_i8x4(
                hx[g * 8 + 0], hx[g * 8 + 2], hx[g * 8 + 4], hx[g * 8 + 6]));
            hx_odd[g] = static_cast<int32_t>(pack_i8x4(
                hx[g * 8 + 1], hx[g * 8 + 3], hx[g * 8 + 5], hx[g * 8 + 7]));
        }

        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            const uint8_t* row = hW_base.data() + static_cast<size_t>(n) * (K / 2);
            for (int g = 0; g < K_GRP; ++g) {
                for (int j = 0; j < 4; ++j) {
                    uint8_t packed = row[g * 4 + j];
                    acc += static_cast<int>(packed & 0x0F) * static_cast<int>(hx[g * 8 + j * 2 + 0]);
                    acc += static_cast<int>((packed >> 4) & 0x0F) * static_cast<int>(hx[g * 8 + j * 2 + 1]);
                }
            }
            hy_ref[n] = acc;
        }

        std::vector<uint4*> d_W(NUM_BUFS);
        for (int b = 0; b < NUM_BUFS; ++b) {
            HIP_CHECK(hipMalloc(&d_W[b], W_BYTES_40));
            HIP_CHECK(hipMemcpy(d_W[b], hW_base.data(), W_BYTES_40, hipMemcpyHostToDevice));
        }
        int4 *d_xe, *d_xo;
        int32_t *d_y;
        HIP_CHECK(hipMalloc(&d_xe, K_GRP * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_xo, K_GRP * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_y, N * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_xe, hx_even.data(), K_GRP * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_xo, hx_odd.data(), K_GRP * sizeof(int32_t), hipMemcpyHostToDevice));

        int grid = N / 16;  // 1248 blocks x 256 threads (16 rows/block)
        double ops = 2.0 * N * K;
        double bytes_40 = static_cast<double>(W_BYTES_40) + static_cast<double>(K) + static_cast<double>(N) * 4.0;
        HIP_CHECK(hipMemset(d_y, 0xCC, N * sizeof(int32_t)));
        print_gpu_clocks("pre-gemv");
        auto st = benchmark_kernel(
            [&](int iter) {
                gemv_w4a8_sudot4_kernel<<<grid, 256>>>(d_W[iter % NUM_BUFS], d_xe, d_xo, d_y, N, K_VEC);
            },
            NUM_BUFS, 40);
        print_gpu_clocks("post-gemv");

        // Poison and explicitly verify buffer 0
        HIP_CHECK(hipMemset(d_y, 0xCC, N * sizeof(int32_t)));
        gemv_w4a8_sudot4_kernel<<<grid, 256>>>(d_W[0], d_xe, d_xo, d_y, N, K_VEC);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hy_gpu.data(), d_y, N * sizeof(int32_t), hipMemcpyDeviceToHost));
        int mm = 0;
        for (int n = 0; n < N; ++n) if (hy_gpu[n] != hy_ref[n]) ++mm;

        double bat_gbs = bytes_40 / 1e9 / (st.batched_ms / 1e3);
        double med_gbs = bytes_40 / 1e9 / (st.median_ms / 1e3);
        double min_gbs = bytes_40 / 1e9 / (st.min_ms / 1e3);
        double bat_tops = ops / 1e12 / (st.batched_ms / 1e3);
        std::printf("  M=1 W4A8 GEMV (N=19968, K=6656, low_nibble_even_col, cold-L3 8x66.45MB ring):\n");
        std::printf("    4.0 bpw raw bytes (W+x+y): %.2f MB (ref: fractional_q4 gs=256 4.125 bpw W+meta = %.2f MB, +3.125%%, not read here)\n",
                    bytes_40 / 1e6, static_cast<double>(W_BYTES_4125) / 1e6);
        std::printf("    bat=%6.3f ms (%6.2f GB/s, %5.1f%% of read roofline, %5.2f TOPS)\n",
                    st.batched_ms, bat_gbs, 100.0 * bat_gbs / best_read_bat_gbs, bat_tops);
        std::printf("    med=%6.3f ms (%6.2f GB/s) | min=%6.3f ms (%6.2f GB/s) | max=%6.3f ms [chk=%d/%d %s]\n",
                    st.median_ms, med_gbs, st.min_ms, min_gbs, st.max_ms, mm, N, record(mm == 0));
        std::printf("    roofline sanity check (read_bat >= gemv_bat): %.2f >= %.2f -> %s\n",
                    best_read_bat_gbs, bat_gbs,
                    best_read_bat_gbs >= bat_gbs ? "OK" : "NOTE: GEMV slightly exceeded read kernel");

        for (int b = 0; b < NUM_BUFS; ++b) HIP_CHECK(hipFree(d_W[b]));
        HIP_CHECK(hipFree(d_xe));
        HIP_CHECK(hipFree(d_xo));
        HIP_CHECK(hipFree(d_y));
    }

    std::printf("\nALL CHECKS: %s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
