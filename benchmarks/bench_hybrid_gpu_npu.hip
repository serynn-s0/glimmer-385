#include "glimmer385/npu_hsa.hpp"

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using glimmer385::npu::ArgPair;
using glimmer385::npu::NpuBuffer;
using glimmer385::npu::NpuHsaContext;
using glimmer385::npu::NpuKernel;

#define HIP_CHECK(expr)                                                                         \
    do {                                                                                        \
        hipError_t _err = (expr);                                                               \
        if (_err != hipSuccess) {                                                               \
            std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,      \
                         hipGetErrorString(_err));                                              \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

using Clock = std::chrono::steady_clock;
using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool file_exists(const std::string& path) {
    std::ifstream ifs(path);
    return ifs.good();
}

// Best-effort sysfs clock/power/temp snapshot matching bench_gpu_roofline.hip.
void print_clocks(const char* label) {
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
                fclk_line[sizeof(fclk_line) - 1] = '\0';
                break;
            }
        }
        std::fclose(f);
    }
    std::printf("  [clocks %s] sclk=%.0f MHz, fclk=[%s], power=%.1f W, temp=%.1f C\n", label,
                freq_hz >= 0 ? static_cast<double>(freq_hz) / 1e6 : -1.0, fclk_line,
                power_uw >= 0 ? static_cast<double>(power_uw) / 1e6 : -1.0,
                temp_mc >= 0 ? static_cast<double>(temp_mc) / 1e3 : -1.0);
}

// -----------------------------------------------------------------------------
// GPU kernels (gfx1151, Wave32)
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(256) void gpu_write_pattern_kernel(uint32_t* __restrict__ dst,
                                                                std::size_t n_words,
                                                                uint32_t salt) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_words) {
        dst[idx] = static_cast<uint32_t>(idx * 2654435761u ^ salt);
    }
}

__global__ __launch_bounds__(256) void gpu_verify_pattern_kernel(const uint32_t* __restrict__ src,
                                                                 std::size_t n_words,
                                                                 uint32_t salt,
                                                                 unsigned long long* err_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_words) {
        const uint32_t expected = static_cast<uint32_t>(idx * 2654435761u ^ salt);
        if (src[idx] != expected) {
            atomicAdd(err_count, 1ull);
        }
    }
}

__global__ __launch_bounds__(256) void gpu_fill_i8_kernel(int8_t* __restrict__ dst,
                                                          std::size_t n_bytes, int8_t val) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_bytes) {
        dst[idx] = val;
    }
}

__global__ __launch_bounds__(256) void gpu_verify_i32_kernel(const int32_t* __restrict__ src,
                                                             std::size_t n_elems, int32_t expected,
                                                             unsigned long long* err_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elems && src[idx] != expected) {
        atomicAdd(err_count, 1ull);
    }
}

// Compute-bound peak INT8 WMMA kernel (matches bench_gpu_roofline.hip).
template <int ITERS>
__global__ __launch_bounds__(256) void peak_wmma_iu8_kernel(const uint32_t* __restrict__ seed,
                                                            int32_t* __restrict__ out) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = seed[tid & 255];

    const v4i a0 = {static_cast<int>(s ^ 0x13579BDFu), static_cast<int>(s ^ 0x2468ACE0u),
                    static_cast<int>(s ^ 0x369CF258u), static_cast<int>(s ^ 0x7F1E2D3Cu)};
    const v4i a1 = {static_cast<int>((s + 17u) ^ 0x11223344u),
                    static_cast<int>((s + 31u) ^ 0x55667788u),
                    static_cast<int>((s + 47u) ^ 0x19283746u),
                    static_cast<int>((s + 61u) ^ 0x64738291u)};
    const v4i b0 = {static_cast<int>(s & 0x0F0F0F0Fu), static_cast<int>((s >> 1) & 0x0F0F0F0Fu),
                    static_cast<int>((s >> 2) & 0x0F0F0F0Fu),
                    static_cast<int>((s >> 3) & 0x0F0F0F0Fu)};
    const v4i b1 = {static_cast<int>((s ^ 0x05050505u) & 0x0F0F0F0Fu),
                    static_cast<int>((s ^ 0x0A0A0A0Au) & 0x0F0F0F0Fu),
                    static_cast<int>((s ^ 0x03030303u) & 0x0F0F0F0Fu),
                    static_cast<int>((s ^ 0x0C0C0C0Cu) & 0x0F0F0F0Fu)};

    auto init_acc = [&](int base) -> v8i {
        v8i r;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            r[i] = static_cast<int>(s + static_cast<uint32_t>(base + i * 13));
        return r;
    };
    v8i c0 = init_acc(1), c1 = init_acc(2), c2 = init_acc(3), c3 = init_acc(5);
    v8i c4 = init_acc(7), c5 = init_acc(11), c6 = init_acc(17), c7 = init_acc(19);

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

// Realistic dense tiled INT8 WMMA GEMM (BM=64, BN=128, BK=128, matches bench_gpu_roofline.hip).
__global__ __launch_bounds__(256) void wmma_gemm_bm64_bn128_bk128(const int8_t* __restrict__ A,
                                                                  const uint8_t* __restrict__ B_nk,
                                                                  int32_t* __restrict__ D,
                                                                  int /*M*/, int N, int K) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int PAD = 16;
    constexpr int STRIDE = BK + PAD;

    __shared__ alignas(16) int8_t As[2][BM][STRIDE];
    __shared__ alignas(16) uint8_t Bs[2][BN][STRIDE];

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int mn = lane & 15;
    const int half = lane >> 4;
    const int wave_m = (wave_id >> 2) * 32;
    const int wave_n = (wave_id & 3) * 32;

    const int load_r = tid >> 3;
    const int load_c = (tid & 7) << 4;
    const std::size_t a_r0_off = static_cast<std::size_t>(block_m + load_r) * K + load_c;
    const std::size_t a_r1_off = static_cast<std::size_t>(block_m + load_r + 32) * K + load_c;
    const std::size_t b_r0_off = static_cast<std::size_t>(block_n + load_r) * K + load_c;
    const std::size_t b_r1_off = static_cast<std::size_t>(block_n + load_r + 32) * K + load_c;
    const std::size_t b_r2_off = static_cast<std::size_t>(block_n + load_r + 64) * K + load_c;
    const std::size_t b_r3_off = static_cast<std::size_t>(block_n + load_r + 96) * K + load_c;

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
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k);
        if (has_next) {
            const int k_next = (kt + 1) * BK;
            a_r0 = *reinterpret_cast<const uint4*>(&A[a_r0_off + k_next]);
            a_r1 = *reinterpret_cast<const uint4*>(&A[a_r1_off + k_next]);
            b_r0 = *reinterpret_cast<const uint4*>(&B_nk[b_r0_off + k_next]);
            b_r1 = *reinterpret_cast<const uint4*>(&B_nk[b_r1_off + k_next]);
            b_r2 = *reinterpret_cast<const uint4*>(&B_nk[b_r2_off + k_next]);
            b_r3 = *reinterpret_cast<const uint4*>(&B_nk[b_r3_off + k_next]);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const v4i a_f0 = *reinterpret_cast<const v4i*>(&As[cur][wave_m + mn][kk]);
            const v4i a_f1 = *reinterpret_cast<const v4i*>(&As[cur][wave_m + 16 + mn][kk]);
            const v4i b_f0 = *reinterpret_cast<const v4i*>(&Bs[cur][wave_n + mn][kk]);
            const v4i b_f1 = *reinterpret_cast<const v4i*>(&Bs[cur][wave_n + 16 + mn][kk]);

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

    const int out_n0 = block_n + wave_n + mn;
    const int out_n1 = out_n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::size_t m0 = static_cast<std::size_t>(block_m + wave_m + i * 2 + half) * N;
        const std::size_t m1 = static_cast<std::size_t>(block_m + wave_m + 16 + i * 2 + half) * N;
        D[m0 + out_n0] = acc00[i];
        D[m0 + out_n1] = acc01[i];
        D[m1 + out_n0] = acc10[i];
        D[m1 + out_n1] = acc11[i];
    }
}

// Decode M=1 W4A8 GEMV using native sudot4 (matches bench_gpu_roofline.hip).
__global__ __launch_bounds__(256) void gemv_w4a8_sudot4_kernel(
    const uint4* __restrict__ W_packed, const int4* __restrict__ x_even,
    const int4* __restrict__ x_odd, int32_t* __restrict__ y, int N, int K_vec) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t sub = lane & 15;
    const uint32_t row_in_wave = lane >> 4;
    const uint32_t wave_in_block = threadIdx.x >> 5;
    const int row = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(wave_in_block) * 2 +
                    static_cast<int>(row_in_wave);
    if (row >= N) return;

    const uint4* w_row = W_packed + static_cast<std::size_t>(row) * K_vec;
    int32_t acc0 = 0, acc1 = 0;
    for (int kv = static_cast<int>(sub); kv < K_vec; kv += 16) {
        const uint4 wv = w_row[kv];
        const int4 xe = x_even[kv];
        const int4 xo = x_odd[kv];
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
// Test 0: Zero-copy GPU (gfx1151) <-> NPU (aie2p) buffer sharing
// -----------------------------------------------------------------------------
bool test_zero_copy_gpu_npu(NpuHsaContext& ctx, const std::string& kernel_root) {
    std::cout << "\n=== Test 0: Zero-Copy GPU (gfx1151) <-> NPU (aie2p) Buffer Sharing ===\n";
    if (ctx.gpu_agent().handle == 0) {
        std::cerr << "  FAIL: no GPU HSA agent found\n";
        return false;
    }

    // Subtest 0A: 16 MiB passthrough on the EXACT SAME NpuBuffer granted to gpu_agent().
    const std::string pt_dir = kernel_root + "/passthrough_8col_16m";
    const std::string g_dir = kernel_root + "/gemm_i8_512x1024x1024";
    if (!file_exists(pt_dir + "/main.pdi") || !file_exists(g_dir + "/main.pdi")) {
        std::cerr << "  FAIL: missing kernel artifacts for zero-copy test\n";
        return false;
    }

    unsigned long long* d_err = nullptr;
    HIP_CHECK(hipMalloc(&d_err, sizeof(unsigned long long)));

    auto run_pt_zerocopy = [&](std::size_t nbytes, const std::string& dir, const char* label) {
        // Use CPU fine-grained vmem mapped RW to {cpu, gpu, aie} (proven zero-copy path on ROCm 10.2).
        NpuBuffer in_buf = ctx.alloc_shared_buffer(nbytes);
        NpuBuffer out_buf = ctx.alloc_shared_buffer(nbytes);
        std::memset(out_buf.data(), 0xEE, nbytes);

        const std::size_t nwords = nbytes / sizeof(uint32_t);
        const uint32_t salt = 0x5A3CC3A5u;
        const int blocks = static_cast<int>((nwords + 255) / 256);

        // GPU writes input directly into the NPU vmem VA (zero host copy).
        gpu_write_pattern_kernel<<<blocks, 256>>>(in_buf.as<uint32_t>(), nwords, salt);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        // NPU reads GPU-written buffer and writes output directly into NPU+GPU shared VA.
        NpuKernel pt = ctx.load_pdi_insts(dir + "/main.pdi", dir + "/insts.bin");
        const ArgPair args[2] = {in_buf.as_arg(), out_buf.as_arg()};
        ctx.dispatch_sync(pt, args, 5ull * 1000 * 1000 * 1000);

        // GPU verifies output directly from the shared VA (zero host copy).
        HIP_CHECK(hipMemset(d_err, 0, sizeof(unsigned long long)));
        gpu_verify_pattern_kernel<<<blocks, 256>>>(out_buf.as<uint32_t>(), nwords, salt, d_err);
        HIP_CHECK(hipGetLastError());
        unsigned long long gpu_mismatches = 0;
        HIP_CHECK(hipMemcpy(&gpu_mismatches, d_err, sizeof(unsigned long long),
                            hipMemcpyDeviceToHost));

        // CPU independently verifies exact output.
        std::size_t cpu_mismatches = 0;
        const uint32_t* out_p = out_buf.as<uint32_t>();
        for (std::size_t i = 0; i < nwords; ++i) {
            if (out_p[i] != static_cast<uint32_t>(i * 2654435761u ^ salt)) {
                ++cpu_mismatches;
            }
        }
        const bool pass = (gpu_mismatches == 0 && cpu_mismatches == 0);
        std::cout << "  [" << label << "] va_in=0x" << std::hex << in_buf.va() << " va_out=0x"
                  << out_buf.va() << std::dec << " gpu_mismatches=" << gpu_mismatches
                  << " cpu_mismatches=" << cpu_mismatches << " -> " << (pass ? "PASS" : "FAIL")
                  << "\n";
        return pass;
    };

    bool ok = true;
    ok &= run_pt_zerocopy(16ull * 1024 * 1024, pt_dir, "Passthrough 16 MiB GPU->NPU->GPU");

    // Subtest 0B: GPU fills A (all 3s) and B (all 7s), NPU runs 32-core GEMM 512x1024x1024,
    // GPU verifies every single output element equals 1024 * 3 * 7 = 21504!
    {
        const std::size_t a_bytes = 512ull * 1024;
        const std::size_t b_bytes = 1024ull * 1024;
        const std::size_t c_elems = 512ull * 1024;
        const std::size_t c_bytes = c_elems * sizeof(int32_t);
        NpuBuffer A = ctx.alloc_shared_buffer(a_bytes);
        NpuBuffer B = ctx.alloc_shared_buffer(b_bytes);
        NpuBuffer C = ctx.alloc_shared_buffer(c_bytes);
        std::memset(C.data(), 0xCC, c_bytes);

        gpu_fill_i8_kernel<<<static_cast<int>((a_bytes + 255) / 256), 256>>>(A.as<int8_t>(),
                                                                             a_bytes, 3);
        gpu_fill_i8_kernel<<<static_cast<int>((b_bytes + 255) / 256), 256>>>(B.as<int8_t>(),
                                                                             b_bytes, 7);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        NpuKernel gk = ctx.load_pdi_insts(g_dir + "/main.pdi", g_dir + "/insts.bin");
        const ArgPair args[3] = {A.as_arg(), B.as_arg(), C.as_arg()};
        ctx.dispatch_sync(gk, args, 5ull * 1000 * 1000 * 1000);

        const int32_t expected = 1024 * 3 * 7;
        HIP_CHECK(hipMemset(d_err, 0, sizeof(unsigned long long)));
        gpu_verify_i32_kernel<<<static_cast<int>((c_elems + 255) / 256), 256>>>(
            C.as<int32_t>(), c_elems, expected, d_err);
        HIP_CHECK(hipGetLastError());
        unsigned long long gpu_mismatches = 0;
        HIP_CHECK(hipMemcpy(&gpu_mismatches, d_err, sizeof(unsigned long long),
                            hipMemcpyDeviceToHost));
        std::size_t cpu_mismatches = 0;
        const int32_t* cp = C.as<int32_t>();
        for (std::size_t i = 0; i < c_elems; ++i) {
            if (cp[i] != expected) {
                ++cpu_mismatches;
            }
        }
        const bool pass = (gpu_mismatches == 0 && cpu_mismatches == 0);
        std::cout << "  [GEMM 512x1024x1024 GPU->NPU->GPU] expected=" << expected
                  << " gpu_mismatches=" << gpu_mismatches << " cpu_mismatches=" << cpu_mismatches
                  << " -> " << (pass ? "PASS" : "FAIL") << "\n";
        ok &= pass;
    }

    HIP_CHECK(hipFree(d_err));
    return ok;
}

// -----------------------------------------------------------------------------
// Test A: Simultaneous GPU (gfx1151) + NPU (aie2p) Compute Scaling
// -----------------------------------------------------------------------------
bool test_hybrid_compute(NpuHsaContext& ctx, const std::string& kernel_root) {
    std::cout << "\n=== Test A: Hybrid Prefill Compute Scaling (gfx1151 + aie2p) ===\n";

    // Allocate GPU WMMA peak buffers + realistic tiled GEMM buffers (M=1024, N=4096, K=2048).
    constexpr int PEAK_ITERS = 256;
    constexpr int PEAK_BLOCKS = 32 * 4 * 4; // 512 blocks of 256 threads
    constexpr int PEAK_THREADS = 256;
    uint32_t* d_seed = nullptr;
    int32_t* d_peak_out = nullptr;
    HIP_CHECK(hipMalloc(&d_seed, 256 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_peak_out, static_cast<std::size_t>(PEAK_BLOCKS) * PEAK_THREADS * sizeof(int32_t)));
    std::vector<uint32_t> h_seed(256);
    for (int i = 0; i < 256; ++i) h_seed[i] = static_cast<uint32_t>(i * 1103515245u + 12345u);
    HIP_CHECK(hipMemcpy(d_seed, h_seed.data(), 256 * sizeof(uint32_t), hipMemcpyHostToDevice));

    // Peak WMMA ops per launch: blocks * waves * ITERS * 8 WMMA/iter * 2 * 16 * 16 * 16.
    const double peak_ops_per_launch = static_cast<double>(PEAK_BLOCKS) * (PEAK_THREADS / 32) *
                                       PEAK_ITERS * 8.0 * (2.0 * 16.0 * 16.0 * 16.0);

    // Realistic tiled GEMM buffers: M=1024, N=4096, K=2048 (17.18 Gops/launch).
    constexpr int GM = 1024, GN = 4096, GK = 2048;
    int8_t* d_A = nullptr;
    uint8_t* d_B = nullptr;
    int32_t* d_D = nullptr;
    HIP_CHECK(hipMalloc(&d_A, static_cast<std::size_t>(GM) * GK));
    HIP_CHECK(hipMalloc(&d_B, static_cast<std::size_t>(GN) * GK));
    HIP_CHECK(hipMalloc(&d_D, static_cast<std::size_t>(GM) * GN * sizeof(int32_t)));
    HIP_CHECK(hipMemset(d_A, 1, static_cast<std::size_t>(GM) * GK));
    HIP_CHECK(hipMemset(d_B, 2, static_cast<std::size_t>(GN) * GK));
    const double tiled_ops_per_launch = 2.0 * static_cast<double>(GM) * GN * GK;
    const dim3 gemm_grid(GN / 128, GM / 64);

    hipStream_t stream{};
    HIP_CHECK(hipStreamCreate(&stream));

    auto run_pair = [&](const char* label, bool use_peak_gpu, const std::string& npu_dir,
                        bool is_regpeak, double npu_ops_per_disp, int npu_batch) -> bool {
        if (!file_exists(npu_dir + "/main.pdi")) {
            std::cerr << "  FAIL: missing " << npu_dir << "/main.pdi\n";
            return false;
        }
        std::cout << "\n  --- " << label << " ---\n";
        NpuKernel npu_k = ctx.load_pdi_insts(npu_dir + "/main.pdi", npu_dir + "/insts.bin");
        NpuBuffer na, nb, nc;
        if (is_regpeak) {
            na = ctx.alloc_buffer(64ull * 64);
            nb = ctx.alloc_buffer(64ull * 64);
            nc = ctx.alloc_buffer(32ull * 64 * 64 * 4);
        } else {
            na = ctx.alloc_buffer(1024ull * 4096);
            nb = ctx.alloc_buffer(4096ull * 2048);
            nc = ctx.alloc_buffer(1024ull * 2048 * 4);
        }
        std::memset(na.data(), 2, na.size());
        std::memset(nb.data(), 3, nb.size());
        std::memset(nc.data(), 0, nc.size());
        const ArgPair nargs[3] = {na.as_arg(), nb.as_arg(), nc.as_arg()};

        auto launch_gpu = [&]() {
            if (use_peak_gpu) {
                peak_wmma_iu8_kernel<PEAK_ITERS><<<PEAK_BLOCKS, PEAK_THREADS, 0, stream>>>(
                    d_seed, d_peak_out);
            } else {
                wmma_gemm_bm64_bn128_bk128<<<gemm_grid, 256, 0, stream>>>(d_A, d_B, d_D, GM, GN,
                                                                          GK);
            }
        };
        const double gpu_ops_per_launch = use_peak_gpu ? peak_ops_per_launch : tiled_ops_per_launch;

        // Identical 500 ms burn-in + 1000 ms timed window per mode for fair STAPM/PPT clocks.
        constexpr double kBurnMs = 500.0;
        constexpr double kWindowMs = 1000.0;

        // 1) GPU alone (500 ms burn-in -> 1000 ms timed, mid-window clocks).
        {
            const auto wb = Clock::now();
            do {
                for (int i = 0; i < 4; ++i) launch_gpu();
                HIP_CHECK(hipStreamSynchronize(stream));
            } while (elapsed_ms(wb, Clock::now()) < kBurnMs);
        }
        int gpu_iters_solo = 0;
        bool gpu_clk_sampled = false;
        const auto gt0 = Clock::now();
        do {
            for (int i = 0; i < 4; ++i) launch_gpu();
            if (!gpu_clk_sampled && elapsed_ms(gt0, Clock::now()) >= 0.5 * kWindowMs) {
                print_clocks("gpu-solo mid");
                gpu_clk_sampled = true;
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            gpu_iters_solo += 4;
        } while (elapsed_ms(gt0, Clock::now()) < kWindowMs);
        const double gpu_ms_solo = elapsed_ms(gt0, Clock::now());
        const double gpu_tops_solo =
            (gpu_ops_per_launch * gpu_iters_solo / (gpu_ms_solo * 1e-3)) / 1e12;

        // 2) NPU alone (500 ms burn-in -> 1000 ms timed, mid-window clocks).
        {
            const auto wb = Clock::now();
            do {
                ctx.dispatch_repeat_sync(npu_k, nargs, npu_batch, npu_batch,
                                         10ull * 1000 * 1000 * 1000);
            } while (elapsed_ms(wb, Clock::now()) < kBurnMs);
        }
        int npu_disp_solo = 0;
        bool npu_clk_sampled = false;
        const auto nt0 = Clock::now();
        do {
            ctx.dispatch_repeat_sync(npu_k, nargs, npu_batch, npu_batch,
                                     10ull * 1000 * 1000 * 1000);
            npu_disp_solo += npu_batch;
            if (!npu_clk_sampled && elapsed_ms(nt0, Clock::now()) >= 0.5 * kWindowMs) {
                print_clocks("npu-solo mid");
                npu_clk_sampled = true;
            }
        } while (elapsed_ms(nt0, Clock::now()) < kWindowMs);
        const double npu_ms_solo = elapsed_ms(nt0, Clock::now());
        const double npu_tops_solo =
            (npu_ops_per_disp * npu_disp_solo / (npu_ms_solo * 1e-3)) / 1e12;

        // 3) GPU + NPU simultaneously (500 ms concurrent burn-in -> 1000 ms timed, mid-window clocks).
        // Poison output buffers right before timed concurrent run to verify bit-exactness under load.
        std::memset(nc.data(), 0xCC, nc.size());
        if (!use_peak_gpu) {
            HIP_CHECK(hipMemset(d_D, 0xCC, static_cast<std::size_t>(GM) * GN * sizeof(int32_t)));
        }

        std::barrier sync_burn(2);
        std::barrier sync_start(2);
        std::atomic<bool> burn_stop{false};
        std::atomic<bool> stop{false};
        int gpu_iters_sim = 0;
        int npu_disp_sim = 0;
        double gpu_ms_sim = 0.0;
        double npu_ms_sim = 0.0;
        std::string npu_err;

        std::thread npu_thread([&]() {
            bool reached_start = false;
            try {
                sync_burn.arrive_and_wait();
                while (!burn_stop.load(std::memory_order_relaxed)) {
                    ctx.dispatch_repeat_sync(npu_k, nargs, npu_batch, npu_batch,
                                             10ull * 1000 * 1000 * 1000);
                }
                reached_start = true;
                sync_start.arrive_and_wait();
                const auto t0 = Clock::now();
                while (!stop.load(std::memory_order_relaxed)) {
                    ctx.dispatch_repeat_sync(npu_k, nargs, npu_batch, npu_batch,
                                             10ull * 1000 * 1000 * 1000);
                    npu_disp_sim += npu_batch;
                }
                npu_ms_sim = elapsed_ms(t0, Clock::now());
            } catch (const std::exception& e) {
                npu_err = e.what();
                burn_stop.store(true, std::memory_order_relaxed);
                stop.store(true, std::memory_order_relaxed);
                if (!reached_start) {
                    sync_start.arrive_and_drop();
                }
            }
        });

        std::thread gpu_thread([&]() {
            sync_burn.arrive_and_wait();
            const auto wb = Clock::now();
            while (elapsed_ms(wb, Clock::now()) < kBurnMs &&
                   !burn_stop.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 4; ++i) launch_gpu();
                HIP_CHECK(hipStreamSynchronize(stream));
            }
            burn_stop.store(true, std::memory_order_relaxed);

            sync_start.arrive_and_wait();
            bool sim_clk_sampled = false;
            const auto t0 = Clock::now();
            while (elapsed_ms(t0, Clock::now()) < kWindowMs &&
                   !stop.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 4; ++i) launch_gpu();
                if (!sim_clk_sampled && elapsed_ms(t0, Clock::now()) >= 0.5 * kWindowMs) {
                    print_clocks("hybrid-sim mid");
                    sim_clk_sampled = true;
                }
                HIP_CHECK(hipStreamSynchronize(stream));
                gpu_iters_sim += 4;
            }
            stop.store(true, std::memory_order_relaxed);
            gpu_ms_sim = elapsed_ms(t0, Clock::now());
        });

        gpu_thread.join();
        npu_thread.join();
        if (!npu_err.empty()) {
            std::cerr << "  FAIL: NPU thread error during simultaneous run: " << npu_err << "\n";
            return false;
        }

        // Verify exact outputs after simultaneous GPU+NPU execution.
        const int32_t npu_expected = is_regpeak ? (64 * 2 * 3 * 1024) : (4096 * 2 * 3);
        const std::size_t npu_c_elems = nc.size() / sizeof(int32_t);
        std::size_t npu_bad = 0;
        const int32_t* ncp = nc.as<int32_t>();
        for (std::size_t i = 0; i < npu_c_elems; ++i) {
            if (ncp[i] != npu_expected) ++npu_bad;
        }
        std::size_t gpu_bad = 0;
        if (!use_peak_gpu) {
            unsigned long long* d_err = nullptr;
            HIP_CHECK(hipMalloc(&d_err, sizeof(unsigned long long)));
            HIP_CHECK(hipMemset(d_err, 0, sizeof(unsigned long long)));
            const std::size_t d_elems = static_cast<std::size_t>(GM) * GN;
            gpu_verify_i32_kernel<<<static_cast<int>((d_elems + 255) / 256), 256>>>(
                d_D, d_elems, 2048 * 1 * 2, d_err);
            HIP_CHECK(hipGetLastError());
            unsigned long long gerr = 0;
            HIP_CHECK(hipMemcpy(&gerr, d_err, sizeof(unsigned long long), hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(d_err));
            gpu_bad = static_cast<std::size_t>(gerr);
        }
        if (npu_bad != 0 || gpu_bad != 0) {
            std::cerr << "  FAIL post-concurrent verify: npu_bad=" << npu_bad
                      << " gpu_bad=" << gpu_bad << "\n";
            return false;
        }

        const double gpu_tops_sim =
            (gpu_ops_per_launch * gpu_iters_sim / (gpu_ms_sim * 1e-3)) / 1e12;
        const double npu_tops_sim =
            (npu_ops_per_disp * npu_disp_sim / (npu_ms_sim * 1e-3)) / 1e12;
        const double combined_tops = gpu_tops_sim + npu_tops_sim;
        const double ideal_sum = gpu_tops_solo + npu_tops_solo;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Post-concurrent verify: PASS (npu_bad=0/" << npu_c_elems
                  << (use_peak_gpu ? ", gpu=hash-kernel" : ", gpu_bad=0") << ")\n";
        std::cout << "  GPU solo:       " << gpu_tops_solo << " TOPS (" << gpu_iters_solo
                  << " launches in " << gpu_ms_solo << " ms)\n";
        std::cout << "  NPU solo:       " << npu_tops_solo << " TOPS (" << npu_disp_solo
                  << " disp in " << npu_ms_solo << " ms)\n";
        std::cout << "  GPU+NPU sim:    GPU=" << gpu_tops_sim << " TOPS ("
                  << (100.0 * gpu_tops_sim / gpu_tops_solo) << "% solo) + NPU=" << npu_tops_sim
                  << " TOPS (" << (100.0 * npu_tops_sim / npu_tops_solo) << "% solo)\n";
        std::cout << "  COMBINED:       " << combined_tops << " TOPS ("
                  << (100.0 * combined_tops / ideal_sum) << "% of ideal sum " << ideal_sum
                  << " TOPS, " << (combined_tops / gpu_tops_solo) << "x vs GPU-only)\n";
        return true;
    };

    const double regpeak_ops = 32.0 * 1024.0 * (2.0 * 64.0 * 64.0 * 64.0);
    const double streaming_ops = 2.0 * 1024.0 * 4096.0 * 2048.0;

    bool ok = true;
    ok &= run_pair("Peak GPU WMMA + NPU regpeak_r1024", true,
                   kernel_root + "/gemm_i8_regpeak_r1024", true, regpeak_ops, 16);
    ok &= run_pair("Tiled GPU WMMA (1024x4096x2048) + NPU streaming GEMM (1024x4096x2048)", false,
                   kernel_root + "/gemm_i8_1024x4096x2048", false, streaming_ops, 16);

    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_seed));
    HIP_CHECK(hipFree(d_peak_out));
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_D));
    return ok;
}

// -----------------------------------------------------------------------------
// Test B: Decode Bus Contention Penalty (GPU Cold-L3 M=1 W4A8 GEMV + Concurrent NPU DMA)
// -----------------------------------------------------------------------------
bool test_decode_bus_contention(NpuHsaContext& ctx, const std::string& kernel_root) {
    std::cout << "\n=== Test B: GPU Decode (Cold-L3 M=1 W4A8 GEMV) + Concurrent NPU DMA ===\n";
    const std::string dma_dir = kernel_root + "/passthrough_8col_128m";
    if (!file_exists(dma_dir + "/main.pdi")) {
        std::cerr << "  FAIL: missing " << dma_dir << "/main.pdi\n";
        return false;
    }

    constexpr int N = 19968;
    constexpr int K = 6656;
    constexpr int K_vec = K / 32; // 208 uint4/row -> 3328 B/row
    constexpr int SLOTS = 8;
    const std::size_t w_bytes = static_cast<std::size_t>(N) * (K / 2); // 66.45 MB (63.38 MiB) per slot
    const std::size_t ring_bytes = w_bytes * SLOTS;                    // 531.6 MB (507.0 MiB, >32 MiB L3!)

    uint4* d_W_ring = nullptr;
    int4* d_xe = nullptr;
    int4* d_xo = nullptr;
    int32_t* d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_W_ring, ring_bytes));
    HIP_CHECK(hipMalloc(&d_xe, static_cast<std::size_t>(K_vec) * sizeof(int4)));
    HIP_CHECK(hipMalloc(&d_xo, static_cast<std::size_t>(K_vec) * sizeof(int4)));
    HIP_CHECK(hipMalloc(&d_y, static_cast<std::size_t>(N) * sizeof(int32_t)));
    HIP_CHECK(hipMemset(d_W_ring, 0x35, ring_bytes));
    HIP_CHECK(hipMemset(d_xe, 1, static_cast<std::size_t>(K_vec) * sizeof(int4)));
    HIP_CHECK(hipMemset(d_xo, 2, static_cast<std::size_t>(K_vec) * sizeof(int4)));

    hipStream_t stream{};
    HIP_CHECK(hipStreamCreate(&stream));

    const int blocks = (N + 15) / 16;
    const std::size_t w_u4_per_slot = w_bytes / sizeof(uint4);
    auto launch_gemv = [&](int slot) {
        gemv_w4a8_sudot4_kernel<<<blocks, 256, 0, stream>>>(
            d_W_ring + static_cast<std::size_t>(slot % SLOTS) * w_u4_per_slot, d_xe, d_xo, d_y, N,
            K_vec);
    };

    // Setup NPU 128 MiB streaming passthrough (256 MiB R+W per dispatch).
    constexpr std::size_t kDmaBytes = 128ull * 1024 * 1024;
    NpuKernel dma_k = ctx.load_pdi_insts(dma_dir + "/main.pdi", dma_dir + "/insts.bin");
    NpuBuffer dma_in = ctx.alloc_buffer(kDmaBytes);
    NpuBuffer dma_out = ctx.alloc_buffer(kDmaBytes);
    std::memset(dma_in.data(), 0x5A, kDmaBytes);
    std::memset(dma_out.data(), 0, kDmaBytes);
    const ArgPair dma_args[2] = {dma_in.as_arg(), dma_out.as_arg()};

    constexpr double kBurnMs = 500.0;
    constexpr double kWindowMs = 1000.0;

    // 1) GPU decode GEMV solo (hipMalloc COARSE_GRAINED): 500 ms burn-in -> 1000 ms timed.
    {
        int w_it = 0;
        const auto wb = Clock::now();
        do {
            for (int i = 0; i < SLOTS; ++i) launch_gemv(w_it + i);
            HIP_CHECK(hipStreamSynchronize(stream));
            w_it += SLOTS;
        } while (elapsed_ms(wb, Clock::now()) < kBurnMs);
    }
    int kSoloIters = 0;
    bool solo_clk_sampled = false;
    const auto g0 = Clock::now();
    do {
        for (int i = 0; i < SLOTS; ++i) launch_gemv(kSoloIters + i);
        if (!solo_clk_sampled && elapsed_ms(g0, Clock::now()) >= 0.5 * kWindowMs) {
            print_clocks("decode-solo mid");
            solo_clk_sampled = true;
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        kSoloIters += SLOTS;
    } while (elapsed_ms(g0, Clock::now()) < kWindowMs);
    const double g_solo_ms = elapsed_ms(g0, Clock::now());
    const double g_solo_gbps = (static_cast<double>(w_bytes) * kSoloIters / (g_solo_ms * 1e-3)) / 1e9;

    // 2) Bonus M2/M4 check: exact same cold-L3 W4A8 GEMV reading from alloc_shared_buffer()
    // (CPU FINE_GRAINED vmem mapped RW to {CPU, GPU, AIE}) vs hipMalloc (COARSE_GRAINED).
    const int32_t expected_y = (K / 2) * (5 * 1 + 3 * 2);
    NpuBuffer shared_W_ring = ctx.alloc_shared_buffer(ring_bytes);
    std::memset(shared_W_ring.data(), 0x35, ring_bytes);
    auto launch_gemv_shared = [&](int slot) {
        gemv_w4a8_sudot4_kernel<<<blocks, 256, 0, stream>>>(
            shared_W_ring.as<uint4>() + static_cast<std::size_t>(slot % SLOTS) * w_u4_per_slot,
            d_xe, d_xo, d_y, N, K_vec);
    };
    {
        int w_it = 0;
        const auto wb = Clock::now();
        do {
            for (int i = 0; i < SLOTS; ++i) launch_gemv_shared(w_it + i);
            HIP_CHECK(hipStreamSynchronize(stream));
            w_it += SLOTS;
        } while (elapsed_ms(wb, Clock::now()) < kBurnMs);
    }
    HIP_CHECK(hipMemset(d_y, 0xCC, static_cast<std::size_t>(N) * sizeof(int32_t)));
    int kSharedIters = 0;
    bool shared_clk_sampled = false;
    const auto gs0 = Clock::now();
    do {
        for (int i = 0; i < SLOTS; ++i) launch_gemv_shared(kSharedIters + i);
        if (!shared_clk_sampled && elapsed_ms(gs0, Clock::now()) >= 0.5 * kWindowMs) {
            print_clocks("decode-shared mid");
            shared_clk_sampled = true;
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        kSharedIters += SLOTS;
    } while (elapsed_ms(gs0, Clock::now()) < kWindowMs);
    const double g_shared_ms = elapsed_ms(gs0, Clock::now());
    const double g_shared_gbps =
        (static_cast<double>(w_bytes) * kSharedIters / (g_shared_ms * 1e-3)) / 1e9;
    std::vector<int32_t> h_y_shared(N);
    HIP_CHECK(hipMemcpy(h_y_shared.data(), d_y, static_cast<std::size_t>(N) * sizeof(int32_t),
                        hipMemcpyDeviceToHost));
    std::size_t shared_y_bad = 0;
    for (int i = 0; i < N; ++i) {
        if (h_y_shared[i] != expected_y) ++shared_y_bad;
    }
    if (shared_y_bad != 0) {
        std::cerr << "  FAIL shared_W_ring verify: shared_y_bad=" << shared_y_bad << "/" << N
                  << "\n";
        return false;
    }

    // 3) Simultaneous GPU decode GEMV (hipMalloc) + NPU 128 MiB in + 128 MiB out (256 MiB R+W) DMA.
    // Poison outputs right before timed concurrent window.
    std::memset(dma_out.data(), 0x00, kDmaBytes);
    HIP_CHECK(hipMemset(d_y, 0xCC, static_cast<std::size_t>(N) * sizeof(int32_t)));

    std::barrier sync_burn(2);
    std::barrier sync_start(2);
    std::atomic<bool> burn_stop{false};
    std::atomic<bool> stop{false};
    int g_sim_iters = 0;
    int n_sim_iters = 0;
    double g_sim_ms = 0.0;
    double n_sim_ms = 0.0;
    std::string npu_err;

    std::thread npu_thread([&]() {
        bool reached_start = false;
        try {
            sync_burn.arrive_and_wait();
            while (!burn_stop.load(std::memory_order_relaxed)) {
                ctx.dispatch_sync(dma_k, dma_args, 5ull * 1000 * 1000 * 1000);
            }
            reached_start = true;
            sync_start.arrive_and_wait();
            const auto t0 = Clock::now();
            while (!stop.load(std::memory_order_relaxed)) {
                ctx.dispatch_sync(dma_k, dma_args, 5ull * 1000 * 1000 * 1000);
                ++n_sim_iters;
            }
            n_sim_ms = elapsed_ms(t0, Clock::now());
        } catch (const std::exception& e) {
            npu_err = e.what();
            burn_stop.store(true, std::memory_order_relaxed);
            stop.store(true, std::memory_order_relaxed);
            if (!reached_start) {
                sync_start.arrive_and_drop();
            }
        }
    });

    std::thread gpu_thread([&]() {
        sync_burn.arrive_and_wait();
        int w_it = 0;
        const auto wb = Clock::now();
        while (elapsed_ms(wb, Clock::now()) < kBurnMs &&
               !burn_stop.load(std::memory_order_relaxed)) {
            for (int i = 0; i < SLOTS; ++i) launch_gemv(w_it + i);
            HIP_CHECK(hipStreamSynchronize(stream));
            w_it += SLOTS;
        }
        burn_stop.store(true, std::memory_order_relaxed);

        sync_start.arrive_and_wait();
        bool sim_clk_sampled = false;
        const auto t0 = Clock::now();
        while (elapsed_ms(t0, Clock::now()) < kWindowMs &&
               !stop.load(std::memory_order_relaxed)) {
            for (int i = 0; i < SLOTS; ++i) launch_gemv(g_sim_iters + i);
            if (!sim_clk_sampled && elapsed_ms(t0, Clock::now()) >= 0.5 * kWindowMs) {
                print_clocks("decode+npu-dma mid");
                sim_clk_sampled = true;
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            g_sim_iters += SLOTS;
        }
        stop.store(true, std::memory_order_relaxed);
        g_sim_ms = elapsed_ms(t0, Clock::now());
    });

    gpu_thread.join();
    npu_thread.join();
    if (!npu_err.empty()) {
        std::cerr << "  FAIL: NPU thread error during contention test: " << npu_err << "\n";
        return false;
    }

    // Verify exact outputs of BOTH dma_out and d_y after concurrent execution.
    std::vector<int32_t> h_y(N);
    HIP_CHECK(hipMemcpy(h_y.data(), d_y, static_cast<std::size_t>(N) * sizeof(int32_t),
                        hipMemcpyDeviceToHost));
    std::size_t y_bad = 0;
    for (int i = 0; i < N; ++i) {
        if (h_y[i] != expected_y) ++y_bad;
    }
    std::size_t dma_bad = 0;
    const uint8_t* dp = dma_out.as<uint8_t>();
    for (std::size_t i = 0; i < kDmaBytes; ++i) {
        if (dp[i] != 0x5Au) ++dma_bad;
    }
    if (y_bad != 0 || dma_bad != 0) {
        std::cerr << "  FAIL post-concurrent verify: y_bad=" << y_bad << " dma_bad=" << dma_bad
                  << "\n";
        return false;
    }

    const double g_sim_gbps = (static_cast<double>(w_bytes) * g_sim_iters / (g_sim_ms * 1e-3)) / 1e9;
    const double n_sim_gbps =
        (2.0 * static_cast<double>(kDmaBytes) * n_sim_iters / (n_sim_ms * 1e-3)) / 1e9;
    const double drop_pct = 100.0 * (g_solo_gbps - g_sim_gbps) / g_solo_gbps;
    const double shared_delta_pct = 100.0 * (g_shared_gbps - g_solo_gbps) / g_solo_gbps;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Shared FG pool verify:  PASS (shared_y_bad=0/" << N << ")\n";
    std::cout << "  Post-concurrent verify: PASS (y_bad=0/" << N << ", dma_bad=0/" << kDmaBytes
              << ")\n";
    std::cout << "  GPU W4A8 GEMV (hipMalloc):      " << g_solo_gbps << " GB/s (" << kSoloIters
              << " iters in " << g_solo_ms << " ms)\n";
    std::cout << "  GPU W4A8 GEMV (shared FG pool): " << g_shared_gbps << " GB/s (" << kSharedIters
              << " iters in " << g_shared_ms << " ms)  [vs hipMalloc = "
              << (shared_delta_pct >= 0 ? "+" : "") << shared_delta_pct << "%]\n";
    std::cout << "  GPU W4A8 GEMV + NPU DMA:        " << g_sim_gbps << " GB/s (" << g_sim_iters
              << " iters in " << g_sim_ms << " ms)  [penalty = -" << drop_pct << "%]\n";
    std::cout << "  NPU DMA during decode:          " << n_sim_gbps << " GB/s R+W (" << n_sim_iters
              << " x 256 MiB R+W [128 in+128 out] in " << n_sim_ms << " ms)\n";
    std::cout << "  Combined memory traffic:        " << (g_sim_gbps + n_sim_gbps) << " GB/s\n";

    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_W_ring));
    HIP_CHECK(hipFree(d_xe));
    HIP_CHECK(hipFree(d_xo));
    HIP_CHECK(hipFree(d_y));
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string kernel_root =
        (argc > 1) ? argv[1] : "/home/leo/projects/glimmer-385/build/npu_kernels";

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::cout << "=== glimmer-385 Hybrid GPU (gfx1151) + NPU (aie2p) Benchmarks ===\n";
    std::cout << "  GPU: " << prop.name << " (" << prop.gcnArchName << ", "
              << prop.multiProcessorCount << " CUs)\n";

    try {
        NpuHsaContext ctx;
        std::cout << "  NPU: " << ctx.info().name << " (data pool="
                  << (ctx.info().data_pool_size / (1024.0 * 1024.0 * 1024.0)) << " GiB)\n";

        bool ok = true;
        ok &= test_zero_copy_gpu_npu(ctx, kernel_root);
        ok &= test_hybrid_compute(ctx, kernel_root);
        ok &= test_decode_bus_contention(ctx, kernel_root);

        std::cout << "\nOverall status: " << (ok ? "PASS" : "FAIL") << "\n";
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 2;
    }
}
