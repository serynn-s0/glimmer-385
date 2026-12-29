// Milestone M3: Exhaustive Correctness Tests + Cold-L3 Benchmarks for gfx1151 W4A8 Kernels
//
// Tests K1 (rmsnorm_quant_i8), K2 (swiglu_quant_i8), K3 (gemv_fq4_w4a8 M=1),
// K4 (gemm_fq4_w4a8_m16 M<=16), and K5 (gemm_fq4_w4a8_prefill M>=64) against
// exact FP64 CPU references matching Meta's qat_quantization_spec.json verbatim.

#include "glimmer385/gpu_kernels.hpp"
#include "glimmer385/attn_kernels.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

using namespace glimmer385::gpu;

// M1A measured hardware baselines (BENCHMARKS.md)
static constexpr double kRooflineReadGBs = 237.63;       // M1A median LPDDR5X read BW
static constexpr double kRooflineWmmaPeakTOPS = 35.46;   // M1A batched WMMA peak
static constexpr double kRocblasM512Ms = 4.268;          // rocBLAS i8_r M=512, N=19968, K=6656 (31.88 TOPS)
static constexpr double kRocblasM16Ms = 1.113;           // rocBLAS i8_r M=16,  N=19968, K=6656
static constexpr double kRocblasM1Ms = 2.565;            // rocBLAS i8_r M=1,   N=19968, K=6656
static constexpr double kM1AM512TOPS = 19.39;            // M1A prototype M=512 (7.018 ms)

// -----------------------------------------------------------------------------
// Host-side exact IEEE RTNE conversion helpers
// -----------------------------------------------------------------------------
static inline uint16_t f32_to_bf16_bits_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);  // quiet NaN
    }
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

static inline __hip_bfloat16 f32_to_bf16(float f) {
    uint16_t bits = f32_to_bf16_bits_rn(f);
    __hip_bfloat16 h;
    std::memcpy(&h, &bits, 2);
    return h;
}

static inline float bf16_to_f32(__hip_bfloat16 h) {
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    uint32_t x = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

static inline __half f32_to_fp16(float f) {
    return __float2half_rn(f);
}

static inline float fp16_to_f32(__half h) {
    return __half2float(h);
}

static inline int8_t cpu_quant_i8_rtne(double val, double scale) {
    double q = std::nearbyint(val / scale);
    if (q < -127.0) q = -127.0;
    if (q > 127.0) q = 127.0;
    return static_cast<int8_t>(static_cast<int>(q));
}

// Exact FP64 reference for fractional_q4 GEMM/GEMV matching qat_quantization_spec.json:
//   w = (q + offset) * scale,  y = sum_k w_k * (x_q[k] * x_scale)
static void cpu_fq4_ref_f64(
    const uint8_t* W_packed,
    const __half* W_scale,
    const __half* W_offset,
    const int8_t* x_q,
    const __half* x_scale,
    int M, int N, int K, int gs,
    std::vector<double>& y_out,
    const std::vector<int>& m_list = {},
    const std::vector<int>& n_list = {}) {
    const int n_groups = K / gs;
    const int K_half = K / 2;
    auto do_mn = [&](int m, int n) {
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * K_half;
        const __half* sc_row = W_scale + static_cast<size_t>(n) * n_groups;
        const __half* off_row = W_offset + static_cast<size_t>(n) * n_groups;
        const int8_t* x_row = x_q + static_cast<size_t>(m) * K;
        double xsc = static_cast<double>(fp16_to_f32(x_scale[m]));
        double acc = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            double sc = static_cast<double>(fp16_to_f32(sc_row[g]));
            double off = static_cast<double>(fp16_to_f32(off_row[g]));
            double grp = 0.0;
            for (int kk = 0; kk < gs; ++kk) {
                int col = g * gs + kk;
                uint8_t byte = w_row[col >> 1];
                uint8_t q = (col & 1) ? (byte >> 4) : (byte & 0x0F);
                double w = (static_cast<double>(q) + off) * sc;
                grp += w * static_cast<double>(x_row[col]);
            }
            acc += grp;
        }
        y_out[static_cast<size_t>(m) * N + n] = acc * xsc;
    };
    if (m_list.empty() || n_list.empty()) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) do_mn(m, n);
        }
    } else {
        for (size_t i = 0; i < m_list.size(); ++i) do_mn(m_list[i], n_list[i]);
    }
}

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int bad = 0;
    int total = 0;
};

static ErrorStats compare_f32(const float* got, const double* ref, int count,
                              double abs_tol, double rel_tol,
                              const std::vector<size_t>& idxs = {}) {
    ErrorStats st{};
    auto check = [&](size_t i) {
        double g = static_cast<double>(got[i]);
        double r = ref[i];
        double ae = std::abs(g - r);
        double re = ae / std::max(std::abs(r), 1e-6);
        st.max_abs = std::max(st.max_abs, ae);
        st.max_rel = std::max(st.max_rel, re);
        ++st.total;
        if (std::isnan(g) || std::isinf(g) || ae > abs_tol + rel_tol * std::abs(r)) {
            ++st.bad;
        }
    };
    if (idxs.empty()) {
        for (int i = 0; i < count; ++i) check(static_cast<size_t>(i));
    } else {
        for (size_t idx : idxs) check(idx);
    }
    return st;
}

static ErrorStats compare_bf16(const __hip_bfloat16* got, const double* ref, int count,
                               double abs_tol, double rel_tol,
                               const std::vector<size_t>& idxs = {}) {
    ErrorStats st{};
    auto check = [&](size_t i) {
        double g = static_cast<double>(bf16_to_f32(got[i]));
        double r = ref[i];
        double r_bf16 = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(r))));
        double ae = std::abs(g - r_bf16);
        double re = ae / std::max(std::abs(r_bf16), 1e-6);
        st.max_abs = std::max(st.max_abs, ae);
        st.max_rel = std::max(st.max_rel, re);
        ++st.total;
        if (std::isnan(g) || std::isinf(g) || ae > abs_tol + rel_tol * std::abs(r_bf16)) {
            ++st.bad;
        }
    };
    if (idxs.empty()) {
        for (int i = 0; i < count; ++i) check(static_cast<size_t>(i));
    } else {
        for (size_t idx : idxs) check(idx);
    }
    return st;
}

// -----------------------------------------------------------------------------
// Timing helper (matches M1A bench_gpu_roofline.hip discipline)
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

    HIP_CHECK(hipEventRecord(start, nullptr));
    for (int i = 0; i < iters; ++i) launch(warmup + i);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(stop, nullptr));
    HIP_CHECK(hipEventSynchronize(stop));
    float batched_total_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&batched_total_ms, start, stop));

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

// Simple 512 MiB read burn-in to warm LPDDR5X fabric & GPU clocks before timing.
__global__ __launch_bounds__(256) void burn_read_kernel(const uint4* __restrict__ src,
                                                        size_t n_vec,
                                                        uint32_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) out[0] = acc;
}

static void print_gpu_clocks(const char* label) {
    long long freq_hz = -1, power_uw = -1, temp_mc = -1;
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
                label, freq_hz >= 0 ? freq_hz / 1e6 : -1.0, fclk_line,
                power_uw >= 0 ? power_uw / 1e6 : -1.0, temp_mc >= 0 ? temp_mc / 1e3 : -1.0);
}

static void fabric_burn_in() {
    constexpr size_t BYTES = 512ULL * 1024 * 1024;
    uint4* d_buf = nullptr;
    uint32_t* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, BYTES));
    HIP_CHECK(hipMalloc(&d_out, 16));
    HIP_CHECK(hipMemset(d_buf, 0x5A, BYTES));
    auto t0 = std::chrono::steady_clock::now();
    int iters = 0;
    do {
        burn_read_kernel<<<1024, 256>>>(d_buf, BYTES / 16, d_out);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        ++iters;
    } while (std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - t0).count() < 250.0);
    double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("  Fabric burn-in: %d x 512 MiB reads in %.1f ms\n", iters, ms);
    print_gpu_clocks("post-burn");
    HIP_CHECK(hipFree(d_buf));
    HIP_CHECK(hipFree(d_out));
}

// Helper to pack random fractional_q4 weights + scale/offset
enum class OffsetMode { Mixed, Neg, Pos, Zero, Extreme };

static void make_fq4_weights(
    std::mt19937& rng,
    int N, int K, int gs,
    OffsetMode mode,
    std::vector<uint8_t>& hW,
    std::vector<__half>& hS,
    std::vector<__half>& hO) {
    const int K_half = K / 2;
    const int n_groups = K / gs;
    hW.resize(static_cast<size_t>(N) * K_half);
    hS.resize(static_cast<size_t>(N) * n_groups);
    hO.resize(static_cast<size_t>(N) * n_groups);

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(0.002f, 0.05f);
    std::uniform_real_distribution<float> off_neg(-15.0f, -0.5f);
    std::uniform_real_distribution<float> off_pos(0.5f, 15.0f);
    std::uniform_real_distribution<float> off_mix(-12.0f, 12.0f);
    std::uniform_real_distribution<float> off_ext(-200.0f, 200.0f);

    for (auto& b : hW) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : hS) s = f32_to_fp16(sc_dist(rng));
    for (auto& o : hO) {
        float v = 0.0f;
        switch (mode) {
            case OffsetMode::Mixed:   v = off_mix(rng); break;
            case OffsetMode::Neg:     v = off_neg(rng); break;
            case OffsetMode::Pos:     v = off_pos(rng); break;
            case OffsetMode::Zero:    v = 0.0f; break;
            case OffsetMode::Extreme: v = off_ext(rng); break;
        }
        o = f32_to_fp16(v);
    }
}

static void make_quant_act(
    std::mt19937& rng,
    int M, int K, int gs,
    bool zero_all,
    std::vector<int8_t>& hx_q,
    std::vector<int8_t>& hx_even,
    std::vector<int8_t>& hx_odd,
    std::vector<__half>& hx_sc,
    std::vector<int32_t>& hx_sum) {
    const int n_groups = K / gs;
    hx_q.resize(static_cast<size_t>(M) * K);
    hx_even.resize(static_cast<size_t>(M) * (K / 2));
    hx_odd.resize(static_cast<size_t>(M) * (K / 2));
    hx_sc.resize(M);
    hx_sum.resize(static_cast<size_t>(M) * n_groups, 0);

    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.25f);
    for (int m = 0; m < M; ++m) {
        hx_sc[m] = zero_all ? f32_to_fp16(kActScaleMin) : f32_to_fp16(sc_dist(rng));
        for (int g = 0; g < n_groups; ++g) {
            int32_t s = 0;
            for (int kk = 0; kk < gs; ++kk) {
                int col = g * gs + kk;
                int8_t q = zero_all ? 0 : static_cast<int8_t>(i8_dist(rng));
                hx_q[static_cast<size_t>(m) * K + col] = q;
                if ((col & 1) == 0) {
                    hx_even[static_cast<size_t>(m) * (K / 2) + (col >> 1)] = q;
                } else {
                    hx_odd[static_cast<size_t>(m) * (K / 2) + (col >> 1)] = q;
                }
                s += q;
            }
            hx_sum[static_cast<size_t>(m) * n_groups + g] = s;
        }
    }
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("=== glimmer-385 M3: gfx1151 fractional_q4 W4A8 Kernels ===\n");
    std::printf("Device: %s (%s), %d WGPs (%d CUs)\n\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                prop.multiProcessorCount * 2);

    std::mt19937 rng(1337);
    bool all_pass = true;
    auto mark = [&](bool ok) {
        if (!ok) all_pass = false;
        return ok ? "PASS" : "FAIL";
    };

    // =========================================================================
    // [1] K1: rmsnorm_quant_i8 correctness (incl. exact bf16(w+1) vs fp32(w+1))
    // =========================================================================
    std::printf("--- [1] K1: rmsnorm_quant_i8 correctness ---\n");
    {
        auto test_k1 = [&](const char* label, int M, int K, int gs, float eps,
                           bool with_weight, bool zero_x, float x_amp,
                           bool want_q, bool want_eo, bool test_bf16_w_diff = false) {
            std::normal_distribution<float> nd(0.0f, x_amp);
            std::uniform_real_distribution<float> wd(-0.5f, 0.5f);
            std::vector<__hip_bfloat16> hx(static_cast<size_t>(M) * K);
            std::vector<__hip_bfloat16> hw(K);
            for (int i = 0; i < M * K; ++i) hx[i] = f32_to_bf16(zero_x ? 0.0f : nd(rng));
            for (int k = 0; k < K; ++k) {
                if (test_bf16_w_diff) {
                    // Weights near 2^-9 / 3*2^-9 where bf16(w+1) differs maximally from fp32(w+1)!
                    hw[k] = f32_to_bf16((k & 1) ? 0.005859375f : 0.001953125f);
                } else {
                    hw[k] = f32_to_bf16(wd(rng));
                }
            }

            const int n_groups = K / gs;
            // FP64 CPU reference (with exact bf16(w+1) AND fp32(w+1) for negative check)
            std::vector<int8_t> ref_q(static_cast<size_t>(M) * K);
            std::vector<int8_t> ref_q_fp32(static_cast<size_t>(M) * K);
            std::vector<int8_t> ref_e(static_cast<size_t>(M) * (K / 2));
            std::vector<int8_t> ref_o(static_cast<size_t>(M) * (K / 2));
            std::vector<__half> ref_sc(M);
            std::vector<int32_t> ref_sum(static_cast<size_t>(M) * n_groups, 0);
            int bf16_vs_fp32_diffs = 0;

            for (int m = 0; m < M; ++m) {
                double sum_sq = 0.0;
                for (int k = 0; k < K; ++k) {
                    double xf = static_cast<double>(bf16_to_f32(hx[static_cast<size_t>(m) * K + k]));
                    sum_sq += xf * xf;
                }
                double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(K) + static_cast<double>(eps));
                std::vector<double> y(K), y_fp32w(K);
                double amax = 0.0, amax_fp32w = 0.0;
                for (int k = 0; k < K; ++k) {
                    double xf = static_cast<double>(bf16_to_f32(hx[static_cast<size_t>(m) * K + k]));
                    double w_eff = with_weight
                        ? static_cast<double>(bf16_to_f32(f32_to_bf16(bf16_to_f32(hw[k]) + 1.0f)))
                        : 1.0;
                    double w_fp32 = with_weight
                        ? static_cast<double>(bf16_to_f32(hw[k]) + 1.0f)
                        : 1.0;
                    y[k] = xf * inv_rms * w_eff;
                    y_fp32w[k] = xf * inv_rms * w_fp32;
                    amax = std::max(amax, std::abs(y[k]));
                    amax_fp32w = std::max(amax_fp32w, std::abs(y_fp32w[k]));
                }
                __half sh = f32_to_fp16(static_cast<float>(std::max(amax / 127.0, static_cast<double>(kActScaleMin))));
                __half sh_fp32 = f32_to_fp16(static_cast<float>(std::max(amax_fp32w / 127.0, static_cast<double>(kActScaleMin))));
                ref_sc[m] = sh;
                double sd = static_cast<double>(fp16_to_f32(sh));
                double sd_fp32 = static_cast<double>(fp16_to_f32(sh_fp32));
                for (int k = 0; k < K; ++k) {
                    int8_t q = cpu_quant_i8_rtne(y[k], sd);
                    int8_t q_fp32 = cpu_quant_i8_rtne(y_fp32w[k], sd_fp32);
                    if (q != q_fp32) ++bf16_vs_fp32_diffs;
                    ref_q[static_cast<size_t>(m) * K + k] = q;
                    ref_q_fp32[static_cast<size_t>(m) * K + k] = q_fp32;
                    if ((k & 1) == 0) ref_e[static_cast<size_t>(m) * (K / 2) + (k >> 1)] = q;
                    else ref_o[static_cast<size_t>(m) * (K / 2) + (k >> 1)] = q;
                    ref_sum[static_cast<size_t>(m) * n_groups + k / gs] += q;
                }
            }

            __hip_bfloat16 *dx, *dw = nullptr;
            int8_t *dxq = nullptr, *dxe = nullptr, *dxo = nullptr;
            __half* dxsc;
            int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dx, hx.size() * 2));
            HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
            if (with_weight) {
                HIP_CHECK(hipMalloc(&dw, hw.size() * 2));
                HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
            }
            if (want_q) {
                HIP_CHECK(hipMalloc(&dxq, ref_q.size()));
                HIP_CHECK(hipMemset(dxq, 0xCC, ref_q.size()));
            }
            if (want_eo) {
                HIP_CHECK(hipMalloc(&dxe, ref_e.size()));
                HIP_CHECK(hipMalloc(&dxo, ref_o.size()));
                HIP_CHECK(hipMemset(dxe, 0xCC, ref_e.size()));
                HIP_CHECK(hipMemset(dxo, 0xCC, ref_o.size()));
            }
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, ref_sum.size() * 4));
            HIP_CHECK(hipMemset(dxsc, 0xCC, M * 2));
            HIP_CHECK(hipMemset(dxsum, 0xCC, ref_sum.size() * 4));

            HIP_CHECK(rmsnorm_quant_i8_bf16(dx, dw, dxq, dxe, dxo, dxsc, dxsum, M, K, gs, eps));
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<__half> got_sc(M);
            std::vector<int32_t> got_sum(ref_sum.size());
            HIP_CHECK(hipMemcpy(got_sc.data(), dxsc, M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sum.data(), dxsum, ref_sum.size() * 4, hipMemcpyDeviceToHost));

            int sc_mm = 0, q_mm = 0, eo_mm = 0, sum_mm = 0, max_q_diff = 0;
            int exact_diff_vs_bf16 = 0, exact_diff_vs_fp32 = 0;
            for (int m = 0; m < M; ++m) {
                uint16_t a, b;
                std::memcpy(&a, &got_sc[m], 2);
                std::memcpy(&b, &ref_sc[m], 2);
                if (a != b) ++sc_mm;
            }
            if (want_q) {
                std::vector<int8_t> got_q(ref_q.size());
                HIP_CHECK(hipMemcpy(got_q.data(), dxq, ref_q.size(), hipMemcpyDeviceToHost));
                for (size_t i = 0; i < ref_q.size(); ++i) {
                    int d = std::abs(static_cast<int>(got_q[i]) - static_cast<int>(ref_q[i]));
                    max_q_diff = std::max(max_q_diff, d);
                    if (d > 1) ++q_mm;
                    if (got_q[i] != ref_q[i]) ++exact_diff_vs_bf16;
                    if (got_q[i] != ref_q_fp32[i]) ++exact_diff_vs_fp32;
                }
            }
            if (want_eo) {
                std::vector<int8_t> got_e(ref_e.size()), got_o(ref_o.size());
                HIP_CHECK(hipMemcpy(got_e.data(), dxe, ref_e.size(), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(got_o.data(), dxo, ref_o.size(), hipMemcpyDeviceToHost));
                for (size_t i = 0; i < ref_e.size(); ++i) {
                    if (std::abs(static_cast<int>(got_e[i]) - static_cast<int>(ref_e[i])) > 1) ++eo_mm;
                    if (std::abs(static_cast<int>(got_o[i]) - static_cast<int>(ref_o[i])) > 1) ++eo_mm;
                }
            }
            // x_sum MUST match the GPU's own quantized x_q exactly (zero drift!).
            if (want_q) {
                std::vector<int8_t> got_q(ref_q.size());
                HIP_CHECK(hipMemcpy(got_q.data(), dxq, ref_q.size(), hipMemcpyDeviceToHost));
                for (int m = 0; m < M; ++m) {
                    for (int g = 0; g < n_groups; ++g) {
                        int32_t s = 0;
                        for (int kk = 0; kk < gs; ++kk) s += got_q[static_cast<size_t>(m) * K + g * gs + kk];
                        if (got_sum[static_cast<size_t>(m) * n_groups + g] != s) ++sum_mm;
                    }
                }
            } else if (want_eo) {
                std::vector<int8_t> got_e(ref_e.size()), got_o(ref_o.size());
                HIP_CHECK(hipMemcpy(got_e.data(), dxe, ref_e.size(), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(got_o.data(), dxo, ref_o.size(), hipMemcpyDeviceToHost));
                for (int m = 0; m < M; ++m) {
                    for (int g = 0; g < n_groups; ++g) {
                        int32_t s = 0;
                        for (int p = 0; p < gs / 2; ++p) {
                            s += got_e[static_cast<size_t>(m) * (K / 2) + g * (gs / 2) + p];
                            s += got_o[static_cast<size_t>(m) * (K / 2) + g * (gs / 2) + p];
                        }
                        if (got_sum[static_cast<size_t>(m) * n_groups + g] != s) ++sum_mm;
                    }
                }
            }
            if (zero_x) {
                uint16_t bits;
                std::memcpy(&bits, &got_sc[0], 2);
                if (bits != 0x0001u) ++sc_mm;  // exact 2^-24 FP16 min subnormal!
            }
            // Exact negative check for bf16(w+1) vs fp32(w+1): a broken fp32(w+1) kernel MUST fail!
            bool ok = (sc_mm == 0) && (q_mm == 0) && (eo_mm == 0) && (sum_mm == 0);
            if (test_bf16_w_diff) {
                ok = ok && (bf16_vs_fp32_diffs > 0) &&
                     (exact_diff_vs_bf16 <= 2) &&
                     (exact_diff_vs_fp32 >= bf16_vs_fp32_diffs - 2);
            }
            std::printf("  %-34s sc_mm=%d q_mm(>1)=%d eo_mm(>1)=%d sum_mm=%d max_dq=%d%s [%s]\n",
                        label, sc_mm, q_mm, eo_mm, sum_mm, max_q_diff,
                        test_bf16_w_diff ? " (bf16!=fp32 verified)" : "",
                        mark(ok));
            if (test_bf16_w_diff) {
                std::printf("    exact diffs: gpu_vs_bf16=%d (<=2), gpu_vs_fp32=%d (ref_diff=%d)\n",
                            exact_diff_vs_bf16, exact_diff_vs_fp32, bf16_vs_fp32_diffs);
            }

            HIP_CHECK(hipFree(dx));
            if (dw) HIP_CHECK(hipFree(dw));
            if (dxq) HIP_CHECK(hipFree(dxq));
            if (dxe) HIP_CHECK(hipFree(dxe));
            if (dxo) HIP_CHECK(hipFree(dxo));
            HIP_CHECK(hipFree(dxsc));
            HIP_CHECK(hipFree(dxsum));
        };

        test_k1("M=4 K=6656 gs=256 eps=1e-5 both",  4, 6656, 256, 1e-5f, true,  false, 2.0f, true,  true);
        test_k1("M=4 K=6656 gs=64  eps=1e-8 q_only",4, 6656,  64, 1e-8f, true,  false, 2.0f, true,  false);
        test_k1("M=4 K=6656 gs=32  eps=1e-5 eo_only",4,6656,  32, 1e-5f, true,  false, 2.0f, false, true);
        test_k1("M=2 K=19968 gs=256 no-smem",       2,19968, 256, 1e-5f, true,  false, 2.0f, true,  true);
        test_k1("M=2 K=4096 gs=256 weightless",     2, 4096, 256, 1e-5f, false, false, 1.5f, true,  true);
        test_k1("M=2 K=256  gs=256 x==0 (2^-24)",   2,  256, 256, 1e-5f, true,  true,  0.0f, true,  true);
        test_k1("M=2 K=6656 gs=256 extreme amax",   2, 6656, 256, 1e-5f, true,  false, 500.f,true,  true);
        test_k1("M=4 K=6656 gs=256 bf16(w+1) tie",  4, 6656, 256, 1e-5f, true,  false, 1.0f, true,  false, true);

        // Verify plus_one=false (target final norm & all DFlash-2 norms: direct w, no +1 shift).
        for (int is_f32 : {0, 1}) {
            constexpr int M = 2, K = 512, gs = 256;
            const int n_groups = K / gs;
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::uniform_real_distribution<float> wd(0.2f, 2.5f);
            std::vector<float> hx_f(M * K);
            std::vector<__hip_bfloat16> hx_b(M * K), hw(K);
            for (int i = 0; i < M * K; ++i) {
                float v = nd(rng);
                hx_f[i] = v;
                hx_b[i] = f32_to_bf16(v);
            }
            for (auto& v : hw) v = f32_to_bf16(wd(rng));
            std::vector<int8_t> ref_q(M * K);
            std::vector<__half> ref_sc(M);
            for (int m = 0; m < M; ++m) {
                double sq = 0.0;
                for (int k = 0; k < K; ++k) {
                    double xf = is_f32 ? static_cast<double>(hx_f[m * K + k])
                                       : static_cast<double>(bf16_to_f32(hx_b[m * K + k]));
                    sq += xf * xf;
                }
                double inv_rms = 1.0 / std::sqrt(sq / K + 1e-5);
                std::vector<double> y(K);
                double amax = 0.0;
                for (int k = 0; k < K; ++k) {
                    double xf = is_f32 ? static_cast<double>(hx_f[m * K + k])
                                       : static_cast<double>(bf16_to_f32(hx_b[m * K + k]));
                    double w_eff = static_cast<double>(bf16_to_f32(hw[k]));  // NO +1!
                    y[k] = xf * inv_rms * w_eff;
                    amax = std::max(amax, std::abs(y[k]));
                }
                ref_sc[m] = f32_to_fp16(static_cast<float>(std::max(amax / 127.0, static_cast<double>(kActScaleMin))));
                double sd = fp16_to_f32(ref_sc[m]);
                for (int k = 0; k < K; ++k) ref_q[m * K + k] = cpu_quant_i8_rtne(y[k], sd);
            }
            __hip_bfloat16* dw; int8_t* dxq; __half* dxsc; int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dw, hw.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, M * K));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, M * n_groups * 4));
            HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dxq, 0xCC, M * K));
            HIP_CHECK(hipMemset(dxsc, 0xCC, M * 2));
            HIP_CHECK(hipMemset(dxsum, 0xCC, M * n_groups * 4));
            if (is_f32) {
                float* dx;
                HIP_CHECK(hipMalloc(&dx, hx_f.size() * 4));
                HIP_CHECK(hipMemcpy(dx, hx_f.data(), hx_f.size() * 4, hipMemcpyHostToDevice));
                HIP_CHECK(rmsnorm_quant_i8_f32(dx, dw, dxq, nullptr, nullptr, dxsc, dxsum,
                                               M, K, gs, 1e-5f, nullptr, false));
                HIP_CHECK(hipFree(dx));
            } else {
                __hip_bfloat16* dx;
                HIP_CHECK(hipMalloc(&dx, hx_b.size() * 2));
                HIP_CHECK(hipMemcpy(dx, hx_b.data(), hx_b.size() * 2, hipMemcpyHostToDevice));
                HIP_CHECK(rmsnorm_quant_i8_bf16(dx, dw, dxq, nullptr, nullptr, dxsc, dxsum,
                                                M, K, gs, 1e-5f, nullptr, false));
                HIP_CHECK(hipFree(dx));
            }
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int8_t> got_q(M * K);
            std::vector<__half> got_sc(M);
            std::vector<int32_t> got_sum(M * n_groups);
            HIP_CHECK(hipMemcpy(got_q.data(), dxq, M * K, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sc.data(), dxsc, M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sum.data(), dxsum, got_sum.size() * 4, hipMemcpyDeviceToHost));
            int sc_mm = 0, q_mm = 0, sum_mm = 0;
            for (int m = 0; m < M; ++m) {
                uint16_t a, b; std::memcpy(&a, &got_sc[m], 2); std::memcpy(&b, &ref_sc[m], 2);
                if (a != b) ++sc_mm;
                for (int g = 0; g < n_groups; ++g) {
                    int32_t s = 0;
                    for (int kk = 0; kk < gs; ++kk) {
                        int idx = m * K + g * gs + kk;
                        s += got_q[idx];
                        if (got_q[idx] != ref_q[idx]) ++q_mm;
                    }
                    if (got_sum[m * n_groups + g] != s) ++sum_mm;
                }
            }
            std::printf("  plus_one=false %-4s M=2 K=%-5d     sc_mm=%d q_mm=%d sum_mm=%d [%s]\n",
                        is_f32 ? "f32" : "bf16", K, sc_mm, q_mm, sum_mm,
                        mark(sc_mm == 0 && q_mm == 0 && sum_mm == 0));
            HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dxq));
            HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        }
        // Also test plus_one=false with USE_SMEM=false (K=19968) and weight==nullptr.
        for (int with_w : {1, 0}) {
            constexpr int M = 1, K = 19968, gs = 256;
            const int n_groups = K / gs;
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::uniform_real_distribution<float> wd(0.2f, 2.5f);
            std::vector<__hip_bfloat16> hx(K), hw(K);
            for (int k = 0; k < K; ++k) { hx[k] = f32_to_bf16(nd(rng)); hw[k] = f32_to_bf16(wd(rng)); }
            double sq = 0.0;
            for (int k = 0; k < K; ++k) { double v = bf16_to_f32(hx[k]); sq += v * v; }
            double inv_rms = 1.0 / std::sqrt(sq / K + 1e-5);
            std::vector<double> y(K);
            double amax = 0.0;
            for (int k = 0; k < K; ++k) {
                double w_eff = with_w ? static_cast<double>(bf16_to_f32(hw[k])) : 1.0;
                y[k] = static_cast<double>(bf16_to_f32(hx[k])) * inv_rms * w_eff;
                amax = std::max(amax, std::abs(y[k]));
            }
            __half ref_sc = f32_to_fp16(static_cast<float>(std::max(amax / 127.0, static_cast<double>(kActScaleMin))));
            double sd = fp16_to_f32(ref_sc);
            std::vector<int8_t> ref_q(K);
            for (int k = 0; k < K; ++k) ref_q[k] = cpu_quant_i8_rtne(y[k], sd);
            __hip_bfloat16 *dx, *dw = nullptr; int8_t* dxq; __half* dxsc; int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dx, K * 2));
            HIP_CHECK(hipMemcpy(dx, hx.data(), K * 2, hipMemcpyHostToDevice));
            if (with_w) { HIP_CHECK(hipMalloc(&dw, K * 2)); HIP_CHECK(hipMemcpy(dw, hw.data(), K * 2, hipMemcpyHostToDevice)); }
            HIP_CHECK(hipMalloc(&dxq, K)); HIP_CHECK(hipMalloc(&dxsc, 2)); HIP_CHECK(hipMalloc(&dxsum, n_groups * 4));
            HIP_CHECK(hipMemset(dxq, 0xCC, K)); HIP_CHECK(hipMemset(dxsc, 0xCC, 2)); HIP_CHECK(hipMemset(dxsum, 0xCC, n_groups * 4));
            HIP_CHECK(rmsnorm_quant_i8_bf16(dx, dw, dxq, nullptr, nullptr, dxsc, dxsum, M, K, gs, 1e-5f, nullptr, false));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int8_t> got_q(K); __half got_sc; std::vector<int32_t> got_sum(n_groups);
            HIP_CHECK(hipMemcpy(got_q.data(), dxq, K, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&got_sc, dxsc, 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sum.data(), dxsum, n_groups * 4, hipMemcpyDeviceToHost));
            uint16_t a, b; std::memcpy(&a, &got_sc, 2); std::memcpy(&b, &ref_sc, 2);
            int sc_mm = (a != b), q_mm = 0, sum_mm = 0;
            for (int g = 0; g < n_groups; ++g) {
                int32_t s = 0;
                for (int kk = 0; kk < gs; ++kk) {
                    int idx = g * gs + kk; s += got_q[idx];
                    if (std::abs(int(got_q[idx]) - int(ref_q[idx])) > 1) ++q_mm;
                }
                if (got_sum[g] != s) ++sum_mm;
            }
            std::printf("  plus_one=false %-18s sc_mm=%d q_mm(>1)=%d sum_mm=%d [%s]\n",
                        with_w ? "K=19968 no-smem" : "K=19968 weightless",
                        sc_mm, q_mm, sum_mm, mark(sc_mm == 0 && q_mm == 0 && sum_mm == 0));
            HIP_CHECK(hipFree(dx)); if (dw) HIP_CHECK(hipFree(dw));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        }

        // Also test rmsnorm_quant_i8_f32 overload (gs=256, 64, 32 + weightless).
        for (int gs : {256, 64, 32}) {
            constexpr int M = 2, K = 512;
            const int n_groups = K / gs;
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::uniform_real_distribution<float> wd(-0.4f, 0.4f);
            std::vector<float> hx(M * K);
            std::vector<__hip_bfloat16> hw(K);
            for (auto& v : hx) v = nd(rng);
            for (auto& v : hw) v = f32_to_bf16(wd(rng));
            std::vector<int8_t> ref_q(M * K);
            std::vector<__half> ref_sc(M);
            for (int m = 0; m < M; ++m) {
                double sq = 0.0;
                for (int k = 0; k < K; ++k) sq += static_cast<double>(hx[m * K + k]) * hx[m * K + k];
                double inv_rms = 1.0 / std::sqrt(sq / K + 1e-5);
                std::vector<double> y(K);
                double amax = 0.0;
                for (int k = 0; k < K; ++k) {
                    double w_eff = static_cast<double>(bf16_to_f32(f32_to_bf16(bf16_to_f32(hw[k]) + 1.0f)));
                    y[k] = static_cast<double>(hx[m * K + k]) * inv_rms * w_eff;
                    amax = std::max(amax, std::abs(y[k]));
                }
                ref_sc[m] = f32_to_fp16(static_cast<float>(std::max(amax / 127.0, static_cast<double>(kActScaleMin))));
                double sd = fp16_to_f32(ref_sc[m]);
                for (int k = 0; k < K; ++k) ref_q[m * K + k] = cpu_quant_i8_rtne(y[k], sd);
            }
            float* dx; __hip_bfloat16* dw; int8_t* dxq; __half* dxsc; int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dx, hx.size() * 4));
            HIP_CHECK(hipMalloc(&dw, hw.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, M * K));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, M * n_groups * 4));
            HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dxq, 0xCC, M * K));
            HIP_CHECK(hipMemset(dxsc, 0xCC, M * 2));
            HIP_CHECK(hipMemset(dxsum, 0xCC, M * n_groups * 4));
            HIP_CHECK(rmsnorm_quant_i8_f32(dx, dw, dxq, nullptr, nullptr, dxsc, dxsum, M, K, gs, 1e-5f));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int8_t> got_q(M * K);
            std::vector<__half> got_sc(M);
            std::vector<int32_t> got_sum(M * n_groups);
            HIP_CHECK(hipMemcpy(got_q.data(), dxq, M * K, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sc.data(), dxsc, M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sum.data(), dxsum, got_sum.size() * 4, hipMemcpyDeviceToHost));
            int sc_mm = 0, q_mm = 0, sum_mm = 0;
            for (int m = 0; m < M; ++m) {
                uint16_t a, b; std::memcpy(&a, &got_sc[m], 2); std::memcpy(&b, &ref_sc[m], 2);
                if (a != b) ++sc_mm;
                for (int g = 0; g < n_groups; ++g) {
                    int32_t s = 0;
                    for (int kk = 0; kk < gs; ++kk) {
                        int idx = m * K + g * gs + kk;
                        s += got_q[idx];
                        if (std::abs(int(got_q[idx]) - int(ref_q[idx])) > 1) ++q_mm;
                    }
                    if (got_sum[m * n_groups + g] != s) ++sum_mm;
                }
            }
            std::printf("  f32 overload M=2 K=512 gs=%-3d      sc_mm=%d q_mm(>1)=%d sum_mm=%d [%s]\n",
                        gs, sc_mm, q_mm, sum_mm, mark(sc_mm == 0 && q_mm == 0 && sum_mm == 0));
            HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        }
    }

    // =========================================================================
    // [2] K2: swiglu_quant_i8 correctness
    // =========================================================================
    std::printf("\n--- [2] K2: swiglu_quant_i8 correctness ---\n");
    {
        auto test_k2 = [&](const char* label, int M, int K, int gs, bool zero_x, float amp) {
            std::normal_distribution<float> nd(0.0f, amp);
            std::vector<__hip_bfloat16> hg(static_cast<size_t>(M) * K);
            std::vector<__hip_bfloat16> hu(static_cast<size_t>(M) * K);
            for (int i = 0; i < M * K; ++i) {
                hg[i] = f32_to_bf16(zero_x ? 0.0f : nd(rng));
                hu[i] = f32_to_bf16(zero_x ? 0.0f : nd(rng));
            }
            const int n_groups = K / gs;
            std::vector<int8_t> ref_q(static_cast<size_t>(M) * K);
            std::vector<__half> ref_sc(M);
            for (int m = 0; m < M; ++m) {
                std::vector<double> y(K);
                double amax = 0.0;
                for (int k = 0; k < K; ++k) {
                    double gf = static_cast<double>(bf16_to_f32(hg[static_cast<size_t>(m) * K + k]));
                    double uf = static_cast<double>(bf16_to_f32(hu[static_cast<size_t>(m) * K + k]));
                    y[k] = (gf / (1.0 + std::exp(-gf))) * uf;
                    amax = std::max(amax, std::abs(y[k]));
                }
                __half sh = f32_to_fp16(static_cast<float>(std::max(amax / 127.0, static_cast<double>(kActScaleMin))));
                ref_sc[m] = sh;
                double sd = static_cast<double>(fp16_to_f32(sh));
                for (int k = 0; k < K; ++k) ref_q[static_cast<size_t>(m) * K + k] = cpu_quant_i8_rtne(y[k], sd);
            }

            __hip_bfloat16 *dg, *du;
            int8_t *dxq, *dxe, *dxo;
            __half* dxsc;
            int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dg, hg.size() * 2));
            HIP_CHECK(hipMalloc(&du, hu.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, ref_q.size()));
            HIP_CHECK(hipMalloc(&dxe, ref_q.size() / 2));
            HIP_CHECK(hipMalloc(&dxo, ref_q.size() / 2));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, static_cast<size_t>(M) * n_groups * 4));
            HIP_CHECK(hipMemcpy(dg, hg.data(), hg.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(du, hu.data(), hu.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dxq, 0xCC, ref_q.size()));
            HIP_CHECK(hipMemset(dxe, 0xCC, ref_q.size() / 2));
            HIP_CHECK(hipMemset(dxo, 0xCC, ref_q.size() / 2));
            HIP_CHECK(hipMemset(dxsc, 0xCC, M * 2));
            HIP_CHECK(hipMemset(dxsum, 0xCC, static_cast<size_t>(M) * n_groups * 4));

            HIP_CHECK(swiglu_quant_i8_bf16(dg, du, dxq, dxe, dxo, dxsc, dxsum, M, K, gs));
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<int8_t> got_q(ref_q.size()), got_e(ref_q.size() / 2), got_o(ref_q.size() / 2);
            std::vector<__half> got_sc(M);
            std::vector<int32_t> got_sum(static_cast<size_t>(M) * n_groups);
            HIP_CHECK(hipMemcpy(got_q.data(), dxq, got_q.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_e.data(), dxe, got_e.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_o.data(), dxo, got_o.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sc.data(), dxsc, M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sum.data(), dxsum, got_sum.size() * 4, hipMemcpyDeviceToHost));

            int sc_mm = 0, q_mm = 0, eo_mm = 0, sum_mm = 0, max_dq = 0;
            for (int m = 0; m < M; ++m) {
                uint16_t a, b;
                std::memcpy(&a, &got_sc[m], 2);
                std::memcpy(&b, &ref_sc[m], 2);
                if (a != b) ++sc_mm;
                if (zero_x && a != 0x0001u) ++sc_mm;
                for (int g = 0; g < n_groups; ++g) {
                    int32_t s = 0;
                    for (int kk = 0; kk < gs; ++kk) {
                        size_t idx = static_cast<size_t>(m) * K + g * gs + kk;
                        s += got_q[idx];
                        int d = std::abs(static_cast<int>(got_q[idx]) - static_cast<int>(ref_q[idx]));
                        max_dq = std::max(max_dq, d);
                        if (d > 1) ++q_mm;
                        size_t p = static_cast<size_t>(m) * (K / 2) + ((g * gs + kk) >> 1);
                        int8_t eo = ((kk & 1) == 0) ? got_e[p] : got_o[p];
                        if (eo != got_q[idx]) ++eo_mm;
                    }
                    if (got_sum[static_cast<size_t>(m) * n_groups + g] != s) ++sum_mm;
                }
            }
            bool ok = (sc_mm == 0) && (q_mm == 0) && (eo_mm == 0) && (sum_mm == 0);
            std::printf("  %-34s sc_mm=%d q_mm(>1)=%d eo_mm=%d sum_mm=%d max_dq=%d [%s]\n",
                        label, sc_mm, q_mm, eo_mm, sum_mm, max_dq, mark(ok));

            HIP_CHECK(hipFree(dg));
            HIP_CHECK(hipFree(du));
            HIP_CHECK(hipFree(dxq));
            HIP_CHECK(hipFree(dxe));
            HIP_CHECK(hipFree(dxo));
            HIP_CHECK(hipFree(dxsc));
            HIP_CHECK(hipFree(dxsum));
        };

        test_k2("M=4 K=6656  gs=256 reg-512",   4,  6656, 256, false, 3.0f);
        test_k2("M=2 K=19968 gs=256 reg-512",   2, 19968, 256, false, 3.0f);
        test_k2("M=2 K=19968 gs=64  reg-512",   2, 19968,  64, false, 3.0f);
        test_k2("M=2 K=19968 gs=32  reg-512",   2, 19968,  32, false, 3.0f);
        test_k2("M=2 K=20736 gs=256 global",    2, 20736, 256, false, 3.0f);
        test_k2("M=2 K=512   gs=256 x==0",      2,   512, 256, true,  0.0f);
        test_k2("M=2 K=19968 gs=256 extreme",   2, 19968, 256, false, 20.0f);

        // Also test swiglu_quant_i8_f32 overload (gs=256, 64, 32).
        for (int gs : {256, 64, 32}) {
            constexpr int M = 2, K = 512;
            const int n_groups = K / gs;
            std::normal_distribution<float> nd(0.0f, 2.5f);
            std::vector<float> hg(M * K), hu(M * K);
            for (int i = 0; i < M * K; ++i) { hg[i] = nd(rng); hu[i] = nd(rng); }
            std::vector<int8_t> ref_q(M * K);
            std::vector<__half> ref_sc(M);
            for (int m = 0; m < M; ++m) {
                std::vector<double> y(K);
                double amax = 0.0;
                for (int k = 0; k < K; ++k) {
                    double gf = hg[m * K + k], uf = hu[m * K + k];
                    y[k] = (gf / (1.0 + std::exp(-gf))) * uf;
                    amax = std::max(amax, std::abs(y[k]));
                }
                ref_sc[m] = f32_to_fp16(static_cast<float>(std::max(amax / 127.0, static_cast<double>(kActScaleMin))));
                double sd = fp16_to_f32(ref_sc[m]);
                for (int k = 0; k < K; ++k) ref_q[m * K + k] = cpu_quant_i8_rtne(y[k], sd);
            }
            float *dg, *du; int8_t* dxq; __half* dxsc; int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dg, hg.size() * 4));
            HIP_CHECK(hipMalloc(&du, hu.size() * 4));
            HIP_CHECK(hipMalloc(&dxq, M * K));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, M * n_groups * 4));
            HIP_CHECK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(du, hu.data(), hu.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dxq, 0xCC, M * K));
            HIP_CHECK(hipMemset(dxsc, 0xCC, M * 2));
            HIP_CHECK(hipMemset(dxsum, 0xCC, M * n_groups * 4));
            HIP_CHECK(swiglu_quant_i8_f32(dg, du, dxq, nullptr, nullptr, dxsc, dxsum, M, K, gs));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int8_t> got_q(M * K);
            std::vector<__half> got_sc(M);
            std::vector<int32_t> got_sum(M * n_groups);
            HIP_CHECK(hipMemcpy(got_q.data(), dxq, M * K, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sc.data(), dxsc, M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_sum.data(), dxsum, got_sum.size() * 4, hipMemcpyDeviceToHost));
            int sc_mm = 0, q_mm = 0, sum_mm = 0;
            for (int m = 0; m < M; ++m) {
                uint16_t a, b; std::memcpy(&a, &got_sc[m], 2); std::memcpy(&b, &ref_sc[m], 2);
                if (a != b) ++sc_mm;
                for (int g = 0; g < n_groups; ++g) {
                    int32_t s = 0;
                    for (int kk = 0; kk < gs; ++kk) {
                        int idx = m * K + g * gs + kk;
                        s += got_q[idx];
                        if (std::abs(int(got_q[idx]) - int(ref_q[idx])) > 1) ++q_mm;
                    }
                    if (got_sum[m * n_groups + g] != s) ++sum_mm;
                }
            }
            std::printf("  f32 overload M=2 K=512 gs=%-3d      sc_mm=%d q_mm(>1)=%d sum_mm=%d [%s]\n",
                        gs, sc_mm, q_mm, sum_mm, mark(sc_mm == 0 && q_mm == 0 && sum_mm == 0));
            HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(du));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        }
    }

    // =========================================================================
    // [3] K3: gemv_fq4_w4a8 correctness (all gs, shapes, offsets, lm_head)
    // =========================================================================
    std::printf("\n--- [3] K3: gemv_fq4_w4a8 (M=1) correctness ---\n");
    {
        auto test_k3 = [&](const char* label, int N, int K, int gs, OffsetMode om, bool zero_x = false) {
            std::vector<uint8_t> hW;
            std::vector<__half> hS, hO, hx_sc;
            std::vector<int8_t> hx_q, hx_e, hx_o;
            std::vector<int32_t> hx_sum;
            make_fq4_weights(rng, N, K, gs, om, hW, hS, hO);
            make_quant_act(rng, 1, K, gs, zero_x, hx_q, hx_e, hx_o, hx_sc, hx_sum);

            // Sample up to 256 rows for large N (exact full check for N <= 2048).
            std::vector<int> n_list;
            std::vector<size_t> idxs;
            if (N <= 2048) {
                for (int n = 0; n < N; ++n) { n_list.push_back(n); idxs.push_back(n); }
            } else {
                // Include first 16, last 16, and random interior rows (tests 64-bit indexing!).
                for (int n = 0; n < 16; ++n) n_list.push_back(n);
                for (int n = N - 16; n < N; ++n) n_list.push_back(n);
                for (int i = 0; i < 128; ++i) n_list.push_back(rng() % N);
                for (int n : n_list) idxs.push_back(static_cast<size_t>(n));
            }
            std::vector<int> m_list(n_list.size(), 0);
            std::vector<double> ref(N, 0.0);
            cpu_fq4_ref_f64(hW.data(), hS.data(), hO.data(), hx_q.data(), hx_sc.data(),
                            1, N, K, gs, ref, m_list, n_list);

            uint8_t* dW; __half *dS, *dO, *dxsc; int8_t *dxe, *dxo; int32_t* dxsum;
            float* dy_f32; __hip_bfloat16* dy_bf16;
            HIP_CHECK(hipMalloc(&dW, hW.size()));
            HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
            HIP_CHECK(hipMalloc(&dO, hO.size() * 2));
            HIP_CHECK(hipMalloc(&dxe, hx_e.size()));
            HIP_CHECK(hipMalloc(&dxo, hx_o.size()));
            HIP_CHECK(hipMalloc(&dxsc, 2));
            HIP_CHECK(hipMalloc(&dxsum, hx_sum.size() * 4));
            HIP_CHECK(hipMalloc(&dy_f32, static_cast<size_t>(N) * 4));
            HIP_CHECK(hipMalloc(&dy_bf16, static_cast<size_t>(N) * 2));

            HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dO, hO.data(), hO.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxe, hx_e.data(), hx_e.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxo, hx_o.data(), hx_o.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsc, hx_sc.data(), 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsum, hx_sum.data(), hx_sum.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dy_f32, 0xCC, static_cast<size_t>(N) * 4));
            HIP_CHECK(hipMemset(dy_bf16, 0xCC, static_cast<size_t>(N) * 2));

            HIP_CHECK(gemv_fq4_w4a8_f32(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_f32, N, K, gs));
            HIP_CHECK(gemv_fq4_w4a8_bf16(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_bf16, N, K, gs));
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got_f32(N);
            std::vector<__hip_bfloat16> got_bf16(N);
            HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, static_cast<size_t>(N) * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_bf16.data(), dy_bf16, static_cast<size_t>(N) * 2, hipMemcpyDeviceToHost));

            auto ef = compare_f32(got_f32.data(), ref.data(), N, 1e-2, 1e-4, idxs);
            auto eb = compare_bf16(got_bf16.data(), ref.data(), N, 1e-2, 1e-2, idxs);
            bool ok = (ef.bad == 0) && (eb.bad == 0);
            if (zero_x) ok = ok && (ef.max_abs == 0.0) && (eb.max_abs == 0.0);
            std::printf("  %-36s f32(bad=%d/%d max_abs=%.2e max_rel=%.2e) bf16(bad=%d) [%s]\n",
                        label, ef.bad, ef.total, ef.max_abs, ef.max_rel, eb.bad, mark(ok));

            HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
            HIP_CHECK(hipFree(dxe)); HIP_CHECK(hipFree(dxo)); HIP_CHECK(hipFree(dxsc));
            HIP_CHECK(hipFree(dxsum)); HIP_CHECK(hipFree(dy_f32)); HIP_CHECK(hipFree(dy_bf16));
        };

        test_k3("N=37     K=256   gs=256 odd-N/1-grp",    37,   256, 256, OffsetMode::Mixed);
        test_k3("N=128    K=768   gs=256 odd-3grp",      128,   768, 256, OffsetMode::Neg);
        test_k3("N=256    K=6656  gs=256 pos-off",       256,  6656, 256, OffsetMode::Pos);
        test_k3("N=256    K=6656  gs=256 zero-off",      256,  6656, 256, OffsetMode::Zero);
        test_k3("N=256    K=6656  gs=256 ext-off",       256,  6656, 256, OffsetMode::Extreme);
        test_k3("N=256    K=6656  gs=256 x==0",          256,  6656, 256, OffsetMode::Mixed, true);
        test_k3("N=256    K=6656  gs=64  mixed",         256,  6656,  64, OffsetMode::Mixed);
        test_k3("N=256    K=6656  gs=32  mixed",         256,  6656,  32, OffsetMode::Mixed);
        test_k3("N=4096   K=6656  gs=256 gate_proj",    4096,  6656, 256, OffsetMode::Mixed);
        test_k3("N=6656   K=19968 gs=256 down_proj",    6656, 19968, 256, OffsetMode::Mixed);
        test_k3("N=19968  K=6656  gs=256 mlp_up",      19968,  6656, 256, OffsetMode::Mixed);
        test_k3("N=202048 K=6656  gs=256 lm_head",    202048,  6656, 256, OffsetMode::Mixed);
    }

    // =========================================================================
    // [4] K4: gemm_fq4_w4a8_m16 correctness
    // =========================================================================
    std::printf("\n--- [4] K4: gemm_fq4_w4a8_m16 (1<=M<=16) correctness ---\n");
    {
        auto test_k4 = [&](const char* label, int M, int N, int K, int gs, OffsetMode om) {
            std::vector<uint8_t> hW;
            std::vector<__half> hS, hO, hx_sc;
            std::vector<int8_t> hx_q, hx_e, hx_o;
            std::vector<int32_t> hx_sum;
            make_fq4_weights(rng, N, K, gs, om, hW, hS, hO);
            make_quant_act(rng, M, K, gs, false, hx_q, hx_e, hx_o, hx_sc, hx_sum);

            std::vector<int> m_list, n_list;
            std::vector<size_t> idxs;
            if (static_cast<size_t>(M) * N <= 16384) {
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        m_list.push_back(m); n_list.push_back(n);
                        idxs.push_back(static_cast<size_t>(m) * N + n);
                    }
            } else {
                for (int m = 0; m < M; ++m) {
                    for (int n : {0, 1, 15, 63, N / 2, N - 16, N - 1}) {
                        m_list.push_back(m); n_list.push_back(n);
                        idxs.push_back(static_cast<size_t>(m) * N + n);
                    }
                }
                for (int i = 0; i < 128; ++i) {
                    int m = rng() % M, n = rng() % N;
                    m_list.push_back(m); n_list.push_back(n);
                    idxs.push_back(static_cast<size_t>(m) * N + n);
                }
            }
            std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
            cpu_fq4_ref_f64(hW.data(), hS.data(), hO.data(), hx_q.data(), hx_sc.data(),
                            M, N, K, gs, ref, m_list, n_list);

            uint8_t* dW; __half *dS, *dO, *dxsc; int8_t* dxq; int32_t* dxsum;
            float* dy_f32; __hip_bfloat16* dy_bf16;
            HIP_CHECK(hipMalloc(&dW, hW.size()));
            HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
            HIP_CHECK(hipMalloc(&dO, hO.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, hx_q.size()));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, hx_sum.size() * 4));
            HIP_CHECK(hipMalloc(&dy_f32, static_cast<size_t>(M) * N * 4));
            HIP_CHECK(hipMalloc(&dy_bf16, static_cast<size_t>(M) * N * 2));

            HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dO, hO.data(), hO.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxq, hx_q.data(), hx_q.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsc, hx_sc.data(), M * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsum, hx_sum.data(), hx_sum.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dy_f32, 0xCC, static_cast<size_t>(M) * N * 4));
            HIP_CHECK(hipMemset(dy_bf16, 0xCC, static_cast<size_t>(M) * N * 2));

            HIP_CHECK(gemm_fq4_w4a8_m16_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32, M, N, K, gs));
            HIP_CHECK(gemm_fq4_w4a8_m16_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, M, N, K, gs));
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got_f32(static_cast<size_t>(M) * N);
            std::vector<__hip_bfloat16> got_bf16(static_cast<size_t>(M) * N);
            HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, got_f32.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_bf16.data(), dy_bf16, got_bf16.size() * 2, hipMemcpyDeviceToHost));

            auto ef = compare_f32(got_f32.data(), ref.data(), static_cast<int>(ref.size()), 1e-2, 1e-4, idxs);
            auto eb = compare_bf16(got_bf16.data(), ref.data(), static_cast<int>(ref.size()), 1e-2, 1e-2, idxs);
            bool ok = (ef.bad == 0) && (eb.bad == 0);
            std::printf("  %-38s f32(bad=%d/%d max_abs=%.2e max_rel=%.2e) bf16(bad=%d) [%s]\n",
                        label, ef.bad, ef.total, ef.max_abs, ef.max_rel, eb.bad, mark(ok));

            HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
            HIP_CHECK(hipFree(dy_f32)); HIP_CHECK(hipFree(dy_bf16));
        };

        test_k4("M=1  N=100    K=256   gs=256 tail",     1,    100,   256, 256, OffsetMode::Mixed);
        test_k4("M=7  N=100    K=128   gs=64  tail",     7,    100,   128,  64, OffsetMode::Neg);
        test_k4("M=7  N=100    K=128   gs=32  tail",     7,    100,   128,  32, OffsetMode::Pos);
        test_k4("M=16 N=256    K=6656  gs=256 zero-off",16,    256,  6656, 256, OffsetMode::Zero);
        test_k4("M=16 N=256    K=6656  gs=256 ext-off", 16,    256,  6656, 256, OffsetMode::Extreme);
        test_k4("M=16 N=256    K=6656  gs=64  mixed",   16,    256,  6656,  64, OffsetMode::Mixed);
        test_k4("M=16 N=256    K=6656  gs=32  mixed",   16,    256,  6656,  32, OffsetMode::Mixed);
        test_k4("M=16 N=4096   K=6656  gs=256 gate",    16,   4096,  6656, 256, OffsetMode::Mixed);
        test_k4("M=16 N=6656   K=19968 gs=256 down",    16,   6656, 19968, 256, OffsetMode::Mixed);
        test_k4("M=16 N=19968  K=6656  gs=256 mlp_up",  16,  19968,  6656, 256, OffsetMode::Mixed);
        test_k4("M=16 N=202048 K=6656  gs=256 lm_head", 16, 202048,  6656, 256, OffsetMode::Mixed);

        // K4 Split-K deterministic verification (M=1,7,16; gs=256,64,32; bn=32,64; split_k=2,3,4,8)
        auto test_k4_sk = [&](const char* label, int M, int N, int K, int gs, int split_k, int bn) {
            std::vector<uint8_t> hW;
            std::vector<__half> hS, hO, hx_sc;
            std::vector<int8_t> hx_q, hx_e, hx_o;
            std::vector<int32_t> hx_sum;
            make_fq4_weights(rng, N, K, gs, OffsetMode::Mixed, hW, hS, hO);
            make_quant_act(rng, M, K, gs, false, hx_q, hx_e, hx_o, hx_sc, hx_sum);

            std::vector<int> m_list, n_list;
            std::vector<size_t> idxs;
            if (static_cast<size_t>(M) * N <= 16384) {
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        m_list.push_back(m); n_list.push_back(n);
                        idxs.push_back(static_cast<size_t>(m) * N + n);
                    }
            } else {
                for (int m = 0; m < M; ++m)
                    for (int n : {0, 1, 31, 63, N / 2, N - 1}) {
                        m_list.push_back(m); n_list.push_back(n);
                        idxs.push_back(static_cast<size_t>(m) * N + n);
                    }
                for (int i = 0; i < 64; ++i) {
                    int m = rng() % M, n = rng() % N;
                    m_list.push_back(m); n_list.push_back(n);
                    idxs.push_back(static_cast<size_t>(m) * N + n);
                }
            }
            std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
            cpu_fq4_ref_f64(hW.data(), hS.data(), hO.data(), hx_q.data(), hx_sc.data(),
                            M, N, K, gs, ref, m_list, n_list);

            const size_t ws_bytes = gemm_fq4_w4a8_m16_splitk_workspace_bytes(M, N, split_k);
            uint8_t* dW; __half *dS, *dO, *dxsc; int8_t* dxq; int32_t* dxsum;
            float *d_ws, *dy_f32; __hip_bfloat16* dy_bf16;
            HIP_CHECK(hipMalloc(&dW, hW.size()));
            HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
            HIP_CHECK(hipMalloc(&dO, hO.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, hx_q.size()));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, hx_sum.size() * 4));
            HIP_CHECK(hipMalloc(&d_ws, ws_bytes));
            HIP_CHECK(hipMalloc(&dy_f32, static_cast<size_t>(M) * N * 4));
            HIP_CHECK(hipMalloc(&dy_bf16, static_cast<size_t>(M) * N * 2));
            HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dO, hO.data(), hO.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxq, hx_q.data(), hx_q.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsc, hx_sc.data(), M * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsum, hx_sum.data(), hx_sum.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(d_ws, 0xCC, ws_bytes));
            HIP_CHECK(hipMemset(dy_f32, 0xCC, static_cast<size_t>(M) * N * 4));
            HIP_CHECK(hipMemset(dy_bf16, 0xCC, static_cast<size_t>(M) * N * 2));

            HIP_CHECK(gemm_fq4_w4a8_m16_splitk_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32,
                                                   M, N, K, gs, split_k, bn, d_ws, ws_bytes));
            HIP_CHECK(hipMemset(d_ws, 0xCC, ws_bytes));
            HIP_CHECK(gemm_fq4_w4a8_m16_splitk_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16,
                                                    M, N, K, gs, split_k, bn, d_ws, ws_bytes));
            // Verify workspace-too-small check returns hipErrorInvalidValue.
            bool ws_guard_ok = (gemm_fq4_w4a8_m16_splitk_bf16(
                                    dW, dS, dO, dxq, dxsc, dxsum, dy_bf16,
                                    M, N, K, gs, split_k, bn, d_ws, ws_bytes - 4) == hipErrorInvalidValue);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got_f32(static_cast<size_t>(M) * N);
            std::vector<__hip_bfloat16> got_bf16(static_cast<size_t>(M) * N);
            HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, got_f32.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_bf16.data(), dy_bf16, got_bf16.size() * 2, hipMemcpyDeviceToHost));
            auto ef = compare_f32(got_f32.data(), ref.data(), static_cast<int>(ref.size()), 1e-2, 1e-4, idxs);
            auto eb = compare_bf16(got_bf16.data(), ref.data(), static_cast<int>(ref.size()), 1e-2, 1e-2, idxs);
            bool ok = (ef.bad == 0) && (eb.bad == 0) && ws_guard_ok;
            std::printf("  %-38s f32(bad=%d/%d max_rel=%.2e) bf16(bad=%d) ws=%s [%s]\n",
                        label, ef.bad, ef.total, ef.max_rel, eb.bad, ws_guard_ok ? "OK" : "FAIL", mark(ok));
            HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
            HIP_CHECK(hipFree(d_ws)); HIP_CHECK(hipFree(dy_f32)); HIP_CHECK(hipFree(dy_bf16));
        };
        test_k4_sk("SK=2 bn=64 M=1  N=256  K=1024 gs=256",  1,  256,  1024, 256, 2, 64);
        test_k4_sk("SK=4 bn=32 M=7  N=100  K=512  gs=64",   7,  100,   512,  64, 4, 32);
        test_k4_sk("SK=8 bn=32 M=16 N=256  K=6656 gs=256", 16,  256,  6656, 256, 8, 32);
        test_k4_sk("SK=3 bn=64 M=16 N=6656 K=19968 gs=256",16, 6656, 19968, 256, 3, 64);
        test_k4_sk("SK=4 bn=64 M=16 N=6656 K=4096 gs=32",  16, 6656,  4096,  32, 4, 64);
        test_k4_sk("SK=8 bn=32 M=16 N=96   K=256  gs=256", 16,   96,   256, 256, 8, 32);  // empty splits!
    }

    // =========================================================================
    // [5] K5: gemm_fq4_w4a8_prefill correctness (all configs, gs, tails, lm_head)
    // =========================================================================
    std::printf("\n--- [5] K5: gemm_fq4_w4a8_prefill correctness ---\n");
    const std::pair<PrefillTileConfig, const char*> k5_cfgs[] = {
        {PrefillTileConfig::BM64_BN128_BK64_W8,       "BM64_BN128_BK64_W8"},
        {PrefillTileConfig::BM128_BN128_BK64_W16,     "BM128_BN128_BK64_W16"},
        {PrefillTileConfig::BM128_BN128_BK128_W16,    "BM128_BN128_BK128_W16"},
        {PrefillTileConfig::BM128_BN64_BK64_W8,       "BM128_BN64_BK64_W8"},
        {PrefillTileConfig::BM128_BN128_BK64_W8_4x2,  "BM128_BN128_BK64_W8_4x2"},
        {PrefillTileConfig::BM64_BN128_BK128_W8,      "BM64_BN128_BK128_W8"},
        {PrefillTileConfig::BM128_BN128_BK128_W8_4x2, "BM128_BN128_BK128_W8_4x2"},
        {PrefillTileConfig::BM128_BN256_BK64_W16_4x4, "BM128_BN256_BK64_W16_4x4"},
        {PrefillTileConfig::BM64_BN256_BK128_W8_2x4,  "BM64_BN256_BK128_W8_2x4"},
        {PrefillTileConfig::BM128_BN128_BK256_W16_SGL,"BM128_BN128_BK256_W16_SGL"},
    };
    {
        auto test_k5 = [&](const char* label, int M, int N, int K, int gs,
                           OffsetMode om, PrefillTileConfig cfg, bool check_f32) {
            std::vector<uint8_t> hW;
            std::vector<__half> hS, hO, hx_sc;
            std::vector<int8_t> hx_q, hx_e, hx_o;
            std::vector<int32_t> hx_sum;
            make_fq4_weights(rng, N, K, gs, om, hW, hS, hO);
            make_quant_act(rng, M, K, gs, false, hx_q, hx_e, hx_o, hx_sc, hx_sum);

            std::vector<int> m_list, n_list;
            std::vector<size_t> idxs;
            for (int m : {0, 1, 17, M / 2, M - 1}) {
                for (int n : {0, 1, 15, 63, N / 2, N - 1}) {
                    m_list.push_back(m); n_list.push_back(n);
                    idxs.push_back(static_cast<size_t>(m) * N + n);
                }
            }
            for (int i = 0; i < 128; ++i) {
                int m = rng() % M, n = rng() % N;
                m_list.push_back(m); n_list.push_back(n);
                idxs.push_back(static_cast<size_t>(m) * N + n);
            }
            std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
            cpu_fq4_ref_f64(hW.data(), hS.data(), hO.data(), hx_q.data(), hx_sc.data(),
                            M, N, K, gs, ref, m_list, n_list);

            uint8_t* dW; __half *dS, *dO, *dxsc; int8_t* dxq; int32_t* dxsum;
            __hip_bfloat16* dy_bf16; float* dy_f32 = nullptr;
            HIP_CHECK(hipMalloc(&dW, hW.size()));
            HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
            HIP_CHECK(hipMalloc(&dO, hO.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, hx_q.size()));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, hx_sum.size() * 4));
            HIP_CHECK(hipMalloc(&dy_bf16, static_cast<size_t>(M) * N * 2));
            if (check_f32) HIP_CHECK(hipMalloc(&dy_f32, static_cast<size_t>(M) * N * 4));

            HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dO, hO.data(), hO.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxq, hx_q.data(), hx_q.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsc, hx_sc.data(), M * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsum, hx_sum.data(), hx_sum.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dy_bf16, 0xCC, static_cast<size_t>(M) * N * 2));
            if (check_f32) HIP_CHECK(hipMemset(dy_f32, 0xCC, static_cast<size_t>(M) * N * 4));

            HIP_CHECK(gemm_fq4_w4a8_prefill_bf16_cfg(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, M, N, K, gs, cfg));
            if (check_f32) {
                HIP_CHECK(gemm_fq4_w4a8_prefill_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32, M, N, K, gs));
            }
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<__hip_bfloat16> got_bf16(static_cast<size_t>(M) * N);
            HIP_CHECK(hipMemcpy(got_bf16.data(), dy_bf16, got_bf16.size() * 2, hipMemcpyDeviceToHost));
            auto eb = compare_bf16(got_bf16.data(), ref.data(), static_cast<int>(ref.size()), 1e-2, 1e-2, idxs);

            bool ok = (eb.bad == 0);
            int fbad = 0; double fmax = 0.0;
            if (check_f32) {
                std::vector<float> got_f32(static_cast<size_t>(M) * N);
                HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, got_f32.size() * 4, hipMemcpyDeviceToHost));
                auto ef = compare_f32(got_f32.data(), ref.data(), static_cast<int>(ref.size()), 1e-2, 1e-4, idxs);
                fbad = ef.bad; fmax = ef.max_rel;
                ok = ok && (ef.bad == 0);
                HIP_CHECK(hipFree(dy_f32));
            }
            std::printf("  %-40s bf16(bad=%d/%d max_rel=%.2e)", label, eb.bad, eb.total, eb.max_rel);
            if (check_f32) std::printf(" f32(bad=%d max_rel=%.2e)", fbad, fmax);
            std::printf(" [%s]\n", mark(ok));

            HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
            HIP_CHECK(hipFree(dy_bf16));
        };

        for (auto& [cfg, name] : k5_cfgs) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "cfg=%s (128x256x512 gs=256)", name);
            test_k5(lbl, 128, 256, 512, 256, OffsetMode::Mixed, cfg, false);
        }
        test_k5("Auto M=70 N=190 K=256 gs=256 tail",     70,    190,   256, 256, OffsetMode::Mixed, PrefillTileConfig::Auto, true);
        test_k5("Auto M=64 N=192 K=192 gs=64  K%BK!=0",  64,    192,   192,  64, OffsetMode::Mixed, PrefillTileConfig::Auto, true);
        test_k5("Auto M=64 N=192 K=96  gs=32  K%BK!=0",  64,    192,    96,  32, OffsetMode::Mixed, PrefillTileConfig::Auto, true);
        test_k5("Auto M=128 N=192 K=192 gs=64 K%BK!=0", 128,    192,   192,  64, OffsetMode::Mixed, PrefillTileConfig::Auto, true);
        test_k5("Auto M=64 N=256 K=512 gs=64  mixed",    64,    256,   512,  64, OffsetMode::Mixed, PrefillTileConfig::Auto, true);
        test_k5("Auto M=64 N=256 K=512 gs=32  mixed",    64,    256,   512,  32, OffsetMode::Mixed, PrefillTileConfig::Auto, true);
        test_k5("Auto M=64 N=256 K=512 gs=256 ext-off",  64,    256,   512, 256, OffsetMode::Extreme, PrefillTileConfig::Auto, true);
        test_k5("Auto M=64 N=202048 K=6656 lm_head",     64, 202048,  6656, 256, OffsetMode::Mixed, PrefillTileConfig::Auto, false);
    }

    // =========================================================================
    // [5b] Padded row-stride correctness (0xFF-poisoned padding MUST NOT be read)
    // =========================================================================
    std::printf("\n--- [5b] Padded row-stride (o_proj 6656x4096, stride=2176 B, 0xFF poison) ---\n");
    {
        constexpr int N = 6656, K = 4096, GS = 256, STRIDE = 2176;
        constexpr int K_HALF = K / 2;  // 2048 B
        constexpr int M_MAX = 64;
        std::vector<uint8_t> hW, hW_pad(static_cast<size_t>(N) * STRIDE, 0xFF);
        std::vector<__half> hS, hO, hx_sc;
        std::vector<int8_t> hx_q, hx_e, hx_o;
        std::vector<int32_t> hx_sum;
        make_fq4_weights(rng, N, K, GS, OffsetMode::Mixed, hW, hS, hO);
        make_quant_act(rng, M_MAX, K, GS, false, hx_q, hx_e, hx_o, hx_sc, hx_sum);
        for (int n = 0; n < N; ++n) {
            std::memcpy(hW_pad.data() + static_cast<size_t>(n) * STRIDE,
                        hW.data() + static_cast<size_t>(n) * K_HALF, K_HALF);
        }

        std::vector<int> m_list, n_list;
        std::vector<size_t> idxs;
        for (int m : {0, 1, 7, 15, 31, 63}) {
            for (int n : {0, 1, 31, 63, N / 2, N - 1}) {
                m_list.push_back(m); n_list.push_back(n);
                idxs.push_back(static_cast<size_t>(m) * N + n);
            }
        }
        std::vector<double> ref(static_cast<size_t>(M_MAX) * N, 0.0);
        cpu_fq4_ref_f64(hW.data(), hS.data(), hO.data(), hx_q.data(), hx_sc.data(),
                        M_MAX, N, K, GS, ref, m_list, n_list);

        uint8_t* dW; __half *dS, *dO, *dxsc; int8_t *dxq, *dxe, *dxo; int32_t* dxsum;
        float *dy_f32, *d_ws; __hip_bfloat16* dy_bf16;
        const size_t ws_bytes = gemm_fq4_w4a8_m16_splitk_workspace_bytes(16, N, 2);
        HIP_CHECK(hipMalloc(&dW, hW_pad.size()));
        HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
        HIP_CHECK(hipMalloc(&dO, hO.size() * 2));
        HIP_CHECK(hipMalloc(&dxq, hx_q.size()));
        HIP_CHECK(hipMalloc(&dxe, K_HALF));
        HIP_CHECK(hipMalloc(&dxo, K_HALF));
        HIP_CHECK(hipMalloc(&dxsc, M_MAX * 2));
        HIP_CHECK(hipMalloc(&dxsum, hx_sum.size() * 4));
        HIP_CHECK(hipMalloc(&dy_f32, static_cast<size_t>(M_MAX) * N * 4));
        HIP_CHECK(hipMalloc(&dy_bf16, static_cast<size_t>(M_MAX) * N * 2));
        HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

        HIP_CHECK(hipMemcpy(dW, hW_pad.data(), hW_pad.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dO, hO.data(), hO.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dxq, hx_q.data(), hx_q.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dxe, hx_e.data(), K_HALF, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dxo, hx_o.data(), K_HALF, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dxsc, hx_sc.data(), M_MAX * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dxsum, hx_sum.data(), hx_sum.size() * 4, hipMemcpyHostToDevice));

        // Invalid stride validation (too small, negative, misaligned) AND group_size==0 guards (no SIGFPE!).
        bool guard_ok =
            (rmsnorm_quant_i8_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 256, 0, 1e-5f) == hipErrorInvalidValue) &&
            (rmsnorm_quant_i8_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 256, 0, 1e-5f) == hipErrorInvalidValue) &&
            (swiglu_quant_i8_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 256, 0) == hipErrorInvalidValue) &&
            (swiglu_quant_i8_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 256, 0) == hipErrorInvalidValue) &&
            (gemv_fq4_w4a8_bf16(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_bf16, N, K, 0) == hipErrorInvalidValue) &&
            (gemv_fq4_w4a8_bf16(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_bf16, N, K, GS, nullptr, -16) == hipErrorInvalidValue) &&
            (gemv_fq4_w4a8_bf16(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_bf16, N, K, GS, nullptr, K_HALF - 16) == hipErrorInvalidValue) &&
            (gemv_fq4_w4a8_bf16(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_bf16, N, K, GS, nullptr, K_HALF + 8) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_m16_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, 16, N, K, 0) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_m16_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, 16, N, K, GS, nullptr, K_HALF - 16) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_m16_splitk_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, 16, N, K, 0, 2, 32, d_ws, ws_bytes) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_m16_splitk_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, 16, N, K, GS, 2, 32, d_ws, ws_bytes, nullptr, K_HALF + 8) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_prefill_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32, 64, N, K, 0) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_prefill_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, 64, N, K, 0) == hipErrorInvalidValue) &&
            (gemm_fq4_w4a8_prefill_bf16(dW, dS, dO, dxq, dxsc, dxsum, dy_bf16, 64, N, K, GS, nullptr, K_HALF + 8) == hipErrorInvalidValue);
        std::printf("  invalid stride & gs==0 guards (K1..K5)                         [%s]\n", mark(guard_ok));

        // K3 M=1
        HIP_CHECK(hipMemset(dy_f32, 0xCC, static_cast<size_t>(N) * 4));
        HIP_CHECK(gemv_fq4_w4a8_f32(dW, dS, dO, dxe, dxo, dxsc, dxsum, dy_f32, N, K, GS, nullptr, STRIDE));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got_f32(static_cast<size_t>(M_MAX) * N);
        HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, static_cast<size_t>(N) * 4, hipMemcpyDeviceToHost));
        std::vector<size_t> idx_m0 = {0, 1, 31, 63, N / 2, N - 1};
        auto e3 = compare_f32(got_f32.data(), ref.data(), N, 1e-2, 1e-4, idx_m0);
        std::printf("  K3  M=1  padded stride=2176  f32(bad=%d/%d max_rel=%.2e)        [%s]\n",
                    e3.bad, e3.total, e3.max_rel, mark(e3.bad == 0));

        // K4 M=16 regular
        std::vector<size_t> idx_m16;
        for (size_t i : idxs) if (i < 16ULL * N) idx_m16.push_back(i);
        HIP_CHECK(hipMemset(dy_f32, 0xCC, 16ULL * N * 4));
        HIP_CHECK(gemm_fq4_w4a8_m16_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32, 16, N, K, GS, nullptr, STRIDE));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, 16ULL * N * 4, hipMemcpyDeviceToHost));
        auto e4 = compare_f32(got_f32.data(), ref.data(), 16 * N, 1e-2, 1e-4, idx_m16);
        std::printf("  K4  M=16 padded stride=2176  f32(bad=%d/%d max_rel=%.2e)        [%s]\n",
                    e4.bad, e4.total, e4.max_rel, mark(e4.bad == 0));

        // K4 M=16 Split-K (bn=32, sk=2)
        HIP_CHECK(hipMemset(d_ws, 0xCC, ws_bytes));
        HIP_CHECK(hipMemset(dy_f32, 0xCC, 16ULL * N * 4));
        HIP_CHECK(gemm_fq4_w4a8_m16_splitk_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32, 16, N, K, GS, 2, 32, d_ws, ws_bytes, nullptr, STRIDE));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, 16ULL * N * 4, hipMemcpyDeviceToHost));
        auto e4s = compare_f32(got_f32.data(), ref.data(), 16 * N, 1e-2, 1e-4, idx_m16);
        std::printf("  K4S M=16 SK=2 bn=32 s=2176   f32(bad=%d/%d max_rel=%.2e)        [%s]\n",
                    e4s.bad, e4s.total, e4s.max_rel, mark(e4s.bad == 0));

        // K5 M=64 Auto (BM64_BN256_BK128_W8_2x4)
        HIP_CHECK(hipMemset(dy_f32, 0xCC, static_cast<size_t>(M_MAX) * N * 4));
        HIP_CHECK(gemm_fq4_w4a8_prefill_f32(dW, dS, dO, dxq, dxsc, dxsum, dy_f32, M_MAX, N, K, GS, nullptr, STRIDE));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got_f32.data(), dy_f32, got_f32.size() * 4, hipMemcpyDeviceToHost));
        auto e5 = compare_f32(got_f32.data(), ref.data(), M_MAX * N, 1e-2, 1e-4, idxs);
        std::printf("  K5  M=64 padded stride=2176  f32(bad=%d/%d max_rel=%.2e)        [%s]\n",
                    e5.bad, e5.total, e5.max_rel, mark(e5.bad == 0));

        // Unaligned padded-stride 0xFF-poison test (CHECK_BOUNDS=true across K4 & K5 M=70 BM=128).
        {
            constexpr int uM = 70, uM16 = 7, uN = 100, uK = 192, uGS = 64, uSTRIDE = 128;
            constexpr int uKH = uK / 2;  // 96 B (< uSTRIDE 128 B)
            std::vector<uint8_t> uhW, uhW_pad(static_cast<size_t>(uN) * uSTRIDE, 0xFF);
            std::vector<__half> uhS, uhO, ux_sc;
            std::vector<int8_t> ux_q, ux_e, ux_o;
            std::vector<int32_t> ux_sum;
            make_fq4_weights(rng, uN, uK, uGS, OffsetMode::Mixed, uhW, uhS, uhO);
            make_quant_act(rng, uM, uK, uGS, false, ux_q, ux_e, ux_o, ux_sc, ux_sum);
            for (int n = 0; n < uN; ++n) {
                std::memcpy(uhW_pad.data() + static_cast<size_t>(n) * uSTRIDE,
                            uhW.data() + static_cast<size_t>(n) * uKH, uKH);
            }
            std::vector<double> uref(static_cast<size_t>(uM) * uN, 0.0);
            cpu_fq4_ref_f64(uhW.data(), uhS.data(), uhO.data(), ux_q.data(), ux_sc.data(),
                            uM, uN, uK, uGS, uref);
            uint8_t* udW; __half *udS, *udO, *udxsc; int8_t* udxq; int32_t* udxsum; float* udy;
            HIP_CHECK(hipMalloc(&udW, uhW_pad.size())); HIP_CHECK(hipMalloc(&udS, uhS.size() * 2));
            HIP_CHECK(hipMalloc(&udO, uhO.size() * 2)); HIP_CHECK(hipMalloc(&udxq, ux_q.size()));
            HIP_CHECK(hipMalloc(&udxsc, uM * 2)); HIP_CHECK(hipMalloc(&udxsum, ux_sum.size() * 4));
            HIP_CHECK(hipMalloc(&udy, static_cast<size_t>(uM) * uN * 4));
            HIP_CHECK(hipMemcpy(udW, uhW_pad.data(), uhW_pad.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(udS, uhS.data(), uhS.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(udO, uhO.data(), uhO.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(udxq, ux_q.data(), ux_q.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(udxsc, ux_sc.data(), uM * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(udxsum, ux_sum.data(), ux_sum.size() * 4, hipMemcpyHostToDevice));
            // K4 CHECK_BOUNDS=true
            HIP_CHECK(hipMemset(udy, 0xCC, static_cast<size_t>(uM16) * uN * 4));
            HIP_CHECK(gemm_fq4_w4a8_m16_f32(udW, udS, udO, udxq, udxsc, udxsum, udy, uM16, uN, uK, uGS, nullptr, uSTRIDE));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> ugot(static_cast<size_t>(uM) * uN);
            HIP_CHECK(hipMemcpy(ugot.data(), udy, static_cast<size_t>(uM16) * uN * 4, hipMemcpyDeviceToHost));
            auto ue4 = compare_f32(ugot.data(), uref.data(), uM16 * uN, 1e-2, 1e-4);
            // K5 M=70 (>64 -> BM=128) CHECK_BOUNDS=true
            HIP_CHECK(hipMemset(udy, 0xCC, static_cast<size_t>(uM) * uN * 4));
            HIP_CHECK(gemm_fq4_w4a8_prefill_f32(udW, udS, udO, udxq, udxsc, udxsum, udy, uM, uN, uK, uGS, nullptr, uSTRIDE));
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(ugot.data(), udy, ugot.size() * 4, hipMemcpyDeviceToHost));
            auto ue5 = compare_f32(ugot.data(), uref.data(), uM * uN, 1e-2, 1e-4);
            std::printf("  unaligned K4(M=7) & K5(M=70) N=100 K=192 s=128 (0xFF) bad=%d/%d [%s]\n",
                        ue4.bad, ue5.bad, mark(ue4.bad == 0 && ue5.bad == 0));
            HIP_CHECK(hipFree(udW)); HIP_CHECK(hipFree(udS)); HIP_CHECK(hipFree(udO));
            HIP_CHECK(hipFree(udxq)); HIP_CHECK(hipFree(udxsc)); HIP_CHECK(hipFree(udxsum));
            HIP_CHECK(hipFree(udy));
        }

        HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
        HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxe)); HIP_CHECK(hipFree(dxo));
        HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        HIP_CHECK(hipFree(dy_f32)); HIP_CHECK(hipFree(dy_bf16)); HIP_CHECK(hipFree(d_ws));
    }

    // =========================================================================
    // [5c] Fused A4 + K1: post_norm_residual_add_rmsnorm_quant_i8_bf16
    //      Bit-exact parity against running A4 then K1 back-to-back!
    // =========================================================================
    {
        std::printf("\n--- [5c] Fused A4+K1: post_norm_residual_add_rmsnorm_quant_i8_bf16 ---\n");
        struct FusedCase {
            const char* label;
            int M; int H; int gs;
            bool post_p1; bool pre_p1;
            int alias_mode; // 0=oop, 1=hidden_out==residual, 2=hidden_out==proj
            bool null_wpre; bool want_eo; bool want_q;
        };
        const FusedCase cases[] = {
            {"M=1   H=6656 gs=256 p1=TT oop eo",    1, 6656, 256, true,  true,  0, false, true,  true},
            {"M=1   H=6656 gs=256 p1=TT inp eo",    1, 6656, 256, true,  true,  1, false, true,  true},
            {"M=16  H=6656 gs=256 p1=TT inp q",    16, 6656, 256, true,  true,  1, false, false, true},
            {"M=16  H=6656 gs=256 p1=TT p==o q",   16, 6656, 256, true,  true,  2, false, false, true},
            {"M=16  H=6656 gs=256 p1=TF inp q",    16, 6656, 256, true,  false, 1, false, false, true},
            {"M=16  H=6656 gs=256 p1=FF inp q",    16, 6656, 256, false, false, 1, false, false, true},
            {"M=512 H=6656 gs=256 p1=TT inp q",   512, 6656, 256, true,  true,  1, false, false, true},
            {"M=16  H=6656 gs=64  p1=TT inp eo",   16, 6656,  64, true,  true,  1, false, true,  true},
            {"M=16  H=6656 gs=32  p1=FT inp eo",   16, 6656,  32, false, true,  1, false, true,  true},
            {"M=1   H=6656 gs=256 null-wpre inp",   1, 6656, 256, true,  true,  1, true,  true,  true},
            {"M=4   H=8448 gs=256 no-smem inp",     4, 8448, 256, true,  true,  1, false, true,  true},
            {"M=4   H=6656 gs=256 eo_only inp",     4, 6656, 256, true,  true,  1, false, true,  false},
        };
        constexpr float kPostEps = 1e-8f;
        constexpr float kPreEps = 1e-5f;
        for (const auto& tc : cases) {
            const size_t n_el = static_cast<size_t>(tc.M) * tc.H;
            const size_t n_half = static_cast<size_t>(tc.M) * (tc.H / 2);
            const size_t n_grp = static_cast<size_t>(tc.M) * (tc.H / tc.gs);

            std::vector<__hip_bfloat16> h_proj(n_el), h_res(n_el), h_wp(tc.H), h_wq(tc.H);
            std::mt19937 rng_f(12345u + tc.M * 31u + tc.gs * 7u + tc.H);
            std::normal_distribution<float> dist(0.0f, 1.5f);
            for (auto& v : h_proj) v = __float2bfloat16(dist(rng_f));
            for (auto& v : h_res)  v = __float2bfloat16(dist(rng_f));
            for (auto& v : h_wp)   v = __float2bfloat16(dist(rng_f) * 0.2f);
            for (auto& v : h_wq)   v = __float2bfloat16(dist(rng_f) * 0.2f);

            __hip_bfloat16 *dp_ref, *dp_got, *dr_ref, *dr_got, *dh_ref, *dh_got, *dwp, *dwq;
            int8_t *dq_ref, *dq_got, *de_ref, *de_got, *do_ref, *do_got;
            __half *dsc_ref, *dsc_got;
            int32_t *dsum_ref, *dsum_got;
            HIP_CHECK(hipMalloc(&dp_ref, n_el * 2));
            HIP_CHECK(hipMalloc(&dp_got, n_el * 2));
            HIP_CHECK(hipMalloc(&dr_ref, n_el * 2));
            HIP_CHECK(hipMalloc(&dr_got, n_el * 2));
            HIP_CHECK(hipMalloc(&dh_ref, n_el * 2));
            HIP_CHECK(hipMalloc(&dh_got, n_el * 2));
            HIP_CHECK(hipMalloc(&dwp, tc.H * 2));
            HIP_CHECK(hipMalloc(&dwq, tc.H * 2));
            HIP_CHECK(hipMalloc(&dq_ref, n_el));   HIP_CHECK(hipMalloc(&dq_got, n_el));
            HIP_CHECK(hipMalloc(&de_ref, n_half)); HIP_CHECK(hipMalloc(&de_got, n_half));
            HIP_CHECK(hipMalloc(&do_ref, n_half)); HIP_CHECK(hipMalloc(&do_got, n_half));
            HIP_CHECK(hipMalloc(&dsc_ref, tc.M * 2)); HIP_CHECK(hipMalloc(&dsc_got, tc.M * 2));
            HIP_CHECK(hipMalloc(&dsum_ref, n_grp * 4)); HIP_CHECK(hipMalloc(&dsum_got, n_grp * 4));

            HIP_CHECK(hipMemcpy(dp_ref, h_proj.data(), n_el * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dp_got, h_proj.data(), n_el * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dr_ref, h_res.data(), n_el * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dr_got, h_res.data(), n_el * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dwp, h_wp.data(), tc.H * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dwq, h_wq.data(), tc.H * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(dq_ref, 0xAA, n_el));   HIP_CHECK(hipMemset(dq_got, 0xAA, n_el));
            HIP_CHECK(hipMemset(de_ref, 0x55, n_half)); HIP_CHECK(hipMemset(de_got, 0x55, n_half));
            HIP_CHECK(hipMemset(do_ref, 0x33, n_half)); HIP_CHECK(hipMemset(do_got, 0x33, n_half));

            __hip_bfloat16* out_ref = (tc.alias_mode == 1) ? dr_ref : ((tc.alias_mode == 2) ? dp_ref : dh_ref);
            __hip_bfloat16* out_got = (tc.alias_mode == 1) ? dr_got : ((tc.alias_mode == 2) ? dp_got : dh_got);
            const __hip_bfloat16* wpre_ptr = tc.null_wpre ? nullptr : dwq;

            HIP_CHECK(post_norm_residual_add_bf16(dp_ref, dr_ref, dwp, out_ref, tc.M, tc.H, kPostEps, tc.post_p1));
            HIP_CHECK(rmsnorm_quant_i8_bf16(out_ref, wpre_ptr,
                                            tc.want_q ? dq_ref : nullptr,
                                            tc.want_eo ? de_ref : nullptr,
                                            tc.want_eo ? do_ref : nullptr,
                                            dsc_ref, dsum_ref, tc.M, tc.H, tc.gs, kPreEps, nullptr, tc.pre_p1));

            HIP_CHECK(post_norm_residual_add_rmsnorm_quant_i8_bf16(
                dp_got, dr_got, dwp, wpre_ptr, out_got,
                tc.want_q ? dq_got : nullptr,
                tc.want_eo ? de_got : nullptr,
                tc.want_eo ? do_got : nullptr,
                dsc_got, dsum_got, tc.M, tc.H, tc.gs, kPostEps, kPreEps, tc.post_p1, tc.pre_p1));
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<uint16_t> h_ref(n_el), h_got(n_el), s_ref(tc.M), s_got(tc.M);
            std::vector<int8_t> q_ref(n_el), q_got(n_el), e_ref(n_half), e_got(n_half), o_ref(n_half), o_got(n_half);
            std::vector<int32_t> sm_ref(n_grp), sm_got(n_grp);
            HIP_CHECK(hipMemcpy(h_ref.data(), out_ref, n_el * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_got.data(), out_got, n_el * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(s_ref.data(), dsc_ref, tc.M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(s_got.data(), dsc_got, tc.M * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(q_ref.data(), dq_ref, n_el, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(q_got.data(), dq_got, n_el, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(e_ref.data(), de_ref, n_half, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(e_got.data(), de_got, n_half, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o_ref.data(), do_ref, n_half, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o_got.data(), do_got, n_half, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(sm_ref.data(), dsum_ref, n_grp * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(sm_got.data(), dsum_got, n_grp * 4, hipMemcpyDeviceToHost));

            size_t h_mm = 0, sc_mm = 0, q_mm = 0, eo_mm = 0, sum_mm = 0;
            for (size_t i = 0; i < n_el; ++i) {
                if (h_ref[i] != h_got[i]) ++h_mm;
                if (q_ref[i] != q_got[i]) ++q_mm;
            }
            for (int m = 0; m < tc.M; ++m) if (s_ref[m] != s_got[m]) ++sc_mm;
            for (size_t i = 0; i < n_half; ++i) {
                if (e_ref[i] != e_got[i] || o_ref[i] != o_got[i]) ++eo_mm;
            }
            for (size_t i = 0; i < n_grp; ++i) if (sm_ref[i] != sm_got[i]) ++sum_mm;

            bool ok = (h_mm == 0 && sc_mm == 0 && q_mm == 0 && eo_mm == 0 && sum_mm == 0);
            std::printf("  %-35s h_mm=%zu sc_mm=%zu q_mm=%zu eo_mm=%zu sum_mm=%zu [%s]\n",
                        tc.label, h_mm, sc_mm, q_mm, eo_mm, sum_mm, mark(ok));

            HIP_CHECK(hipFree(dp_ref)); HIP_CHECK(hipFree(dp_got));
            HIP_CHECK(hipFree(dr_ref)); HIP_CHECK(hipFree(dr_got));
            HIP_CHECK(hipFree(dh_ref)); HIP_CHECK(hipFree(dh_got));
            HIP_CHECK(hipFree(dwp)); HIP_CHECK(hipFree(dwq));
            HIP_CHECK(hipFree(dq_ref)); HIP_CHECK(hipFree(dq_got));
            HIP_CHECK(hipFree(de_ref)); HIP_CHECK(hipFree(de_got));
            HIP_CHECK(hipFree(do_ref)); HIP_CHECK(hipFree(do_got));
            HIP_CHECK(hipFree(dsc_ref)); HIP_CHECK(hipFree(dsc_got));
            HIP_CHECK(hipFree(dsum_ref)); HIP_CHECK(hipFree(dsum_got));
        }
    }

    // =========================================================================
    // [5d] Fused K4 gate_up_swiglu + quant_i8_from_bf16_amax FP64 parity
    // =========================================================================
    {
        std::printf("\n--- [5d] Fused K4 gate_up_swiglu + quant_i8_from_bf16_amax ---\n");
        struct GUCase { const char* label; int M; int N; int K; int wg_s; int wu_s; };
        const GUCase gu_cases[] = {
            {"M=16 N=512 K=512 aligned",     16, 512, 512, 0, 0},
            {"M=13 N=100 K=512 unaligned",   13, 100, 512, 288, 304},
            {"M=16 N=256 K=256 1-tile",      16, 256, 256, 0, 0},
        };
        for (const auto& tc : gu_cases) {
            constexpr int GS = 256;
            const int wg_stride = tc.wg_s ? tc.wg_s : (tc.K / 2);
            const int wu_stride = tc.wu_s ? tc.wu_s : (tc.K / 2);
            const int n_grp = tc.K / GS;
            const int out_grp = (tc.N / GS);  // when tc.N % 256 == 0

            std::mt19937 rng_g(777u + tc.M * 19u + tc.N);
            std::uniform_int_distribution<int> qdist(0, 15);
            std::uniform_int_distribution<int> xdist(-64, 64);
            std::normal_distribution<float> fdist(0.0f, 0.05f);

            std::vector<uint8_t> hWg(static_cast<size_t>(tc.N) * wg_stride, 0xFF);
            std::vector<uint8_t> hWu(static_cast<size_t>(tc.N) * wu_stride, 0xFF);
            std::vector<__half> hSg(tc.N * n_grp), hOg(tc.N * n_grp);
            std::vector<__half> hSu(tc.N * n_grp), hOu(tc.N * n_grp);
            for (int n = 0; n < tc.N; ++n) {
                for (int k = 0; k < tc.K / 2; ++k) {
                    hWg[static_cast<size_t>(n) * wg_stride + k] = static_cast<uint8_t>(qdist(rng_g) | (qdist(rng_g) << 4));
                    hWu[static_cast<size_t>(n) * wu_stride + k] = static_cast<uint8_t>(qdist(rng_g) | (qdist(rng_g) << 4));
                }
                for (int g = 0; g < n_grp; ++g) {
                    hSg[n * n_grp + g] = __float2half_rn(0.005f + std::fabs(fdist(rng_g)));
                    hOg[n * n_grp + g] = __float2half_rn(-7.5f + fdist(rng_g) * 10.0f);
                    hSu[n * n_grp + g] = __float2half_rn(0.005f + std::fabs(fdist(rng_g)));
                    hOu[n * n_grp + g] = __float2half_rn(-7.5f + fdist(rng_g) * 10.0f);
                }
            }
            std::vector<int8_t> hxq(tc.M * tc.K);
            std::vector<__half> hxsc(tc.M);
            std::vector<int32_t> hxsum(tc.M * n_grp, 0);
            for (int m = 0; m < tc.M; ++m) {
                hxsc[m] = __float2half_rn(0.01f + 0.002f * m);
                for (int k = 0; k < tc.K; ++k) {
                    int8_t q = static_cast<int8_t>(xdist(rng_g));
                    hxq[m * tc.K + k] = q;
                    hxsum[m * n_grp + (k / GS)] += q;
                }
            }

            // FP64 CPU reference for silu(gate)*up
            std::vector<double> ref_f64(tc.M * tc.N);
            std::vector<float> ref_amax(tc.M, 0.0f);
            for (int m = 0; m < tc.M; ++m) {
                const double xsc = __half2float(hxsc[m]);
                for (int n = 0; n < tc.N; ++n) {
                    double ga = 0.0, ua = 0.0;
                    for (int g = 0; g < n_grp; ++g) {
                        double scg = __half2float(hSg[n * n_grp + g]), offg = __half2float(hOg[n * n_grp + g]);
                        double scu = __half2float(hSu[n * n_grp + g]), offu = __half2float(hOu[n * n_grp + g]);
                        double gd = 0.0, ud = 0.0;
                        for (int k = g * GS; k < (g + 1) * GS; ++k) {
                            uint8_t bg = hWg[static_cast<size_t>(n) * wg_stride + (k / 2)];
                            uint8_t bu = hWu[static_cast<size_t>(n) * wu_stride + (k / 2)];
                            double qg = (k & 1) ? (bg >> 4) : (bg & 0x0F);
                            double qu = (k & 1) ? (bu >> 4) : (bu & 0x0F);
                            double xv = static_cast<double>(hxq[m * tc.K + k]);
                            gd += (qg + offg) * xv;
                            ud += (qu + offu) * xv;
                        }
                        ga += gd * scg;
                        ua += ud * scu;
                    }
                    double gv = ga * xsc, uv = ua * xsc;
                    double sv = (gv / (1.0 + std::exp(-gv))) * uv;
                    float sv_bf = __bfloat162float(__float2bfloat16(static_cast<float>(sv)));
                    ref_f64[m * tc.N + n] = static_cast<double>(sv_bf);
                    ref_amax[m] = std::max(ref_amax[m], std::fabs(sv_bf));
                }
            }

            uint8_t *dWg, *dWu; __half *dSg, *dOg, *dSu, *dOu, *dxsc, *dxsc2;
            int8_t *dxq, *dxq2; int32_t *dxsum, *dxsum2;
            __hip_bfloat16 *d_sw; float *d_amax;
            HIP_CHECK(hipMalloc(&dWg, hWg.size())); HIP_CHECK(hipMalloc(&dWu, hWu.size()));
            HIP_CHECK(hipMalloc(&dSg, hSg.size() * 2)); HIP_CHECK(hipMalloc(&dOg, hOg.size() * 2));
            HIP_CHECK(hipMalloc(&dSu, hSu.size() * 2)); HIP_CHECK(hipMalloc(&dOu, hOu.size() * 2));
            HIP_CHECK(hipMalloc(&dxq, hxq.size())); HIP_CHECK(hipMalloc(&dxsc, hxsc.size() * 2));
            HIP_CHECK(hipMalloc(&dxsum, hxsum.size() * 4));
            HIP_CHECK(hipMalloc(&d_sw, tc.M * tc.N * 2));
            HIP_CHECK(hipMalloc(&d_amax, tc.M * 4));
            HIP_CHECK(hipMemcpy(dWg, hWg.data(), hWg.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dWu, hWu.data(), hWu.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dSg, hSg.data(), hSg.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dOg, hOg.data(), hOg.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dSu, hSu.data(), hSu.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dOu, hOu.data(), hOu.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxq, hxq.data(), hxq.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsc, hxsc.data(), hxsc.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dxsum, hxsum.data(), hxsum.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(d_amax, 0, tc.M * 4));

            HIP_CHECK(gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
                dWg, dSg, dOg, dWu, dSu, dOu, dxq, dxsc, dxsum, d_sw, d_amax,
                tc.M, tc.N, tc.K, GS, nullptr, tc.wg_s, tc.wu_s));
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<__hip_bfloat16> got_sw(tc.M * tc.N);
            std::vector<float> got_sw_f(tc.M * tc.N), got_amax(tc.M);
            HIP_CHECK(hipMemcpy(got_sw.data(), d_sw, tc.M * tc.N * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(got_amax.data(), d_amax, tc.M * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < got_sw.size(); ++i) got_sw_f[i] = __bfloat162float(got_sw[i]);
            auto err = compare_f32(got_sw_f.data(), ref_f64.data(), tc.M * tc.N, 2e-2, 2e-3);
            double amax_err = 0.0;
            for (int m = 0; m < tc.M; ++m) {
                amax_err = std::max(amax_err, std::fabs(static_cast<double>(got_amax[m]) - ref_amax[m]) / std::max<double>(ref_amax[m], 1e-6));
            }

            bool q_ok = true;
            if ((tc.N % 256) == 0) {
                HIP_CHECK(hipMalloc(&dxq2, tc.M * tc.N));
                HIP_CHECK(hipMalloc(&dxsc2, tc.M * 2));
                HIP_CHECK(hipMalloc(&dxsum2, tc.M * out_grp * 4));
                HIP_CHECK(quant_i8_from_bf16_amax(d_sw, d_amax, dxq2, nullptr, nullptr, dxsc2, dxsum2, tc.M, tc.N, GS));
                HIP_CHECK(hipDeviceSynchronize());

                // Verify row_amax was reset to 0.0f AND quant matches quant_i8_per_token-style exact RTNE!
                std::vector<float> amax_after(tc.M);
                std::vector<__half> got_sc2(tc.M);
                std::vector<int8_t> got_q2(tc.M * tc.N);
                std::vector<int32_t> got_sum2(tc.M * out_grp);
                HIP_CHECK(hipMemcpy(amax_after.data(), d_amax, tc.M * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(got_sc2.data(), dxsc2, tc.M * 2, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(got_q2.data(), dxq2, tc.M * tc.N, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(got_sum2.data(), dxsum2, tc.M * out_grp * 4, hipMemcpyDeviceToHost));
                for (int m = 0; m < tc.M; ++m) {
                    if (amax_after[m] != 0.0f) q_ok = false;
                    __half exp_sh = __float2half_rn(std::max(got_amax[m] / 127.0f, kActScaleMin));
                    if (std::memcmp(&got_sc2[m], &exp_sh, 2) != 0) q_ok = false;
                    float sf = __half2float(exp_sh);
                    for (int g = 0; g < out_grp; ++g) {
                        int32_t s = 0;
                        for (int k = g * GS; k < (g + 1) * GS; ++k) {
                            float qf = std::min(std::max(std::rint(got_sw_f[m * tc.N + k] / sf), -127.0f), 127.0f);
                            int8_t exp_q = static_cast<int8_t>(static_cast<int>(qf));
                            if (got_q2[m * tc.N + k] != exp_q) q_ok = false;
                            s += exp_q;
                        }
                        if (got_sum2[m * out_grp + g] != s) q_ok = false;
                    }
                }
                HIP_CHECK(hipFree(dxq2)); HIP_CHECK(hipFree(dxsc2)); HIP_CHECK(hipFree(dxsum2));
            }
            bool ok = (err.bad == 0) && (amax_err < 2e-2) && q_ok;
            std::printf("  %-28s bad=%d max_rel=%.2e amax_rel=%.2e quant_reset=%s [%s]\n",
                        tc.label, err.bad, err.max_rel, amax_err, q_ok ? "OK" : "FAIL", mark(ok));

            // Extra check on aligned case: row_amax==nullptr, null-pointer guard,
            // and 2 back-to-back calls reusing row_amax with ZERO intermediate hipMemset!
            if (tc.M == 16 && tc.N == 512 && tc.K == 512) {
                bool null_guard_ok =
                    (gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
                         nullptr, dSg, dOg, dWu, dSu, dOu, dxq, dxsc, dxsum, d_sw, nullptr,
                         tc.M, tc.N, tc.K, GS) == hipErrorInvalidValue) &&
                    (gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
                         dWg, dSg, dOg, dWu, dSu, dOu, dxq, dxsc, dxsum, nullptr, nullptr,
                         tc.M, tc.N, tc.K, GS) == hipErrorInvalidValue);

                // row_amax == nullptr path matches ref_f64 exactly
                HIP_CHECK(hipMemset(d_sw, 0, tc.M * tc.N * 2));
                HIP_CHECK(gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
                    dWg, dSg, dOg, dWu, dSu, dOu, dxq, dxsc, dxsum, d_sw, nullptr,
                    tc.M, tc.N, tc.K, GS, nullptr, tc.wg_s, tc.wu_s));
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<__hip_bfloat16> sw_na(tc.M * tc.N);
                std::vector<float> sw_na_f(tc.M * tc.N);
                HIP_CHECK(hipMemcpy(sw_na.data(), d_sw, tc.M * tc.N * 2, hipMemcpyDeviceToHost));
                for (size_t i = 0; i < sw_na.size(); ++i) sw_na_f[i] = __bfloat162float(sw_na[i]);
                auto err_na = compare_f32(sw_na_f.data(), ref_f64.data(), tc.M * tc.N, 2e-2, 2e-3);

                // 2 back-to-back calls without hipMemset(d_amax): call 2 uses smaller x_scale
                // so any stale amax left over from call 1 would immediately fail!
                HIP_CHECK(hipMalloc(&dxq2, tc.M * tc.N));
                HIP_CHECK(hipMalloc(&dxsc2, tc.M * 2));
                HIP_CHECK(hipMalloc(&dxsum2, tc.M * out_grp * 4));
                HIP_CHECK(hipMemset(d_amax, 0, tc.M * 4));

                // Call 1 (full scale) -> quant resets d_amax to 0.0f
                HIP_CHECK(gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
                    dWg, dSg, dOg, dWu, dSu, dOu, dxq, dxsc, dxsum, d_sw, d_amax,
                    tc.M, tc.N, tc.K, GS, nullptr, tc.wg_s, tc.wu_s));
                HIP_CHECK(quant_i8_from_bf16_amax(d_sw, d_amax, dxq2, nullptr, nullptr, dxsc2, dxsum2, tc.M, tc.N, GS));
                // Call 2 (quarter x_scale -> strictly smaller output amax, NO hipMemset(d_amax)!)
                std::vector<__half> hxsc_small(tc.M);
                for (int m = 0; m < tc.M; ++m) hxsc_small[m] = __float2half_rn(__half2float(hxsc[m]) * 0.25f);
                __half* dxsc_small;
                HIP_CHECK(hipMalloc(&dxsc_small, tc.M * 2));
                HIP_CHECK(hipMemcpy(dxsc_small, hxsc_small.data(), tc.M * 2, hipMemcpyHostToDevice));
                HIP_CHECK(gemm_fq4_w4a8_m16_gate_up_swiglu_bf16(
                    dWg, dSg, dOg, dWu, dSu, dOu, dxq, dxsc_small, dxsum, d_sw, d_amax,
                    tc.M, tc.N, tc.K, GS, nullptr, tc.wg_s, tc.wu_s));
                HIP_CHECK(quant_i8_from_bf16_amax(d_sw, d_amax, dxq2, nullptr, nullptr, dxsc2, dxsum2, tc.M, tc.N, GS));
                HIP_CHECK(hipDeviceSynchronize());

                std::vector<__hip_bfloat16> sw2(tc.M * tc.N);
                std::vector<__half> sc2(tc.M);
                std::vector<float> amax2(tc.M);
                HIP_CHECK(hipMemcpy(sw2.data(), d_sw, tc.M * tc.N * 2, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(sc2.data(), dxsc2, tc.M * 2, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(amax2.data(), d_amax, tc.M * 4, hipMemcpyDeviceToHost));
                bool reuse_ok = true;
                for (int m = 0; m < tc.M; ++m) {
                    float true_amax = 0.0f;
                    for (int n = 0; n < tc.N; ++n) {
                        true_amax = std::max(true_amax, std::fabs(__bfloat162float(sw2[m * tc.N + n])));
                    }
                    __half exp_sh = __float2half_rn(std::max(true_amax / 127.0f, kActScaleMin));
                    if (std::memcmp(&sc2[m], &exp_sh, 2) != 0 || amax2[m] != 0.0f) reuse_ok = false;
                }
                std::printf("  %-28s null_guard=%s null_amax=%s b2b_reuse=%s [%s]\n",
                            "M=16 N=512 K=512 guards",
                            null_guard_ok ? "OK" : "FAIL",
                            (err_na.bad == 0) ? "OK" : "FAIL",
                            reuse_ok ? "OK" : "FAIL",
                            mark(null_guard_ok && err_na.bad == 0 && reuse_ok));
                HIP_CHECK(hipFree(dxsc_small));
                HIP_CHECK(hipFree(dxq2)); HIP_CHECK(hipFree(dxsc2)); HIP_CHECK(hipFree(dxsum2));
            }

            HIP_CHECK(hipFree(dWg)); HIP_CHECK(hipFree(dWu));
            HIP_CHECK(hipFree(dSg)); HIP_CHECK(hipFree(dOg));
            HIP_CHECK(hipFree(dSu)); HIP_CHECK(hipFree(dOu));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
            HIP_CHECK(hipFree(d_sw)); HIP_CHECK(hipFree(d_amax));
        }

        // Verify quant_i8_from_bf16_amax gs=32 & gs=64 + x_even/x_odd + zero-memset reuse
        for (int gs : {32, 64, 256}) {
            constexpr int M = 2, K = 512;
            const int ng = K / gs;
            std::vector<__hip_bfloat16> hx(M * K);
            std::vector<float> h_amax(M, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) {
                    float v = (m == 0 ? 0.5f : 0.05f) * std::sin(0.13f * (m * K + k));
                    __hip_bfloat16 b = __float2bfloat16(v);
                    hx[m * K + k] = b;
                    h_amax[m] = std::max(h_amax[m], std::fabs(__bfloat162float(b)));
                }
            }
            __hip_bfloat16* dx; float* da; int8_t *dq, *de, *dodd; __half* dsc; int32_t* dsm;
            HIP_CHECK(hipMalloc(&dx, M * K * 2)); HIP_CHECK(hipMalloc(&da, M * 4));
            HIP_CHECK(hipMalloc(&dq, M * K)); HIP_CHECK(hipMalloc(&de, M * K / 2)); HIP_CHECK(hipMalloc(&dodd, M * K / 2));
            HIP_CHECK(hipMalloc(&dsc, M * 2)); HIP_CHECK(hipMalloc(&dsm, M * ng * 4));
            HIP_CHECK(hipMemcpy(dx, hx.data(), M * K * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(da, h_amax.data(), M * 4, hipMemcpyHostToDevice));
            HIP_CHECK(quant_i8_from_bf16_amax(dx, da, dq, de, dodd, dsc, dsm, M, K, gs));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int8_t> gq(M * K), ge(M * K / 2), go(M * K / 2);
            std::vector<float> ga(M);
            std::vector<int32_t> gsm(M * ng);
            std::vector<__half> gsc(M);
            HIP_CHECK(hipMemcpy(gq.data(), dq, M * K, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(ge.data(), de, M * K / 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(go.data(), dodd, M * K / 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(ga.data(), da, M * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(gsm.data(), dsm, M * ng * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(gsc.data(), dsc, M * 2, hipMemcpyDeviceToHost));
            bool ok = true;
            for (int m = 0; m < M; ++m) {
                if (ga[m] != 0.0f) ok = false;
                float sf = __half2float(gsc[m]);
                for (int g = 0; g < ng; ++g) {
                    int32_t s = 0;
                    for (int k = g * gs; k < (g + 1) * gs; ++k) {
                        int8_t eq = static_cast<int8_t>(static_cast<int>(
                            std::min(std::max(std::rint(__bfloat162float(hx[m * K + k]) / sf), -127.0f), 127.0f)));
                        if (gq[m * K + k] != eq) ok = false;
                        if ((k & 1) == 0 && ge[m * (K / 2) + (k / 2)] != eq) ok = false;
                        if ((k & 1) == 1 && go[m * (K / 2) + (k / 2)] != eq) ok = false;
                        s += eq;
                    }
                    if (gsm[m * ng + g] != s) ok = false;
                }
            }
            std::printf("  quant_i8_from_bf16_amax gs=%-3d eo+reset [%s]\n", gs, mark(ok));
            HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(da));
            HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(de)); HIP_CHECK(hipFree(dodd));
            HIP_CHECK(hipFree(dsc)); HIP_CHECK(hipFree(dsm));
        }
    }

    // =========================================================================
    // [6] Cold-L3 Performance Benchmarks
    // =========================================================================
    std::printf("\n--- [6] Cold-L3 Performance Benchmarks ---\n");
    fabric_burn_in();

    // K1 & K2 microbenchmarks
    {
        std::printf("\n  [K1/K2 Fused Norm/SwiGLU + INT8 Quant]\n");
        for (int M : {1, 16, 512}) {
            int K = 6656;
            __hip_bfloat16 *dx, *dw; int8_t *dxq, *dxe, *dxo; __half* dxsc; int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dx, static_cast<size_t>(M) * K * 2));
            HIP_CHECK(hipMalloc(&dw, K * 2));
            HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(M) * K));
            HIP_CHECK(hipMalloc(&dxe, static_cast<size_t>(M) * K / 2));
            HIP_CHECK(hipMalloc(&dxo, static_cast<size_t>(M) * K / 2));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, static_cast<size_t>(M) * (K / 256) * 4));
            HIP_CHECK(hipMemset(dx, 0x3C, static_cast<size_t>(M) * K * 2));
            HIP_CHECK(hipMemset(dw, 0x3C, K * 2));
            auto st = benchmark_kernel([&](int) {
                HIP_CHECK(rmsnorm_quant_i8_bf16(dx, dw, dxq, (M == 1 ? dxe : nullptr),
                                                (M == 1 ? dxo : nullptr), dxsc, dxsum, M, K, 256, 1e-5f));
            }, 10, 50);
            double bytes = static_cast<double>(M) * K * 3.0 + K * 2.0;
            std::printf("    K1 rmsnorm M=%3d K=%5d: bat=%6.4f ms | med=%6.4f ms | min=%6.4f ms (%6.1f GB/s)\n",
                        M, K, st.batched_ms, st.median_ms, st.min_ms, bytes / 1e9 / (st.batched_ms / 1e3));
            HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxe)); HIP_CHECK(hipFree(dxo));
            HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        }
        for (int M : {1, 16, 512}) {
            int K = 19968;
            __hip_bfloat16 *dg, *du; int8_t *dxq, *dxe, *dxo; __half* dxsc; int32_t* dxsum;
            HIP_CHECK(hipMalloc(&dg, static_cast<size_t>(M) * K * 2));
            HIP_CHECK(hipMalloc(&du, static_cast<size_t>(M) * K * 2));
            HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(M) * K));
            HIP_CHECK(hipMalloc(&dxe, static_cast<size_t>(M) * K / 2));
            HIP_CHECK(hipMalloc(&dxo, static_cast<size_t>(M) * K / 2));
            HIP_CHECK(hipMalloc(&dxsc, M * 2));
            HIP_CHECK(hipMalloc(&dxsum, static_cast<size_t>(M) * (K / 256) * 4));
            HIP_CHECK(hipMemset(dg, 0x3C, static_cast<size_t>(M) * K * 2));
            HIP_CHECK(hipMemset(du, 0x3C, static_cast<size_t>(M) * K * 2));
            auto st = benchmark_kernel([&](int) {
                HIP_CHECK(swiglu_quant_i8_bf16(dg, du, dxq, (M == 1 ? dxe : nullptr),
                                               (M == 1 ? dxo : nullptr), dxsc, dxsum, M, K, 256));
            }, 10, 50);
            double bytes = static_cast<double>(M) * K * 5.0;
            std::printf("    K2 swiglu  M=%3d K=%5d: bat=%6.4f ms | med=%6.4f ms | min=%6.4f ms (%6.1f GB/s)\n",
                        M, K, st.batched_ms, st.median_ms, st.min_ms, bytes / 1e9 / (st.batched_ms / 1e3));
            HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(du));
            HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxe)); HIP_CHECK(hipFree(dxo));
            HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        }
    }

    // K3 (M=1) & K4 (M=16) cold-L3 ring benchmarks (real 4.125 bpw bytes!)
    // Exact Glimmer 1.5 dimensions (note o_proj = 6656 x 4096 = 32 Q heads x 128!).
    // stride_bytes == 0 means tight K/2; o_proj_pad uses 2176 B (+128 B) to defeat 2 KiB channel alias.
    struct Shape { const char* name; int N; int K; int stride_bytes; };
    const Shape shapes[] = {
        {"mlp_up   ",  19968,  6656,    0},
        {"down_proj",   6656, 19968,    0},
        {"qkv_gate ",   8704,  6656,    0},  // stacked q(4096)+k(256)+v(256)+gate(4096)
        {"o_proj   ",   6656,  4096,    0},
        {"o_proj_pd",   6656,  4096, 2176},
        {"q/gate   ",   4096,  6656,    0},
        {"k/v_proj ",    256,  6656,    0},
        {"lm_head  ", 202048,  6656,    0},
    };
    auto cold_ring_slots = [](size_t slot_bytes) -> int {
        constexpr size_t MIN_COLD_BYTES = 560ULL * 1024 * 1024;
        if (slot_bytes >= MIN_COLD_BYTES) return 1;
        return std::clamp(static_cast<int>((MIN_COLD_BYTES + slot_bytes - 1) / slot_bytes), 1, 512);
    };
    std::printf("\n  [K3 M=1 Decode GEMV (fractional_q4 gs=256, real 4.125 bpw, cold-L3 ring)]\n");
    for (const auto& sh : shapes) {
        constexpr int GS = 256;
        const size_t row_stride = sh.stride_bytes ? static_cast<size_t>(sh.stride_bytes) : static_cast<size_t>(sh.K / 2);
        const size_t w_bytes = static_cast<size_t>(sh.N) * row_stride;
        const size_t w_payload = static_cast<size_t>(sh.N) * (sh.K / 2);
        const size_t m_bytes = static_cast<size_t>(sh.N) * (sh.K / GS) * 2;
        const size_t slot_bytes = w_bytes + m_bytes * 2;
        const size_t payload_bytes = w_payload + m_bytes * 2;
        const int num_slots = cold_ring_slots(slot_bytes);
        std::vector<uint8_t*> dW(num_slots);
        std::vector<__half*> dS(num_slots), dO(num_slots);
        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipMalloc(&dW[s], w_bytes));
            HIP_CHECK(hipMalloc(&dS[s], m_bytes));
            HIP_CHECK(hipMalloc(&dO[s], m_bytes));
            HIP_CHECK(hipMemset(dW[s], 0x35 + (s & 0x3F), w_bytes));
            HIP_CHECK(hipMemset(dS[s], 0x2C, m_bytes));
            HIP_CHECK(hipMemset(dO[s], 0x10, m_bytes));
        }
        int8_t *dxe, *dxo; __half* dxsc; int32_t* dxsum; __hip_bfloat16* dy;
        HIP_CHECK(hipMalloc(&dxe, sh.K / 2));
        HIP_CHECK(hipMalloc(&dxo, sh.K / 2));
        HIP_CHECK(hipMalloc(&dxsc, 2));
        HIP_CHECK(hipMalloc(&dxsum, (sh.K / GS) * 4));
        HIP_CHECK(hipMalloc(&dy, static_cast<size_t>(sh.N) * 2));
        HIP_CHECK(hipMemset(dxe, 0x05, sh.K / 2));
        HIP_CHECK(hipMemset(dxo, 0x03, sh.K / 2));
        HIP_CHECK(hipMemset(dxsc, 0x2C, 2));
        HIP_CHECK(hipMemset(dxsum, 0x01, (sh.K / GS) * 4));

        int warmup = std::min(num_slots, 32);
        int iters = (sh.N >= 100000) ? 15 : 40;
        auto st = benchmark_kernel([&](int i) {
            int s = i % num_slots;
            HIP_CHECK(gemv_fq4_w4a8_bf16(dW[s], dS[s], dO[s], dxe, dxo, dxsc, dxsum, dy,
                                         sh.N, sh.K, GS, nullptr, sh.stride_bytes));
        }, warmup, iters);

        double total_bytes = static_cast<double>(payload_bytes) + sh.K + static_cast<double>(sh.N) * 2.0;
        double bat_gbs = total_bytes / 1e9 / (st.batched_ms / 1e3);
        double med_gbs = total_bytes / 1e9 / (st.median_ms / 1e3);
        double min_gbs = total_bytes / 1e9 / (st.min_ms / 1e3);
        std::printf("    %s %6dx%5d (s=%4zu, ring=%3d): %6.2f MB | bat=%6.3f ms (%6.2f GB/s, %5.1f%%) | med=%6.3f (%6.2f) min=%6.3f (%6.2f)",
                    sh.name, sh.N, sh.K, row_stride, num_slots, total_bytes / 1e6,
                    st.batched_ms, bat_gbs, 100.0 * bat_gbs / kRooflineReadGBs,
                    st.median_ms, med_gbs, st.min_ms, min_gbs);
        if (sh.N == 19968 && sh.K == 6656) {
            std::printf(" | %.2fx vs rocBLAS i8_r (%.3f ms)", kRocblasM1Ms / st.batched_ms, kRocblasM1Ms);
        }
        std::printf("\n");

        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipFree(dW[s])); HIP_CHECK(hipFree(dS[s])); HIP_CHECK(hipFree(dO[s]));
        }
        HIP_CHECK(hipFree(dxe)); HIP_CHECK(hipFree(dxo)); HIP_CHECK(hipFree(dxsc));
        HIP_CHECK(hipFree(dxsum)); HIP_CHECK(hipFree(dy));
    }

    std::printf("\n  [K4 M=16 DFlash-2 Verify WMMA GEMM (fractional_q4 gs=256, real 4.125 bpw, cold-L3 ring)]\n");
    for (const auto& sh : shapes) {
        constexpr int M = 16;
        constexpr int GS = 256;
        const size_t row_stride = sh.stride_bytes ? static_cast<size_t>(sh.stride_bytes) : static_cast<size_t>(sh.K / 2);
        const size_t w_bytes = static_cast<size_t>(sh.N) * row_stride;
        const size_t w_payload = static_cast<size_t>(sh.N) * (sh.K / 2);
        const size_t m_bytes = static_cast<size_t>(sh.N) * (sh.K / GS) * 2;
        const size_t slot_bytes = w_bytes + m_bytes * 2;
        const size_t payload_bytes = w_payload + m_bytes * 2;
        const int num_slots = cold_ring_slots(slot_bytes);
        std::vector<uint8_t*> dW(num_slots);
        std::vector<__half*> dS(num_slots), dO(num_slots);
        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipMalloc(&dW[s], w_bytes));
            HIP_CHECK(hipMalloc(&dS[s], m_bytes));
            HIP_CHECK(hipMalloc(&dO[s], m_bytes));
            HIP_CHECK(hipMemset(dW[s], 0x35 + (s & 0x3F), w_bytes));
            HIP_CHECK(hipMemset(dS[s], 0x2C, m_bytes));
            HIP_CHECK(hipMemset(dO[s], 0x10, m_bytes));
        }
        int8_t* dxq; __half* dxsc; int32_t* dxsum; __hip_bfloat16* dy;
        HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(M) * sh.K));
        HIP_CHECK(hipMalloc(&dxsc, M * 2));
        HIP_CHECK(hipMalloc(&dxsum, static_cast<size_t>(M) * (sh.K / GS) * 4));
        HIP_CHECK(hipMalloc(&dy, static_cast<size_t>(M) * sh.N * 2));
        HIP_CHECK(hipMemset(dxq, 0x05, static_cast<size_t>(M) * sh.K));
        HIP_CHECK(hipMemset(dxsc, 0x2C, M * 2));
        HIP_CHECK(hipMemset(dxsum, 0x01, static_cast<size_t>(M) * (sh.K / GS) * 4));

        int warmup = std::min(num_slots, 32);
        int iters = (sh.N >= 100000) ? 15 : 40;
        auto st = benchmark_kernel([&](int i) {
            int s = i % num_slots;
            HIP_CHECK(gemm_fq4_w4a8_m16_bf16(dW[s], dS[s], dO[s], dxq, dxsc, dxsum, dy,
                                             M, sh.N, sh.K, GS, nullptr, sh.stride_bytes));
        }, warmup, iters);

        double total_bytes = static_cast<double>(payload_bytes) + static_cast<double>(M) * sh.K +
                             static_cast<double>(M) * sh.N * 2.0;
        double ops = 2.0 * M * sh.N * sh.K;
        double bat_gbs = total_bytes / 1e9 / (st.batched_ms / 1e3);
        double med_gbs = total_bytes / 1e9 / (st.median_ms / 1e3);
        double min_gbs = total_bytes / 1e9 / (st.min_ms / 1e3);
        double bat_tops = ops / 1e12 / (st.batched_ms / 1e3);
        std::printf("    %s %6dx%5d (s=%4zu, ring=%3d): %6.2f MB | bat=%6.3f ms (%6.2f GB/s, %5.1f%%, %4.2f TOPS) | med=%6.3f (%6.2f) min=%6.3f (%6.2f)",
                    sh.name, sh.N, sh.K, row_stride, num_slots, total_bytes / 1e6,
                    st.batched_ms, bat_gbs, 100.0 * bat_gbs / kRooflineReadGBs, bat_tops,
                    st.median_ms, med_gbs, st.min_ms, min_gbs);
        if (sh.N == 19968 && sh.K == 6656) {
            std::printf(" | %.2fx vs rocBLAS i8_r (%.3f ms)", kRocblasM16Ms / st.batched_ms, kRocblasM16Ms);
        }
        std::printf("\n");

        // Split-K sweep on wave-tail shapes (down_proj, qkv_gate, o_proj, o_proj_pd, k/v_proj).
        if ((sh.N == 6656 && sh.K == 19968) || (sh.N == 8704 && sh.K == 6656) ||
            (sh.N == 6656 && sh.K == 4096)  || (sh.N == 256 && sh.K == 6656)) {
            struct SKCfg { int bn; int sk; };
            std::vector<SKCfg> cfgs;
            if (sh.N == 6656 && sh.K == 19968) cfgs = {{32, 2}, {64, 2}, {64, 3}, {64, 4}};
            else if (sh.N == 8704)             cfgs = {{64, 2}, {32, 2}};
            else if (sh.N == 6656)             cfgs = {{32, 1}, {64, 2}, {32, 2}};
            else                               cfgs = {{32, 4}, {32, 8}};
            size_t max_ws = gemm_fq4_w4a8_m16_splitk_workspace_bytes(M, sh.N, 8);
            float* d_ws;
            HIP_CHECK(hipMalloc(&d_ws, max_ws));
            HIP_CHECK(hipMemset(d_ws, 0, max_ws));
            for (auto c : cfgs) {
                size_t ws_b = gemm_fq4_w4a8_m16_splitk_workspace_bytes(M, sh.N, c.sk);
                auto skst = benchmark_kernel([&](int i) {
                    int s = i % num_slots;
                    HIP_CHECK(gemm_fq4_w4a8_m16_splitk_bf16(
                        dW[s], dS[s], dO[s], dxq, dxsc, dxsum, dy,
                        M, sh.N, sh.K, GS, c.sk, c.bn, d_ws, ws_b, nullptr, sh.stride_bytes));
                }, warmup, iters);
                double sk_gbs = total_bytes / 1e9 / (skst.batched_ms / 1e3);
                double sk_med_gbs = total_bytes / 1e9 / (skst.median_ms / 1e3);
                double sk_min_gbs = total_bytes / 1e9 / (skst.min_ms / 1e3);
                std::printf("      -> Split-K (bn=%2d, sk=%d, grid=%3d): bat=%6.3f ms (%6.2f GB/s, %5.1f%%) | med=%6.3f (%6.2f) min=%6.3f (%6.2f)\n",
                            c.bn, c.sk, ((sh.N + c.bn - 1) / c.bn) * c.sk,
                            skst.batched_ms, sk_gbs, 100.0 * sk_gbs / kRooflineReadGBs,
                            skst.median_ms, sk_med_gbs, skst.min_ms, sk_min_gbs);
            }
            HIP_CHECK(hipFree(d_ws));
        }

        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipFree(dW[s])); HIP_CHECK(hipFree(dS[s])); HIP_CHECK(hipFree(dO[s]));
        }
        HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        HIP_CHECK(hipFree(dy));
    }

    // K5 tile sweeps (M=512 and M=64) + cold-L3 full Glimmer shape suite
    for (int M_SWEEP : {512, 64}) {
        std::printf("\n  [K5 M=%3d Prefill Tile Sweep (N=19968, K=6656, fractional_q4 gs=256)]\n", M_SWEEP);
        constexpr int N = 19968, K = 6656, GS = 256;
        const size_t w_bytes = static_cast<size_t>(N) * (K / 2);
        const size_t m_bytes = static_cast<size_t>(N) * (K / GS) * 2;
        const size_t slot_bytes = w_bytes + m_bytes * 2;
        const int num_slots = (M_SWEEP == 64) ? cold_ring_slots(slot_bytes) : 1;
        std::vector<uint8_t*> dW(num_slots);
        std::vector<__half*> dS(num_slots), dO(num_slots);
        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipMalloc(&dW[s], w_bytes));
            HIP_CHECK(hipMalloc(&dS[s], m_bytes));
            HIP_CHECK(hipMalloc(&dO[s], m_bytes));
            HIP_CHECK(hipMemset(dW[s], 0x35 + (s & 0x3F), w_bytes));
            HIP_CHECK(hipMemset(dS[s], 0x2C, m_bytes));
            HIP_CHECK(hipMemset(dO[s], 0x10, m_bytes));
        }
        int8_t* dxq; __half* dxsc; int32_t* dxsum; __hip_bfloat16* dy;
        HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(M_SWEEP) * K));
        HIP_CHECK(hipMalloc(&dxsc, M_SWEEP * 2));
        HIP_CHECK(hipMalloc(&dxsum, static_cast<size_t>(M_SWEEP) * (K / GS) * 4));
        HIP_CHECK(hipMalloc(&dy, static_cast<size_t>(M_SWEEP) * N * 2));
        HIP_CHECK(hipMemset(dxq, 0x05, static_cast<size_t>(M_SWEEP) * K));
        HIP_CHECK(hipMemset(dxsc, 0x2C, M_SWEEP * 2));
        HIP_CHECK(hipMemset(dxsum, 0x01, static_cast<size_t>(M_SWEEP) * (K / GS) * 4));

        double ops = 2.0 * M_SWEEP * N * K;
        for (auto& [cfg, name] : k5_cfgs) {
            auto st = benchmark_kernel([&](int i) {
                int s = i % num_slots;
                HIP_CHECK(gemm_fq4_w4a8_prefill_bf16_cfg(dW[s], dS[s], dO[s], dxq, dxsc, dxsum, dy, M_SWEEP, N, K, GS, cfg));
            }, std::max(5, num_slots), 20);
            double bat_tops = ops / 1e12 / (st.batched_ms / 1e3);
            double med_tops = ops / 1e12 / (st.median_ms / 1e3);
            double min_tops = ops / 1e12 / (st.min_ms / 1e3);
            if (M_SWEEP == 512) {
                std::printf("    %-26s bat=%6.3f ms (%5.2f TOPS, %5.1f%% pk, %4.2fx M1A, %4.2fx rocBLAS) | med=%6.3f (%5.2f) min=%6.3f (%5.2f)\n",
                            name, st.batched_ms, bat_tops,
                            100.0 * bat_tops / kRooflineWmmaPeakTOPS,
                            bat_tops / kM1AM512TOPS,
                            kRocblasM512Ms / st.batched_ms,
                            st.median_ms, med_tops, st.min_ms, min_tops);
            } else {
                std::printf("    %-26s (ring=%d) bat=%6.3f ms (%5.2f TOPS, %5.1f%% pk) | med=%6.3f (%5.2f) min=%6.3f (%5.2f)\n",
                            name, num_slots, st.batched_ms, bat_tops,
                            100.0 * bat_tops / kRooflineWmmaPeakTOPS,
                            st.median_ms, med_tops, st.min_ms, min_tops);
            }
        }
        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipFree(dW[s])); HIP_CHECK(hipFree(dS[s])); HIP_CHECK(hipFree(dO[s]));
        }
        HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        HIP_CHECK(hipFree(dy));
    }

    std::printf("\n  [K5 M=512 Auto Glimmer Shape Suite (exact dims, cold-L3 ring)]\n");
    const Shape prefill_shapes[] = {
        {"mlp_up   ", 19968,  6656,    0},
        {"down_proj",  6656, 19968,    0},
        {"qkv_gate ",  8704,  6656,    0},
        {"o_proj   ",  6656,  4096,    0},
        {"o_proj_pd",  6656,  4096, 2176},
        {"q/gate   ",  4096,  6656,    0},
    };
    for (const auto& sh : prefill_shapes) {
        constexpr int M = 512, GS = 256;
        const size_t row_stride = sh.stride_bytes ? static_cast<size_t>(sh.stride_bytes) : static_cast<size_t>(sh.K / 2);
        const size_t w_bytes = static_cast<size_t>(sh.N) * row_stride;
        const size_t m_bytes = static_cast<size_t>(sh.N) * (sh.K / GS) * 2;
        const size_t slot_bytes = w_bytes + m_bytes * 2;
        const int num_slots = cold_ring_slots(slot_bytes);
        std::vector<uint8_t*> dW(num_slots);
        std::vector<__half*> dS(num_slots), dO(num_slots);
        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipMalloc(&dW[s], w_bytes));
            HIP_CHECK(hipMalloc(&dS[s], m_bytes));
            HIP_CHECK(hipMalloc(&dO[s], m_bytes));
            HIP_CHECK(hipMemset(dW[s], 0x35 + (s & 0x3F), w_bytes));
            HIP_CHECK(hipMemset(dS[s], 0x2C, m_bytes));
            HIP_CHECK(hipMemset(dO[s], 0x10, m_bytes));
        }
        int8_t* dxq; __half* dxsc; int32_t* dxsum; __hip_bfloat16* dy;
        HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(M) * sh.K));
        HIP_CHECK(hipMalloc(&dxsc, M * 2));
        HIP_CHECK(hipMalloc(&dxsum, static_cast<size_t>(M) * (sh.K / GS) * 4));
        HIP_CHECK(hipMalloc(&dy, static_cast<size_t>(M) * sh.N * 2));
        HIP_CHECK(hipMemset(dxq, 0x05, static_cast<size_t>(M) * sh.K));
        HIP_CHECK(hipMemset(dxsc, 0x2C, M * 2));
        HIP_CHECK(hipMemset(dxsum, 0x01, static_cast<size_t>(M) * (sh.K / GS) * 4));

        double ops = 2.0 * M * sh.N * sh.K;
        auto st = benchmark_kernel([&](int i) {
            int s = i % num_slots;
            HIP_CHECK(gemm_fq4_w4a8_prefill_bf16(dW[s], dS[s], dO[s], dxq, dxsc, dxsum, dy,
                                                 M, sh.N, sh.K, GS, nullptr, sh.stride_bytes));
        }, std::min(num_slots, 16), 20);
        double bat_tops = ops / 1e12 / (st.batched_ms / 1e3);
        double med_tops = ops / 1e12 / (st.median_ms / 1e3);
        double min_tops = ops / 1e12 / (st.min_ms / 1e3);
        std::printf("    %s M=512 N=%5d K=%5d (s=%4zu, ring=%2d): bat=%6.3f ms (%5.2f TOPS, %5.1f%% pk) | med=%6.3f (%5.2f) min=%6.3f (%5.2f)\n",
                    sh.name, sh.N, sh.K, row_stride, num_slots, st.batched_ms, bat_tops,
                    100.0 * bat_tops / kRooflineWmmaPeakTOPS,
                    st.median_ms, med_tops, st.min_ms, min_tops);
        for (int s = 0; s < num_slots; ++s) {
            HIP_CHECK(hipFree(dW[s])); HIP_CHECK(hipFree(dS[s])); HIP_CHECK(hipFree(dO[s]));
        }
        HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxsc)); HIP_CHECK(hipFree(dxsum));
        HIP_CHECK(hipFree(dy));
    }
    print_gpu_clocks("post-bench");

    std::printf("\nALL CHECKS: %s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
