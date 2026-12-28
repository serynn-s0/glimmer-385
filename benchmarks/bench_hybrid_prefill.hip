#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "glimmer385/g385_format.hpp"
#include "glimmer385/gpu_kernels.hpp"
#include "glimmer385/hybrid_prefill.hpp"
#include "glimmer385/npu_gemm.hpp"

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = (mant & (round_bit - 1)) != 0;
        uint32_t m = mant >> shift;
        if ((mant & round_bit) && (sticky || (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = (mant & 0x00000FFFu) != 0;
    uint32_t m = mant >> 13;
    if ((mant & round_bit) && (sticky || (m & 1u))) {
        ++m;
        if (m == 0x0400u) {
            m = 0;
            if (++exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

double compute_cosine(double dot, double norm_ref, double norm_got) {
    if (!std::isfinite(dot) || !std::isfinite(norm_ref) || !std::isfinite(norm_got)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (norm_ref == 0.0 && norm_got == 0.0) return 1.0;
    if (norm_ref == 0.0 || norm_got == 0.0) return 0.0;
    return dot / std::sqrt(norm_ref * norm_got);
}

// Monotonic sign-magnitude BF16 ULP distance (treats +0.0 and -0.0 as distance 0).
uint32_t bf16_ulp_dist(uint16_t a, uint16_t b) {
    auto to_ord = [](uint16_t x) -> int32_t {
        if ((x & 0x7FFFu) == 0u) return 0x8000;
        return (x & 0x8000u) ? (0x8000 - static_cast<int32_t>(x & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(x));
    };
    const int32_t d = to_ord(a) - to_ord(b);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

struct WeightSlot {
    glimmer385::npu::NpuBuffer wp;
    glimmer385::npu::NpuBuffer ws;
    glimmer385::npu::NpuBuffer wo;
};

struct ShapeSpec {
    const char* label;
    const char* npu_dir_m256;
    const char* npu_dir_m128;
    uint32_t n;
    uint32_t k;
    uint32_t packed_stride;
    bool poison_pad;
};

// GPU kernel to write & read sentinel pattern into y_bf16[0:elems], warming gfx1151 L2!
__global__ void warm_l2_write_read_kernel(uint16_t* __restrict y,
                                          std::size_t elems,
                                          uint16_t sentinel,
                                          uint32_t* __restrict bad_count) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < elems; i += stride) {
        y[i] = sentinel;
    }
    __threadfence_block();
    uint32_t local_bad = 0;
    for (std::size_t i = tid; i < elems; i += stride) {
        if (y[i] != sentinel) ++local_bad;
    }
    if (local_bad) atomicAdd(bad_count, local_bad);
}

// GPU kernel launched immediately on the exact same gpu_stream after NPU completion
// (zero hipMemcpy / zero hipDeviceSynchronize between NPU completion and GPU verify!).
__global__ void verify_y_gpu_kernel(const uint16_t* __restrict got,
                                    const uint16_t* __restrict ref,
                                    std::size_t elems,
                                    uint16_t sentinel,
                                    uint32_t* __restrict mismatch_count,
                                    uint32_t* __restrict sentinel_count,
                                    uint32_t* __restrict first_info) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < elems; i += stride) {
        const uint16_t g = got[i];
        const uint16_t r = ref[i];
        if (g == sentinel && r != sentinel) {
            atomicAdd(sentinel_count, 1u);
        }
        auto to_ord = [](uint16_t x) -> int32_t {
            if ((x & 0x7FFFu) == 0u) return 0x8000;
            return (x & 0x8000u) ? (0x8000 - static_cast<int32_t>(x & 0x7FFFu))
                                 : (0x8000 + static_cast<int32_t>(x));
        };
        auto bf16_f32 = [](uint16_t x) -> float {
            const uint32_t u = static_cast<uint32_t>(x) << 16;
            float f;
            memcpy(&f, &u, sizeof(f));
            return f;
        };
        const int32_t d = to_ord(g) - to_ord(r);
        const uint32_t ulp = static_cast<uint32_t>(d < 0 ? -d : d);
        const float gf = bf16_f32(g);
        const float rf = bf16_f32(r);
        const bool non_finite = !isfinite(gf) || !isfinite(rf);
        const float adiff = fabsf(gf - rf);
        const float rdiff = adiff / fmaxf(1e-6f, fabsf(rf));
        if (non_finite || (g == sentinel && r != sentinel) || (ulp > 2u && adiff > 1e-2f && rdiff > 0.015f)) {
            const uint32_t prev = atomicAdd(mismatch_count, 1u);
            if (prev == 0u) {
                first_info[0] = static_cast<uint32_t>(i);
                first_info[1] = static_cast<uint32_t>(g);
                first_info[2] = static_cast<uint32_t>(r);
            }
        }
    }
}

bool run_warm_l2_coherency_test(glimmer385::npu::NpuHsaContext& ctx,
                                glimmer385::hybrid::HybridPrefillExecutor& exec,
                                hipStream_t gpu_stream,
                                const std::string& npu_root) {
    constexpr uint32_t N = 6656, K = 4096, pstride = 2176, gsz = 256, ng = K / gsz;
    constexpr uint32_t max_m = 512;
    constexpr uint16_t kSentinel = 0x55AAu;
    const std::string k256 = npu_root + "/fq4_xstat_o_proj_m256";
    if (!std::filesystem::exists(k256 + "/main.pdi")) {
        std::printf("[warm-L2 coherency] MISSING %s\n", k256.c_str());
        return false;
    }
    auto npu_o = glimmer385::npu::NpuFq4Gemm::load(ctx, k256);

    // Read-only weights in cpu_coarse (alloc_shared_buffer).
    auto buf_wp = ctx.alloc_shared_buffer(static_cast<std::size_t>(N) * pstride);
    auto buf_ws = ctx.alloc_shared_buffer(static_cast<std::size_t>(N) * ng * sizeof(uint16_t));
    auto buf_wo = ctx.alloc_shared_buffer(static_cast<std::size_t>(N) * ng * sizeof(uint16_t));
    // Activations in cpu_fine (alloc_shared_coherent_buffer).
    auto buf_xq = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * K);
    auto buf_xs = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * ng * sizeof(int32_t));
    auto buf_xc = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * sizeof(uint16_t));

    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> x_dist(-127, 127);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.03f);
    std::uniform_real_distribution<float> off_dist(-8.0f, 8.0f);

    auto* wp = buf_wp.as<uint8_t>();
    auto* ws = buf_ws.as<uint16_t>();
    auto* wo = buf_wo.as<uint16_t>();
    for (uint32_t n = 0; n < N; ++n) {
        uint8_t* row = wp + static_cast<std::size_t>(n) * pstride;
        for (uint32_t b = 0; b < K / 2; ++b) row[b] = static_cast<uint8_t>(byte_dist(rng));
        for (uint32_t b = K / 2; b < pstride; ++b) row[b] = 0xFFu;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(N) * ng; ++i) {
        ws[i] = f32_to_fp16(sc_dist(rng));
        wo[i] = f32_to_fp16(off_dist(rng));
    }
    auto* x_q = buf_xq.as<int8_t>();
    auto* x_sum = buf_xs.as<int32_t>();
    auto* x_scale = buf_xc.as<uint16_t>();
    for (uint32_t m = 0; m < max_m; ++m) {
        for (uint32_t k = 0; k < K; ++k) x_q[static_cast<std::size_t>(m) * K + k] = static_cast<int8_t>(x_dist(rng));
        x_scale[m] = f32_to_fp16(sc_dist(rng));
        for (uint32_t g = 0; g < ng; ++g) {
            int32_t s = 0;
            for (uint32_t k = 0; k < gsz; ++k) s += x_q[static_cast<std::size_t>(m) * K + g * gsz + k];
            x_sum[static_cast<std::size_t>(m) * ng + g] = s;
        }
    }

    // Compute exact reference once via GPU-only on a separate buffer.
    auto buf_ref = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * N * sizeof(uint16_t));
    {
        glimmer385::hybrid::HybridFq4Call rcall{
            {wp, ws, wo, N, K, gsz, pstride}, x_q, x_scale, x_sum, buf_ref.as<uint16_t>(), max_m
        };
        exec.run_gpu_only(rcall, gpu_stream);
    }

    // Allocate device counters in coherent pool.
    auto buf_bad = ctx.alloc_shared_coherent_buffer(sizeof(uint32_t));
    auto buf_mm = ctx.alloc_shared_coherent_buffer(sizeof(uint32_t));
    auto buf_sent = ctx.alloc_shared_coherent_buffer(sizeof(uint32_t));
    auto buf_first = ctx.alloc_shared_coherent_buffer(3 * sizeof(uint32_t));

    std::printf("\n=== Warm-L2 Coherency Test (GPU-write/read -> NPU-overwrite -> GPU-verify, same stream) ===\n");
    std::printf("  shape: o_proj (N=%u, K=%u)  sentinel=0x%04x  zero memcpy/deviceSync before verify\n",
                N, K, kSentinel);

    bool fine_all_ok = true;
    struct Mode { const char* name; bool fine; uint32_t M; uint32_t m_npu; };
    const Mode modes[] = {
        {"cpu_coarse", false, 512, 256}, // m_gpu > 0
        {"cpu_coarse", false, 256, 256}, // m_gpu == 0
        {"cpu_fine",   true,  512, 256}, // m_gpu > 0
        {"cpu_fine",   true,  256, 256}, // m_gpu == 0
    };
    for (const auto& md : modes) {
        const std::size_t elems = static_cast<std::size_t>(md.M) * N;
        auto buf_y = md.fine
            ? ctx.alloc_shared_coherent_buffer(elems * sizeof(uint16_t))
            : ctx.alloc_shared_buffer(elems * sizeof(uint16_t));
        *buf_bad.as<uint32_t>() = 0;
        *buf_mm.as<uint32_t>() = 0;
        *buf_sent.as<uint32_t>() = 0;
        buf_first.as<uint32_t>()[0] = 0;
        buf_first.as<uint32_t>()[1] = 0;
        buf_first.as<uint32_t>()[2] = 0;

        // 1) Warm gfx1151 L2 by writing & reading sentinel pattern A into y_bf16[0:M].
        warm_l2_write_read_kernel<<<256, 256, 0, gpu_stream>>>(
            buf_y.as<uint16_t>(), elems, kSentinel, buf_bad.as<uint32_t>());

        // 2) NPU overwrites y_bf16[0:m_npu] (and GPU writes [m_npu:M] if m_gpu > 0) via run_fq4().
        glimmer385::hybrid::HybridFq4Call call{
            {wp, ws, wo, N, K, gsz, pstride}, x_q, x_scale, x_sum, buf_y.as<uint16_t>(), md.M
        };
        exec.run_fq4(npu_o, call, md.m_npu, gpu_stream);

        // 3) Immediately verify on the EXACT SAME gpu_stream (zero hipMemcpy / hipDeviceSynchronize!).
        verify_y_gpu_kernel<<<256, 256, 0, gpu_stream>>>(
            buf_y.as<uint16_t>(), buf_ref.as<uint16_t>(), elems, kSentinel,
            buf_mm.as<uint32_t>(), buf_sent.as<uint32_t>(), buf_first.as<uint32_t>());
        if (hipError_t err = hipStreamSynchronize(gpu_stream); err != hipSuccess) {
            throw std::runtime_error(std::string("warm-L2 verify sync failed: ") + hipGetErrorString(err));
        }

        const uint32_t bad_w = *buf_bad.as<uint32_t>();
        const uint32_t mm = *buf_mm.as<uint32_t>();
        const uint32_t sent = *buf_sent.as<uint32_t>();
        const bool ok = (bad_w == 0 && mm == 0 && sent == 0);
        std::printf("  %-10s  M=%3u m_npu=%3u m_gpu=%3u  warm_bad=%u  mismatches=%u  sentinels=%u  %s",
                    md.name, md.M, md.m_npu, md.M - md.m_npu, bad_w, mm, sent,
                    ok ? "PASS" : "FAIL (stale L2!)");
        if (!ok) {
            const uint32_t* fi = buf_first.as<uint32_t>();
            std::printf("  [first idx=%u got=0x%04x ref=0x%04x]", fi[0], fi[1], fi[2]);
        }
        std::printf("\n");
        if (md.fine && !ok) fine_all_ok = false;
    }
    return fine_all_ok;
}

bool verify_output(const WeightSlot& slot,
                   const ShapeSpec& sp,
                   const int8_t* x_q,
                   const uint16_t* x_scale,
                   const int32_t* x_sum,
                   const uint16_t* y,
                   uint32_t M,
                   uint32_t m_npu,
                   const char* tag) {
    constexpr uint32_t gsz = 256;
    const uint32_t ng = sp.k / gsz;
    const auto* wp = slot.wp.as<uint8_t>();
    const auto* ws = slot.ws.as<uint16_t>();
    const auto* wo = slot.wo.as<uint16_t>();

    // Sample rows across BOTH NPU [0, m_npu) and GPU [m_npu, M) slices!
    std::vector<uint32_t> check_ms;
    check_ms.push_back(0u);
    if (m_npu > 0) {
        check_ms.push_back(1u);
        check_ms.push_back(m_npu - 1);
    }
    if (m_npu < M) {
        check_ms.push_back(m_npu);
        if (m_npu + 1 < M) check_ms.push_back(m_npu + 1);
        check_ms.push_back(M - 1);
    }
    std::sort(check_ms.begin(), check_ms.end());
    check_ms.erase(std::unique(check_ms.begin(), check_ms.end()), check_ms.end());

    const std::vector<uint32_t> check_ns = {
        0u, 3u, 63u, 255u, sp.n / 4, sp.n / 2, (3 * sp.n) / 4, sp.n - 1
    };

    std::size_t checks = 0, mismatches = 0, sentinels = 0;
    uint32_t max_ulp = 0;
    double dot = 0.0, nr = 0.0, ng_norm = 0.0;
    for (uint32_t m : check_ms) {
        const double sx = static_cast<double>(fp16_to_f32(x_scale[m]));
        const int8_t* xr = x_q + static_cast<std::size_t>(m) * sp.k;
        const int32_t* xsr = x_sum + static_cast<std::size_t>(m) * ng;
        for (uint32_t n : check_ns) {
            const uint8_t* wr = wp + static_cast<std::size_t>(n) * sp.packed_stride;
            double acc = 0.0;
            for (uint32_t g = 0; g < ng; ++g) {
                const double sc = static_cast<double>(fp16_to_f32(ws[static_cast<std::size_t>(n) * ng + g]));
                const double off = static_cast<double>(fp16_to_f32(wo[static_cast<std::size_t>(n) * ng + g]));
                int32_t d_i32 = 0;
                const uint32_t k0 = g * gsz;
                for (uint32_t k = 0; k < gsz; ++k) {
                    const uint8_t b = wr[(k0 + k) / 2];
                    const int32_t q = ((k & 1) == 0) ? (b & 0x0F) : (b >> 4);
                    d_i32 += static_cast<int32_t>(xr[k0 + k]) * q;
                }
                acc += (static_cast<double>(d_i32) + off * static_cast<double>(xsr[g])) * sc;
            }
            const double ref_f = acc * sx;
            const uint16_t ref_b = f32_to_bf16_rtne(static_cast<float>(ref_f));
            const uint16_t got_b = y[static_cast<std::size_t>(m) * sp.n + n];
            if (got_b == 0xCCCCu) ++sentinels;
            const double got_f = static_cast<double>(bf16_to_f32(got_b));
            const bool non_finite = !std::isfinite(got_f) || !std::isfinite(ref_f);
            const uint32_t ulp = bf16_ulp_dist(got_b, ref_b);
            max_ulp = std::max(max_ulp, ulp);
            dot += got_f * ref_f;
            nr += ref_f * ref_f;
            ng_norm += got_f * got_f;
            const bool zero_fail = (m == 0 && (got_b & 0x7FFFu) != 0u);
            if (non_finite || ulp > 2u || zero_fail) {
                if (mismatches < 6) {
                    std::printf("    MISMATCH [%s] (m=%u, n=%u): got=0x%04x (%.5f) ref=0x%04x (%.5f) ulp=%u\n",
                                tag, m, n, got_b, got_f, ref_b, ref_f, ulp);
                }
                ++mismatches;
            }
            ++checks;
        }
    }
    const double cos = compute_cosine(dot, nr, ng_norm);
    const bool ok = (mismatches == 0 && sentinels == 0 && std::isfinite(cos) && cos >= 0.999998);
    std::printf("    verify[%s]: checks=%zu mismatches=%zu sentinels=%zu max_ulp=%u cos=%.8f %s\n",
                tag, checks, mismatches, sentinels, max_ulp, cos, ok ? "PASS" : "FAIL");
    return ok;
}

std::string read_sysfs_first(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "?";
    std::string s;
    std::getline(ifs, s);
    return s.empty() ? "?" : s;
}

void print_clocks(const char* label) {
    // Scan /sys/class/drm/card*/device dynamically so card1/card0 both work on gfx1151.
    std::string pwr = "?", temp = "?", sclk = "?";
    std::string drm_dir;
    if (std::filesystem::exists("/sys/class/drm")) {
        for (const auto& e : std::filesystem::directory_iterator("/sys/class/drm")) {
            const auto name = e.path().filename().string();
            if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
            if (std::filesystem::exists(e.path() / "device" / "pp_dpm_sclk")) {
                drm_dir = (e.path() / "device").string();
                break;
            }
        }
    }
    if (!drm_dir.empty()) {
        std::ifstream ifs(drm_dir + "/pp_dpm_sclk");
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.find('*') != std::string::npos) sclk = line;
        }
        if (std::filesystem::exists(drm_dir + "/hwmon")) {
            for (const auto& e : std::filesystem::directory_iterator(drm_dir + "/hwmon")) {
                if (std::filesystem::exists(e.path() / "power1_average"))
                    pwr = read_sysfs_first((e.path() / "power1_average").string());
                if (std::filesystem::exists(e.path() / "temp1_input"))
                    temp = read_sysfs_first((e.path() / "temp1_input").string());
            }
        }
    }
    std::printf("    [clocks %s] sclk='%s' pwr_uW=%s temp_mC=%s\n",
                label, sclk.c_str(), pwr.c_str(), temp.c_str());
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string npu_root = "/home/leo/projects/glimmer-385/build/npu_kernels";
        std::string only;
        double burn_ms = 500.0;
        double window_ms = 1000.0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--root" && i + 1 < argc) npu_root = argv[++i];
            else if (a == "--only" && i + 1 < argc) only = argv[++i];
            else if (a == "--burn-ms" && i + 1 < argc) burn_ms = std::atof(argv[++i]);
            else if (a == "--window-ms" && i + 1 < argc) window_ms = std::atof(argv[++i]);
        }

        glimmer385::npu::NpuHsaContext ctx;
        glimmer385::hybrid::HybridPrefillExecutor exec(ctx);
        hipStream_t gpu_stream = nullptr;
        if (hipStreamCreate(&gpu_stream) != hipSuccess) {
            throw std::runtime_error("hipStreamCreate failed");
        }

        const ShapeSpec shapes[] = {
            {"mlp_up",    "fq4_xstat_mlp_up_m256",    "fq4_xstat_mlp_up_m128",    19968,  6656, 3328, false},
            {"qkv_gate",  "fq4_xstat_qkv_gate_m256",  "fq4_xstat_qkv_gate_m128",   8704,  6656, 3328, false},
            {"o_proj",    "fq4_xstat_o_proj_m256",    "fq4_xstat_o_proj_m128",     6656,  4096, 2176, true},
            {"down_proj", "fq4_xstat_down_proj_m256", "fq4_xstat_down_proj_m128",  6656, 19968, 9984, false},
        };
        const uint32_t ms_list[] = {512, 768, 1024};

        // Dedicated warm-L2 coherency test BEFORE shape sweeps (compares cpu_coarse vs cpu_fine).
        const bool coherency_ok = run_warm_l2_coherency_test(ctx, exec, gpu_stream, npu_root);

        std::printf("\n=== Zero-Copy Hybrid GPU (gfx1151 K5) + NPU (aie2p FQ4) Prefill Benchmark ===\n");
        std::printf("  burn_ms=%.0f  window_ms=%.0f  cold-MALL ring >= 256 MiB  weights=cpu_coarse  y/x=cpu_fine  baseline rocBLAS i8_r=31.88 TOPS\n",
                    burn_ms, window_ms);

        int ran = 0;
        int passed = 0;
        constexpr uint32_t gsz = 256;
        constexpr double kMinRingBytes = 256.0 * 1024.0 * 1024.0;
        constexpr double kRocblasI8Tops = 31.88;

        for (const auto& sp : shapes) {
            if (!only.empty() && only != sp.label) continue;
            const std::string k256 = npu_root + "/" + sp.npu_dir_m256;
            const std::string k128 = npu_root + "/" + sp.npu_dir_m128;
            if (!std::filesystem::exists(k256 + "/main.pdi") ||
                !std::filesystem::exists(k128 + "/main.pdi")) {
                std::printf("MISSING NPU artifact: %s or %s\n", k256.c_str(), k128.c_str());
                return 2;
            }
            glimmer385::npu::NpuFq4Gemm npu_m256 = glimmer385::npu::NpuFq4Gemm::load(ctx, k256);
            glimmer385::npu::NpuFq4Gemm npu_m128 = glimmer385::npu::NpuFq4Gemm::load(ctx, k128);
            ++ran;

            const uint32_t ng = sp.k / gsz;
            const std::size_t wp_bytes = static_cast<std::size_t>(sp.n) * sp.packed_stride;
            const std::size_t wm_bytes = static_cast<std::size_t>(sp.n) * ng * sizeof(uint16_t);
            const std::size_t slot_bytes = wp_bytes + 2 * wm_bytes;
            const std::size_t n_slots = std::max<std::size_t>(
                2, static_cast<std::size_t>(std::ceil(kMinRingBytes / static_cast<double>(slot_bytes))));

            std::printf("\n=== Shape: %s  (N=%u, K=%u, pstride=%u, ring=%zu slots = %.1f MiB) ===\n",
                        sp.label, sp.n, sp.k, sp.packed_stride, n_slots,
                        (static_cast<double>(n_slots) * slot_bytes) / (1024.0 * 1024.0));

            // Allocate cold-MALL weight ring in shared COARSE_GRAINED pool (zero-copy GPU+NPU!).
            std::vector<WeightSlot> ring;
            ring.reserve(n_slots);
            std::mt19937 rng(42);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_real_distribution<float> sc_dist(0.005f, 0.03f);
            std::uniform_real_distribution<float> off_dist(-8.0f, 8.0f);

            for (std::size_t s = 0; s < n_slots; ++s) {
                WeightSlot ws{};
                ws.wp = ctx.alloc_shared_buffer(wp_bytes);
                ws.ws = ctx.alloc_shared_buffer(wm_bytes);
                ws.wo = ctx.alloc_shared_buffer(wm_bytes);
                auto* wp = ws.wp.as<uint8_t>();
                auto* wsc = ws.ws.as<uint16_t>();
                auto* wof = ws.wo.as<uint16_t>();
                if (s == 0) {
                    for (uint32_t n = 0; n < sp.n; ++n) {
                        uint8_t* row = wp + static_cast<std::size_t>(n) * sp.packed_stride;
                        for (uint32_t b = 0; b < sp.k / 2; ++b) row[b] = static_cast<uint8_t>(byte_dist(rng));
                        if (sp.poison_pad) {
                            for (uint32_t b = sp.k / 2; b < sp.packed_stride; ++b) row[b] = 0xFFu;
                        }
                    }
                    for (std::size_t i = 0; i < static_cast<std::size_t>(sp.n) * ng; ++i) {
                        wsc[i] = f32_to_fp16(sc_dist(rng));
                        wof[i] = f32_to_fp16(off_dist(rng));
                    }
                } else {
                    std::memcpy(wp, ring[0].wp.data(), wp_bytes);
                    std::memcpy(wsc, ring[0].ws.data(), wm_bytes);
                    std::memcpy(wof, ring[0].wo.data(), wm_bytes);
                }
                ring.push_back(std::move(ws));
            }

            const uint32_t max_m = 1024;
            // Mutable NPU<->GPU activation/output scratch uses alloc_shared_coherent_buffer() (cpu_fine).
            // Read-only weights above remain on alloc_shared_buffer() (cpu_coarse) for full GPU L2 caching.
            auto buf_xq = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * sp.k);
            auto buf_xs = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * ng * sizeof(int32_t));
            auto buf_xc = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * sizeof(uint16_t));
            auto buf_y  = ctx.alloc_shared_coherent_buffer(static_cast<std::size_t>(max_m) * sp.n * sizeof(uint16_t));

            auto* x_q = buf_xq.as<int8_t>();
            auto* x_sum = buf_xs.as<int32_t>();
            auto* x_scale = buf_xc.as<uint16_t>();
            auto* y = buf_y.as<uint16_t>();

            std::uniform_int_distribution<int> x_dist(-127, 127);
            for (uint32_t m = 0; m < max_m; ++m) {
                if (m == 0) {
                    std::memset(x_q, 0, sp.k);
                } else {
                    for (uint32_t k = 0; k < sp.k; ++k) {
                        x_q[static_cast<std::size_t>(m) * sp.k + k] = static_cast<int8_t>(x_dist(rng));
                    }
                }
                x_scale[m] = f32_to_fp16(sc_dist(rng));
                for (uint32_t g = 0; g < ng; ++g) {
                    int32_t s = 0;
                    for (uint32_t k = 0; k < gsz; ++k) {
                        s += x_q[static_cast<std::size_t>(m) * sp.k + g * gsz + k];
                    }
                    x_sum[static_cast<std::size_t>(m) * ng + g] = s;
                }
            }

            auto dispatch_one = [&](const glimmer385::hybrid::HybridFq4Call& call, uint32_t m_npu) {
                if (m_npu == 0) {
                    exec.run_gpu_only(call, gpu_stream);
                } else if ((m_npu % 256u) == 0u) {
                    exec.run_fq4(npu_m256, call, m_npu, gpu_stream);
                } else {
                    exec.run_fq4(npu_m128, call, m_npu, gpu_stream);
                }
            };

            bool shape_ok = true;
            for (uint32_t M : ms_list) {
                const double ops = 2.0 * static_cast<double>(M) * sp.k * sp.n;
                std::printf("  --- M=%u (%.2f GOP) ---\n", M, ops / 1e9);

                std::vector<uint32_t> splits;
                if (M == 512) {
                    splits = {0u, 128u, 256u};
                } else if (M == 768) {
                    splits = {0u, 128u, 256u};
                } else {
                    splits = {0u, 256u, 384u};
                }

                double gpu_only_tops = 0.0;
                for (uint32_t m_npu : splits) {
                    const char* mode = (m_npu == 0) ? "gpu-only" : "hybrid";
                    std::string tag = std::string(mode) + "(npu=" + std::to_string(m_npu) + ",gpu=" + std::to_string(M - m_npu) + ")";

                    // 1) Same-mode pre-burn
                    std::size_t slot_idx = 0;
                    const auto b_start = Clock::now();
                    while (elapsed_ms(b_start, Clock::now()) < burn_ms) {
                        const auto& sl = ring[slot_idx++ % n_slots];
                        glimmer385::hybrid::HybridFq4Call call{
                            {sl.wp.as<uint8_t>(), sl.ws.as<uint16_t>(), sl.wo.as<uint16_t>(),
                             sp.n, sp.k, gsz, sp.packed_stride},
                            x_q, x_scale, x_sum, y, M
                        };
                        dispatch_one(call, m_npu);
                    }

                    // 2) Matched measurement window
                    const auto w_start = Clock::now();
                    std::size_t iters = 0;
                    bool sampled_clocks = false;
                    while (elapsed_ms(w_start, Clock::now()) < window_ms || iters < 3) {
                        if (!sampled_clocks && elapsed_ms(w_start, Clock::now()) >= 0.5 * window_ms) {
                            print_clocks(tag.c_str());
                            sampled_clocks = true;
                        }
                        const auto& sl = ring[slot_idx++ % n_slots];
                        glimmer385::hybrid::HybridFq4Call call{
                            {sl.wp.as<uint8_t>(), sl.ws.as<uint16_t>(), sl.wo.as<uint16_t>(),
                             sp.n, sp.k, gsz, sp.packed_stride},
                            x_q, x_scale, x_sum, y, M
                        };
                        dispatch_one(call, m_npu);
                        ++iters;
                    }
                    const double total_ms = elapsed_ms(w_start, Clock::now());
                    const double avg_ms = total_ms / static_cast<double>(iters);
                    const double tops = (ops / (avg_ms * 1e-3)) / 1e12;
                    if (m_npu == 0) gpu_only_tops = tops;
                    const double vs_gpu = (gpu_only_tops > 0.0) ? (tops / gpu_only_tops) : 1.0;
                    const double vs_rb = tops / kRocblasI8Tops;
                    std::printf("    %-28s  iters=%3zu  avg=%.3f ms  %.2f TOPS  (%.2fx vs GPU-K5, %.2fx vs rocBLAS i8_r 31.88T)\n",
                                tag.c_str(), iters, avg_ms, tops, vs_gpu, vs_rb);

                    // 3) Post-concurrent poisoned verification!
                    std::memset(y, 0xCC, static_cast<std::size_t>(M) * sp.n * sizeof(uint16_t));
                    const auto& vsl = ring[0];
                    glimmer385::hybrid::HybridFq4Call vcall{
                        {vsl.wp.as<uint8_t>(), vsl.ws.as<uint16_t>(), vsl.wo.as<uint16_t>(),
                         sp.n, sp.k, gsz, sp.packed_stride},
                        x_q, x_scale, x_sum, y, M
                    };
                    dispatch_one(vcall, m_npu);
                    if (!verify_output(vsl, sp, x_q, x_scale, x_sum, y, M, m_npu, tag.c_str())) {
                        shape_ok = false;
                    }
                }
            }
            if (shape_ok) ++passed;
        }

        (void)hipStreamDestroy(gpu_stream);
        std::printf("\nSummary: coherency(cpu_fine)=%s  shapes=%d/%d passed\n",
                    coherency_ok ? "PASS" : "FAIL", passed, ran);
        if (ran == 0) return 2;
        return (coherency_ok && passed == ran) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
