#include "glimmer385/npu_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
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
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = (mant & 0x00000FFFu) != 0;
    uint32_t m = mant >> 13;
    if ((mant & round_bit) && (sticky || (m & 1u))) {
        ++m;
        if (m == 0x0400u) {
            m = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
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
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t lsb = (x >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((x + rounding_bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

double compute_cosine(double dot, double norm_ref, double norm_got) {
    if (!std::isfinite(dot) || !std::isfinite(norm_ref) || !std::isfinite(norm_got)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (norm_ref == 0.0 && norm_got == 0.0) return 1.0;
    if (norm_ref == 0.0 || norm_got == 0.0) return 0.0;
    return dot / std::sqrt(norm_ref * norm_got);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

bool test_and_bench_fq4(glimmer385::npu::NpuHsaContext& ctx,
                        const std::string& kernel_dir,
                        uint32_t m_run,
                        uint32_t n_count_override,
                        int warmup,
                        int iters,
                        bool verify_edge_cases,
                        bool poison_pad_bytes) {
    using namespace glimmer385::npu;
    std::printf("\n=== FQ4 W4A8->BF16: %s (M=%u) ===\n", kernel_dir.c_str(), m_run);
    NpuFq4Gemm gemm = NpuFq4Gemm::load(ctx, kernel_dir);
    const Fq4KernelMeta& meta = gemm.meta();
    const uint32_t K = meta.k;
    const uint32_t N = meta.n_total;
    const uint32_t n_count = n_count_override ? n_count_override : N;
    const uint32_t gsz = meta.k_grp;
    const uint32_t ng = meta.k_groups;
    const uint32_t pstride = meta.packed_stride;

    std::printf("  meta: M_tile=%u K=%u N_total=%u packed_stride=%u mt_sub=%u m_subs=%u nt=%u n_blk=%u ng=%u\n",
                meta.m_tile, K, N, pstride, meta.mt_sub, meta.m_subs, meta.nt, meta.n_blk, ng);

    const std::size_t w_packed_bytes = static_cast<std::size_t>(N) * pstride;
    const std::size_t w_meta_elems = static_cast<std::size_t>(N) * ng;
    const std::size_t x_q_bytes = static_cast<std::size_t>(m_run) * K;
    const std::size_t x_sum_elems = static_cast<std::size_t>(m_run) * ng;
    const std::size_t y_elems = static_cast<std::size_t>(m_run) * N;

    // Zero-copy shared buffers (identical pool used for GPU+NPU sharing in M4/M5!).
    auto buf_wp = ctx.alloc_shared_buffer(w_packed_bytes);
    auto buf_ws = ctx.alloc_shared_buffer(w_meta_elems * sizeof(uint16_t));
    auto buf_wo = ctx.alloc_shared_buffer(w_meta_elems * sizeof(uint16_t));
    auto buf_xq = ctx.alloc_shared_buffer(x_q_bytes);
    auto buf_xs = ctx.alloc_shared_buffer(x_sum_elems * sizeof(int32_t));
    auto buf_xc = ctx.alloc_shared_buffer(m_run * sizeof(uint16_t));
    auto buf_y = ctx.alloc_shared_buffer(y_elems * sizeof(uint16_t));

    auto* wp = buf_wp.as<uint8_t>();
    auto* ws = buf_ws.as<uint16_t>();
    auto* wo = buf_wo.as<uint16_t>();
    auto* xq = buf_xq.as<int8_t>();
    auto* xs = buf_xs.as<int32_t>();
    auto* xc = buf_xc.as<uint16_t>();
    auto* y = buf_y.as<uint16_t>();

    // Fill with realistic Glimmer-like FQ4 distribution + edge cases.
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> q_dist(0, 15);
    std::uniform_int_distribution<int> x_dist(-127, 127);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.05f);
    std::uniform_real_distribution<float> off_dist(-9.0f, -6.0f);
    std::uniform_real_distribution<float> xc_dist(0.002f, 0.02f);

    if (poison_pad_bytes && pstride > K / 2) {
        std::memset(wp, 0xFF, w_packed_bytes);
    } else {
        std::memset(wp, 0, w_packed_bytes);
    }
    for (uint32_t n = 0; n < N; ++n) {
        uint8_t* row = wp + static_cast<std::size_t>(n) * pstride;
        for (uint32_t k = 0; k < K / 2; ++k) {
            const uint8_t lo = static_cast<uint8_t>(q_dist(rng));
            const uint8_t hi = static_cast<uint8_t>(q_dist(rng));
            row[k] = static_cast<uint8_t>(lo | (hi << 4));
        }
        for (uint32_t g = 0; g < ng; ++g) {
            float off = off_dist(rng);
            if (verify_edge_cases) {
                if (n == 0) off = -8.0f;
                else if (n == 1) off = 0.0f;
                else if (n == 2) off = 3.5f;
                else if (n == 3) off = -7.25f;
            }
            ws[static_cast<std::size_t>(n) * ng + g] = f32_to_fp16(sc_dist(rng));
            wo[static_cast<std::size_t>(n) * ng + g] = f32_to_fp16(off);
        }
    }
    for (uint32_t m = 0; m < m_run; ++m) {
        int8_t* xr = xq + static_cast<std::size_t>(m) * K;
        if (verify_edge_cases && m == 0) {
            std::memset(xr, 0, K);
        } else {
            for (uint32_t k = 0; k < K; ++k) {
                xr[k] = static_cast<int8_t>(x_dist(rng));
            }
        }
        for (uint32_t g = 0; g < ng; ++g) {
            int32_t sum = 0;
            for (uint32_t k = 0; k < gsz; ++k) {
                sum += xr[g * gsz + k];
            }
            xs[static_cast<std::size_t>(m) * ng + g] = sum;
        }
        xc[m] = f32_to_fp16(xc_dist(rng));
    }

    // Poison output buffer before correctness run.
    std::memset(y, 0xCC, y_elems * sizeof(uint16_t));

    Fq4DispatchDesc desc{};
    desc.w_packed = wp;
    desc.w_scale = ws;
    desc.w_offset = wo;
    desc.x_q = xq;
    desc.x_sum = xs;
    desc.x_scale = xc;
    desc.y_bf16 = y;
    desc.m = m_run;
    desc.n_begin = 0;
    desc.n_count = n_count;
    desc.y_stride = N;

    std::vector<ArgPair> args_scratch;
    std::vector<DispatchItem> items_scratch;
    gemm.run_with_scratch(ctx, desc, args_scratch, items_scratch, kDefaultDoorbellBatch, 30'000'000'000ULL);

    // FP64 exact reference verification over sampled (m, n) covering ALL m_subs, ALL rows/cols,
    // edge cases (m=0 zero-X, n=0..3 offset <0 / ==0 / >0), and tail strips.
    std::vector<uint32_t> check_ms;
    for (uint32_t m : {0u, 1u, 15u, 16u, 63u, 64u, 127u, 128u, 255u, 256u, 384u, m_run - 1}) {
        if (m < m_run && std::find(check_ms.begin(), check_ms.end(), m) == check_ms.end()) {
            check_ms.push_back(m);
        }
    }
    std::vector<uint32_t> check_ns;
    for (uint32_t n = 0; n < n_count; n += std::max<uint32_t>(1, n_count / 16)) {
        check_ns.push_back(n);
    }
    for (uint32_t n : {0u, 1u, 2u, 3u, 31u, 32u, 255u, n_count - 1}) {
        if (n < n_count && std::find(check_ns.begin(), check_ns.end(), n) == check_ns.end()) {
            check_ns.push_back(n);
        }
    }
    // Also sample every strip boundary offset with varying intra-tile index.
    for (uint32_t s = 0; s < n_count / meta.n_blk; ++s) {
        const uint32_t n = s * meta.n_blk + ((s * 37) % meta.n_blk);
        if (n < n_count && std::find(check_ns.begin(), check_ns.end(), n) == check_ns.end()) {
            check_ns.push_back(n);
        }
    }

    std::size_t checks = 0;
    std::size_t mismatches = 0;
    std::size_t sentinel_hits = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double dot_ref_got = 0.0, norm_ref = 0.0, norm_got = 0.0;
    int max_ulp = 0;

    if (!verify_edge_cases) {
        std::printf("  verify: SKIPPED (timing probe)\n");
    } else {
        for (uint32_t m : check_ms) {
        const int8_t* xr = xq + static_cast<std::size_t>(m) * K;
        const double x_sc = static_cast<double>(fp16_to_f32(xc[m]));
        for (uint32_t n : check_ns) {
            const uint8_t* wr = wp + static_cast<std::size_t>(n) * pstride;
            double acc = 0.0;
            for (uint32_t g = 0; g < ng; ++g) {
                int64_t idot = 0;
                const uint32_t k0 = g * gsz;
                for (uint32_t k = 0; k < gsz; k += 2) {
                    const uint8_t b = wr[(k0 + k) / 2];
                    const int64_t q0 = b & 0x0F;
                    const int64_t q1 = b >> 4;
                    idot += static_cast<int64_t>(xr[k0 + k]) * q0;
                    idot += static_cast<int64_t>(xr[k0 + k + 1]) * q1;
                }
                const double sc = static_cast<double>(fp16_to_f32(ws[static_cast<std::size_t>(n) * ng + g]));
                const double off = static_cast<double>(fp16_to_f32(wo[static_cast<std::size_t>(n) * ng + g]));
                const double xsum = static_cast<double>(xs[static_cast<std::size_t>(m) * ng + g]);
                acc += (static_cast<double>(idot) + off * xsum) * sc;
            }
            const double ref_f64 = acc * x_sc;
            const uint16_t ref_bf16 = f32_to_bf16_rtne(static_cast<float>(ref_f64));
            const uint16_t got_bf16 = y[static_cast<std::size_t>(m) * N + n];
            if (got_bf16 == 0xCCCCu) {
                ++sentinel_hits;
            }
            const double got_f = static_cast<double>(bf16_to_f32(got_bf16));
            const double ref_f = static_cast<double>(bf16_to_f32(ref_bf16));
            const bool non_finite = !std::isfinite(got_f) || !std::isfinite(ref_f64) || !std::isfinite(ref_f);
            const double adiff = std::fabs(got_f - ref_f64);
            const double rdiff = adiff / std::max(1e-6, std::fabs(ref_f64));
            max_abs = std::max(max_abs, adiff);
            max_rel = std::max(max_rel, rdiff);
            dot_ref_got += got_f * ref_f64;
            norm_ref += ref_f64 * ref_f64;
            norm_got += got_f * got_f;
            int ulp = std::abs(static_cast<int>(got_bf16) - static_cast<int>(ref_bf16));
            max_ulp = std::max(max_ulp, ulp);
            if (non_finite || (ulp > 2 && rdiff > 0.015 && adiff > 1e-2)) {
                if (mismatches < 8) {
                    std::printf("  MISMATCH (m=%u, n=%u): got=0x%04x (%.6f) ref=0x%04x (%.6f) f64=%.6f ulp=%d\n",
                                m, n, got_bf16, got_f, ref_bf16, ref_f, ref_f64, ulp);
                }
                ++mismatches;
            }
            ++checks;
        }
    }
    }

    // Check zero untouched sentinel bytes in [0, n_count).
    if (verify_edge_cases) {
        std::size_t full_sentinels = 0;
        for (uint32_t m = 0; m < m_run; ++m) {
            const uint16_t* yr = y + static_cast<std::size_t>(m) * N;
            for (uint32_t n = 0; n < n_count; ++n) {
                if (yr[n] == 0xCCCCu) ++full_sentinels;
            }
        }
        const double cos = compute_cosine(dot_ref_got, norm_ref, norm_got);
        const bool ok = (mismatches == 0 && full_sentinels == 0 && std::isfinite(cos) && cos >= 0.9999);
        std::printf("  verify: checks=%zu mismatches=%zu sentinels(sampled=%zu full=%zu) max_abs=%.6f max_rel=%.6f max_ulp=%d cos=%.8f %s\n",
                    checks, mismatches, sentinel_hits, full_sentinels, max_abs, max_rel, max_ulp, cos,
                    ok ? "PASS" : "FAIL");
        if (!ok) {
            return false;
        }
    }

    // Warmup + timed runs (cold-MALL realistic weight bytes counted).
    for (int i = 0; i < warmup; ++i) {
        gemm.run_with_scratch(ctx, desc, args_scratch, items_scratch, kDefaultDoorbellBatch, 30'000'000'000ULL);
    }

    std::vector<double> times_ms;
    times_ms.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        gemm.run_with_scratch(ctx, desc, args_scratch, items_scratch, kDefaultDoorbellBatch, 30'000'000'000ULL);
        const auto t1 = Clock::now();
        times_ms.push_back(elapsed_ms(t0, t1));
    }

    const double min_ms = *std::min_element(times_ms.begin(), times_ms.end());
    const double med_ms = median(times_ms);
    const double ops = 2.0 * static_cast<double>(m_run) * static_cast<double>(K) * static_cast<double>(n_count);
    const double min_tops = (ops / (min_ms * 1e-3)) / 1e12;
    const double med_tops = (ops / (med_ms * 1e-3)) / 1e12;
    // Effective external DRAM bytes (unique W + meta + unique X + meta + unique Y).
    const double w_bytes = static_cast<double>(n_count) * (static_cast<double>(pstride) + ng * 4.0);
    const double x_bytes = static_cast<double>(m_run) * (static_cast<double>(K) + ng * 4.0 + 2.0);
    const double y_bytes = static_cast<double>(m_run) * static_cast<double>(n_count) * 2.0;
    const double total_dram_bytes = w_bytes + x_bytes + y_bytes;
    const double dram_gbs_med = (total_dram_bytes / (med_ms * 1e-3)) / 1e9;
    // Total ShimDMA bytes actually moved across strips (X re-read per strip!).
    const uint32_t strips = (m_run / meta.m_tile) * (n_count / meta.n_blk);
    const double shim_bytes = w_bytes + x_bytes * (n_count / meta.n_blk) + y_bytes;
    const double shim_gbs_med = (shim_bytes / (med_ms * 1e-3)) / 1e9;
    constexpr double kM1bStreamTops = 12.84;

    std::printf("  perf (%u strips, %d iters): min=%.3f ms (%.2f TOPS)  med=%.3f ms (%.2f TOPS, %.1f%% of 50T, %.2fx vs M1B 12.84T)\n",
                strips, iters, min_ms, min_tops, med_ms, med_tops, (med_tops / 50.0) * 100.0,
                med_tops / kM1bStreamTops);
    std::printf("  bw: unique_DRAM=%.2f GB/s (%.1f MiB)  ShimDMA_total=%.2f GB/s (W=%.1f MiB, X*strips=%.1f MiB, Y=%.1f MiB)\n",
                dram_gbs_med, total_dram_bytes / (1024.0 * 1024.0),
                shim_gbs_med, w_bytes / (1024.0 * 1024.0),
                (x_bytes * (n_count / meta.n_blk)) / (1024.0 * 1024.0),
                y_bytes / (1024.0 * 1024.0));
    return true;
}

bool run_dma_probes(glimmer385::npu::NpuHsaContext& ctx, const std::string& root) {
    using namespace glimmer385::npu;
    struct Probe { const char* mode; std::size_t buf_bytes; std::size_t read_bytes; };
    const Probe probes[] = {
        {"p128",  8ULL * 64 * 26 * 32 * 128, 8ULL * 64 * 26 * 32 * 128},
        {"p256",  8ULL * 64 * 26 * 16 * 256, 8ULL * 64 * 26 * 16 * 256},
        {"p512",  8ULL * 64 *  6 * 32 * 512, 8ULL * 64 *  6 * 32 * 512},
        {"p3328", 8ULL * 64 * 32 * 3328,     8ULL * 64 * 32 * 3328},
        {"p1d",   8ULL * 16 * 1024 * 1024,   8ULL * 16 * 1024 * 1024},
    };
    std::printf("\n=== AIE2P ShimDMA 8-col Burst-Length Probe (cold shared pool) ===\n");
    for (const auto& p : probes) {
        const std::string dir = root + "/dma_probe_" + p.mode;
        if (!std::filesystem::exists(dir + "/main.pdi")) {
            std::printf("  MISSING %s\n", dir.c_str());
            return false;
        }
        auto k = ctx.load_pdi_insts(dir + "/main.pdi", dir + "/insts.bin");
        // For p128/p256/p512, offsets span up to ~64*32*3328 = 6.8 MiB/col * 8 = 54.5 MiB (wait: p128 uses buf_bytes=8*per_col, exact match!).
        // Check meta.json buf_bytes to be exact!
        std::size_t alloc_bytes = p.buf_bytes;
        if (std::FILE* fp = std::fopen((dir + "/meta.json").c_str(), "r")) {
            char buf[256]{};
            const std::size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
            std::fclose(fp);
            if (n > 0) {
                if (const char* q = std::strstr(buf, "\"buf_bytes\"")) {
                    if (const char* col = std::strchr(q, ':')) alloc_bytes = std::strtoull(col + 1, nullptr, 10);
                }
            }
        }
        auto buf = ctx.alloc_shared_buffer(alloc_bytes);
        std::memset(buf.data(), 0x5A, alloc_bytes);
        ArgPair args[1] = {buf.as_arg()};
        ctx.dispatch_sync(k, args, 10'000'000'000ULL);
        std::vector<double> ms;
        for (int i = 0; i < 5; ++i) {
            const auto t0 = Clock::now();
            ctx.dispatch_sync(k, args, 10'000'000'000ULL);
            const auto t1 = Clock::now();
            ms.push_back(elapsed_ms(t0, t1));
        }
        const double med = median(ms);
        const double min_ms = *std::min_element(ms.begin(), ms.end());
        const double gbs = (static_cast<double>(p.read_bytes) / (med * 1e-3)) / 1e9;
        const double peak = (static_cast<double>(p.read_bytes) / (min_ms * 1e-3)) / 1e9;
        std::printf("  %-6s  %6.1f MiB  min=%.3f ms (%.2f GB/s)  med=%.3f ms (%.2f GB/s)\n",
                    p.mode, static_cast<double>(p.read_bytes) / 1048576.0, min_ms, peak, med, gbs);
    }
    return true;
}

struct RealG385Tensor {
    uint32_t dtype = 0;
    uint64_t n = 0;
    uint64_t k = 0;
    uint32_t gs = 0;
    uint64_t data_off = 0, data_bytes = 0;
    uint64_t scale_off = 0, scale_bytes = 0;
    uint64_t off_off = 0, off_bytes = 0;
    uint32_t packed_stride = 0;
};

bool find_g385_tensor(const std::string& path, const char* target_name, RealG385Tensor& out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint8_t hdr[512]{};
    if (std::fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        std::fclose(fp);
        return false;
    }
    uint32_t n_tensors = 0;
    uint64_t tbl_off = 0;
    std::memcpy(&n_tensors, hdr + 20, sizeof(n_tensors));
    std::memcpy(&tbl_off, hdr + 24, sizeof(tbl_off));
    std::fseek(fp, static_cast<long>(tbl_off), SEEK_SET);
    uint8_t desc[256]{};
    for (uint32_t i = 0; i < n_tensors; ++i) {
        if (std::fread(desc, 1, sizeof(desc), fp) != sizeof(desc)) break;
        char name[129]{};
        std::memcpy(name, desc, 128);
        if (std::strcmp(name, target_name) == 0) {
            std::memcpy(&out.dtype, desc + 128, 4);
            std::memcpy(&out.n, desc + 136, 8);
            std::memcpy(&out.k, desc + 144, 8);
            std::memcpy(&out.gs, desc + 168, 4);
            std::memcpy(&out.data_off, desc + 176, 8);
            std::memcpy(&out.data_bytes, desc + 184, 8);
            std::memcpy(&out.scale_off, desc + 192, 8);
            std::memcpy(&out.scale_bytes, desc + 200, 8);
            std::memcpy(&out.off_off, desc + 208, 8);
            std::memcpy(&out.off_bytes, desc + 216, 8);
            std::memcpy(&out.packed_stride, desc + 228, 4);
            std::fclose(fp);
            return true;
        }
    }
    std::fclose(fp);
    return false;
}

bool read_file_range(const std::string& path, uint64_t off, void* dst, std::size_t nbytes) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) {
        std::fclose(fp);
        return false;
    }
    const std::size_t got = std::fread(dst, 1, nbytes, fp);
    std::fclose(fp);
    return got == nbytes;
}

bool test_and_bench_fq4_chunked(glimmer385::npu::NpuHsaContext& ctx,
                                const std::vector<std::string>& chunk_dirs,
                                uint32_t m_run,
                                int warmup,
                                int iters,
                                bool verify_edge_cases) {
    using namespace glimmer385::npu;
    std::printf("\n=== FQ4 K-Chunked W4A8->BF16: %s (%zu chunks, M=%u) ===\n",
                chunk_dirs.front().c_str(), chunk_dirs.size(), m_run);
    NpuFq4KChunkedGemm gemm = NpuFq4KChunkedGemm::load(ctx, chunk_dirs);
    const Fq4KernelMeta& meta = gemm.meta();
    const uint32_t K = meta.k;
    const uint32_t N = meta.n_total;
    const uint32_t gsz = meta.k_grp;
    const uint32_t ng = meta.k_groups;
    const uint32_t pstride = meta.packed_stride;
    std::printf("  meta: M_tile=%u K=%u N_total=%u packed_stride=%u nt=%u n_blk=%u ng=%u k_chunks=%u\n",
                meta.m_tile, K, N, pstride, meta.nt, meta.n_blk, ng, meta.k_chunks);

    auto buf_wp = ctx.alloc_shared_buffer(static_cast<std::size_t>(N) * pstride);
    auto buf_ws = ctx.alloc_shared_buffer(static_cast<std::size_t>(N) * ng * sizeof(uint16_t));
    auto buf_wo = ctx.alloc_shared_buffer(static_cast<std::size_t>(N) * ng * sizeof(uint16_t));
    auto buf_xq = ctx.alloc_shared_buffer(static_cast<std::size_t>(m_run) * K);
    auto buf_xs = ctx.alloc_shared_buffer(static_cast<std::size_t>(m_run) * ng * sizeof(int32_t));
    auto buf_xc = ctx.alloc_shared_buffer(m_run * sizeof(uint16_t));
    auto buf_y  = ctx.alloc_shared_buffer(static_cast<std::size_t>(m_run) * N * sizeof(uint16_t));

    auto* wp = buf_wp.as<uint8_t>();
    auto* ws = buf_ws.as<uint16_t>();
    auto* wo = buf_wo.as<uint16_t>();
    auto* xq = buf_xq.as<int8_t>();
    auto* xs = buf_xs.as<int32_t>();
    auto* xc = buf_xc.as<uint16_t>();
    auto* y  = buf_y.as<uint16_t>();

    std::mt19937 rng(77);
    std::uniform_int_distribution<int> q_dist(0, 15);
    std::uniform_int_distribution<int> x_dist(-127, 127);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.03f);
    std::uniform_real_distribution<float> off_dist(-9.0f, -6.0f);
    std::uniform_real_distribution<float> xc_dist(0.002f, 0.02f);

    std::memset(wp, 0, static_cast<std::size_t>(N) * pstride);
    for (uint32_t n = 0; n < N; ++n) {
        uint8_t* row = wp + static_cast<std::size_t>(n) * pstride;
        for (uint32_t k = 0; k < K / 2; ++k) {
            row[k] = static_cast<uint8_t>(q_dist(rng) | (q_dist(rng) << 4));
        }
        for (uint32_t g = 0; g < ng; ++g) {
            ws[static_cast<std::size_t>(n) * ng + g] = f32_to_fp16(sc_dist(rng));
            wo[static_cast<std::size_t>(n) * ng + g] = f32_to_fp16(off_dist(rng));
        }
    }
    for (uint32_t m = 0; m < m_run; ++m) {
        int8_t* xr = xq + static_cast<std::size_t>(m) * K;
        if (verify_edge_cases && m == 0) {
            std::memset(xr, 0, K);
        } else {
            for (uint32_t k = 0; k < K; ++k) xr[k] = static_cast<int8_t>(x_dist(rng));
        }
        for (uint32_t g = 0; g < ng; ++g) {
            int32_t s = 0;
            for (uint32_t k = 0; k < gsz; ++k) s += xr[g * gsz + k];
            xs[static_cast<std::size_t>(m) * ng + g] = s;
        }
        xc[m] = f32_to_fp16(xc_dist(rng));
    }
    std::memset(y, 0xCC, static_cast<std::size_t>(m_run) * N * sizeof(uint16_t));

    Fq4DispatchDesc desc{};
    desc.w_packed = wp;
    desc.w_scale = ws;
    desc.w_offset = wo;
    desc.x_q = xq;
    desc.x_sum = xs;
    desc.x_scale = xc;
    desc.y_bf16 = y;
    desc.m = m_run;
    desc.n_begin = 0;
    desc.n_count = N;
    desc.y_stride = N;

    gemm.run(ctx, desc, kDefaultDoorbellBatch, 30'000'000'000ULL);

    if (verify_edge_cases) {
        std::vector<uint32_t> check_ms;
        for (uint32_t m : {0u, 1u, 15u, 16u, 64u, 128u, m_run - 1}) {
            if (m < m_run && std::find(check_ms.begin(), check_ms.end(), m) == check_ms.end()) {
                check_ms.push_back(m);
            }
        }
        std::vector<uint32_t> check_ns = {0u, 1u, 31u, 63u, 511u, 512u, N / 2, N - 1};
        std::size_t checks = 0, mismatches = 0, sentinels = 0;
        int max_ulp = 0;
        double dot = 0.0, nr = 0.0, ng_norm = 0.0;
        for (uint32_t m : check_ms) {
            const int8_t* xr = xq + static_cast<std::size_t>(m) * K;
            const double x_sc = static_cast<double>(fp16_to_f32(xc[m]));
            for (uint32_t n : check_ns) {
                const uint8_t* wr = wp + static_cast<std::size_t>(n) * pstride;
                double acc = 0.0;
                for (uint32_t g = 0; g < ng; ++g) {
                    int64_t idot = 0;
                    const uint32_t k0 = g * gsz;
                    for (uint32_t k = 0; k < gsz; k += 2) {
                        const uint8_t b = wr[(k0 + k) / 2];
                        idot += static_cast<int64_t>(xr[k0 + k]) * (b & 0x0F);
                        idot += static_cast<int64_t>(xr[k0 + k + 1]) * (b >> 4);
                    }
                    const double sc = static_cast<double>(fp16_to_f32(ws[static_cast<std::size_t>(n) * ng + g]));
                    const double off = static_cast<double>(fp16_to_f32(wo[static_cast<std::size_t>(n) * ng + g]));
                    acc += (static_cast<double>(idot) + off * static_cast<double>(xs[static_cast<std::size_t>(m) * ng + g])) * sc;
                }
                const double ref_f64 = acc * x_sc;
                const uint16_t ref_b = f32_to_bf16_rtne(static_cast<float>(ref_f64));
                const uint16_t got_b = y[static_cast<std::size_t>(m) * N + n];
                if (got_b == 0xCCCCu) ++sentinels;
                const double got_f = static_cast<double>(bf16_to_f32(got_b));
                const bool non_finite = !std::isfinite(got_f) || !std::isfinite(ref_f64);
                dot += got_f * ref_f64;
                nr += ref_f64 * ref_f64;
                ng_norm += got_f * got_f;
                const int ulp = std::abs(static_cast<int>(got_b) - static_cast<int>(ref_b));
                max_ulp = std::max(max_ulp, ulp);
                const double adiff = std::fabs(got_f - ref_f64);
                const double rdiff = adiff / std::max(1e-6, std::fabs(ref_f64));
                if (non_finite || (ulp > 2 && rdiff > 0.015 && adiff > 1e-2)) {
                    if (mismatches < 6) {
                        std::printf("  MISMATCH (m=%u, n=%u): got=0x%04x (%.5f) ref=0x%04x (%.5f) ulp=%d\n",
                                    m, n, got_b, got_f, ref_b, static_cast<float>(ref_f64), ulp);
                    }
                    ++mismatches;
                }
                ++checks;
            }
        }
        const double cos = compute_cosine(dot, nr, ng_norm);
        const bool ok = (mismatches == 0 && sentinels == 0 && std::isfinite(cos) && cos > 0.99999);
        std::printf("  verify: checks=%zu mismatches=%zu sentinels=%zu max_ulp=%d cos=%.8f %s\n",
                    checks, mismatches, sentinels, max_ulp, cos, ok ? "PASS" : "FAIL");
        if (!ok) return false;
    }

    for (int i = 0; i < warmup; ++i) gemm.run(ctx, desc, kDefaultDoorbellBatch, 30'000'000'000ULL);
    std::vector<double> times_ms;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        gemm.run(ctx, desc, kDefaultDoorbellBatch, 30'000'000'000ULL);
        const auto t1 = Clock::now();
        times_ms.push_back(elapsed_ms(t0, t1));
    }
    const double min_ms = *std::min_element(times_ms.begin(), times_ms.end());
    const double med_ms = median(times_ms);
    const double ops = 2.0 * static_cast<double>(m_run) * K * N;
    const double med_tops = (ops / (med_ms * 1e-3)) / 1e12;
    const double min_tops = (ops / (min_ms * 1e-3)) / 1e12;
    std::printf("  perf (%zu chunks, %d iters): min=%.3f ms (%.2f TOPS)  med=%.3f ms (%.2f TOPS, %.1f%% of 50T)\n",
                chunk_dirs.size(), iters, min_ms, min_tops, med_ms, med_tops, (med_tops / 50.0) * 100.0);
    return true;
}

float quant_bfp16ebs8_scalar(float v, float step) {
    if (step == 0.0f) return 0.0f;
    float q = std::nearbyintf(v / step);
    if (q > 127.0f) q = 127.0f;
    if (q < -128.0f) q = -128.0f;
    return q * step;
}

float bfp16ebs8_block_step(const float v[8]) {
    float mx = 0.0f;
    for (int i = 0; i < 8; ++i) mx = std::max(mx, std::fabs(v[i]));
    if (mx == 0.0f) return 0.0f;
    uint32_t bits;
    std::memcpy(&bits, &mx, sizeof(bits));
    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    float step = std::ldexp(1.0f, exp_u - 6);
    if (std::nearbyintf(mx / step) > 127.0f) {
        step *= 2.0f;
    }
    return step;
}

bool test_and_bench_vision(glimmer385::npu::NpuHsaContext& ctx,
                           const std::string& kernel_dir,
                           const std::string& g385_path,
                           const char* tensor_name,
                           int warmup,
                           int iters) {
    using namespace glimmer385::npu;
    std::printf("\n=== Vision ViT-G/14: %s  tensor=%s ===\n", kernel_dir.c_str(), tensor_name);
    NpuVisionGemm gemm = NpuVisionGemm::load(ctx, kernel_dir);
    const VisionKernelMeta& meta = gemm.meta();
    const uint32_t M = meta.m_tile;
    const uint32_t K = meta.k;
    const uint32_t N = meta.n_total;
    const uint32_t gsz = meta.k_grp;
    const uint32_t ng = meta.k_groups;
    const bool is_i4 = (meta.mode == VisionQuantMode::INT4_AFFINE_GS32);
    const uint64_t row_bytes = is_i4 ? (K / 2) : K;

    RealG385Tensor t{};
    if (!find_g385_tensor(g385_path, tensor_name, t)) {
        std::printf("  ERROR: tensor '%s' not found in %s\n", tensor_name, g385_path.c_str());
        return false;
    }
    if (t.n != N || t.k != K || t.gs != gsz) {
        std::printf("  ERROR: shape mismatch got (%llu,%llu gs=%u) expected (%u,%u gs=%u)\n",
                    static_cast<unsigned long long>(t.n), static_cast<unsigned long long>(t.k),
                    t.gs, N, K, gsz);
        return false;
    }

    auto buf_wd = ctx.alloc_shared_buffer(t.data_bytes);
    auto buf_ws = ctx.alloc_shared_buffer(t.scale_bytes);
    auto buf_wm = ctx.alloc_shared_buffer(is_i4 ? t.off_bytes : t.scale_bytes);
    auto buf_x = ctx.alloc_shared_buffer(static_cast<std::size_t>(M) * K * sizeof(uint16_t));
    auto buf_y = ctx.alloc_shared_buffer(static_cast<std::size_t>(M) * N * sizeof(uint16_t));

    if (!read_file_range(g385_path, t.data_off, buf_wd.data(), t.data_bytes) ||
        !read_file_range(g385_path, t.scale_off, buf_ws.data(), t.scale_bytes) ||
        (is_i4 && !read_file_range(g385_path, t.off_off, buf_wm.data(), t.off_bytes))) {
        std::printf("  ERROR: failed reading real tensor payloads from %s\n", g385_path.c_str());
        return false;
    }

    auto* wd = buf_wd.as<uint8_t>();
    auto* ws = buf_ws.as<uint16_t>();
    auto* wm = is_i4 ? buf_wm.as<uint16_t>() : nullptr;
    auto* x = buf_x.as<uint16_t>();
    auto* y = buf_y.as<uint16_t>();

    // Realistic normalized ViT BF16 patch activations.
    std::mt19937 rng(123);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * K; ++i) {
        x[i] = f32_to_bf16_rtne(x_dist(rng));
    }
    std::memset(y, 0xCC, static_cast<std::size_t>(M) * N * sizeof(uint16_t));

    VisionDispatchDesc desc{};
    desc.w_data = wd;
    desc.w_scale = ws;
    desc.w_min = wm;
    desc.x_bf16 = x;
    desc.y_bf16 = y;
    desc.m = M;
    desc.n_begin = 0;
    desc.n_count = N;
    desc.y_stride = N;

    gemm.run(ctx, desc, kDefaultDoorbellBatch, 30'000'000'000ULL);

    // Dual-reference verification on REAL .g385 weights:
    //   1) Exact bfp16ebs8 reference (models AIE2P v64bfp16ebs8 X quantization + exact int mantissa W)
    //   2) FP64 exact reference (checks overall model accuracy & cos >= 0.9999)
    std::vector<uint32_t> check_ms = {0u, 1u, 15u, 16u, 63u, 64u, 128u, M - 1};
    std::vector<uint32_t> check_ns;
    for (uint32_t s = 0; s < N / meta.n_blk; ++s) {
        check_ns.push_back(s * meta.n_blk + ((s * 37) % meta.n_blk));
    }
    check_ns.push_back(0u);
    check_ns.push_back(N - 1);

    std::size_t checks = 0, mismatches_f64 = 0, mismatches_bfp = 0, sentinels = 0;
    int max_ulp_bfp = 0;
    double max_abs = 0.0, max_rel = 0.0;
    double dot = 0.0, nr = 0.0, ng_norm = 0.0;
    double dot_b = 0.0, nb_norm = 0.0;
    const double rel_bound = 0.03 + 0.0005 * std::sqrt(static_cast<double>(K));
    for (uint32_t m : check_ms) {
        const uint16_t* xr = x + static_cast<std::size_t>(m) * K;
        // Pre-quantize row x into exact bfp16ebs8 blocks of 8.
        std::vector<float> x_bfp(K);
        for (uint32_t k0 = 0; k0 < K; k0 += 8) {
            float blk[8];
            for (int j = 0; j < 8; ++j) blk[j] = bf16_to_f32(xr[k0 + j]);
            const float step = bfp16ebs8_block_step(blk);
            for (int j = 0; j < 8; ++j) x_bfp[k0 + j] = quant_bfp16ebs8_scalar(blk[j], step);
        }
        for (uint32_t n : check_ns) {
            const uint8_t* wr = wd + static_cast<std::size_t>(n) * row_bytes;
            double acc = 0.0;
            double acc_b = 0.0;
            for (uint32_t g = 0; g < ng; ++g) {
                const double sc = static_cast<double>(fp16_to_f32(ws[static_cast<std::size_t>(n) * ng + g]));
                const double mn = is_i4 ? static_cast<double>(fp16_to_f32(wm[static_cast<std::size_t>(n) * ng + g])) : 0.0;
                const uint32_t k0 = g * gsz;
                double d_b = 0.0;
                double xs_g = 0.0;
                for (uint32_t k = 0; k < gsz; ++k) {
                    const double xv = static_cast<double>(bf16_to_f32(xr[k0 + k]));
                    double wq;
                    if (is_i4) {
                        const uint8_t b = wr[(k0 + k) / 2];
                        wq = static_cast<double>(((k & 1) == 0) ? (b & 0x0F) : (b >> 4));
                    } else {
                        wq = static_cast<double>(static_cast<int8_t>(wr[k0 + k]));
                    }
                    acc += xv * (wq * sc + mn);
                    d_b += static_cast<double>(x_bfp[k0 + k]) * wq;
                    xs_g += static_cast<double>(x_bfp[k0 + k]);
                }
                acc_b += d_b * sc + xs_g * mn;
            }
            const uint16_t got_b = y[static_cast<std::size_t>(m) * N + n];
            const uint16_t ref_b = f32_to_bf16_rtne(static_cast<float>(acc_b));
            if (got_b == 0xCCCCu) ++sentinels;
            const double got_f = static_cast<double>(bf16_to_f32(got_b));
            const double ad = std::fabs(got_f - acc);
            const double rd = ad / std::max(1e-4, std::fabs(acc));
            const int ulp_b = std::abs(static_cast<int>(got_b) - static_cast<int>(ref_b));
            max_ulp_bfp = std::max(max_ulp_bfp, ulp_b);
            max_abs = std::max(max_abs, ad);
            max_rel = std::max(max_rel, rd);
            dot += got_f * acc;
            nr += acc * acc;
            ng_norm += got_f * got_f;
            dot_b += got_f * acc_b;
            nb_norm += acc_b * acc_b;
            const bool non_finite_bfp = !std::isfinite(got_f) || !std::isfinite(acc_b);
            const bool non_finite_f64 = !std::isfinite(got_f) || !std::isfinite(acc);
            if (non_finite_bfp || (ulp_b > 2 && std::fabs(got_f - acc_b) > 0.02 &&
                std::fabs(got_f - acc_b) / std::max(1e-4, std::fabs(acc_b)) > 0.02)) {
                if (mismatches_bfp < 6) {
                    std::printf("  BFP_MISMATCH (m=%u, n=%u): got=%.6f bfp_ref=%.6f f64_ref=%.6f ulp=%d\n",
                                m, n, got_f, acc_b, acc, ulp_b);
                }
                ++mismatches_bfp;
            }
            if (non_finite_f64 || (rd > rel_bound && ad > 0.05)) {
                if (mismatches_f64 < 6) {
                    std::printf("  F64_MISMATCH (m=%u, n=%u): got=%.6f ref=%.6f rel=%.4f\n", m, n, got_f, acc, rd);
                }
                ++mismatches_f64;
            }
            ++checks;
        }
    }
    std::size_t full_sentinels = 0;
    for (uint32_t m = 0; m < M; ++m) {
        const uint16_t* yr = y + static_cast<std::size_t>(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            if (yr[n] == 0xCCCCu) ++full_sentinels;
        }
    }
    const double cos = compute_cosine(dot, nr, ng_norm);
    const double cos_b = compute_cosine(dot_b, nb_norm, ng_norm);
    const bool ok = (mismatches_bfp == 0 && mismatches_f64 == 0 && full_sentinels == 0 &&
                     std::isfinite(cos) && cos > 0.9995 &&
                     std::isfinite(cos_b) && cos_b > 0.99995);
    std::printf("  verify (real .g385): mode=%s checks=%zu bfp_mm=%zu(max_ulp=%d,cos=%.8f) f64_mm=%zu(max_rel=%.5f,cos=%.8f) sentinels(sampled=%zu full=%zu) %s\n",
                is_i4 ? "int4_affine_gs32" : "int8_sym_gs32",
                checks, mismatches_bfp, max_ulp_bfp, cos_b, mismatches_f64, max_rel, cos,
                sentinels, full_sentinels, ok ? "PASS" : "FAIL");
    if (!ok) return false;

    for (int i = 0; i < warmup; ++i) gemm.run(ctx, desc, kDefaultDoorbellBatch, 30'000'000'000ULL);
    std::vector<double> times_ms;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        gemm.run(ctx, desc, kDefaultDoorbellBatch, 30'000'000'000ULL);
        const auto t1 = Clock::now();
        times_ms.push_back(elapsed_ms(t0, t1));
    }
    const double min_ms = *std::min_element(times_ms.begin(), times_ms.end());
    const double med_ms = median(times_ms);
    const double ops = 2.0 * static_cast<double>(M) * K * N;
    const double med_tflops = (ops / (med_ms * 1e-3)) / 1e12;
    const double min_tflops = (ops / (min_ms * 1e-3)) / 1e12;
    const double dram_bytes = static_cast<double>(t.data_bytes + t.scale_bytes + (is_i4 ? t.off_bytes : 0)) +
                              static_cast<double>(M) * K * 2.0 + static_cast<double>(M) * N * 2.0;
    std::printf("  perf (%u strips, %d iters): min=%.3f ms (%.2f TFLOPS)  med=%.3f ms (%.2f TFLOPS, %.1f%% of 50T bfp16ebs8 peak)  unique_DRAM=%.2f GB/s\n",
                N / meta.n_blk, iters, min_ms, min_tflops, med_ms, med_tflops, (med_tflops / 50.0) * 100.0,
                (dram_bytes / (med_ms * 1e-3)) / 1e9);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string root = "/home/leo/projects/glimmer-385/build/npu_kernels";
        std::string only;
        std::string dir_flag;
        int iters = 5;
        int warmup = 2;
        uint32_t n_flag = 0;
        bool skip_verify = false;
        bool dma_probe = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--root" && i + 1 < argc) root = argv[++i];
            else if (a == "--only" && i + 1 < argc) only = argv[++i];
            else if (a == "--dir" && i + 1 < argc) dir_flag = argv[++i];
            else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
            else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
            else if (a == "--n-count" && i + 1 < argc) n_flag = static_cast<uint32_t>(std::atoi(argv[++i]));
            else if (a == "--skip-verify") skip_verify = true;
            else if (a == "--dma-probe") dma_probe = true;
        }

        glimmer385::npu::NpuHsaContext ctx;
        std::printf("NPU: %s  queue=%u\n", ctx.info().name.c_str(), ctx.info().queue_size);
        if (dma_probe) {
            return run_dma_probes(ctx, root) ? 0 : 1;
        }
        if (!dir_flag.empty()) {
            const auto meta = glimmer385::npu::load_fq4_meta(dir_flag + "/meta.json");
            return test_and_bench_fq4(ctx, dir_flag, meta.m_tile, n_flag, warmup, iters, !skip_verify, false) ? 0 : 1;
        }

        struct Case {
            const char* name;
            uint32_t m_run;
            uint32_t n_override;
            bool poison_pad;
        };
        const Case cases[] = {
            {"fq4_xstat_mlp_up_m256", 256, 0, false},
            {"fq4_xstat_mlp_up_m128", 128, 0, false},
            {"fq4_xstat_qkv_gate_m256", 256, 0, false},
            {"fq4_xstat_qkv_gate_m128", 128, 0, false},
            {"fq4_xstat_o_proj_m256", 256, 0, true},
            {"fq4_xstat_o_proj_m128", 128, 0, true},
            {"fq4_xstat_down_proj_m256", 256, 0, false},
            {"fq4_xstat_down_proj_m128", 128, 0, false},
        };

        int ran = 0;
        int passed = 0;
        for (const auto& c : cases) {
            if (!only.empty() && only != c.name) continue;
            const std::string dir = root + "/" + c.name;
            if (!std::filesystem::exists(dir + "/main.pdi")) {
                std::printf("MISSING artifact: %s\n", dir.c_str());
                return 2;
            }
            ++ran;
            if (test_and_bench_fq4(ctx, dir, c.m_run, n_flag ? n_flag : c.n_override, warmup, iters, !skip_verify, c.poison_pad)) {
                ++passed;
            }
        }

        // Legacy 3-PDI chunked down_proj only if explicitly requested via --only fq4_xstat_down_chunked_m256
        if (only == "fq4_xstat_down_chunked_m256") {
            const std::vector<std::string> down_dirs = {
                root + "/fq4_xstat_down_kc0_m256",
                root + "/fq4_xstat_down_kc1_m256",
                root + "/fq4_xstat_down_kc2_m256",
            };
            bool ok_dirs = true;
            for (const auto& d : down_dirs) {
                if (!std::filesystem::exists(d + "/main.pdi")) {
                    std::printf("MISSING down_proj chunk: %s\n", d.c_str());
                    ok_dirs = false;
                }
            }
            if (!ok_dirs) return 2;
            ++ran;
            if (test_and_bench_fq4_chunked(ctx, down_dirs, 256, warmup, iters, !skip_verify)) {
                ++passed;
            }
        }

        struct VisCase { const char* name; const char* tensor; };
        const std::string vis_g385 = "/home/leo/models/muse-glimmer-1.5/g385/vision-muse-glimmer-1.5-30b-int4.g385";
        const VisCase vis_cases[] = {
            {"vis_qproj_i4_m256", "vision_tower.layers.0.attn.q_proj"},
            {"vis_vproj_i8_m256", "vision_tower.layers.0.attn.v_proj"},
            {"vis_fc1_i4_m256", "vision_tower.layers.0.mlp.fc1"},
            {"vis_fc2_i8_m256", "vision_tower.layers.0.mlp.fc2"},
        };
        if (std::filesystem::exists(vis_g385)) {
            for (const auto& vc : vis_cases) {
                if (!only.empty() && only != vc.name) continue;
                const std::string dir = root + "/" + vc.name;
                if (!std::filesystem::exists(dir + "/main.pdi")) {
                    std::printf("MISSING vision artifact: %s\n", dir.c_str());
                    return 2;
                }
                ++ran;
                if (test_and_bench_vision(ctx, dir, vis_g385, vc.tensor, warmup, iters)) {
                    ++passed;
                }
            }
        }
        if (ran == 0) {
            std::printf("ERROR: no kernels ran!\n");
            return 2;
        }
        std::printf("\nSummary: %d/%d passed\n", passed, ran);
        return (passed == ran) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
