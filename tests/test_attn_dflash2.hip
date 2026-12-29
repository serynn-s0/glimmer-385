#include "glimmer385/attn_kernels.hpp"
#include "glimmer385/dflash2_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

using namespace glimmer385::gpu;

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            std::fprintf(stderr, "HIP ERROR at %s:%d: %s\n", __FILE__, __LINE__,        \
                         hipGetErrorString(_err));                                      \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

namespace {

inline float bf16_to_f32(__hip_bfloat16 x) { return __bfloat162float(x); }
inline __hip_bfloat16 f32_to_bf16(float x) { return __float2bfloat16(x); }
inline __hip_bfloat16 f64_to_bf16(double x) { return __float2bfloat16(static_cast<float>(x)); }
inline float fp16_to_f32(__half x) { return __half2float(x); }
inline __half f64_to_fp16(double x) { return __float2half_rn(static_cast<float>(x)); }

inline double bf16_round_f64(double x) {
    return static_cast<double>(bf16_to_f32(f64_to_bf16(x)));
}

inline int8_t quant_i8_ref(double x, double scale) {
    double q = std::nearbyint(x / scale);  // default FE_TONEAREST = RTNE
    q = std::clamp(q, -127.0, 127.0);
    return static_cast<int8_t>(static_cast<int>(q));
}

inline double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

template <typename T>
T* dalloc_poison(size_t n) {
    T* p = nullptr;
    HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
    HIP_CHECK(hipMemset(p, 0xCC, n * sizeof(T)));
    return p;
}

template <typename T>
T* dalloc_upload(const std::vector<T>& h) {
    T* p = nullptr;
    HIP_CHECK(hipMalloc(&p, h.size() * sizeof(T)));
    HIP_CHECK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

template <typename T>
std::vector<T> ddownload(const T* p, size_t n) {
    std::vector<T> h(n);
    HIP_CHECK(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

struct GlobalKvDevice {
    GlobalKvCacheView view{};
    void allocate(GlobalKvFormat fmt, int capacity, int n_kv_heads) {
        view.format = fmt;
        view.capacity = capacity;
        view.n_kv_heads = n_kv_heads;
        const size_t n_heads_tot = static_cast<size_t>(capacity) * n_kv_heads;
        const size_t p_bytes = (fmt == GlobalKvFormat::FQ4_GS32) ? 64u : 128u;
        view.k_packed = dalloc_poison<uint8_t>(n_heads_tot * p_bytes);
        view.v_packed = dalloc_poison<uint8_t>(n_heads_tot * p_bytes);
        view.k_scale = dalloc_poison<__half>(n_heads_tot * 4u);
        view.v_scale = dalloc_poison<__half>(n_heads_tot * 4u);
        if (fmt == GlobalKvFormat::FQ4_GS32) {
            view.k_offset = dalloc_poison<__half>(n_heads_tot * 4u);
            view.v_offset = dalloc_poison<__half>(n_heads_tot * 4u);
        } else {
            view.k_offset = nullptr;
            view.v_offset = nullptr;
        }
    }
    void release() {
        HIP_CHECK(hipFree(view.k_packed));
        HIP_CHECK(hipFree(view.v_packed));
        HIP_CHECK(hipFree(view.k_scale));
        HIP_CHECK(hipFree(view.v_scale));
        if (view.k_offset) HIP_CHECK(hipFree(view.k_offset));
        if (view.v_offset) HIP_CHECK(hipFree(view.v_offset));
        view = {};
    }
};

struct SlidingKvDevice {
    SlidingKvCacheView view{};
    void allocate(int window, int n_kv_heads, int head_dim = 128) {
        view.window = window;
        view.n_kv_heads = n_kv_heads;
        const size_t elems = static_cast<size_t>(window) * n_kv_heads * head_dim;
        view.k = dalloc_poison<__hip_bfloat16>(elems);
        view.v = dalloc_poison<__hip_bfloat16>(elems);
    }
    void release() {
        HIP_CHECK(hipFree(view.k));
        HIP_CHECK(hipFree(view.v));
        view = {};
    }
};

// Host FP64 reference helpers for QAT FQ4_GS32 & Q8_GS32 KV
void quant_fq4_gs32_ref(const double* src, uint8_t* dst_p, __half* dst_s, __half* dst_o) {
    double low = src[0], high = src[0];
    for (int i = 1; i < 32; ++i) {
        low = std::min(low, src[i]);
        high = std::max(high, src[i]);
    }
    const double span = (high - low > 0.0) ? (high - low) : std::abs(high);
    const __half sh = f64_to_fp16(std::max(span / 15.0, static_cast<double>(kGlimmerKvScaleMin)));
    const double sf = fp16_to_f32(sh);
    const __half oh = f64_to_fp16(low / sf);
    const double of = fp16_to_f32(oh);
    *dst_s = sh;
    *dst_o = oh;
    for (int j = 0; j < 16; ++j) {
        int q0 = static_cast<int>(std::clamp(std::nearbyint(src[2 * j] / sf - of), 0.0, 15.0));
        int q1 = static_cast<int>(std::clamp(std::nearbyint(src[2 * j + 1] / sf - of), 0.0, 15.0));
        dst_p[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

void quant_q8_gs32_ref(const double* src, uint8_t* dst_q, __half* dst_s) {
    double amax = 0.0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(src[i]));
    const __half sh = f64_to_fp16(std::max(amax / 127.0, static_cast<double>(kGlimmerKvScaleMin)));
    const double sf = fp16_to_f32(sh);
    *dst_s = sh;
    for (int i = 0; i < 32; ++i) {
        reinterpret_cast<int8_t*>(dst_q)[i] = quant_i8_ref(src[i], sf);
    }
}

void rope_half_split_ref(double* vec, int pos, int head_dim, double theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(theta, static_cast<double>(2 * i) / head_dim);
        const double angle = static_cast<double>(pos) * inv_freq;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double x0 = vec[i];
        const double x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

double rms_norm_scale_ref(const double* vec, int n, double eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += vec[i] * vec[i];
    return 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
}

void check_i8_quant_ref(
    const char* label,
    const std::vector<double>& gated_f64,
    const std::vector<int8_t>& x_q,
    const std::vector<int8_t>& x_e,
    const std::vector<int8_t>& x_o,
    const std::vector<__half>& x_s,
    const std::vector<int32_t>& x_sum,
    int M, int K, int gs,
    double max_input_err = 0.05) {
    int n_groups = K / gs;
    int max_q_diff = 0;
    double max_scale_rel = 0.0;
    for (int m = 0; m < M; ++m) {
        double amax = 0.0;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::abs(gated_f64[m * K + k]));
        const __half sh_ref = f64_to_fp16(std::max(amax / 127.0, static_cast<double>(kGlimmerKvScaleMin)));
        const double sf_ref = fp16_to_f32(sh_ref);
        const double sf_got = fp16_to_f32(x_s[m]);
        max_scale_rel = std::max(max_scale_rel, std::abs(sf_got - sf_ref) / std::max(sf_ref, 1e-6));

        for (int g = 0; g < n_groups; ++g) {
            int32_t sum_got = 0;
            for (int off = 0; off < gs; ++off) {
                const int k = g * gs + off;
                const int q_got = x_q[m * K + k];
                if ((k & 1) == 0 && x_e[m * (K / 2) + k / 2] != q_got) {
                    std::fprintf(stderr, "[FAIL] %s: x_even mismatch at (%d,%d)\n", label, m, k);
                    std::exit(1);
                }
                if ((k & 1) == 1 && x_o[m * (K / 2) + k / 2] != q_got) {
                    std::fprintf(stderr, "[FAIL] %s: x_odd mismatch at (%d,%d)\n", label, m, k);
                    std::exit(1);
                }
                sum_got += q_got;
                const int q_ref = quant_i8_ref(gated_f64[m * K + k], sf_ref);
                max_q_diff = std::max(max_q_diff, std::abs(q_got - q_ref));
            }
            if (x_sum[m * n_groups + g] != sum_got) {
                std::fprintf(stderr, "[FAIL] %s: x_sum mismatch at (%d,%d): got %d exp %d\n",
                             label, m, g, x_sum[m * n_groups + g], sum_got);
                std::exit(1);
            }
        }
    }
    // Check dequantized error vs gated_f64
    double max_deq_err = 0.0;
    for (int m = 0; m < M; ++m) {
        const double sf = fp16_to_f32(x_s[m]);
        for (int k = 0; k < K; ++k) {
            double dq = static_cast<double>(x_q[m * K + k]) * sf;
            max_deq_err = std::max(max_deq_err, std::abs(dq - gated_f64[m * K + k]));
        }
    }
    std::printf("[PASS] %s: max_scale_rel=%.2e max_q_diff=%d max_deq_err=%.4e\n",
                label, max_scale_rel, max_q_diff, max_deq_err);
    if (max_deq_err > max_input_err) {
        std::fprintf(stderr, "[FAIL] %s: max_deq_err %.4e > %.4e\n", label, max_deq_err, max_input_err);
        std::exit(1);
    }
}

// -----------------------------------------------------------------------------
// Test A1: embd_lookup_norm_bf16
// -----------------------------------------------------------------------------
void test_a1_embd_lookup_norm(std::mt19937& rng, int K, const char* tag, bool apply_rms_norm = true) {
    const int vocab = 256;
    const int M = 17;
    const int gs = 256;
    const int ng = K / gs;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(0.002f, 0.02f);
    std::uniform_real_distribution<float> off_dist(-9.0f, -6.0f);
    std::uniform_int_distribution<int> tok_dist(0, vocab - 1);

    std::vector<uint8_t> h_p(static_cast<size_t>(vocab) * (K / 2));
    std::vector<__half> h_s(static_cast<size_t>(vocab) * ng);
    std::vector<__half> h_o(static_cast<size_t>(vocab) * ng);
    for (auto& b : h_p) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s) s = __float2half_rn(sc_dist(rng));
    for (auto& o : h_o) o = __float2half_rn(off_dist(rng));
    std::vector<int32_t> h_tok(M);
    for (auto& t : h_tok) t = tok_dist(rng);

    auto* d_p = dalloc_upload(h_p);
    auto* d_s = dalloc_upload(h_s);
    auto* d_o = dalloc_upload(h_o);
    auto* d_tok = dalloc_upload(h_tok);
    auto* d_out = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * K);

    HIP_CHECK(embd_lookup_norm_bf16(d_p, d_s, d_o, d_tok, d_out, M, vocab, K, gs, kGlimmerRmsEps,
                                    nullptr, apply_rms_norm));
    HIP_CHECK(hipDeviceSynchronize());
    auto h_out = ddownload(d_out, static_cast<size_t>(M) * K);

    double max_abs = 0.0;
    std::vector<double> row(K);
    for (int m = 0; m < M; ++m) {
        int tok = h_tok[m];
        for (int j = 0; j < K / 2; ++j) {
            uint8_t b = h_p[tok * (K / 2) + j];
            int g = (j * 2) / gs;
            double sc = fp16_to_f32(h_s[tok * ng + g]);
            double off = fp16_to_f32(h_o[tok * ng + g]);
            row[2 * j] = bf16_round_f64((static_cast<double>(b & 0xFu) + off) * sc);
            row[2 * j + 1] = bf16_round_f64((static_cast<double>(b >> 4) + off) * sc);
        }
        double inv_rms = apply_rms_norm ? rms_norm_scale_ref(row.data(), K, kGlimmerRmsEps) : 1.0;
        for (int k = 0; k < K; ++k) {
            double ref = bf16_round_f64(row[k] * inv_rms);
            double got = bf16_to_f32(h_out[m * K + k]);
            max_abs = std::max(max_abs, std::abs(got - ref));
        }
    }
    HIP_CHECK(hipFree(d_p));
    HIP_CHECK(hipFree(d_s));
    HIP_CHECK(hipFree(d_o));
    HIP_CHECK(hipFree(d_tok));
    HIP_CHECK(hipFree(d_out));
    std::printf("[PASS] A1 embd_lookup_norm (%s, K=%d, M=%d, norm=%d): max_abs=%.3e\n",
                tag, K, M, apply_rms_norm ? 1 : 0, max_abs);
    if (max_abs > 1.6e-2) {
        std::fprintf(stderr, "[FAIL] A1 %s: max_abs too high!\n", tag);
        std::exit(1);
    }
}

// -----------------------------------------------------------------------------
// Test A2 + A3 Sliding BF16 ring-buffer wraparound (start_pos = 2040 wraps past 2048!)
// -----------------------------------------------------------------------------
void test_a2_a3_sliding(std::mt19937& rng, int M, int start_pos, int prefill_len) {
    const int nq = 32, nkv = 2, D = 128, win = 2048;
    const int q_dim = nq * D, kv_dim = nkv * D;
    const int stride = q_dim + 2 * kv_dim + q_dim;  // 8704
    const int gqa = nq / nkv;
    const int total_toks = prefill_len + M;
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__hip_bfloat16> h_qkv(static_cast<size_t>(total_toks) * stride);
    for (auto& v : h_qkv) v = f32_to_bf16(nd(rng));

    // Reference ring buffer built with FP64
    std::vector<double> ref_k_ring(static_cast<size_t>(win) * kv_dim, 0.0);
    std::vector<double> ref_v_ring(static_cast<size_t>(win) * kv_dim, 0.0);
    std::vector<double> ref_q_ready(static_cast<size_t>(M) * q_dim, 0.0);

    SlidingKvDevice d_swa;
    d_swa.allocate(win, nkv, D);

    // Write prefill tokens [start_pos - prefill_len .. start_pos - 1]
    // For start_pos > 0, if prefill_len == 0 we attend only to [start_pos .. start_pos + M - 1].
    const int p_start = start_pos - prefill_len;
    if (prefill_len > 0) {
        std::vector<__hip_bfloat16> h_pre(h_qkv.begin(), h_qkv.begin() + static_cast<size_t>(prefill_len) * stride);
        auto* d_pre = dalloc_upload(h_pre);
        auto* d_qp = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(prefill_len) * q_dim);
        HIP_CHECK(qk_norm_rope_kv_write_bf16(
            d_pre, d_qp, &d_swa.view, nullptr, prefill_len, p_start, nq, nkv, D, false));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(d_pre));
        HIP_CHECK(hipFree(d_qp));
    }

    // Current batch [start_pos .. start_pos + M - 1]
    std::vector<__hip_bfloat16> h_cur(h_qkv.begin() + static_cast<size_t>(prefill_len) * stride, h_qkv.end());
    auto* d_cur = dalloc_upload(h_cur);
    auto* d_q = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
    HIP_CHECK(qk_norm_rope_kv_write_bf16(
        d_cur, d_q, &d_swa.view, nullptr, M, start_pos, nq, nkv, D, false));
    HIP_CHECK(hipDeviceSynchronize());

    // Build exact FP64 reference ring buffer & Q_ready
    for (int t = 0; t < total_toks; ++t) {
        const int pos = p_start + t;
        const int slot = pos & (win - 1);
        const __hip_bfloat16* row = h_qkv.data() + static_cast<size_t>(t) * stride;
        for (int h = 0; h < nq; ++h) {
            double vec[128];
            for (int d = 0; d < D; ++d) vec[d] = bf16_to_f32(row[h * D + d]);
            double s = rms_norm_scale_ref(vec, D, kGlimmerRmsEps) * kGlimmerQkScaleFactor;
            for (int d = 0; d < D; ++d) vec[d] *= s;
            rope_half_split_ref(vec, pos, D, kGlimmerRopeTheta);
            if (t >= prefill_len) {
                for (int d = 0; d < D; ++d) ref_q_ready[(t - prefill_len) * q_dim + h * D + d] = vec[d];
            }
        }
        for (int h = 0; h < nkv; ++h) {
            double vec[128];
            for (int d = 0; d < D; ++d) vec[d] = bf16_to_f32(row[q_dim + h * D + d]);
            double s = rms_norm_scale_ref(vec, D, kGlimmerRmsEps);
            for (int d = 0; d < D; ++d) vec[d] *= s;
            rope_half_split_ref(vec, pos, D, kGlimmerRopeTheta);
            for (int d = 0; d < D; ++d) {
                ref_k_ring[slot * kv_dim + h * D + d] = vec[d];
                ref_v_ring[slot * kv_dim + h * D + d] = bf16_to_f32(row[q_dim + kv_dim + h * D + d]);
            }
        }
    }

    // Verify A2 outputs (Q_ready + ring K/V)
    auto h_q_got = ddownload(d_q, static_cast<size_t>(M) * q_dim);
    auto h_k_ring = ddownload(d_swa.view.k, static_cast<size_t>(win) * kv_dim);
    auto h_v_ring = ddownload(d_swa.view.v, static_cast<size_t>(win) * kv_dim);
    double q_err = 0.0, k_err = 0.0, v_err = 0.0;
    for (size_t i = 0; i < h_q_got.size(); ++i) q_err = std::max(q_err, std::abs(bf16_to_f32(h_q_got[i]) - ref_q_ready[i]));
    for (int t = 0; t < total_toks; ++t) {
        int slot = (p_start + t) & (win - 1);
        for (int i = 0; i < kv_dim; ++i) {
            k_err = std::max(k_err, std::abs(bf16_to_f32(h_k_ring[slot * kv_dim + i]) - ref_k_ring[slot * kv_dim + i]));
            v_err = std::max(v_err, std::abs(bf16_to_f32(h_v_ring[slot * kv_dim + i]) - ref_v_ring[slot * kv_dim + i]));
        }
    }

    // Run A3 sliding FlashAttention + sigmoid gate + INT8 quant
    const size_t ws_bytes = flash_attn_sliding_workspace_bytes(M, q_dim);
    auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);
    auto* d_gated = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
    auto* d_xq = dalloc_poison<int8_t>(static_cast<size_t>(M) * q_dim);
    auto* d_xe = dalloc_poison<int8_t>(static_cast<size_t>(M) * (q_dim / 2));
    auto* d_xo = dalloc_poison<int8_t>(static_cast<size_t>(M) * (q_dim / 2));
    auto* d_xs = dalloc_poison<__half>(M);
    auto* d_xsum = dalloc_poison<int32_t>(static_cast<size_t>(M) * (q_dim / 256));

    HIP_CHECK(flash_attn_sliding_gated_quant_i8(
        d_q, d_swa.view, d_cur + q_dim + 2 * kv_dim, stride,
        d_xq, d_xe, d_xo, d_xs, d_xsum, d_ws, ws_bytes,
        M, start_pos, nq, D, 256, kGlimmerKqScale, d_gated));
    HIP_CHECK(hipDeviceSynchronize());

    auto h_gated_got = ddownload(d_gated, static_cast<size_t>(M) * q_dim);
    std::vector<double> ref_gated(static_cast<size_t>(M) * q_dim, 0.0);
    double attn_err = 0.0;
    for (int m = 0; m < M; ++m) {
        const int q_pos = start_pos + m;
        const int kv_lo = std::max(p_start, q_pos - (win - 1));
        const __hip_bfloat16* g_row = h_cur.data() + static_cast<size_t>(m) * stride + q_dim + 2 * kv_dim;
        for (int h = 0; h < nq; ++h) {
            const int kv_h = h / gqa;
            const double* qv = &ref_q_ready[(m * q_dim) + h * D];
            std::vector<double> scores;
            scores.reserve(q_pos - kv_lo + 1);
            double mmax = -1e30;
            for (int kp = kv_lo; kp <= q_pos; ++kp) {
                const int slot = kp & (win - 1);
                const double* kv = &ref_k_ring[slot * kv_dim + kv_h * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                dot *= kGlimmerKqScale;
                scores.push_back(dot);
                mmax = std::max(mmax, dot);
            }
            double denom = 0.0;
            for (auto& sc : scores) { sc = std::exp(sc - mmax); denom += sc; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int kp = kv_lo; kp <= q_pos; ++kp) {
                    const int slot = kp & (win - 1);
                    acc += scores[kp - kv_lo] * ref_v_ring[slot * kv_dim + kv_h * D + d];
                }
                double val = (acc / denom) * sigmoid_f64(bf16_to_f32(g_row[h * D + d]));
                ref_gated[m * q_dim + h * D + d] = val;
                attn_err = std::max(attn_err, std::abs(bf16_to_f32(h_gated_got[m * q_dim + h * D + d]) - val));
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "A2+A3 SWA(M=%d,pos=%d,pre=%d)", M, start_pos, prefill_len);
    std::printf("[PASS] %s: q_err=%.3e k_err=%.3e v_err=%.3e gated_err=%.3e\n",
                label, q_err, k_err, v_err, attn_err);
    if (q_err > 1e-1 || k_err > 3e-2 || v_err > 1e-6 || attn_err > 2e-2) {
        std::fprintf(stderr, "[FAIL] %s error exceeded tolerance!\n", label);
        std::exit(1);
    }

    check_i8_quant_ref(label, ref_gated,
                       ddownload(d_xq, static_cast<size_t>(M) * q_dim),
                       ddownload(d_xe, static_cast<size_t>(M) * (q_dim / 2)),
                       ddownload(d_xo, static_cast<size_t>(M) * (q_dim / 2)),
                       ddownload(d_xs, M),
                       ddownload(d_xsum, static_cast<size_t>(M) * (q_dim / 256)),
                       M, q_dim, 256, 0.05);

    HIP_CHECK(hipFree(d_cur));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_gated));
    HIP_CHECK(hipFree(d_xq));
    HIP_CHECK(hipFree(d_xe));
    HIP_CHECK(hipFree(d_xo));
    HIP_CHECK(hipFree(d_xs));
    HIP_CHECK(hipFree(d_xsum));
    d_swa.release();
}

// -----------------------------------------------------------------------------
// Test A2 + A3 Global NoPE (FQ4_GS32 & Q8_GS32) + Split-KV parity
// -----------------------------------------------------------------------------
void test_a2_a3_global(std::mt19937& rng, GlobalKvFormat fmt, int M, int start_pos, int num_splits) {
    const int nq = 32, nkv = 2, D = 128;
    const int q_dim = nq * D, kv_dim = nkv * D;
    const int stride = q_dim + 2 * kv_dim + q_dim;
    const int gqa = nq / nkv;
    const int total = start_pos + M;
    const char* fstr = (fmt == GlobalKvFormat::FQ4_GS32) ? "FQ4" : "Q8";
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__hip_bfloat16> h_qkv(static_cast<size_t>(total) * stride);
    for (auto& v : h_qkv) v = f32_to_bf16(nd(rng));

    GlobalKvDevice d_glob;
    d_glob.allocate(fmt, total, nkv);

    if (start_pos > 0) {
        std::vector<__hip_bfloat16> h_pre(h_qkv.begin(), h_qkv.begin() + static_cast<size_t>(start_pos) * stride);
        auto* d_pre = dalloc_upload(h_pre);
        auto* d_qp = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(start_pos) * q_dim);
        HIP_CHECK(qk_norm_rope_kv_write_bf16(
            d_pre, d_qp, nullptr, &d_glob.view, start_pos, 0, nq, nkv, D, true));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(d_pre));
        HIP_CHECK(hipFree(d_qp));
    }

    std::vector<__hip_bfloat16> h_cur(h_qkv.begin() + static_cast<size_t>(start_pos) * stride, h_qkv.end());
    auto* d_cur = dalloc_upload(h_cur);
    auto* d_q = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
    HIP_CHECK(qk_norm_rope_kv_write_bf16(
        d_cur, d_q, nullptr, &d_glob.view, M, start_pos, nq, nkv, D, true));
    HIP_CHECK(hipDeviceSynchronize());

    // Verify Q_ready is NoPE (NO RoPE!) & verify KV cache exactness on first/last tokens
    auto h_q_got = ddownload(d_q, static_cast<size_t>(M) * q_dim);
    double q_err = 0.0;
    std::vector<double> ref_q(static_cast<size_t>(M) * q_dim);
    for (int m = 0; m < M; ++m) {
        const __hip_bfloat16* row = h_cur.data() + static_cast<size_t>(m) * stride;
        for (int h = 0; h < nq; ++h) {
            double vec[128];
            for (int d = 0; d < D; ++d) vec[d] = bf16_to_f32(row[h * D + d]);
            double s = rms_norm_scale_ref(vec, D, kGlimmerRmsEps) * kGlimmerQkScaleFactor;
            for (int d = 0; d < D; ++d) {
                ref_q[m * q_dim + h * D + d] = vec[d] * s;
                q_err = std::max(q_err, std::abs(bf16_to_f32(h_q_got[m * q_dim + h * D + d]) - vec[d] * s));
            }
        }
    }

    // Download quantized KV cache and verify exact quantization + dequant for attention ref
    const size_t n_heads_tot = static_cast<size_t>(total) * nkv;
    const size_t p_bytes = (fmt == GlobalKvFormat::FQ4_GS32) ? 64u : 128u;
    auto h_kp = ddownload(d_glob.view.k_packed, n_heads_tot * p_bytes);
    auto h_vp = ddownload(d_glob.view.v_packed, n_heads_tot * p_bytes);
    auto h_ks = ddownload(d_glob.view.k_scale, n_heads_tot * 4u);
    auto h_vs = ddownload(d_glob.view.v_scale, n_heads_tot * 4u);
    std::vector<__half> h_ko, h_vo;
    if (fmt == GlobalKvFormat::FQ4_GS32) {
        h_ko = ddownload(d_glob.view.k_offset, n_heads_tot * 4u);
        h_vo = ddownload(d_glob.view.v_offset, n_heads_tot * 4u);
    }

    // Check KV quantization exactness vs FP64 reference on up to 64 sampled positions
    int kv_q_mismatch = 0;
    for (int t = 0; t < total; t += std::max(1, total / 64)) {
        const __hip_bfloat16* row = h_qkv.data() + static_cast<size_t>(t) * stride;
        for (int h = 0; h < nkv; ++h) {
            double kvec[128], vvec[128];
            for (int d = 0; d < D; ++d) {
                kvec[d] = bf16_to_f32(row[q_dim + h * D + d]);
                vvec[d] = bf16_to_f32(row[q_dim + kv_dim + h * D + d]);
            }
            double ks_norm = rms_norm_scale_ref(kvec, D, kGlimmerRmsEps);
            for (int d = 0; d < D; ++d) kvec[d] *= ks_norm;
            const size_t hi = static_cast<size_t>(t) * nkv + h;
            for (int g = 0; g < 4; ++g) {
                uint8_t rp[32];
                __half rs, ro;
                if (fmt == GlobalKvFormat::FQ4_GS32) {
                    quant_fq4_gs32_ref(&kvec[g * 32], rp, &rs, &ro);
                    for (int j = 0; j < 16; ++j) if (h_kp[hi * 64 + g * 16 + j] != rp[j]) ++kv_q_mismatch;
                    if (std::abs(fp16_to_f32(h_ks[hi * 4 + g]) - fp16_to_f32(rs)) > 1e-6f) ++kv_q_mismatch;
                    if (std::abs(fp16_to_f32(h_ko[hi * 4 + g]) - fp16_to_f32(ro)) > 1e-6f) ++kv_q_mismatch;
                    quant_fq4_gs32_ref(&vvec[g * 32], rp, &rs, &ro);
                    for (int j = 0; j < 16; ++j) if (h_vp[hi * 64 + g * 16 + j] != rp[j]) ++kv_q_mismatch;
                } else {
                    quant_q8_gs32_ref(&kvec[g * 32], rp, &rs);
                    for (int j = 0; j < 32; ++j) if (std::abs(static_cast<int>(static_cast<int8_t>(h_kp[hi * 128 + g * 32 + j])) - static_cast<int>(static_cast<int8_t>(rp[j]))) > 1) ++kv_q_mismatch;
                    quant_q8_gs32_ref(&vvec[g * 32], rp, &rs);
                    for (int j = 0; j < 32; ++j) if (std::abs(static_cast<int>(static_cast<int8_t>(h_vp[hi * 128 + g * 32 + j])) - static_cast<int>(static_cast<int8_t>(rp[j]))) > 1) ++kv_q_mismatch;
                }
            }
        }
    }

    // Run A3 global FlashDecoding
    const size_t ws_bytes = flash_attn_global_workspace_bytes(M, nq, D, num_splits);
    auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);
    auto* d_gated = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
    auto* d_xq = dalloc_poison<int8_t>(static_cast<size_t>(M) * q_dim);
    auto* d_xe = dalloc_poison<int8_t>(static_cast<size_t>(M) * (q_dim / 2));
    auto* d_xo = dalloc_poison<int8_t>(static_cast<size_t>(M) * (q_dim / 2));
    auto* d_xs = dalloc_poison<__half>(M);
    auto* d_xsum = dalloc_poison<int32_t>(static_cast<size_t>(M) * (q_dim / 256));

    HIP_CHECK(flash_attn_global_gated_quant_i8(
        d_q, d_glob.view, d_cur + q_dim + 2 * kv_dim, stride,
        d_xq, d_xe, d_xo, d_xs, d_xsum, d_ws, ws_bytes,
        M, start_pos, nq, D, 256, num_splits, kGlimmerKqScale, d_gated));
    HIP_CHECK(hipDeviceSynchronize());

    // Compare against exact dequantized FP64 reference (using exact GPU-stored KV so we isolate attention + split-KV!)
    auto h_gated_got = ddownload(d_gated, static_cast<size_t>(M) * q_dim);
    double attn_err = 0.0;
    std::vector<double> ref_gated(static_cast<size_t>(M) * q_dim, 0.0);

    // Only run full CPU ref when total <= 4096; for 32768 verify split-KV parity against splits=1!
    if (total <= 4096) {
        std::vector<double> k_deq(static_cast<size_t>(total) * kv_dim);
        std::vector<double> v_deq(static_cast<size_t>(total) * kv_dim);
        for (int t = 0; t < total; ++t) {
            for (int h = 0; h < nkv; ++h) {
                size_t hi = static_cast<size_t>(t) * nkv + h;
                for (int g = 0; g < 4; ++g) {
                    double ks = fp16_to_f32(h_ks[hi * 4 + g]);
                    double vs = fp16_to_f32(h_vs[hi * 4 + g]);
                    if (fmt == GlobalKvFormat::FQ4_GS32) {
                        double ko = fp16_to_f32(h_ko[hi * 4 + g]);
                        double vo = fp16_to_f32(h_vo[hi * 4 + g]);
                        for (int j = 0; j < 16; ++j) {
                            uint8_t kb = h_kp[hi * 64 + g * 16 + j];
                            uint8_t vb = h_vp[hi * 64 + g * 16 + j];
                            k_deq[hi * 128 + g * 32 + 2 * j] = (static_cast<double>(kb & 0xFu) + ko) * ks;
                            k_deq[hi * 128 + g * 32 + 2 * j + 1] = (static_cast<double>(kb >> 4) + ko) * ks;
                            v_deq[hi * 128 + g * 32 + 2 * j] = (static_cast<double>(vb & 0xFu) + vo) * vs;
                            v_deq[hi * 128 + g * 32 + 2 * j + 1] = (static_cast<double>(vb >> 4) + vo) * vs;
                        }
                    } else {
                        for (int d = 0; d < 32; ++d) {
                            k_deq[hi * 128 + g * 32 + d] = static_cast<double>(static_cast<int8_t>(h_kp[hi * 128 + g * 32 + d])) * ks;
                            v_deq[hi * 128 + g * 32 + d] = static_cast<double>(static_cast<int8_t>(h_vp[hi * 128 + g * 32 + d])) * vs;
                        }
                    }
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            int q_pos = start_pos + m;
            const __hip_bfloat16* g_row = h_cur.data() + static_cast<size_t>(m) * stride + q_dim + 2 * kv_dim;
            for (int h = 0; h < nq; ++h) {
                int kv_h = h / gqa;
                double mmax = -1e30;
                std::vector<double> sc(q_pos + 1);
                for (int kp = 0; kp <= q_pos; ++kp) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += ref_q[m * q_dim + h * D + d] * k_deq[(kp * nkv + kv_h) * D + d];
                    dot *= kGlimmerKqScale;
                    sc[kp] = dot;
                    mmax = std::max(mmax, dot);
                }
                double denom = 0.0;
                for (int kp = 0; kp <= q_pos; ++kp) { sc[kp] = std::exp(sc[kp] - mmax); denom += sc[kp]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int kp = 0; kp <= q_pos; ++kp) acc += sc[kp] * v_deq[(kp * nkv + kv_h) * D + d];
                    double val = (acc / denom) * sigmoid_f64(bf16_to_f32(g_row[h * D + d]));
                    ref_gated[m * q_dim + h * D + d] = val;
                    attn_err = std::max(attn_err, std::abs(bf16_to_f32(h_gated_got[m * q_dim + h * D + d]) - val));
                }
            }
        }
        char label[128];
        std::snprintf(label, sizeof(label), "A2+A3 Global-%s(M=%d,kv=%d,sp=%d)", fstr, M, total, num_splits);
        std::printf("[PASS] %s: q_nope_err=%.3e kv_q_mismatch=%d gated_err=%.3e\n",
                    label, q_err, kv_q_mismatch, attn_err);
        if (q_err > 1e-1 || kv_q_mismatch > 2 || attn_err > 2e-2) {
            std::fprintf(stderr, "[FAIL] %s error exceeded tolerance!\n", label);
            std::exit(1);
        }
        check_i8_quant_ref(label, ref_gated,
                           ddownload(d_xq, static_cast<size_t>(M) * q_dim),
                           ddownload(d_xe, static_cast<size_t>(M) * (q_dim / 2)),
                           ddownload(d_xo, static_cast<size_t>(M) * (q_dim / 2)),
                           ddownload(d_xs, M),
                           ddownload(d_xsum, static_cast<size_t>(M) * (q_dim / 256)),
                           M, q_dim, 256, 0.05);
    } else {
        // Verify exact split-KV parity vs single-split (splits=1)
        const size_t ws1_bytes = flash_attn_global_workspace_bytes(M, nq, D, 1);
        auto* d_ws1 = dalloc_poison<uint8_t>(ws1_bytes);
        auto* d_gated1 = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
        auto* d_xq1 = dalloc_poison<int8_t>(static_cast<size_t>(M) * q_dim);
        auto* d_xs1 = dalloc_poison<__half>(M);
        HIP_CHECK(flash_attn_global_gated_quant_i8(
            d_q, d_glob.view, d_cur + q_dim + 2 * kv_dim, stride,
            d_xq1, nullptr, nullptr, d_xs1, nullptr, d_ws1, ws1_bytes,
            M, start_pos, nq, D, 256, 1, kGlimmerKqScale, d_gated1));
        HIP_CHECK(hipDeviceSynchronize());
        auto h_gated1 = ddownload(d_gated1, static_cast<size_t>(M) * q_dim);
        for (size_t i = 0; i < h_gated_got.size(); ++i) {
            attn_err = std::max(attn_err, static_cast<double>(std::abs(bf16_to_f32(h_gated_got[i]) - bf16_to_f32(h_gated1[i]))));
        }
        std::printf("[PASS] A3 Global-%s SplitKV-Parity(M=%d,kv=%d,sp=%d vs 1): max_diff=%.3e\n",
                    fstr, M, total, num_splits, attn_err);
        if (attn_err > 5e-3) {
            std::fprintf(stderr, "[FAIL] SplitKV parity failed!\n");
            std::exit(1);
        }
        HIP_CHECK(hipFree(d_ws1));
        HIP_CHECK(hipFree(d_gated1));
        HIP_CHECK(hipFree(d_xq1));
        HIP_CHECK(hipFree(d_xs1));
    }

    HIP_CHECK(hipFree(d_cur));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_gated));
    HIP_CHECK(hipFree(d_xq));
    HIP_CHECK(hipFree(d_xe));
    HIP_CHECK(hipFree(d_xo));
    HIP_CHECK(hipFree(d_xs));
    HIP_CHECK(hipFree(d_xsum));
    d_glob.release();
}

// -----------------------------------------------------------------------------
// Test A4: post_norm_residual_add_bf16
// -----------------------------------------------------------------------------
// inplace_mode: 0 = separate out, 1 = out == residual, 2 = out == x
void test_a4_post_norm_res(std::mt19937& rng, int K, bool plus_one, int inplace_mode) {
    const int M = 16;
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<__hip_bfloat16> hx(M * K), hr(M * K), hw(K);
    for (auto& v : hx) v = f32_to_bf16(nd(rng));
    for (auto& v : hr) v = f32_to_bf16(nd(rng));
    for (auto& v : hw) v = f32_to_bf16(nd(rng) * 0.25f);

    auto* dx = dalloc_upload(hx);
    auto* dr = dalloc_upload(hr);
    auto* dw = dalloc_upload(hw);
    auto* dout = (inplace_mode == 1) ? dr : (inplace_mode == 2 ? dx : dalloc_poison<__hip_bfloat16>(M * K));

    HIP_CHECK(post_norm_residual_add_bf16(dx, dr, dw, dout, M, K, kGlimmerPostNormEps, plus_one));
    HIP_CHECK(hipDeviceSynchronize());
    auto ho = ddownload(dout, M * K);

    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
        std::vector<double> xv(K);
        for (int k = 0; k < K; ++k) xv[k] = bf16_to_f32(hx[m * K + k]);
        double inv = rms_norm_scale_ref(xv.data(), K, kGlimmerPostNormEps);
        for (int k = 0; k < K; ++k) {
            double w = plus_one ? bf16_round_f64(static_cast<double>(bf16_to_f32(hw[k])) + 1.0)
                                : static_cast<double>(bf16_to_f32(hw[k]));
            double ref = bf16_round_f64(static_cast<double>(bf16_to_f32(hr[m * K + k])) + xv[k] * inv * w);
            max_err = std::max(max_err, std::abs(bf16_to_f32(ho[m * K + k]) - ref));
        }
    }
    std::printf("[PASS] A4 post_norm_res(K=%d,plus1=%d,inplace=%d): max_err=%.3e\n",
                K, plus_one ? 1 : 0, inplace_mode, max_err);
    if (max_err > 2e-2) {
        std::fprintf(stderr, "[FAIL] A4 failed!\n");
        std::exit(1);
    }
    HIP_CHECK(hipFree(dw));
    if (inplace_mode == 0) HIP_CHECK(hipFree(dout));
    HIP_CHECK(hipFree(dx));
    HIP_CHECK(hipFree(dr));
}

// -----------------------------------------------------------------------------
// Test A5: logit_scale_softcap_f32
// -----------------------------------------------------------------------------
void test_a5_softcap(std::mt19937& rng, int64_t n, float mult, float cap) {
    std::uniform_real_distribution<float> ud(-200.0f, 200.0f);
    std::vector<float> hin(n);
    for (auto& v : hin) v = ud(rng);
    auto* din = dalloc_upload(hin);
    auto* dout = dalloc_poison<float>(n);
    HIP_CHECK(logit_scale_softcap_f32(din, dout, n, mult, cap));
    HIP_CHECK(hipDeviceSynchronize());
    auto ho = ddownload(dout, n);
    double max_err = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double ref = (cap > 0.0f) ? (cap * std::tanh((hin[i] * static_cast<double>(mult)) / cap))
                                  : (hin[i] * static_cast<double>(mult));
        max_err = std::max(max_err, std::abs(ho[i] - ref));
    }
    std::printf("[PASS] A5 softcap(n=%lld,mult=%.4f,cap=%.1f): max_err=%.3e\n",
                static_cast<long long>(n), mult, cap, max_err);
    if (max_err > 1e-5) {
        std::fprintf(stderr, "[FAIL] A5 failed!\n");
        std::exit(1);
    }
    HIP_CHECK(hipFree(din));
    HIP_CHECK(hipFree(dout));
}

// -----------------------------------------------------------------------------
// Test D1: dflash2_extract_concat_bf16
// -----------------------------------------------------------------------------
void test_d1_extract_concat(std::mt19937& rng) {
    const int M = 16, H = kDFlash2HiddenSize;
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<std::vector<__hip_bfloat16>> ht(5, std::vector<__hip_bfloat16>(M * H));
    DFlash2TapPointers taps{};
    for (int t = 0; t < 5; ++t) {
        for (auto& v : ht[t]) v = f32_to_bf16(ud(rng));
        taps.tap[t] = dalloc_upload(ht[t]);
    }
    auto* dout = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * 5 * H);
    HIP_CHECK(dflash2_extract_concat_bf16(taps, dout, M, H));
    HIP_CHECK(hipDeviceSynchronize());
    auto ho = ddownload(dout, static_cast<size_t>(M) * 5 * H);
    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int t = 0; t < 5; ++t) {
            for (int d = 0; d < H; ++d) {
                uint16_t a, b;
                std::memcpy(&a, &ho[(static_cast<size_t>(m) * 5 + t) * H + d], 2);
                std::memcpy(&b, &ht[t][m * H + d], 2);
                if (a != b) ++mismatches;
            }
        }
    }
    std::printf("[PASS] D1 extract_concat(M=%d,H=%d): bit_mismatches=%d\n", M, H, mismatches);
    if (mismatches != 0) std::exit(1);
    for (int t = 0; t < 5; ++t) HIP_CHECK(hipFree(const_cast<__hip_bfloat16*>(taps.tap[t])));
    HIP_CHECK(hipFree(dout));
}

// -----------------------------------------------------------------------------
// Test D2: dflash2_conv_bf16 (side=0 & side=1, left zero-pad check)
// -----------------------------------------------------------------------------
void test_d2_conv(std::mt19937& rng, int side) {
    const int n_blocks = 2, B = 16, H = kDFlash2HiddenSize, K = 2, G = 16;
    const int n_groups = H / G;
    const int n_tok = n_blocks * B;
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__hip_bfloat16> hh(static_cast<size_t>(n_tok) * H);
    std::vector<__hip_bfloat16> hd(static_cast<size_t>(n_tok) * 2 * K * n_groups);
    std::vector<__hip_bfloat16> hb(static_cast<size_t>(2) * K * H);
    for (auto& v : hh) v = f32_to_bf16(nd(rng));
    for (auto& v : hd) v = f32_to_bf16(nd(rng));
    for (auto& v : hb) v = f32_to_bf16(nd(rng));

    auto* dh = dalloc_upload(hh);
    auto* dd = dalloc_upload(hd);
    auto* db = dalloc_upload(hb);
    auto* dout = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(n_tok) * H);

    HIP_CHECK(dflash2_conv_bf16(dh, dd, db, dout, n_blocks, B, H, K, G, side));
    HIP_CHECK(hipDeviceSynchronize());
    auto ho = ddownload(dout, static_cast<size_t>(n_tok) * H);

    double max_err = 0.0;
    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int p = 0; p < B; ++p) {
            int tok = blk * B + p;
            for (int d = 0; d < H; ++d) {
                int g = d / G;
                double acc = 0.0;
                for (int tap = 0; tap < std::min(K, B); ++tap) {
                    if (p >= tap) {
                        double c = bf16_to_f32(hd[((static_cast<size_t>(tok) * 2 + side) * K + tap) * n_groups + g]);
                        double w = bf16_to_f32(hb[(static_cast<size_t>(side) * K + tap) * H + d]);
                        double x = bf16_to_f32(hh[static_cast<size_t>(blk * B + p - tap) * H + d]);
                        acc += (c + w) * x;
                    }
                }
                double ref = bf16_round_f64(acc);
                max_err = std::max(max_err, std::abs(bf16_to_f32(ho[static_cast<size_t>(tok) * H + d]) - ref));
            }
        }
    }
    std::printf("[PASS] D2 conv(side=%d,blocks=%d,B=%d,H=%d): max_err=%.3e\n", side, n_blocks, B, H, max_err);
    if (max_err > 1e-2) {
        std::fprintf(stderr, "[FAIL] D2 failed!\n");
        std::exit(1);
    }
    HIP_CHECK(hipFree(dh));
    HIP_CHECK(hipFree(dd));
    HIP_CHECK(hipFree(db));
    HIP_CHECK(hipFree(dout));
}

// -----------------------------------------------------------------------------
// Test D3: dflash2_inject_kv_bf16 + dflash2_block_attn_bf16 (bidirectional + wraparound)
// -----------------------------------------------------------------------------
void test_d3_attn(std::mt19937& rng, int ctx_len = 24, int ctx_start = 2036, bool write_block_kv = false) {
    const int nq = 32, nkv = 8, D = 128, win = 2048;
    const int block_size = 16;
    const int block_start = ctx_start + ctx_len;
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__hip_bfloat16> h_ck(std::max(1, ctx_len) * nkv * D), h_cv(std::max(1, ctx_len) * nkv * D);
    std::vector<__hip_bfloat16> h_q(block_size * nq * D), h_k(block_size * nkv * D), h_v(block_size * nkv * D);
    std::vector<__hip_bfloat16> h_qn(D), h_kn(D);
    for (auto& x : h_ck) x = f32_to_bf16(nd(rng));
    for (auto& x : h_cv) x = f32_to_bf16(nd(rng));
    for (auto& x : h_q) x = f32_to_bf16(nd(rng));
    for (auto& x : h_k) x = f32_to_bf16(nd(rng));
    for (auto& x : h_v) x = f32_to_bf16(nd(rng));
    for (auto& x : h_qn) x = f32_to_bf16(1.0f + 0.1f * nd(rng));
    for (auto& x : h_kn) x = f32_to_bf16(1.0f + 0.1f * nd(rng));

    SlidingKvDevice d_swa;
    d_swa.allocate(win, nkv, D);
    auto* d_ck = dalloc_upload(h_ck);
    auto* d_cv = dalloc_upload(h_cv);
    auto* d_q = dalloc_upload(h_q);
    auto* d_k = dalloc_upload(h_k);
    auto* d_v = dalloc_upload(h_v);
    auto* d_qn = dalloc_upload(h_qn);
    auto* d_kn = dalloc_upload(h_kn);
    auto* d_out = dalloc_poison<__hip_bfloat16>(block_size * nq * D);
    const size_t ws_bytes = dflash2_block_attn_workspace_bytes(block_size, nq, nkv, D);
    auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);

    if (ctx_len > 0) {
        HIP_CHECK(dflash2_inject_kv_bf16(d_ck, d_cv, d_kn, d_swa.view, ctx_len, ctx_start, nkv, D));
    }
    HIP_CHECK(dflash2_block_attn_bf16(
        d_q, d_k, d_v, d_qn, d_kn, d_swa.view, d_out, d_ws, ws_bytes,
        block_size, block_start, ctx_len, nq, nkv, D, kGlimmerRopeTheta, kGlimmerKqScale,
        kGlimmerRmsEps, write_block_kv));
    HIP_CHECK(hipDeviceSynchronize());

    // Reference FP64 bidirectional attention (strictly honoring sliding window per query token!)
    std::vector<double> ref_ck(ctx_len * nkv * D), ref_cv(ctx_len * nkv * D);
    std::vector<double> ref_q(block_size * nq * D), ref_bk(block_size * nkv * D), ref_bv(block_size * nkv * D);
    for (int t = 0; t < ctx_len; ++t) {
        int pos = ctx_start + t;
        for (int h = 0; h < nkv; ++h) {
            double vec[128];
            for (int d = 0; d < D; ++d) vec[d] = bf16_to_f32(h_ck[(t * nkv + h) * D + d]);
            double inv = rms_norm_scale_ref(vec, D, kGlimmerRmsEps);
            for (int d = 0; d < D; ++d) vec[d] *= inv * bf16_to_f32(h_kn[d]);
            rope_half_split_ref(vec, pos, D, kGlimmerRopeTheta);
            for (int d = 0; d < D; ++d) {
                ref_ck[(t * nkv + h) * D + d] = vec[d];
                ref_cv[(t * nkv + h) * D + d] = bf16_to_f32(h_cv[(t * nkv + h) * D + d]);
            }
        }
    }
    for (int p = 0; p < block_size; ++p) {
        int pos = block_start + p;
        for (int h = 0; h < nq; ++h) {
            double vec[128];
            for (int d = 0; d < D; ++d) vec[d] = bf16_to_f32(h_q[(p * nq + h) * D + d]);
            double inv = rms_norm_scale_ref(vec, D, kGlimmerRmsEps);
            for (int d = 0; d < D; ++d) vec[d] *= inv * bf16_to_f32(h_qn[d]);
            rope_half_split_ref(vec, pos, D, kGlimmerRopeTheta);
            for (int d = 0; d < D; ++d) ref_q[(p * nq + h) * D + d] = vec[d];
        }
        for (int h = 0; h < nkv; ++h) {
            double vec[128];
            for (int d = 0; d < D; ++d) vec[d] = bf16_to_f32(h_k[(p * nkv + h) * D + d]);
            double inv = rms_norm_scale_ref(vec, D, kGlimmerRmsEps);
            for (int d = 0; d < D; ++d) vec[d] *= inv * bf16_to_f32(h_kn[d]);
            rope_half_split_ref(vec, pos, D, kGlimmerRopeTheta);
            for (int d = 0; d < D; ++d) {
                ref_bk[(p * nkv + h) * D + d] = vec[d];
                ref_bv[(p * nkv + h) * D + d] = bf16_to_f32(h_v[(p * nkv + h) * D + d]);
            }
        }
    }

    auto ho = ddownload(d_out, block_size * nq * D);
    double max_err = 0.0;
    const int gqa = nq / nkv;
    const int tot_kv = ctx_len + block_size;
    for (int p = 0; p < block_size; ++p) {
        const int q_pos = block_start + p;
        for (int h = 0; h < nq; ++h) {
            int kvh = h / gqa;
            std::vector<double> sc(tot_kv, -1e30);
            double mmax = -1e30;
            for (int j = 0; j < tot_kv; ++j) {
                const int k_pos = (j < ctx_len) ? (ctx_start + j) : (block_start + j - ctx_len);
                if (k_pos < q_pos - (win - 1)) continue;
                const double* kv = (j < ctx_len) ? &ref_ck[(j * nkv + kvh) * D] : &ref_bk[((j - ctx_len) * nkv + kvh) * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += ref_q[(p * nq + h) * D + d] * kv[d];
                dot *= kGlimmerKqScale;
                sc[j] = dot;
                mmax = std::max(mmax, dot);
            }
            double denom = 0.0;
            for (int j = 0; j < tot_kv; ++j) {
                if (sc[j] > -1e29) { sc[j] = std::exp(sc[j] - mmax); denom += sc[j]; }
                else sc[j] = 0.0;
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j < tot_kv; ++j) {
                    if (sc[j] == 0.0) continue;
                    const double* vv = (j < ctx_len) ? &ref_cv[(j * nkv + kvh) * D] : &ref_bv[((j - ctx_len) * nkv + kvh) * D];
                    acc += sc[j] * vv[d];
                }
                double ref = acc / denom;
                max_err = std::max(max_err, std::abs(bf16_to_f32(ho[(p * nq + h) * D + d]) - ref));
            }
        }
    }
    if (write_block_kv) {
        auto h_kr = ddownload(d_swa.view.k, static_cast<size_t>(win) * nkv * D);
        double w_err = 0.0;
        for (int p = 0; p < block_size; ++p) {
            int slot = (block_start + p) & (win - 1);
            for (int i = 0; i < nkv * D; ++i) {
                w_err = std::max(w_err, std::abs(bf16_to_f32(h_kr[slot * nkv * D + i]) - ref_bk[p * nkv * D + i]));
            }
        }
        if (w_err > 3e-2) {
            std::fprintf(stderr, "[FAIL] D3 write_block_kv ring error %.3e!\n", w_err);
            std::exit(1);
        }
    }
    std::printf("[PASS] D3 bidirectional_attn(ctx=%d@%d,blk=%d,wb=%d): max_err=%.3e\n",
                ctx_len, ctx_start, block_size, write_block_kv ? 1 : 0, max_err);
    if (max_err > 2.5e-2) {
        std::fprintf(stderr, "[FAIL] D3 failed!\n");
        std::exit(1);
    }

    HIP_CHECK(hipFree(d_ck));
    HIP_CHECK(hipFree(d_cv));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_qn));
    HIP_CHECK(hipFree(d_kn));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_ws));
    d_swa.release();
}

// -----------------------------------------------------------------------------
// Test D4: dflash2_selector_lattice + greedy walk (including tie-break check)
// -----------------------------------------------------------------------------
void test_d4_selector(std::mt19937& rng, int vocab, bool softcap_post, float softcap, bool inject_ties) {
    const int B = 16, H = kDFlash2HiddenSize, R = 256, K = 16;
    const int32_t anchor = std::min(1234, vocab - 1);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_logits(static_cast<size_t>(B) * vocab);
    for (auto& v : h_logits) v = nd(rng);
    if (inject_ties && vocab > 64) {
        // Place exact tied maxima spread across chunk boundaries
        for (int pos = 1; pos < B; ++pos) {
            h_logits[static_cast<size_t>(pos) * vocab + 5] = 42.0f;
            h_logits[static_cast<size_t>(pos) * vocab + vocab / 3] = 42.0f;
            h_logits[static_cast<size_t>(pos) * vocab + vocab - 3] = 42.0f;
        }
    }
    std::vector<__hip_bfloat16> h_hid(static_cast<size_t>(B) * H);
    std::vector<__hip_bfloat16> h_proj(static_cast<size_t>(R) * H);
    std::vector<__hip_bfloat16> h_prev(static_cast<size_t>(vocab) * R);
    std::vector<__hip_bfloat16> h_next(static_cast<size_t>(vocab) * R);
    for (auto& v : h_hid) v = f32_to_bf16(nd(rng) * 0.1f);
    for (auto& v : h_proj) v = f32_to_bf16(nd(rng) * 0.05f);
    for (auto& v : h_prev) v = f32_to_bf16(nd(rng) * 0.2f);
    for (auto& v : h_next) v = f32_to_bf16(nd(rng) * 0.2f);

    auto* d_logits = dalloc_upload(h_logits);
    auto* d_hid = dalloc_upload(h_hid);
    auto* d_proj = dalloc_upload(h_proj);
    auto* d_prev = dalloc_upload(h_prev);
    auto* d_next = dalloc_upload(h_next);
    auto* d_cids = dalloc_poison<int32_t>(B * K);
    auto* d_cvals = dalloc_poison<float>(B * K);
    auto* d_scores = dalloc_poison<float>(B * K * K);
    auto* d_draft = dalloc_poison<int32_t>(B - 1);
    const size_t ws_bytes = dflash2_selector_workspace_bytes(B, R, K);
    auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);

    HIP_CHECK(dflash2_selector_lattice(
        d_logits, d_hid, d_proj, d_prev, d_next, anchor,
        d_cids, d_cvals, d_scores, d_draft, d_ws, ws_bytes,
        B, vocab, H, R, K, softcap_post, softcap));
    HIP_CHECK(hipDeviceSynchronize());

    auto h_cids = ddownload(d_cids, B * K);
    auto h_cvals = ddownload(d_cvals, B * K);
    auto h_scores = ddownload(d_scores, B * K * K);
    auto h_draft_gpu = ddownload(d_draft, B - 1);

    // CPU exact reference
    std::vector<int32_t> ref_cids(B * K, 0);
    std::vector<float> ref_cvals(B * K, 0.0f);
    std::vector<float> ref_scores(B * K * K, 0.0f);
    std::vector<int32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    for (int pos = 1; pos < B; ++pos) {
        const float* row = h_logits.data() + static_cast<size_t>(pos) * vocab;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [row](int32_t a, int32_t b) {
            return (row[a] > row[b]) || (row[a] == row[b] && a < b);
        });
        for (int k = 0; k < K; ++k) {
            ref_cids[pos * K + k] = idx[k];
            ref_cvals[pos * K + k] = row[idx[k]];
        }
    }

    int id_mismatch = 0;
    double score_err = 0.0;
    for (int pos = 1; pos < B; ++pos) {
        for (int k = 0; k < K; ++k) {
            if (h_cids[pos * K + k] != ref_cids[pos * K + k]) ++id_mismatch;
            if (h_cvals[pos * K + k] != ref_cvals[pos * K + k]) ++id_mismatch;
        }
        std::vector<double> gate(R, 0.0);
        for (int r = 0; r < R; ++r) {
            for (int d = 0; d < H; ++d) {
                gate[r] += static_cast<double>(bf16_to_f32(h_hid[pos * H + d])) *
                           static_cast<double>(bf16_to_f32(h_proj[r * H + d]));
            }
        }
        for (int p = 0; p < K; ++p) {
            int32_t pid = (pos == 1) ? anchor : ref_cids[(pos - 1) * K + p];
            for (int s = 0; s < K; ++s) {
                int32_t nid = ref_cids[pos * K + s];
                double dot = 0.0;
                for (int r = 0; r < R; ++r) {
                    dot += static_cast<double>(bf16_to_f32(h_next[static_cast<size_t>(nid) * R + r])) *
                           (static_cast<double>(bf16_to_f32(h_prev[static_cast<size_t>(pid) * R + r])) * gate[r]);
                }
                double sc = dot + ref_cvals[pos * K + s];
                if (softcap_post && softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
                ref_scores[(pos * K + p) * K + s] = static_cast<float>(sc);
                score_err = std::max(score_err, std::abs(h_scores[(pos * K + p) * K + s] - sc));
            }
        }
    }

    std::vector<int32_t> h_draft_cpu(B - 1), ref_draft(B - 1);
    dflash2_greedy_walk_cpu(h_cids.data(), h_scores.data(), h_draft_cpu.data(), B, K);
    dflash2_greedy_walk_cpu(ref_cids.data(), ref_scores.data(), ref_draft.data(), B, K);
    int draft_mismatch = 0;
    for (int i = 0; i < B - 1; ++i) {
        if (h_draft_gpu[i] != ref_draft[i] || h_draft_cpu[i] != ref_draft[i]) ++draft_mismatch;
    }

    std::printf("[PASS] D4 selector(vocab=%d,softcap=%d,ties=%d): id_mismatch=%d score_err=%.3e draft_mismatch=%d\n",
                vocab, softcap_post ? 1 : 0, inject_ties ? 1 : 0, id_mismatch, score_err, draft_mismatch);
    if (id_mismatch != 0 || score_err > 1e-4 || draft_mismatch != 0) {
        std::fprintf(stderr, "[FAIL] D4 failed!\n");
        std::exit(1);
    }

    HIP_CHECK(hipFree(d_logits));
    HIP_CHECK(hipFree(d_hid));
    HIP_CHECK(hipFree(d_proj));
    HIP_CHECK(hipFree(d_prev));
    HIP_CHECK(hipFree(d_next));
    HIP_CHECK(hipFree(d_cids));
    HIP_CHECK(hipFree(d_cvals));
    HIP_CHECK(hipFree(d_scores));
    HIP_CHECK(hipFree(d_draft));
    HIP_CHECK(hipFree(d_ws));
}

// -----------------------------------------------------------------------------
// Benchmarks
// -----------------------------------------------------------------------------
// Cold-MALL kernel timer: flushes >= 64 MiB dummy buffer OUTSIDE event window on every iter
// so reported latency strictly measures cold-DRAM/MALL kernel execution.
static uint32_t* g_mall_flush_buf = nullptr;
static constexpr size_t kMallFlushInts = (64u * 1024u * 1024u) / sizeof(uint32_t);

__global__ void mall_flush_kernel(uint32_t* buf, size_t n, uint32_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += stride) buf[idx] = val;
}

template <typename Fn>
float time_kernel_us(Fn&& fn, int warmup = 5, int iters = 25, bool cold_mall = true) {
    if (cold_mall && !g_mall_flush_buf) {
        HIP_CHECK(hipMalloc(&g_mall_flush_buf, kMallFlushInts * sizeof(uint32_t)));
    }
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    float total_ms = 0.0f;
    for (int i = 0; i < iters; ++i) {
        if (cold_mall) {
            mall_flush_kernel<<<128, 256>>>(g_mall_flush_buf, kMallFlushInts, static_cast<uint32_t>(i));
        }
        HIP_CHECK(hipEventRecord(e0));
        fn();
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        total_ms += ms;
    }
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return (total_ms * 1000.0f) / static_cast<float>(iters);
}

void fill_half_const(__half* d_ptr, size_t n, float val) {
    std::vector<__half> h(n, __float2half_rn(val));
    HIP_CHECK(hipMemcpy(d_ptr, h.data(), n * sizeof(__half), hipMemcpyHostToDevice));
}

void run_benchmarks() {
    std::printf("\n=== Cold-MALL Benchmarks (Radeon 8050S gfx1151, 64 MiB MALL flush/iter) ===\n");
    const int nq = 32, nkv = 2, D = 128, q_dim = nq * D;
    const int stride = q_dim + 2 * nkv * D + q_dim;

    // 1. Sliding BF16 FlashAttn + Gate + Quant at kv_len = 2048
    {
        SlidingKvDevice d_swa;
        d_swa.allocate(2048, nkv, D);
        HIP_CHECK(hipMemset(d_swa.view.k, 0x3C, 2048u * nkv * D * 2u));
        HIP_CHECK(hipMemset(d_swa.view.v, 0x3C, 2048u * nkv * D * 2u));
        for (int M : {1, 16, 512}) {
            auto* d_q = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
            auto* d_g = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * stride);
            auto* d_xq = dalloc_poison<int8_t>(static_cast<size_t>(M) * q_dim);
            auto* d_xs = dalloc_poison<__half>(M);
            auto* d_xsum = dalloc_poison<int32_t>(static_cast<size_t>(M) * (q_dim / 256));
            size_t ws_bytes = flash_attn_sliding_workspace_bytes(M, q_dim);
            auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);
            HIP_CHECK(hipMemset(d_q, 0x3C, static_cast<size_t>(M) * q_dim * 2u));
            HIP_CHECK(hipMemset(d_g, 0x3C, static_cast<size_t>(M) * stride * 2u));

            float us = time_kernel_us([&]() {
                HIP_CHECK(flash_attn_sliding_gated_quant_i8(
                    d_q, d_swa.view, d_g + q_dim + 2 * nkv * D, stride,
                    d_xq, nullptr, nullptr, d_xs, d_xsum, d_ws, ws_bytes,
                    M, 2047, nq, D, 256));
            });
            double kv_bytes = 2048.0 * nkv * 2.0 * D * 2.0;  // 2 MB
            std::printf("  SWA-BF16 FlashAttn+Gate+Quant  M=%3d kv=  2048 : %8.2f us  (KV=%.1f GB/s)\n",
                        M, us, kv_bytes / (us * 1e3));
            HIP_CHECK(hipFree(d_q));
            HIP_CHECK(hipFree(d_g));
            HIP_CHECK(hipFree(d_xq));
            HIP_CHECK(hipFree(d_xs));
            HIP_CHECK(hipFree(d_xsum));
            HIP_CHECK(hipFree(d_ws));
        }
        d_swa.release();
    }

    // 2. Global NoPE FQ4_GS32 & Q8_GS32 FlashDecoding (realistic positive FP16 scales, 0 offsets)
    for (GlobalKvFormat fmt : {GlobalKvFormat::FQ4_GS32, GlobalKvFormat::Q8_GS32}) {
        const char* fstr = (fmt == GlobalKvFormat::FQ4_GS32) ? "FQ4_GS32" : "Q8_GS32 ";
        const double bpt = (fmt == GlobalKvFormat::FQ4_GS32) ? (2.0 * nkv * 80.0) : (2.0 * nkv * 136.0);
        for (int kv_len : {4096, 32768, 131072}) {
            GlobalKvDevice d_glob;
            d_glob.allocate(fmt, kv_len + 16, nkv);
            const size_t nh = static_cast<size_t>(kv_len + 16) * nkv;
            const size_t pb = (fmt == GlobalKvFormat::FQ4_GS32) ? 64u : 128u;
            HIP_CHECK(hipMemset(d_glob.view.k_packed, 0x55, nh * pb));
            HIP_CHECK(hipMemset(d_glob.view.v_packed, 0x55, nh * pb));
            fill_half_const(d_glob.view.k_scale, nh * 4u, 0.05f);
            fill_half_const(d_glob.view.v_scale, nh * 4u, 0.05f);
            if (fmt == GlobalKvFormat::FQ4_GS32) {
                fill_half_const(d_glob.view.k_offset, nh * 4u, -7.5f);
                fill_half_const(d_glob.view.v_offset, nh * 4u, -7.5f);
            }
            for (int M : {1, 16}) {
                int sp = flash_attn_default_num_splits(M, kv_len);
                auto* d_q = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * q_dim);
                auto* d_g = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(M) * stride);
                auto* d_xq = dalloc_poison<int8_t>(static_cast<size_t>(M) * q_dim);
                auto* d_xs = dalloc_poison<__half>(M);
                auto* d_xsum = dalloc_poison<int32_t>(static_cast<size_t>(M) * (q_dim / 256));
                size_t ws_bytes = flash_attn_global_workspace_bytes(M, nq, D, sp);
                auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);
                HIP_CHECK(hipMemset(d_q, 0x3C, static_cast<size_t>(M) * q_dim * 2u));
                HIP_CHECK(hipMemset(d_g, 0x3C, static_cast<size_t>(M) * stride * 2u));

                float us = time_kernel_us([&]() {
                    HIP_CHECK(flash_attn_global_gated_quant_i8(
                        d_q, d_glob.view, d_g + q_dim + 2 * nkv * D, stride,
                        d_xq, nullptr, nullptr, d_xs, d_xsum, d_ws, ws_bytes,
                        M, kv_len - M, nq, D, 256, sp));
                }, 3, 15);
                double kv_bytes = static_cast<double>(kv_len) * bpt;
                std::printf("  Global-%s SplitKV(%2d)  M=%2d kv=%6d : %8.2f us  (KV_eff=%.1f GB/s, %.2f MB)\n",
                            fstr, sp, M, kv_len, us, kv_bytes / (us * 1e3), kv_bytes / 1e6);
                HIP_CHECK(hipFree(d_q));
                HIP_CHECK(hipFree(d_g));
                HIP_CHECK(hipFree(d_xq));
                HIP_CHECK(hipFree(d_xs));
                HIP_CHECK(hipFree(d_xsum));
                HIP_CHECK(hipFree(d_ws));
            }
            d_glob.release();
        }
    }

    // 3. DFlash-2 conv + bidirectional attn + selector lattice (block_size=16, vocab=202048)
    {
        const int B = 16, H = kDFlash2HiddenSize, V = kGlimmerVocabSize, R = 256, K = 16;
        auto* d_h = dalloc_poison<__hip_bfloat16>(B * H);
        auto* d_dyn = dalloc_poison<__hip_bfloat16>(B * 2 * 2 * 416);
        auto* d_base = dalloc_poison<__hip_bfloat16>(2 * 2 * H);
        auto* d_cout = dalloc_poison<__hip_bfloat16>(B * H);
        HIP_CHECK(hipMemset(d_h, 0x3C, B * H * 2u));
        HIP_CHECK(hipMemset(d_dyn, 0x3C, B * 2 * 2 * 416 * 2u));
        HIP_CHECK(hipMemset(d_base, 0x3C, 2 * 2 * H * 2u));
        float conv_us = time_kernel_us([&]() {
            HIP_CHECK(dflash2_conv_bf16(d_h, d_dyn, d_base, d_cout, 1, B, H, 2, 16, 0));
        });
        std::printf("  DFlash-2 conv (1x16, H=6656, k=2, g=16)       : %8.2f us\n", conv_us);

        SlidingKvDevice d_swa;
        d_swa.allocate(2048, 8, 128);
        HIP_CHECK(hipMemset(d_swa.view.k, 0x3C, 2048u * 8 * 128 * 2u));
        HIP_CHECK(hipMemset(d_swa.view.v, 0x3C, 2048u * 8 * 128 * 2u));
        auto* d_q = dalloc_poison<__hip_bfloat16>(B * 32 * 128);
        auto* d_k = dalloc_poison<__hip_bfloat16>(B * 8 * 128);
        auto* d_v = dalloc_poison<__hip_bfloat16>(B * 8 * 128);
        auto* d_qn = dalloc_poison<__hip_bfloat16>(128);
        auto* d_kn = dalloc_poison<__hip_bfloat16>(128);
        auto* d_ao = dalloc_poison<__hip_bfloat16>(B * 32 * 128);
        HIP_CHECK(hipMemset(d_q, 0x3C, B * 32 * 128 * 2u));
        HIP_CHECK(hipMemset(d_k, 0x3C, B * 8 * 128 * 2u));
        HIP_CHECK(hipMemset(d_v, 0x3C, B * 8 * 128 * 2u));
        HIP_CHECK(hipMemset(d_qn, 0x3F, 128 * 2u));
        HIP_CHECK(hipMemset(d_kn, 0x3F, 128 * 2u));
        size_t aws = dflash2_block_attn_workspace_bytes(B, 32, 8, 128);
        auto* d_aws = dalloc_poison<uint8_t>(aws);
        float attn_us = time_kernel_us([&]() {
            HIP_CHECK(dflash2_block_attn_bf16(
                d_q, d_k, d_v, d_qn, d_kn, d_swa.view, d_ao, d_aws, aws,
                B, 2048, 2048 - B, 32, 8, 128));
        });
        std::printf("  DFlash-2 bidir attn (ctx=2032, blk=16, 32/8)  : %8.2f us\n", attn_us);

        std::mt19937 rng(999);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_logits(static_cast<size_t>(B) * V);
        for (auto& x : h_logits) x = nd(rng);
        auto* d_logits = dalloc_upload(h_logits);
        auto* d_proj = dalloc_poison<__hip_bfloat16>(R * H);
        auto* d_prev = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(V) * R);
        auto* d_next = dalloc_poison<__hip_bfloat16>(static_cast<size_t>(V) * R);
        HIP_CHECK(hipMemset(d_proj, 0x3C, R * H * 2u));
        HIP_CHECK(hipMemset(d_prev, 0x3C, static_cast<size_t>(V) * R * 2u));
        HIP_CHECK(hipMemset(d_next, 0x3C, static_cast<size_t>(V) * R * 2u));
        auto* d_cids = dalloc_poison<int32_t>(B * K);
        auto* d_cvals = dalloc_poison<float>(B * K);
        auto* d_scores = dalloc_poison<float>(B * K * K);
        auto* d_draft = dalloc_poison<int32_t>(B - 1);
        size_t sws = dflash2_selector_workspace_bytes(B, R, K);
        auto* d_sws = dalloc_poison<uint8_t>(sws);
        float sel_us = time_kernel_us([&]() {
            HIP_CHECK(dflash2_selector_lattice(
                d_logits, d_h, d_proj, d_prev, d_next, 42,
                d_cids, d_cvals, d_scores, d_draft, d_sws, sws,
                B, V, H, R, K, false, 0.0f));
        }, 3, 15);
        std::printf("  DFlash-2 selector lattice (16x202048, top16)  : %8.2f us\n", sel_us);

        HIP_CHECK(hipFree(d_h));
        HIP_CHECK(hipFree(d_dyn));
        HIP_CHECK(hipFree(d_base));
        HIP_CHECK(hipFree(d_cout));
        HIP_CHECK(hipFree(d_q));
        HIP_CHECK(hipFree(d_k));
        HIP_CHECK(hipFree(d_v));
        HIP_CHECK(hipFree(d_qn));
        HIP_CHECK(hipFree(d_kn));
        HIP_CHECK(hipFree(d_ao));
        HIP_CHECK(hipFree(d_aws));
        HIP_CHECK(hipFree(d_logits));
        HIP_CHECK(hipFree(d_proj));
        HIP_CHECK(hipFree(d_prev));
        HIP_CHECK(hipFree(d_next));
        HIP_CHECK(hipFree(d_cids));
        HIP_CHECK(hipFree(d_cvals));
        HIP_CHECK(hipFree(d_scores));
        HIP_CHECK(hipFree(d_draft));
        HIP_CHECK(hipFree(d_sws));
        d_swa.release();
    }
    if (g_mall_flush_buf) {
        HIP_CHECK(hipFree(g_mall_flush_buf));
        g_mall_flush_buf = nullptr;
    }
}

void test_negative_guards_and_b1_selector() {
    // 1. M > kv_swa.window must return hipErrorInvalidValue
    SlidingKvDevice swa;
    swa.allocate(64, 2, 128);
    auto* dummy_bf = dalloc_poison<__hip_bfloat16>(16);
    hipError_t e1 = qk_norm_rope_kv_write_bf16(
        dummy_bf, dummy_bf, &swa.view, nullptr, 65, 0, 32, 2, 128, false);
    hipError_t e2 = dflash2_inject_kv_bf16(
        dummy_bf, dummy_bf, dummy_bf, swa.view, 65, 0, 2, 128);
    if (e1 != hipErrorInvalidValue || e2 != hipErrorInvalidValue) {
        std::fprintf(stderr, "[FAIL] M > window guard failed (e1=%d e2=%d)\n", int(e1), int(e2));
        std::exit(1);
    }
    HIP_CHECK(hipFree(dummy_bf));
    swa.release();
    std::printf("[PASS] Negative guards: M > kv_swa.window rejected cleanly\n");

    // 2. DFlash-2 selector block_size == 1 zeroes cand_ids, cand_unary, scores
    const int R = 64, K = 16;
    auto* d_l = dalloc_poison<float>(64);
    auto* d_h = dalloc_poison<__hip_bfloat16>(128);
    auto* d_p = dalloc_poison<__hip_bfloat16>(R * 128);
    auto* d_pr = dalloc_poison<__hip_bfloat16>(64 * R);
    auto* d_nx = dalloc_poison<__hip_bfloat16>(64 * R);
    auto* d_cids = dalloc_poison<int32_t>(K);
    auto* d_cvals = dalloc_poison<float>(K);
    auto* d_sc = dalloc_poison<float>(K * K);
    auto* d_ws = dalloc_poison<uint8_t>(256);
    HIP_CHECK(dflash2_selector_lattice(
        d_l, d_h, d_p, d_pr, d_nx, 0, d_cids, d_cvals, d_sc, nullptr, d_ws, 256,
        1, 64, 128, R, K, false, 0.0f));
    HIP_CHECK(hipDeviceSynchronize());
    auto hc = ddownload(d_cids, K);
    auto hu = ddownload(d_cvals, K);
    auto hs = ddownload(d_sc, K * K);
    for (int i = 0; i < K; ++i) if (hc[i] != 0 || hu[i] != 0.0f) { std::fprintf(stderr, "[FAIL] b=1 cand nonzero\n"); std::exit(1); }
    for (int i = 0; i < K * K; ++i) if (hs[i] != 0.0f) { std::fprintf(stderr, "[FAIL] b=1 score nonzero\n"); std::exit(1); }
    HIP_CHECK(hipFree(d_l)); HIP_CHECK(hipFree(d_h)); HIP_CHECK(hipFree(d_p));
    HIP_CHECK(hipFree(d_pr)); HIP_CHECK(hipFree(d_nx));
    HIP_CHECK(hipFree(d_cids)); HIP_CHECK(hipFree(d_cvals));
    HIP_CHECK(hipFree(d_sc)); HIP_CHECK(hipFree(d_ws));
    std::printf("[PASS] D4 selector block_size==1 zeroes cand_ids, cand_unary, scores\n");
}

void test_d_start_pos_graph_parity(std::mt19937& rng) {
    // Verifies d_start_pos != nullptr with forced large splits (early-exit split clamping
    // + fused combine_gated_quant_i8) matches single-split host start_pos closely across
    // short ctx (128, 256) and long ctx (2048).
    const int nq = 32, nkv = 2, D = 128, q_dim = nq * D, kv_dim = nkv * D;
    const int qkvg = q_dim + 2 * kv_dim + q_dim;
    const int M = 16;

    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<__hip_bfloat16> h_q(M * q_dim), h_gate(M * q_dim);
    for (auto& v : h_q) v = __float2bfloat16(dist(rng));
    for (auto& v : h_gate) v = __float2bfloat16(dist(rng));
    auto* d_q = dalloc_poison<__hip_bfloat16>(h_q.size());
    auto* d_gate = dalloc_poison<__hip_bfloat16>(h_gate.size());
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, hipMemcpyHostToDevice));
    auto* d_pos = dalloc_poison<int32_t>(1);

    const size_t ws_bytes = std::max(
        flash_attn_sliding_workspace_bytes(M, q_dim, 8, D),
        flash_attn_global_workspace_bytes(M, nq, D, 64));
    auto* d_ws = dalloc_poison<uint8_t>(ws_bytes);

    auto* d_xq_ref = dalloc_poison<int8_t>(M * q_dim);
    auto* d_xs_ref = dalloc_poison<__half>(M);
    auto* d_xsum_ref = dalloc_poison<int32_t>(M * (q_dim / 256));
    auto* d_g_ref = dalloc_poison<__hip_bfloat16>(M * q_dim);

    auto* d_xq_g = dalloc_poison<int8_t>(M * q_dim);
    auto* d_xs_g = dalloc_poison<__half>(M);
    auto* d_xsum_g = dalloc_poison<int32_t>(M * (q_dim / 256));
    auto* d_g_g = dalloc_poison<__hip_bfloat16>(M * q_dim);

    // 1. SWA-BF16 d_start_pos parity at ctx in {128, 256, 2048} with forced splits=4
    SlidingKvDevice swa;
    swa.allocate(2048, nkv, D);
    {
        std::vector<__hip_bfloat16> hk(2048 * kv_dim), hv(2048 * kv_dim);
        for (auto& v : hk) v = __float2bfloat16(dist(rng));
        for (auto& v : hv) v = __float2bfloat16(dist(rng));
        HIP_CHECK(hipMemcpy(swa.view.k, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(swa.view.v, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
    }
    for (int ctx : {128, 256, 2048}) {
        int32_t sp = ctx - M;
        HIP_CHECK(hipMemcpy(d_pos, &sp, 4, hipMemcpyHostToDevice));
        HIP_CHECK(flash_attn_sliding_gated_quant_i8(
            d_q, swa.view, d_gate, q_dim, d_xq_ref, nullptr, nullptr, d_xs_ref, d_xsum_ref,
            d_ws, ws_bytes, M, sp, nq, D, 256, kGlimmerKqScale, d_g_ref, nullptr, 1, nullptr));
        HIP_CHECK(flash_attn_sliding_gated_quant_i8(
            d_q, swa.view, d_gate, q_dim, d_xq_g, nullptr, nullptr, d_xs_g, d_xsum_g,
            d_ws, ws_bytes, M, 0, nq, D, 256, kGlimmerKqScale, d_g_g, nullptr, 4, d_pos));
        HIP_CHECK(hipDeviceSynchronize());
        auto href = ddownload(d_g_ref, M * q_dim);
        auto hg = ddownload(d_g_g, M * q_dim);
        auto qref = ddownload(d_xq_ref, M * q_dim);
        auto qg = ddownload(d_xq_g, M * q_dim);
        auto sref = ddownload(d_xsum_ref, M * (q_dim / 256));
        auto sg = ddownload(d_xsum_g, M * (q_dim / 256));
        float max_diff = 0.0f;
        int max_qd = 0, sum_bad = 0;
        for (int i = 0; i < M * q_dim; ++i) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(href[i]) - __bfloat162float(hg[i])));
            max_qd = std::max(max_qd, std::abs(int(qref[i]) - int(qg[i])));
        }
        for (int i = 0; i < M * (q_dim / 256); ++i) {
            int32_t row = i / (q_dim / 256), grp = i % (q_dim / 256), s = 0;
            for (int k = 0; k < 256; ++k) s += int32_t(qg[row * q_dim + grp * 256 + k]);
            if (s != sg[i]) ++sum_bad;
            (void)sref;
        }
        if (max_diff > 1e-2f || max_qd > 2 || sum_bad > 0) {
            std::fprintf(stderr, "[FAIL] SWA d_start_pos ctx=%d: diff=%.4e qd=%d sum_bad=%d\n", ctx, max_diff, max_qd, sum_bad);
            std::exit(1);
        }
        std::printf("[PASS] A3 SWA d_start_pos parity (ctx=%4d, sp=4 vs 1): max_diff=%.3e qd=%d sum_bad=%d\n",
                    ctx, max_diff, max_qd, sum_bad);
    }
    swa.release();

    // 2. Global FQ4_GS32 d_start_pos parity at ctx in {128, 256, 2048} with forced splits=64
    GlobalKvDevice glob;
    glob.allocate(GlobalKvFormat::FQ4_GS32, 2048, nkv);
    {
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> sd(0.01f, 0.05f), od(-8.0f, -7.0f);
        std::vector<uint8_t> kp(2048 * nkv * 64), vp(2048 * nkv * 64);
        std::vector<__half> ks(2048 * nkv * 4), ko(2048 * nkv * 4), vs(2048 * nkv * 4), vo(2048 * nkv * 4);
        for (size_t i = 0; i < kp.size(); ++i) { kp[i] = uint8_t(bd(rng)); vp[i] = uint8_t(bd(rng)); }
        for (size_t i = 0; i < ks.size(); ++i) {
            ks[i] = __float2half_rn(sd(rng)); ko[i] = __float2half_rn(od(rng));
            vs[i] = __float2half_rn(sd(rng)); vo[i] = __float2half_rn(od(rng));
        }
        HIP_CHECK(hipMemcpy(glob.view.k_packed, kp.data(), kp.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(glob.view.v_packed, vp.data(), vp.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(glob.view.k_scale, ks.data(), ks.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(glob.view.k_offset, ko.data(), ko.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(glob.view.v_scale, vs.data(), vs.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(glob.view.v_offset, vo.data(), vo.size() * 2, hipMemcpyHostToDevice));
    }
    for (int ctx : {128, 256, 2048}) {
        int32_t sp = ctx - M;
        HIP_CHECK(hipMemcpy(d_pos, &sp, 4, hipMemcpyHostToDevice));
        HIP_CHECK(flash_attn_global_gated_quant_i8(
            d_q, glob.view, d_gate, q_dim, d_xq_ref, nullptr, nullptr, d_xs_ref, d_xsum_ref,
            d_ws, ws_bytes, M, sp, nq, D, 256, 1, kGlimmerKqScale, d_g_ref, nullptr, nullptr));
        HIP_CHECK(flash_attn_global_gated_quant_i8(
            d_q, glob.view, d_gate, q_dim, d_xq_g, nullptr, nullptr, d_xs_g, d_xsum_g,
            d_ws, ws_bytes, M, 0, nq, D, 256, 64, kGlimmerKqScale, d_g_g, nullptr, d_pos));
        HIP_CHECK(hipDeviceSynchronize());
        auto href = ddownload(d_g_ref, M * q_dim);
        auto hg = ddownload(d_g_g, M * q_dim);
        auto qref = ddownload(d_xq_ref, M * q_dim);
        auto qg = ddownload(d_xq_g, M * q_dim);
        auto sg = ddownload(d_xsum_g, M * (q_dim / 256));
        float max_diff = 0.0f;
        int max_qd = 0, sum_bad = 0;
        for (int i = 0; i < M * q_dim; ++i) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(href[i]) - __bfloat162float(hg[i])));
            max_qd = std::max(max_qd, std::abs(int(qref[i]) - int(qg[i])));
        }
        for (int i = 0; i < M * (q_dim / 256); ++i) {
            int32_t row = i / (q_dim / 256), grp = i % (q_dim / 256), s = 0;
            for (int k = 0; k < 256; ++k) s += int32_t(qg[row * q_dim + grp * 256 + k]);
            if (s != sg[i]) ++sum_bad;
        }
        if (max_diff > 1e-2f || max_qd > 2 || sum_bad > 0) {
            std::fprintf(stderr, "[FAIL] GLOB d_start_pos ctx=%d: diff=%.4e qd=%d sum_bad=%d\n", ctx, max_diff, max_qd, sum_bad);
            std::exit(1);
        }
        std::printf("[PASS] A3 GLOB-FQ4 d_start_pos parity (ctx=%4d, sp=64 vs 1): max_diff=%.3e qd=%d sum_bad=%d\n",
                    ctx, max_diff, max_qd, sum_bad);
    }
    glob.release();

    (void)qkvg;
    HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_gate)); HIP_CHECK(hipFree(d_pos)); HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_xq_ref)); HIP_CHECK(hipFree(d_xs_ref)); HIP_CHECK(hipFree(d_xsum_ref)); HIP_CHECK(hipFree(d_g_ref));
    HIP_CHECK(hipFree(d_xq_g)); HIP_CHECK(hipFree(d_xs_g)); HIP_CHECK(hipFree(d_xsum_g)); HIP_CHECK(hipFree(d_g_g));
}

}  // namespace

int main() {
    std::mt19937 rng(20261228);

    std::printf("=== Correctness Verification (FP64 Reference, 0xCC Poisoned Outputs) ===\n");
    test_a1_embd_lookup_norm(rng, 512, "generic", true);
    test_a1_embd_lookup_norm(rng, kGlimmerHiddenSize, "k6656", true);
    test_a1_embd_lookup_norm(rng, kGlimmerHiddenSize, "k6656-nonorm", false);

    // Boundary tests + Sliding BF16 ring-buffer wraparound past 2048!
    test_a2_a3_sliding(rng, 1, 0, 0);
    test_a2_a3_sliding(rng, 16, 0, 0);
    test_a2_a3_sliding(rng, 1, 31, 31);
    test_a2_a3_sliding(rng, 16, 2040, 2040);
    test_a2_a3_sliding(rng, 128, 2000, 2000);

    // Global NoPE (FQ4_GS32 & Q8_GS32) including start_pos=0 & num_splits > kv_total
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 1, 0, 8);
    test_a2_a3_global(rng, GlobalKvFormat::Q8_GS32, 16, 0, 32);
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 1, 127, 1);
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 1, 127, 8);
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 16, 112, 8);
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 128, 64, 1);
    test_a2_a3_global(rng, GlobalKvFormat::Q8_GS32, 1, 127, 8);
    test_a2_a3_global(rng, GlobalKvFormat::Q8_GS32, 16, 112, 8);
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 1, 4095, 32);
    test_a2_a3_global(rng, GlobalKvFormat::Q8_GS32, 16, 4080, 32);
    // Long-context Split-KV parity at kv_len = 32768
    test_a2_a3_global(rng, GlobalKvFormat::FQ4_GS32, 1, 32767, 32);
    test_a2_a3_global(rng, GlobalKvFormat::Q8_GS32, 16, 32752, 32);

    // A4 (separate, inplace out==residual, inplace out==x) & A5
    test_a4_post_norm_res(rng, 512, true, 0);
    test_a4_post_norm_res(rng, kGlimmerHiddenSize, true, 0);
    test_a4_post_norm_res(rng, kGlimmerHiddenSize, false, 1);
    test_a4_post_norm_res(rng, kGlimmerHiddenSize, true, 2);
    test_a5_softcap(rng, 133, kGlimmerOutputMultiplier, kGlimmerLogitSoftcap);
    test_a5_softcap(rng, kGlimmerVocabSize, kGlimmerOutputMultiplier, kGlimmerLogitSoftcap);
    test_a5_softcap(rng, kGlimmerVocabSize, 1.0f, 0.0f);

    // DFlash-2 D1-D4 + boundaries (ctx_len=0, ctx_len=2048 wrap, write_block_kv=true)
    test_d1_extract_concat(rng);
    test_d2_conv(rng, 0);
    test_d2_conv(rng, 1);
    test_d3_attn(rng, 0, 0, false);
    test_d3_attn(rng, 24, 2036, true);
    test_d3_attn(rng, 2048, 2000, false);
    test_d4_selector(rng, 4096, true, 20.0f, true);
    test_d4_selector(rng, kGlimmerVocabSize, false, 0.0f, false);
    test_negative_guards_and_b1_selector();
    test_d_start_pos_graph_parity(rng);

    run_benchmarks();
    std::printf("\nALL TESTS PASSED!\n");
    return 0;
}
