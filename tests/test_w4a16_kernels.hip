#include "glimmer385/w4a16_kernels.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

inline void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "[FAIL] %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

bool run_case(int M, int N, int K, int gs, int stride_bytes, int split_k, bool out_f32, std::mt19937& rng,
              float out_mul = 1.0f, float softcap = 0.0f) {
    const int min_stride = K / 2;
    const int stride = (stride_bytes > 0) ? stride_bytes : min_stride;
    const int n_groups = K / gs;

    std::vector<uint8_t> h_wp(static_cast<size_t>(N) * stride, 0xAA);
    std::vector<__half> h_ws(static_cast<size_t>(N) * n_groups);
    std::vector<__half> h_wo(static_cast<size_t>(N) * n_groups);
    std::vector<__hip_bfloat16> h_x(static_cast<size_t>(M) * K);

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.04f);
    std::uniform_real_distribution<float> off_dist(-8.0f, -7.0f);
    std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < min_stride; ++c) {
            h_wp[static_cast<size_t>(n) * stride + c] = static_cast<uint8_t>(byte_dist(rng));
        }
    }
    for (size_t i = 0; i < h_ws.size(); ++i) {
        h_ws[i] = __float2half_rn(sc_dist(rng));
        h_wo[i] = __float2half_rn(off_dist(rng));
    }
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = __float2bfloat16(x_dist(rng));
    }

    // FP64 reference: exact (q + offset) * scale * x
    std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const uint8_t* wrow = h_wp.data() + static_cast<size_t>(n) * stride;
            for (int k = 0; k < K; ++k) {
                const uint8_t b = wrow[k >> 1];
                const int q = (k & 1) ? (b >> 4) : (b & 0xF);
                const int g = k / gs;
                const double sc = static_cast<double>(__half2float(h_ws[static_cast<size_t>(n) * n_groups + g]));
                const double off = static_cast<double>(__half2float(h_wo[static_cast<size_t>(n) * n_groups + g]));
                const double w = (static_cast<double>(q) + off) * sc;
                const double xv = static_cast<double>(__bfloat162float(h_x[static_cast<size_t>(m) * K + k]));
                acc += xv * w;
            }
            double v = acc;
            if (out_f32 && (out_mul != 1.0f || softcap > 0.0f)) {
                v *= static_cast<double>(out_mul);
                if (softcap > 0.0f) v = static_cast<double>(softcap) * std::tanh(v / static_cast<double>(softcap));
            }
            ref[static_cast<size_t>(m) * N + n] = v;
        }
    }

    uint8_t* d_wp = nullptr;
    __half *d_ws = nullptr, *d_wo = nullptr;
    __hip_bfloat16 *d_x = nullptr, *d_y_bf = nullptr;
    float *d_y_f = nullptr, *d_sk = nullptr;

    check_hip(hipMalloc(&d_wp, h_wp.size()), "malloc wp");
    check_hip(hipMalloc(&d_ws, h_ws.size() * sizeof(__half)), "malloc ws");
    check_hip(hipMalloc(&d_wo, h_wo.size() * sizeof(__half)), "malloc wo");
    check_hip(hipMalloc(&d_x, h_x.size() * sizeof(__hip_bfloat16)), "malloc x");
    check_hip(hipMemcpy(d_wp, h_wp.data(), h_wp.size(), hipMemcpyHostToDevice), "cpy wp");
    check_hip(hipMemcpy(d_ws, h_ws.data(), h_ws.size() * sizeof(__half), hipMemcpyHostToDevice), "cpy ws");
    check_hip(hipMemcpy(d_wo, h_wo.data(), h_wo.size() * sizeof(__half), hipMemcpyHostToDevice), "cpy wo");
    check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice), "cpy x");

    const size_t sk_bytes = glimmer385::gpu::gemm_fq4_w4a16_splitk_workspace_bytes(M, N, std::max(2, split_k));
    if (sk_bytes > 0) check_hip(hipMalloc(&d_sk, sk_bytes), "malloc sk");

    double max_abs = 0.0;
    double max_rel = 0.0;
    // F32 checks directly against FP64 (tolerance 1e-3 rel).
    // BF16 checks against bf16(fp64_ref) with 1 BF16 ULP tolerance (max_rel <= 4e-3 vs FP64).
    const double tol_rel = out_f32 ? 1e-3 : 4.5e-3;
    const double tol_abs = out_f32 ? 1e-2 : 0.1;

    if (out_f32) {
        check_hip(hipMalloc(&d_y_f, static_cast<size_t>(M) * N * sizeof(float)), "malloc yf");
        check_hip(glimmer385::gpu::gemm_fq4_w4a16_f32(
                      d_wp, d_ws, d_wo, d_x, d_y_f, M, N, K, gs, nullptr, stride_bytes, split_k, d_sk, sk_bytes,
                      out_mul, softcap),
                  "gemm_fq4_w4a16_f32");
        check_hip(hipDeviceSynchronize(), "sync");
        std::vector<float> h_y(static_cast<size_t>(M) * N);
        check_hip(hipMemcpy(h_y.data(), d_y_f, h_y.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy yf");
        for (size_t i = 0; i < h_y.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(h_y[i]) - ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs(ref[i])));
        }
        (void)hipFree(d_y_f);
    } else {
        check_hip(hipMalloc(&d_y_bf, static_cast<size_t>(M) * N * sizeof(__hip_bfloat16)), "malloc ybf");
        check_hip(glimmer385::gpu::gemm_fq4_w4a16_bf16(
                      d_wp, d_ws, d_wo, d_x, d_y_bf, M, N, K, gs, nullptr, stride_bytes, split_k, d_sk, sk_bytes),
                  "gemm_fq4_w4a16_bf16");
        check_hip(hipDeviceSynchronize(), "sync");
        std::vector<__hip_bfloat16> h_y(static_cast<size_t>(M) * N);
        check_hip(hipMemcpy(h_y.data(), d_y_bf, h_y.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost), "cpy ybf");
        for (size_t i = 0; i < h_y.size(); ++i) {
            const double got = static_cast<double>(__bfloat162float(h_y[i]));
            const double diff = std::fabs(got - ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs(ref[i])));
        }
        (void)hipFree(d_y_bf);
    }

    (void)hipFree(d_wp);
    (void)hipFree(d_ws);
    (void)hipFree(d_wo);
    (void)hipFree(d_x);
    if (d_sk) (void)hipFree(d_sk);

    const bool ok = (max_abs <= tol_abs && max_rel <= tol_rel);
    std::printf("[%s] W4A16 %s M=%d N=%d K=%d gs=%d stride=%d sk=%d mul=%.3f cap=%.1f | max_abs=%.4e max_rel=%.4e\n",
                ok ? "PASS" : "FAIL", out_f32 ? "F32 " : "BF16",
                M, N, K, gs, stride, split_k, out_mul, softcap, max_abs, max_rel);
    return ok;
}

}  // namespace

int main() {
    std::mt19937 rng(20261228);
    bool all_ok = true;
    // M in {1, 4, 16, 64}, gs in {32, 64, 256}, padded stride 2176 B (o_proj K=4096), Split-K
    all_ok &= run_case(1,  128, 1024, 256, 0,    0, false, rng);
    all_ok &= run_case(1,  128, 1024, 64,  0,    0, true,  rng);
    all_ok &= run_case(1,  128, 1024, 32,  0,    0, false, rng);
    all_ok &= run_case(4,  128, 1024, 256, 0,    2, false, rng);
    all_ok &= run_case(16, 128, 1024, 256, 0,    1, false, rng);
    all_ok &= run_case(16, 128, 1024, 256, 0,    2, true,  rng);
    all_ok &= run_case(16, 128, 1024, 64,  0,    2, false, rng);
    all_ok &= run_case(16, 128, 1024, 32,  0,    2, true,  rng);
    all_ok &= run_case(16, 192, 4096, 256, 2176, 2, false, rng);  // exact o_proj padded stride 2176 B
    all_ok &= run_case(1,  192, 4096, 256, 2176, 0, false, rng);  // M=1 padded stride 2176 B
    all_ok &= run_case(64, 128, 1024, 256, 0,    0, false, rng);
    all_ok &= run_case(64, 128, 4096, 256, 2176, 0, true,  rng);
    all_ok &= run_case(64, 128, 512,  32,  0,    0, false, rng);
    all_ok &= run_case(70, 96,  512,  64,  0,    0, true,  rng);  // non-tile-multiple M, N
    all_ok &= run_case(32, 64,  96,   32,  0,    0, false, rng);  // M > 16, K % 64 == 32 (OOB scale/offset guard)
    all_ok &= run_case(16, 20,  128,  32,  0,    1, false, rng);  // N % 16 != 0, gs=32 (uniform __shfl)
    all_ok &= run_case(16, 20,  128,  64,  0,    1, true,  rng);  // N % 16 != 0, gs=64 (uniform __shfl)
    // Pass 2: M=15 lm_head + fused out_mul & softcap
    constexpr float kOutMul = 0.19611613513818404f;
    all_ok &= run_case(15, 256, 1024, 256, 0,    1, true,  rng, kOutMul, 20.0f);
    all_ok &= run_case(15, 133, 512,  256, 0,    1, true,  rng, 0.5f,    0.0f);
    all_ok &= run_case(16, 256, 1024, 256, 0,    1, true,  rng, kOutMul, 20.0f);
    all_ok &= run_case(16, 256, 1024, 256, 0,    2, true,  rng, kOutMul, 20.0f);
    all_ok &= run_case(1,  256, 1024, 256, 0,    1, true,  rng, kOutMul, 20.0f);
    if (!all_ok) return 1;
    std::printf("ALL W4A16 KERNEL TESTS PASSED!\n");
    return 0;
}
