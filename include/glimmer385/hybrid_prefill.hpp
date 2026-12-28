#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

#include "glimmer385/npu_gemm.hpp"

namespace glimmer385::hybrid {

struct HybridFq4Tensor {
    const uint8_t* w_packed = nullptr;    // Zero-copy alloc_shared_buffer() pointer
    const uint16_t* w_scale = nullptr;    // fp16[N, K/gs]
    const uint16_t* w_offset = nullptr;   // fp16[N, K/gs]
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t group_size = 256;
    uint32_t packed_row_stride_bytes = 0; // 0 defaults to K/2 (e.g., 2176 for o_proj)
};

struct HybridFq4Call {
    HybridFq4Tensor w{};
    const int8_t* x_q = nullptr;          // [M, K]
    const uint16_t* x_scale = nullptr;    // fp16[M]
    const int32_t* x_sum = nullptr;       // [M, K/gs]
    uint16_t* y_bf16 = nullptr;           // bf16[M, N]
    uint32_t m = 0;
};

// Persistent zero-copy Hybrid GPU (gfx1151 K5) + NPU (aie2p FQ4) prefill scheduler.
// Splits arbitrary M along the batch/token dimension:
//   - Rows [0, m_npu)   -> AIE2P NPU via NpuFq4Gemm on a persistent worker thread (zero thread spawn!)
//   - Rows [m_npu, m)   -> gfx1151 GPU via glimmer385::gpu::gemm_fq4_w4a8_prefill_bf16 (K5)
// Both engines read the EXACT SAME zero-copy .g385 weight buffer (no duplication in unified RAM!).
// Thread-safety: single-caller contract (calls to run_fq4 / run_fq4_chunked / run_gpu_only /
// run_npu_only must be serialized externally; the internal worker thread serves one job at a time).
// Lifetime: NpuHsaContext and any NpuFq4Gemm passed in must outlive this executor (or be cleared
// before context teardown).
class HybridPrefillExecutor {
public:
    explicit HybridPrefillExecutor(npu::NpuHsaContext& ctx);
    ~HybridPrefillExecutor();

    HybridPrefillExecutor(const HybridPrefillExecutor&) = delete;
    HybridPrefillExecutor& operator=(const HybridPrefillExecutor&) = delete;

    // Choose default M_npu (multiple of m_tile, or 0 for GPU-only when M < m_tile).
    // Uses empirical ratio npu_tops / (gpu_tops + npu_tops), clamped to [0, M].
    static uint32_t choose_m_npu(uint32_t m, uint32_t m_tile, double gpu_tops, double npu_tops);

    // Run single-K FQ4 kernel (mlp_up, qkv_gate, o_proj) with optional explicit m_npu split.
    // Returns actual m_npu executed (0 if GPU-only fallback).
    uint32_t run_fq4(const npu::NpuFq4Gemm& npu_gemm,
                     const HybridFq4Call& call,
                     uint32_t m_npu,
                     hipStream_t gpu_stream = nullptr,
                     uint32_t doorbell_batch = npu::kDefaultDoorbellBatch,
                     uint64_t timeout_ns = 30'000'000'000ULL);

    // Run K-chunked FQ4 kernel (down_proj) with optional explicit m_npu split.
    uint32_t run_fq4_chunked(const npu::NpuFq4KChunkedGemm& npu_gemm,
                             const HybridFq4Call& call,
                             uint32_t m_npu,
                             hipStream_t gpu_stream = nullptr,
                             uint32_t doorbell_batch = npu::kDefaultDoorbellBatch,
                             uint64_t timeout_ns = 30'000'000'000ULL);

    // Run GPU-only K5 baseline on the exact same call & stream.
    void run_gpu_only(const HybridFq4Call& call, hipStream_t gpu_stream = nullptr);

    // Run NPU-only baseline (m must be a multiple of npu_gemm.meta().m_tile).
    void run_npu_only(const npu::NpuFq4Gemm& npu_gemm,
                      const HybridFq4Call& call,
                      uint32_t doorbell_batch = npu::kDefaultDoorbellBatch,
                      uint64_t timeout_ns = 30'000'000'000ULL);

private:
    void worker_loop();

    npu::NpuHsaContext& ctx_;
    std::vector<npu::ArgPair> args_scratch_;
    std::vector<npu::DispatchItem> items_scratch_;

    // Persistent worker thread state
    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    bool has_job_ = false;
    bool job_done_ = false;
    const npu::NpuFq4Gemm* job_gemm_ = nullptr;
    const npu::NpuFq4KChunkedGemm* job_chunked_ = nullptr;
    npu::Fq4DispatchDesc job_desc_{};
    uint32_t job_batch_ = npu::kDefaultDoorbellBatch;
    uint64_t job_timeout_ns_ = 0;
    std::exception_ptr job_err_;
    std::thread worker_;
};

} // namespace glimmer385::hybrid
