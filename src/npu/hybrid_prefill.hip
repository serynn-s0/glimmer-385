#include "glimmer385/hybrid_prefill.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include "glimmer385/gpu_kernels.hpp"

namespace glimmer385::hybrid {
namespace {

void validate_fq4_call_ptrs(const HybridFq4Call& call) {
    if (!call.w.w_packed || !call.w.w_scale || !call.w.w_offset ||
        !call.x_q || !call.x_scale || !call.x_sum || !call.y_bf16) {
        throw std::invalid_argument("HybridPrefill received null tensor pointer");
    }
}

} // namespace

HybridPrefillExecutor::HybridPrefillExecutor(npu::NpuHsaContext& ctx)
    : ctx_(ctx), worker_(&HybridPrefillExecutor::worker_loop, this) {}

HybridPrefillExecutor::~HybridPrefillExecutor() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_req_.notify_one();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void HybridPrefillExecutor::worker_loop() {
    for (;;) {
        const npu::NpuFq4Gemm* gemm = nullptr;
        const npu::NpuFq4KChunkedGemm* chunked = nullptr;
        npu::Fq4DispatchDesc desc{};
        uint32_t batch = npu::kDefaultDoorbellBatch;
        uint64_t timeout_ns = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [&] { return stop_ || has_job_; });
            if (stop_ && !has_job_) return;
            gemm = job_gemm_;
            chunked = job_chunked_;
            desc = job_desc_;
            batch = job_batch_;
            timeout_ns = job_timeout_ns_;
            has_job_ = false;
        }
        std::exception_ptr err;
        try {
            if (chunked) {
                chunked->run_with_scratch(ctx_, desc, args_scratch_, items_scratch_, batch, timeout_ns);
            } else {
                gemm->run_with_scratch(ctx_, desc, args_scratch_, items_scratch_, batch, timeout_ns);
            }
        } catch (...) {
            err = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_err_ = err;
            job_done_ = true;
        }
        cv_done_.notify_one();
    }
}

uint32_t HybridPrefillExecutor::choose_m_npu(uint32_t m, uint32_t m_tile,
                                             double gpu_tops, double npu_tops) {
    if (m_tile == 0 || m < m_tile || npu_tops <= 0.0) return 0;
    const double frac = npu_tops / (std::max(0.0, gpu_tops) + npu_tops);
    const uint32_t ideal_tiles = static_cast<uint32_t>(
        std::llround((static_cast<double>(m) * frac) / static_cast<double>(m_tile)));
    const uint32_t max_tiles = m / m_tile;
    return std::min(ideal_tiles, max_tiles) * m_tile;
}

void HybridPrefillExecutor::run_gpu_only(const HybridFq4Call& call, hipStream_t gpu_stream) {
    validate_fq4_call_ptrs(call);
    const int pstride = static_cast<int>(call.w.packed_row_stride_bytes);
    hipError_t err = gpu::gemm_fq4_w4a8_prefill_bf16(
        call.w.w_packed,
        reinterpret_cast<const __half*>(call.w.w_scale),
        reinterpret_cast<const __half*>(call.w.w_offset),
        call.x_q,
        reinterpret_cast<const __half*>(call.x_scale),
        call.x_sum,
        reinterpret_cast<__hip_bfloat16*>(call.y_bf16),
        static_cast<int>(call.m),
        static_cast<int>(call.w.n),
        static_cast<int>(call.w.k),
        static_cast<int>(call.w.group_size),
        gpu_stream,
        pstride);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("HybridPrefill GPU K5 failed: ") +
                                 hipGetErrorString(err));
    }
    err = hipStreamSynchronize(gpu_stream);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("HybridPrefill hipStreamSynchronize failed: ") +
                                 hipGetErrorString(err));
    }
}

void HybridPrefillExecutor::run_npu_only(const npu::NpuFq4Gemm& npu_gemm,
                                         const HybridFq4Call& call,
                                         uint32_t doorbell_batch,
                                         uint64_t timeout_ns) {
    validate_fq4_call_ptrs(call);
    if (!npu_gemm.valid()) {
        throw std::invalid_argument("HybridPrefill::run_npu_only called with invalid NpuFq4Gemm");
    }
    const auto& meta = npu_gemm.meta();
    const uint32_t eff_stride =
        call.w.packed_row_stride_bytes == 0 ? (call.w.k / 2) : call.w.packed_row_stride_bytes;
    if (meta.k_mode != 0 || call.w.k != meta.k || call.w.n != meta.n_total ||
        call.w.group_size != meta.k_grp || eff_stride != meta.packed_stride) {
        throw std::invalid_argument("HybridPrefill::run_npu_only shape/stride/mode mismatch with kernel meta");
    }
    npu::Fq4DispatchDesc desc{};
    desc.w_packed = call.w.w_packed;
    desc.w_scale = call.w.w_scale;
    desc.w_offset = call.w.w_offset;
    desc.x_q = call.x_q;
    desc.x_sum = call.x_sum;
    desc.x_scale = call.x_scale;
    desc.y_bf16 = call.y_bf16;
    desc.m = call.m;
    desc.n_begin = 0;
    desc.n_count = call.w.n;
    desc.y_stride = call.w.n;
    npu_gemm.run_with_scratch(ctx_, desc, args_scratch_, items_scratch_, doorbell_batch, timeout_ns);
}

uint32_t HybridPrefillExecutor::run_fq4(const npu::NpuFq4Gemm& npu_gemm,
                                        const HybridFq4Call& call,
                                        uint32_t m_npu,
                                        hipStream_t gpu_stream,
                                        uint32_t doorbell_batch,
                                        uint64_t timeout_ns) {
    validate_fq4_call_ptrs(call);
    if (!npu_gemm.valid() || m_npu == 0) {
        run_gpu_only(call, gpu_stream);
        return 0;
    }
    const auto& meta = npu_gemm.meta();
    const uint32_t eff_stride =
        call.w.packed_row_stride_bytes == 0 ? (call.w.k / 2) : call.w.packed_row_stride_bytes;
    const bool shape_ok = meta.k_mode == 0 && call.w.k == meta.k && call.w.n == meta.n_total &&
                          call.w.group_size == meta.k_grp && eff_stride == meta.packed_stride &&
                          call.m >= meta.m_tile;
    if (!shape_ok) {
        run_gpu_only(call, gpu_stream);
        return 0;
    }

    // Clamp m_npu to valid multiple of meta.m_tile <= call.m.
    m_npu = std::min(m_npu, call.m);
    m_npu = (m_npu / meta.m_tile) * meta.m_tile;
    if (m_npu == 0) {
        run_gpu_only(call, gpu_stream);
        return 0;
    }
    const uint32_t m_gpu = call.m - m_npu;

    // Ensure any prior async GPU producer kernel (e.g. K1/K2) completes & flushes L2
    // before the NPU DMA reads x_q / x_scale / x_sum!
    if (hipError_t sync_err = hipStreamSynchronize(gpu_stream); sync_err != hipSuccess) {
        throw std::runtime_error(std::string("HybridPrefill pre-NPU hipStreamSynchronize failed: ") +
                                 hipGetErrorString(sync_err));
    }

    // 1) Launch NPU slice [0, m_npu) asynchronously on persistent worker thread.
    npu::Fq4DispatchDesc desc{};
    desc.w_packed = call.w.w_packed;
    desc.w_scale = call.w.w_scale;
    desc.w_offset = call.w.w_offset;
    desc.x_q = call.x_q;
    desc.x_sum = call.x_sum;
    desc.x_scale = call.x_scale;
    desc.y_bf16 = call.y_bf16;
    desc.m = m_npu;
    desc.n_begin = 0;
    desc.n_count = call.w.n;
    desc.y_stride = call.w.n;

    {
        std::lock_guard<std::mutex> lk(mu_);
        job_gemm_ = &npu_gemm;
        job_chunked_ = nullptr;
        job_desc_ = desc;
        job_batch_ = doorbell_batch;
        job_timeout_ns_ = timeout_ns;
        job_err_ = nullptr;
        job_done_ = false;
        has_job_ = true;
    }
    cv_req_.notify_one();

    // RAII guard ensures the in-flight worker job finishes even if GPU launch throws.
    struct WorkerWaitGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& done;
        std::exception_ptr& err;
        bool waited = false;
        std::exception_ptr wait() {
            if (waited) return nullptr;
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return done; });
            waited = true;
            return err;
        }
        ~WorkerWaitGuard() {
            if (!waited) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return done; });
                waited = true;
            }
        }
    } guard{mu_, cv_done_, job_done_, job_err_};

    // 2) Simultaneously launch GPU K5 slice [m_npu, call.m) reading EXACT SAME weight pointers!
    hipError_t gpu_err = hipSuccess;
    if (m_gpu > 0) {
        const uint32_t ng = call.w.k / call.w.group_size;
        gpu_err = gpu::gemm_fq4_w4a8_prefill_bf16(
            call.w.w_packed,
            reinterpret_cast<const __half*>(call.w.w_scale),
            reinterpret_cast<const __half*>(call.w.w_offset),
            call.x_q + static_cast<std::size_t>(m_npu) * call.w.k,
            reinterpret_cast<const __half*>(call.x_scale + m_npu),
            call.x_sum + static_cast<std::size_t>(m_npu) * ng,
            reinterpret_cast<__hip_bfloat16*>(call.y_bf16 + static_cast<std::size_t>(m_npu) * call.w.n),
            static_cast<int>(m_gpu),
            static_cast<int>(call.w.n),
            static_cast<int>(call.w.k),
            static_cast<int>(call.w.group_size),
            gpu_stream,
            static_cast<int>(call.w.packed_row_stride_bytes));
        if (gpu_err == hipSuccess) {
            gpu_err = hipStreamSynchronize(gpu_stream);
        }
    }

    // 3) Wait for NPU slice completion and propagate errors cleanly.
    std::exception_ptr npu_err = guard.wait();
    if (npu_err) {
        std::rethrow_exception(npu_err);
    }
    if (gpu_err != hipSuccess) {
        throw std::runtime_error(std::string("HybridPrefill GPU K5 failed: ") +
                                 hipGetErrorString(gpu_err));
    }
    return m_npu;
}

uint32_t HybridPrefillExecutor::run_fq4_chunked(const npu::NpuFq4KChunkedGemm& npu_gemm,
                                                const HybridFq4Call& call,
                                                uint32_t m_npu,
                                                hipStream_t gpu_stream,
                                                uint32_t doorbell_batch,
                                                uint64_t timeout_ns) {
    validate_fq4_call_ptrs(call);
    if (!npu_gemm.valid() || m_npu == 0) {
        run_gpu_only(call, gpu_stream);
        return 0;
    }
    const auto& meta = npu_gemm.meta();
    const uint32_t eff_stride =
        call.w.packed_row_stride_bytes == 0 ? (call.w.k / 2) : call.w.packed_row_stride_bytes;
    const bool shape_ok = call.w.k == meta.k && call.w.n == meta.n_total &&
                          call.w.group_size == meta.k_grp && eff_stride == meta.packed_stride &&
                          call.m >= meta.m_tile;
    if (!shape_ok) {
        run_gpu_only(call, gpu_stream);
        return 0;
    }

    m_npu = std::min(m_npu, call.m);
    m_npu = (m_npu / meta.m_tile) * meta.m_tile;
    if (m_npu == 0) {
        run_gpu_only(call, gpu_stream);
        return 0;
    }
    const uint32_t m_gpu = call.m - m_npu;

    if (hipError_t sync_err = hipStreamSynchronize(gpu_stream); sync_err != hipSuccess) {
        throw std::runtime_error(std::string("HybridPrefill pre-NPU hipStreamSynchronize failed: ") +
                                 hipGetErrorString(sync_err));
    }

    npu::Fq4DispatchDesc desc{};
    desc.w_packed = call.w.w_packed;
    desc.w_scale = call.w.w_scale;
    desc.w_offset = call.w.w_offset;
    desc.x_q = call.x_q;
    desc.x_sum = call.x_sum;
    desc.x_scale = call.x_scale;
    desc.y_bf16 = call.y_bf16;
    desc.m = m_npu;
    desc.n_begin = 0;
    desc.n_count = call.w.n;
    desc.y_stride = call.w.n;

    {
        std::lock_guard<std::mutex> lk(mu_);
        job_gemm_ = nullptr;
        job_chunked_ = &npu_gemm;
        job_desc_ = desc;
        job_batch_ = doorbell_batch;
        job_timeout_ns_ = timeout_ns;
        job_err_ = nullptr;
        job_done_ = false;
        has_job_ = true;
    }
    cv_req_.notify_one();

    struct WorkerWaitGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& done;
        std::exception_ptr& err;
        bool waited = false;
        std::exception_ptr wait() {
            if (waited) return nullptr;
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return done; });
            waited = true;
            return err;
        }
        ~WorkerWaitGuard() {
            if (!waited) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return done; });
                waited = true;
            }
        }
    } guard{mu_, cv_done_, job_done_, job_err_};

    hipError_t gpu_err = hipSuccess;
    if (m_gpu > 0) {
        const uint32_t ng = call.w.k / call.w.group_size;
        gpu_err = gpu::gemm_fq4_w4a8_prefill_bf16(
            call.w.w_packed,
            reinterpret_cast<const __half*>(call.w.w_scale),
            reinterpret_cast<const __half*>(call.w.w_offset),
            call.x_q + static_cast<std::size_t>(m_npu) * call.w.k,
            reinterpret_cast<const __half*>(call.x_scale + m_npu),
            call.x_sum + static_cast<std::size_t>(m_npu) * ng,
            reinterpret_cast<__hip_bfloat16*>(call.y_bf16 + static_cast<std::size_t>(m_npu) * call.w.n),
            static_cast<int>(m_gpu),
            static_cast<int>(call.w.n),
            static_cast<int>(call.w.k),
            static_cast<int>(call.w.group_size),
            gpu_stream,
            static_cast<int>(call.w.packed_row_stride_bytes));
        if (gpu_err == hipSuccess) {
            gpu_err = hipStreamSynchronize(gpu_stream);
        }
    }

    std::exception_ptr npu_err = guard.wait();
    if (npu_err) {
        std::rethrow_exception(npu_err);
    }
    if (gpu_err != hipSuccess) {
        throw std::runtime_error(std::string("HybridPrefill GPU K5 failed: ") +
                                 hipGetErrorString(gpu_err));
    }
    return m_npu;
}

} // namespace glimmer385::hybrid
