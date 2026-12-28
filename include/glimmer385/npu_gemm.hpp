#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glimmer385/npu_hsa.hpp"

namespace glimmer385::npu {

struct Fq4KernelMeta {
    uint32_t m_tile = 0;         // Rows computed per dispatch (e.g., 512 or 256)
    uint32_t k = 0;              // Full reduction dim (exact multiple of k_grp)
    uint32_t n_total = 0;        // Row stride of Y_bf16 in elements (compiled into BDs)
    uint32_t packed_stride = 0;  // Row stride of W_packed in bytes (e.g., 2176 for o_proj)
    uint32_t mt_sub = 0;
    uint32_t m_subs = 0;
    uint32_t nt = 0;
    uint32_t n_blk = 0;          // Cols computed per dispatch (= 8 * nt)
    uint32_t k_grp = 256;
    uint32_t k_groups = 0;
    uint32_t k_chunks = 1;
    uint32_t k_chunk = 0;
    uint32_t k_mode = 0;         // 0=single-K->bf16, 1=kc0->f32, 2=mid f32->f32, 3=last f32->bf16
    uint32_t n_rows = 4;
    uint32_t n_cols = 8;
};

struct Fq4DispatchDesc {
    // Raw .g385 zero-copy pointers (must reside in NpuHsaContext::alloc_shared_buffer()
    // or alloc_buffer() memory accessible by the AIE2P agent).
    const uint8_t* w_packed = nullptr;   // [N_rows_total, packed_stride]
    const uint16_t* w_scale = nullptr;   // fp16[N_rows_total, k_groups]
    const uint16_t* w_offset = nullptr;  // fp16[N_rows_total, k_groups]
    const int8_t* x_q = nullptr;         // [M, k]
    const int32_t* x_sum = nullptr;      // [M, k_groups]
    const uint16_t* x_scale = nullptr;   // fp16[M]
    uint16_t* y_bf16 = nullptr;          // bf16[M, y_stride] (used when k_mode in {0, 3})
    float* y_partial_fp32 = nullptr;     // fp32[M, y_stride] (used when k_mode in {1, 2, 3})

    uint32_t m = 0;          // Multiple of meta.m_tile
    uint32_t n_begin = 0;    // Starting output column (multiple of meta.n_blk)
    uint32_t n_count = 0;    // Number of output columns to compute (multiple of meta.n_blk)
    uint32_t y_stride = 0;   // Must equal meta.n_total (0 defaults to meta.n_total)
};

// Loaded AIE2P fractional_q4 (gs=256) W4A8 -> BF16 GEMM kernel.
// Reuses a single PDI across all tiled M/N strips with <= 32 packets per doorbell batch.
// Lifetime: NpuHsaContext must outlive all NpuFq4Gemm instances loaded from it (its NpuKernel
// frees HSA code/executable resources on destruction against the context).
class NpuFq4Gemm {
public:
    NpuFq4Gemm() = default;

    static NpuFq4Gemm load(NpuHsaContext& ctx, const std::string& kernel_dir);

    bool valid() const noexcept { return kernel_.valid(); }
    const Fq4KernelMeta& meta() const noexcept { return meta_; }
    const NpuKernel& kernel() const noexcept { return kernel_; }

    // Synchronously compute Y[0:m, n_begin:n_begin+n_count] zero-copy on AIE2P.
    void run(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
             uint32_t doorbell_batch = kDefaultDoorbellBatch,
             uint64_t timeout_ns = 0) const;

    // Convenience overload for single-strip or full-matrix timing (calls run() without alloc churn).
    void run_with_scratch(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
                          std::vector<ArgPair>& args_scratch,
                          std::vector<DispatchItem>& items_scratch,
                          uint32_t doorbell_batch = kDefaultDoorbellBatch,
                          uint64_t timeout_ns = 0) const;

private:
    NpuFq4Gemm(Fq4KernelMeta meta, NpuKernel kernel) noexcept
        : meta_(meta), kernel_(std::move(kernel)) {}

    Fq4KernelMeta meta_{};
    NpuKernel kernel_;
};

// Helper: parse simple flat JSON integer fields from meta.json (no external JSON dependency).
Fq4KernelMeta load_fq4_meta(const std::string& meta_path);

// Multi-chunk K-partitioned FQ4 GEMM (e.g., Glimmer down_proj: K=19968 = 3 x 6656).
// Runs kc0 (init y_partial_fp32) -> kc1..kc_{C-2} (accum fp32) -> kc_{C-1} (accum -> y_bf16)
// over a reusable caller/instance-owned shared FP32 scratch buffer.
class NpuFq4KChunkedGemm {
public:
    NpuFq4KChunkedGemm() = default;

    static NpuFq4KChunkedGemm load(NpuHsaContext& ctx,
                                   const std::vector<std::string>& chunk_dirs);

    bool valid() const noexcept { return chunks_.size() >= 2; }
    const Fq4KernelMeta& meta() const noexcept { return meta_; }
    std::size_t num_chunks() const noexcept { return chunks_.size(); }

    void run(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
             uint32_t doorbell_batch = kDefaultDoorbellBatch,
             uint64_t timeout_ns = 0) const;

    void run_with_scratch(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
                          std::vector<ArgPair>& args_scratch,
                          std::vector<DispatchItem>& items_scratch,
                          uint32_t doorbell_batch = kDefaultDoorbellBatch,
                          uint64_t timeout_ns = 0) const;

private:
    NpuFq4KChunkedGemm(std::vector<NpuFq4Gemm> chunks) noexcept
        : meta_(chunks.empty() ? Fq4KernelMeta{} : chunks.front().meta()),
          chunks_(std::move(chunks)) {}

    Fq4KernelMeta meta_{};
    std::vector<NpuFq4Gemm> chunks_;
    mutable NpuBuffer y_partial_scratch_;
};

enum class VisionQuantMode : uint32_t {
    INT4_AFFINE_GS32 = 0,  // w = q_u4 * scale + weight_min
    INT8_SYM_GS32 = 1,     // w = q_i8 * scale
};

struct VisionKernelMeta {
    uint32_t m_tile = 0;
    uint32_t k = 0;
    uint32_t n_total = 0;
    VisionQuantMode mode = VisionQuantMode::INT4_AFFINE_GS32;
    uint32_t mt_sub = 0;
    uint32_t m_subs = 0;
    uint32_t nt = 0;
    uint32_t n_blk = 0;  // 8 * nt (256)
    uint32_t k_grp = 32;
    uint32_t k_groups = 0;
};

struct VisionDispatchDesc {
    const uint8_t* w_data = nullptr;     // int4 packed uint8[N, K/2] or int8[N, K]
    const uint16_t* w_scale = nullptr;   // fp16[N, K/32]
    const uint16_t* w_min = nullptr;     // fp16[N, K/32] (nullptr allowed for int8_sym)
    const uint16_t* x_bf16 = nullptr;    // bf16[M, K]
    uint16_t* y_bf16 = nullptr;          // bf16[M, N_total]

    uint32_t m = 0;          // Multiple of meta.m_tile
    uint32_t n_begin = 0;    // Multiple of meta.n_blk
    uint32_t n_count = 0;    // Multiple of meta.n_blk
    uint32_t y_stride = 0;   // 0 defaults to meta.n_total
};

// Loaded AIE2P Vision Encoder (ViT-G/14) GEMM kernel (native bfp16ebs8 8x8T -> accfloat).
// Lifetime: NpuHsaContext must outlive all NpuVisionGemm instances loaded from it.
class NpuVisionGemm {
public:
    NpuVisionGemm() = default;

    static NpuVisionGemm load(NpuHsaContext& ctx, const std::string& kernel_dir);

    bool valid() const noexcept { return kernel_.valid(); }
    const VisionKernelMeta& meta() const noexcept { return meta_; }
    const NpuKernel& kernel() const noexcept { return kernel_; }

    void run(NpuHsaContext& ctx, const VisionDispatchDesc& desc,
             uint32_t doorbell_batch = kDefaultDoorbellBatch,
             uint64_t timeout_ns = 0) const;

    // Zero-allocation dispatch overload reusing caller-owned scratch vectors.
    void run_with_scratch(NpuHsaContext& ctx, const VisionDispatchDesc& desc,
                          std::vector<ArgPair>& args_scratch,
                          std::vector<DispatchItem>& items_scratch,
                          uint32_t doorbell_batch = kDefaultDoorbellBatch,
                          uint64_t timeout_ns = 0) const;

private:
    NpuVisionGemm(VisionKernelMeta meta, NpuKernel kernel) noexcept
        : meta_(meta), kernel_(std::move(kernel)) {}

    VisionKernelMeta meta_{};
    NpuKernel kernel_;
};

VisionKernelMeta load_vision_meta(const std::string& meta_path);

} // namespace glimmer385::npu
