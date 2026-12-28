#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "glimmer385/engine.hpp"
#include "glimmer385/hybrid_prefill.hpp"
#include "glimmer385/npu_gemm.hpp"
#include "glimmer385/npu_hsa.hpp"

namespace glimmer385 {

enum class NpuPrefillMode {
    // Loads ONLY fq4_xstat_mlp_up_m{128|256} (104 hybrid GEMMs, ~55% of prefill FLOPs)
    // with strictly ZERO PDI switches across all 52 layers and mixed chunk sizes.
    MLP_ONLY = 0,
    // Loads all 4 single-PDI FQ4 shapes (mlp_up, qkv_gate, o_proj, down_proj) for
    // diagnostics/testing. Note: switching between PDIs recreates the AIE queue (~165 ms).
    ALL_SHAPES = 1,
};

struct HybridPrefillConfig {
    // Directory containing fq4_xstat_* subdirectories. Empty = auto-detect.
    std::string kernels_dir;
    NpuPrefillMode mode = NpuPrefillMode::MLP_ONLY;
    // Active NPU M-tile size (128 or 256).
    int m_tile = 256;
    // Minimum M to engage hybrid NPU+GPU split (smaller chunks fall back to GPU K5).
    int min_m = 512;
    // Optional explicit NPU row split override (0 = auto; clamped to <= M/2, multiple of m_tile).
    int npu_split_override = 0;
    uint32_t doorbell_batch = npu::kDefaultDoorbellBatch;
};

struct HybridPrefillStats {
    uint64_t hybrid_calls = 0;
    uint64_t gpu_fallback_calls = 0;
    uint64_t npu_rows_processed = 0;
    uint64_t gpu_rows_processed = 0;
    double hybrid_ms = 0.0;

    void reset() noexcept { *this = HybridPrefillStats{}; }
};

// Adapts M4's HybridPrefillExecutor + compiled aie2p FQ4 kernels to GlimmerEngine's
// PrefillLinearFn hook.
//
// Lifetime contract:
//   - NpuHsaContext must outlive HybridPrefillAdapter.
//   - Call engine.set_prefill_hook({}) (or destroy GlimmerEngine) BEFORE destroying
//     HybridPrefillAdapter.
//   - Requires EngineConfig::shared_scratch_ctx = &ctx (alloc_shared_coherent_buffer)
//     and G385LoadMode::SHARED_POOL weights (alloc_shared_buffer).
class HybridPrefillAdapter {
public:
    HybridPrefillAdapter(npu::NpuHsaContext& ctx, HybridPrefillConfig cfg = {});
    ~HybridPrefillAdapter();

    HybridPrefillAdapter(const HybridPrefillAdapter&) = delete;
    HybridPrefillAdapter& operator=(const HybridPrefillAdapter&) = delete;

    // Pre-prepare the single active PDI (in MLP_ONLY mode) so the first prompt prefill
    // incurs zero queue-recreation overhead.
    void warmup();

    // Returns a PrefillLinearFn callback suitable for GlimmerEngine::set_prefill_hook().
    // Captures `this`; clear the hook before destroying this adapter.
    PrefillLinearFn make_hook();

    const HybridPrefillStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_.reset(); }

    const HybridPrefillConfig& config() const noexcept { return cfg_; }
    std::size_t loaded_kernel_count() const noexcept { return kernels_.size(); }
    const std::string& resolved_kernels_dir() const noexcept { return kernels_dir_; }
    uint64_t queue_recreate_count() const noexcept { return ctx_.queue_recreate_count(); }

    // Resolves default npu_kernels directory (checks <exe_dir>/../../npu_kernels,
    // <exe_dir>/npu_kernels, and build/npu_kernels fallback).
    static std::string default_kernels_dir();

private:
    const npu::NpuFq4Gemm* find_kernel(uint32_t n, uint32_t k,
                                       uint32_t eff_stride, uint32_t group_size) const noexcept;
    int choose_m_npu(int m, int meta_m_tile) const noexcept;

    npu::NpuHsaContext& ctx_;
    HybridPrefillConfig cfg_{};
    std::string kernels_dir_;
    std::vector<npu::NpuFq4Gemm> kernels_;
    hybrid::HybridPrefillExecutor exec_;
    HybridPrefillStats stats_{};
};

}  // namespace glimmer385
