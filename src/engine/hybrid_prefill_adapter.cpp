#include "glimmer385/hybrid_prefill_adapter.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer385 {
namespace {

namespace fs = std::filesystem;

bool has_fq4_kernels(const fs::path& dir) {
    return fs::is_regular_file(dir / "fq4_xstat_mlp_up_m256" / "meta.json") ||
           fs::is_regular_file(dir / "fq4_xstat_mlp_up_m128" / "meta.json");
}

std::string get_exe_dir() {
    std::string buf(4096, '\0');
    const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (n <= 0) return {};
    buf.resize(static_cast<std::size_t>(n));
    return fs::path(buf).parent_path().string();
}

}  // namespace

std::string HybridPrefillAdapter::default_kernels_dir() {
    std::vector<fs::path> candidates;
    const std::string exe_dir = get_exe_dir();
    if (!exe_dir.empty()) {
        candidates.emplace_back(fs::path(exe_dir) / ".." / ".." / "npu_kernels");
        candidates.emplace_back(fs::path(exe_dir) / "npu_kernels");
    }
    candidates.emplace_back("/home/leo/projects/glimmer-385/build/npu_kernels");
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_directory(c, ec) && has_fq4_kernels(c)) {
            return fs::weakly_canonical(c, ec).string();
        }
    }
    return "/home/leo/projects/glimmer-385/build/npu_kernels";
}

HybridPrefillAdapter::HybridPrefillAdapter(npu::NpuHsaContext& ctx, HybridPrefillConfig cfg)
    : ctx_(ctx), cfg_(std::move(cfg)), exec_(ctx) {
    if (cfg_.m_tile != 128 && cfg_.m_tile != 256) {
        throw std::invalid_argument("HybridPrefillConfig::m_tile must be 128 or 256");
    }
    if (cfg_.min_m < cfg_.m_tile) {
        cfg_.min_m = cfg_.m_tile;
    }
    if (cfg_.npu_split_override < 0) {
        throw std::invalid_argument("HybridPrefillConfig::npu_split_override must be >= 0");
    }

    kernels_dir_ = cfg_.kernels_dir.empty() ? default_kernels_dir() : cfg_.kernels_dir;
    const std::string suffix = (cfg_.m_tile == 128) ? "_m128" : "_m256";

    std::vector<std::string> names;
    if (cfg_.mode == NpuPrefillMode::MLP_ONLY) {
        names.push_back("fq4_xstat_mlp_up" + suffix);
    } else {
        names.push_back("fq4_xstat_mlp_up" + suffix);
        names.push_back("fq4_xstat_qkv_gate" + suffix);
        names.push_back("fq4_xstat_o_proj" + suffix);
        names.push_back("fq4_xstat_down_proj" + suffix);
    }

    kernels_.reserve(names.size());
    for (const auto& name : names) {
        const fs::path kdir = fs::path(kernels_dir_) / name;
        if (!fs::is_regular_file(kdir / "meta.json")) {
            throw std::runtime_error("Missing NPU FQ4 kernel directory: " + kdir.string());
        }
        npu::NpuFq4Gemm k = npu::NpuFq4Gemm::load(ctx_, kdir.string());
        if (k.meta().k_mode != 0) {
            throw std::runtime_error("HybridPrefillAdapter requires single-PDI k_mode==0 kernel: " + name);
        }
        kernels_.push_back(std::move(k));
    }
}

HybridPrefillAdapter::~HybridPrefillAdapter() = default;

void HybridPrefillAdapter::warmup() {
    if (!kernels_.empty()) {
        ctx_.prepare_kernel(kernels_.front().kernel());
    }
}

const npu::NpuFq4Gemm* HybridPrefillAdapter::find_kernel(uint32_t n, uint32_t k,
                                                         uint32_t eff_stride,
                                                         uint32_t group_size) const noexcept {
    for (const auto& g : kernels_) {
        const auto& m = g.meta();
        if (m.k_mode == 0 && m.n_total == n && m.k == k &&
            m.packed_stride == eff_stride && m.k_grp == group_size) {
            return &g;
        }
    }
    return nullptr;
}

int HybridPrefillAdapter::choose_m_npu(int m, int meta_m_tile) const noexcept {
    if (meta_m_tile <= 0 || m < meta_m_tile) return 0;
    const int max_npu = std::max(0, m / 2);
    int target = 0;
    if (cfg_.npu_split_override > 0) {
        target = cfg_.npu_split_override;
    } else if (meta_m_tile == 256) {
        // Empirical best split under 35-44 W APU cap: m_npu=256 beats GPU-only
        // across M=512 (1.06x), M=768, and M=1024 (1.30x) with 0 PDI switches.
        target = 256;
    } else {
        // m_tile == 128: m_npu=128 at M=512 (1.09x), m_npu=256 at M>=768.
        target = (m >= 768) ? 256 : 128;
    }
    target = std::min(target, max_npu);
    return (target / meta_m_tile) * meta_m_tile;
}

PrefillLinearFn HybridPrefillAdapter::make_hook() {
    return [this](const FQ4TensorView& W,
                  const int8_t* x_q,
                  const __half* x_scale,
                  const int32_t* x_sum,
                  __hip_bfloat16* y_bf16,
                  int M,
                  hipStream_t stream) -> bool {
        if (M < cfg_.min_m || W.group_size != 256) {
            stats_.gpu_fallback_calls++;
            return false;
        }
        const uint32_t n = static_cast<uint32_t>(W.n);
        const uint32_t k = static_cast<uint32_t>(W.k);
        const uint32_t gs = static_cast<uint32_t>(W.group_size);
        const uint32_t eff_stride = (W.packed_row_stride_bytes == 0)
            ? (k / 2u)
            : static_cast<uint32_t>(W.packed_row_stride_bytes);

        const npu::NpuFq4Gemm* gemm = find_kernel(n, k, eff_stride, gs);
        if (!gemm) {
            stats_.gpu_fallback_calls++;
            return false;
        }
        const int m_npu = choose_m_npu(M, static_cast<int>(gemm->meta().m_tile));
        if (m_npu <= 0) {
            stats_.gpu_fallback_calls++;
            return false;
        }

        hybrid::HybridFq4Call call{};
        call.w.w_packed = W.weight_packed;
        call.w.w_scale = reinterpret_cast<const uint16_t*>(W.weight_scale);
        call.w.w_offset = reinterpret_cast<const uint16_t*>(W.weight_offset);
        call.w.n = n;
        call.w.k = k;
        call.w.group_size = gs;
        call.w.packed_row_stride_bytes = eff_stride;
        call.x_q = x_q;
        call.x_scale = reinterpret_cast<const uint16_t*>(x_scale);
        call.x_sum = x_sum;
        call.y_bf16 = reinterpret_cast<uint16_t*>(y_bf16);
        call.m = static_cast<uint32_t>(M);

        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t ran_npu = exec_.run_fq4(*gemm, call, static_cast<uint32_t>(m_npu),
                                               stream, cfg_.doorbell_batch);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (ran_npu == 0) {
            stats_.gpu_fallback_calls++;
            // run_fq4 already executed GPU-only K5 fallback; return true so caller does not rerun.
            return true;
        }
        stats_.hybrid_calls++;
        stats_.npu_rows_processed += ran_npu;
        stats_.gpu_rows_processed += static_cast<uint64_t>(M - static_cast<int>(ran_npu));
        stats_.hybrid_ms += ms;
        return true;
    };
}

}  // namespace glimmer385
