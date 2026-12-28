#include "glimmer385/npu_gemm.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace glimmer385::npu {
namespace {

uint32_t parse_json_u32(const std::string& json, const char* key, bool required = true,
                        uint32_t fallback = 0) {
    const std::string pat = std::string("\"") + key + "\"";
    std::size_t pos = json.find(pat);
    if (pos == std::string::npos) {
        if (required) {
            throw std::runtime_error(std::string("meta.json missing required key: ") + key);
        }
        return fallback;
    }
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) {
        throw std::runtime_error(std::string("meta.json malformed value for key: ") + key);
    }
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) {
        ++pos;
    }
    std::size_t end = pos;
    while (end < json.size() && std::isdigit(static_cast<unsigned char>(json[end]))) {
        ++end;
    }
    if (end == pos) {
        throw std::runtime_error(std::string("meta.json non-integer value for key: ") + key);
    }
    return static_cast<uint32_t>(std::stoul(json.substr(pos, end - pos)));
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

} // namespace

Fq4KernelMeta load_fq4_meta(const std::string& meta_path) {
    const std::string json = read_text_file(meta_path);
    Fq4KernelMeta m{};
    m.m_tile = parse_json_u32(json, "M");
    m.k = parse_json_u32(json, "K");
    m.n_total = parse_json_u32(json, "N_total");
    m.packed_stride = parse_json_u32(json, "packed_stride");
    m.mt_sub = parse_json_u32(json, "mt_sub");
    m.m_subs = parse_json_u32(json, "m_subs");
    m.nt = parse_json_u32(json, "nt");
    m.n_blk = parse_json_u32(json, "n_blk");
    m.k_grp = parse_json_u32(json, "k_grp", false, 256);
    m.k_groups = parse_json_u32(json, "k_groups");
    m.k_chunks = parse_json_u32(json, "k_chunks", false, 1);
    m.k_chunk = parse_json_u32(json, "k_chunk", false, 0);
    m.k_mode = parse_json_u32(json, "k_mode", false, 0);
    m.n_rows = parse_json_u32(json, "n_rows", false, 4);
    m.n_cols = parse_json_u32(json, "n_cols", false, 8);
    if (m.m_tile == 0 || m.k == 0 || m.n_total == 0 || m.n_blk == 0 || m.k_groups == 0) {
        throw std::runtime_error("meta.json has zero dimension in: " + meta_path);
    }
    if (m.k_grp == 0) {
        throw std::runtime_error("meta.json has k_grp == 0 in: " + meta_path);
    }
    if (m.k_mode > 3) {
        throw std::runtime_error("meta.json has invalid k_mode > 3 in: " + meta_path);
    }
    if ((m.k % 2) != 0) {
        throw std::runtime_error("meta.json has odd K in: " + meta_path);
    }
    if (static_cast<uint64_t>(m.k_groups) * static_cast<uint64_t>(m.k_grp) !=
        static_cast<uint64_t>(m.k)) {
        throw std::runtime_error("meta.json k_groups * k_grp != K in: " + meta_path);
    }
    if ((m.n_total % m.n_blk) != 0) {
        throw std::runtime_error("meta.json n_total not divisible by n_blk in: " + meta_path);
    }
    if (m.packed_stride < m.k / 2) {
        throw std::runtime_error("meta.json packed_stride < K/2 in: " + meta_path);
    }
    return m;
}

NpuFq4Gemm NpuFq4Gemm::load(NpuHsaContext& ctx, const std::string& kernel_dir) {
    Fq4KernelMeta meta = load_fq4_meta(kernel_dir + "/meta.json");
    NpuKernel kernel = ctx.load_pdi_insts(kernel_dir + "/main.pdi", kernel_dir + "/insts.bin");
    return NpuFq4Gemm(meta, std::move(kernel));
}

void NpuFq4Gemm::run(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
                     uint32_t doorbell_batch, uint64_t timeout_ns) const {
    std::vector<ArgPair> args_scratch;
    std::vector<DispatchItem> items_scratch;
    run_with_scratch(ctx, desc, args_scratch, items_scratch, doorbell_batch, timeout_ns);
}

void NpuFq4Gemm::run_with_scratch(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
                                  std::vector<ArgPair>& args_scratch,
                                  std::vector<DispatchItem>& items_scratch,
                                  uint32_t doorbell_batch, uint64_t timeout_ns) const {
    if (!valid()) {
        throw std::runtime_error("NpuFq4Gemm::run called on unloaded kernel");
    }
    if (!desc.w_packed || !desc.w_scale || !desc.w_offset ||
        !desc.x_q || !desc.x_sum || !desc.x_scale) {
        throw std::invalid_argument("NpuFq4Gemm::run received null input pointer");
    }
    const bool write_fp32 = (meta_.k_mode == 1 || meta_.k_mode == 2);
    const bool read_partial = (meta_.k_mode == 2 || meta_.k_mode == 3);
    if (write_fp32 && !desc.y_partial_fp32) {
        throw std::invalid_argument("NpuFq4Gemm::run k_mode 1/2 requires y_partial_fp32");
    }
    if (!write_fp32 && !desc.y_bf16) {
        throw std::invalid_argument("NpuFq4Gemm::run k_mode 0/3 requires y_bf16");
    }
    if (read_partial && !desc.y_partial_fp32) {
        throw std::invalid_argument("NpuFq4Gemm::run k_mode 2/3 requires y_partial_fp32");
    }
    const uint32_t y_stride = desc.y_stride == 0 ? meta_.n_total : desc.y_stride;
    if (y_stride != meta_.n_total) {
        throw std::invalid_argument("NpuFq4Gemm::run y_stride must match compiled meta.n_total");
    }
    if (desc.m == 0 || (desc.m % meta_.m_tile) != 0) {
        throw std::invalid_argument("NpuFq4Gemm::run m must be a positive multiple of meta.m_tile");
    }
    if (desc.n_count == 0 || (desc.n_count % meta_.n_blk) != 0 || (desc.n_begin % meta_.n_blk) != 0) {
        throw std::invalid_argument("NpuFq4Gemm::run n_begin/n_count must be multiples of meta.n_blk");
    }
    if (desc.n_begin > meta_.n_total || desc.n_count > meta_.n_total - desc.n_begin) {
        throw std::invalid_argument("NpuFq4Gemm::run n_begin + n_count exceeds meta.n_total");
    }

    const uint32_t m_tiles = desc.m / meta_.m_tile;
    const uint32_t n_strips = desc.n_count / meta_.n_blk;
    const std::size_t total_dispatches =
        static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(n_strips);

    const std::size_t num_args = read_partial ? 8u : 7u;
    args_scratch.resize(total_dispatches * num_args);
    items_scratch.resize(total_dispatches);

    const uint64_t w_packed_strip_bytes =
        static_cast<uint64_t>(meta_.n_blk) * static_cast<uint64_t>(meta_.packed_stride);
    const uint64_t w_meta_strip_bytes =
        static_cast<uint64_t>(meta_.n_blk) * static_cast<uint64_t>(meta_.k_groups) * sizeof(uint16_t);
    const uint64_t x_q_tile_bytes =
        static_cast<uint64_t>(meta_.m_tile) * static_cast<uint64_t>(meta_.k);
    const uint64_t x_sum_tile_bytes =
        static_cast<uint64_t>(meta_.m_tile) * static_cast<uint64_t>(meta_.k_groups) * sizeof(int32_t);
    const uint64_t x_scale_tile_bytes =
        static_cast<uint64_t>(meta_.m_tile) * sizeof(uint16_t);
    const uint64_t y_elem_bytes = write_fp32 ? 4u : 2u;
    const uint64_t y_strip_elems =
        static_cast<uint64_t>(meta_.m_tile - 1) * static_cast<uint64_t>(y_stride) +
        static_cast<uint64_t>(meta_.n_blk);
    const uint64_t y_strip_bytes = y_strip_elems * y_elem_bytes;
    const uint64_t y_partial_bytes = y_strip_elems * 4u;

    std::size_t idx = 0;
    for (uint32_t mt = 0; mt < m_tiles; ++mt) {
        const uint32_t m_off = mt * meta_.m_tile;
        const uint64_t x_q_va =
            reinterpret_cast<uint64_t>(desc.x_q + static_cast<std::size_t>(m_off) * meta_.k);
        const uint64_t x_sum_va =
            reinterpret_cast<uint64_t>(desc.x_sum + static_cast<std::size_t>(m_off) * meta_.k_groups);
        const uint64_t x_scale_va =
            reinterpret_cast<uint64_t>(desc.x_scale + m_off);

        for (uint32_t ns = 0; ns < n_strips; ++ns) {
            const uint32_t n_off = desc.n_begin + ns * meta_.n_blk;
            const uint64_t w_packed_va = reinterpret_cast<uint64_t>(
                desc.w_packed + static_cast<std::size_t>(n_off) * meta_.packed_stride);
            const uint64_t w_scale_va = reinterpret_cast<uint64_t>(
                desc.w_scale + static_cast<std::size_t>(n_off) * meta_.k_groups);
            const uint64_t w_offset_va = reinterpret_cast<uint64_t>(
                desc.w_offset + static_cast<std::size_t>(n_off) * meta_.k_groups);
            const uint64_t y_partial_va = desc.y_partial_fp32
                ? reinterpret_cast<uint64_t>(desc.y_partial_fp32 + static_cast<std::size_t>(m_off) * y_stride + n_off)
                : 0u;
            const uint64_t y_va = write_fp32
                ? y_partial_va
                : reinterpret_cast<uint64_t>(desc.y_bf16 + static_cast<std::size_t>(m_off) * y_stride + n_off);

            ArgPair* ap = &args_scratch[idx * num_args];
            ap[0] = {w_packed_va, w_packed_strip_bytes};
            ap[1] = {w_scale_va, w_meta_strip_bytes};
            ap[2] = {w_offset_va, w_meta_strip_bytes};
            ap[3] = {x_q_va, x_q_tile_bytes};
            ap[4] = {x_sum_va, x_sum_tile_bytes};
            ap[5] = {x_scale_va, x_scale_tile_bytes};
            ap[6] = {y_va, y_strip_bytes};
            if (read_partial) {
                ap[7] = {y_partial_va, y_partial_bytes};
            }

            items_scratch[idx] = {&kernel_, std::span<const ArgPair>(ap, num_args)};
            ++idx;
        }
    }

    ctx.dispatch_chain_sync(items_scratch, doorbell_batch, timeout_ns);
}

NpuFq4KChunkedGemm NpuFq4KChunkedGemm::load(NpuHsaContext& ctx,
                                            const std::vector<std::string>& chunk_dirs) {
    if (chunk_dirs.size() < 2) {
        throw std::invalid_argument("NpuFq4KChunkedGemm::load requires at least 2 chunk dirs");
    }
    std::vector<NpuFq4Gemm> chunks;
    chunks.reserve(chunk_dirs.size());
    for (std::size_t i = 0; i < chunk_dirs.size(); ++i) {
        auto g = NpuFq4Gemm::load(ctx, chunk_dirs[i]);
        const auto& m = g.meta();
        if (m.k_chunks != chunk_dirs.size() || m.k_chunk != i) {
            throw std::runtime_error("NpuFq4KChunkedGemm chunk metadata mismatch: " + chunk_dirs[i]);
        }
        const uint32_t expected_mode = (i == 0) ? 1u : ((i + 1 == chunk_dirs.size()) ? 3u : 2u);
        if (m.k_mode != expected_mode) {
            throw std::runtime_error("NpuFq4KChunkedGemm unexpected k_mode in: " + chunk_dirs[i]);
        }
        if (i > 0) {
            const auto& m0 = chunks.front().meta();
            if (m.m_tile != m0.m_tile || m.k != m0.k || m.n_total != m0.n_total ||
                m.n_blk != m0.n_blk || m.packed_stride != m0.packed_stride || m.k_grp != m0.k_grp) {
                throw std::runtime_error("NpuFq4KChunkedGemm incompatible chunk shape: " + chunk_dirs[i]);
            }
        }
        chunks.push_back(std::move(g));
    }
    return NpuFq4KChunkedGemm(std::move(chunks));
}

void NpuFq4KChunkedGemm::run(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
                             uint32_t doorbell_batch, uint64_t timeout_ns) const {
    std::vector<ArgPair> args_scratch;
    std::vector<DispatchItem> items_scratch;
    run_with_scratch(ctx, desc, args_scratch, items_scratch, doorbell_batch, timeout_ns);
}

void NpuFq4KChunkedGemm::run_with_scratch(NpuHsaContext& ctx, const Fq4DispatchDesc& desc,
                                          std::vector<ArgPair>& args_scratch,
                                          std::vector<DispatchItem>& items_scratch,
                                          uint32_t doorbell_batch, uint64_t timeout_ns) const {
    if (!valid()) {
        throw std::runtime_error("NpuFq4KChunkedGemm::run called on unloaded kernel");
    }
    const auto& m0 = chunks_.front().meta();
    const uint32_t y_stride = desc.y_stride == 0 ? m0.n_total : desc.y_stride;
    if (desc.m == 0 || (desc.m % m0.m_tile) != 0) {
        throw std::invalid_argument("NpuFq4KChunkedGemm::run m must be a positive multiple of meta.m_tile");
    }
    if (y_stride != m0.n_total) {
        throw std::invalid_argument("NpuFq4KChunkedGemm::run y_stride must match compiled meta.n_total");
    }
    const std::size_t need_bytes =
        static_cast<std::size_t>(desc.m) * static_cast<std::size_t>(y_stride) * sizeof(float);
    Fq4DispatchDesc d = desc;
    if (d.y_partial_fp32 == nullptr) {
        if (!y_partial_scratch_.valid() || y_partial_scratch_.size() < need_bytes) {
            y_partial_scratch_ = ctx.alloc_buffer(need_bytes);
        }
        d.y_partial_fp32 = y_partial_scratch_.as<float>();
    }
    for (const auto& chunk : chunks_) {
        chunk.run_with_scratch(ctx, d, args_scratch, items_scratch, doorbell_batch, timeout_ns);
    }
}

VisionKernelMeta load_vision_meta(const std::string& meta_path) {
    const std::string json = read_text_file(meta_path);
    VisionKernelMeta m{};
    m.m_tile = parse_json_u32(json, "M");
    m.k = parse_json_u32(json, "K");
    m.n_total = parse_json_u32(json, "N_total");
    m.mt_sub = parse_json_u32(json, "mt_sub");
    m.m_subs = parse_json_u32(json, "m_subs");
    m.nt = parse_json_u32(json, "nt");
    m.n_blk = parse_json_u32(json, "n_blk");
    m.k_grp = parse_json_u32(json, "k_grp", false, 32);
    m.k_groups = parse_json_u32(json, "k_groups");
    if (json.find("\"int8_sym\"") != std::string::npos) {
        m.mode = VisionQuantMode::INT8_SYM_GS32;
    } else if (json.find("\"int4_affine\"") != std::string::npos) {
        m.mode = VisionQuantMode::INT4_AFFINE_GS32;
    } else {
        throw std::runtime_error("vision meta.json missing valid mode in: " + meta_path);
    }
    if (m.m_tile == 0 || m.k == 0 || m.n_total == 0 || m.n_blk == 0 || m.k_groups == 0) {
        throw std::runtime_error("vision meta.json has zero dimension in: " + meta_path);
    }
    if (m.k_grp == 0) {
        throw std::runtime_error("vision meta.json has k_grp == 0 in: " + meta_path);
    }
    if ((m.k % 2) != 0) {
        throw std::runtime_error("vision meta.json has odd K in: " + meta_path);
    }
    if (static_cast<uint64_t>(m.k_groups) * static_cast<uint64_t>(m.k_grp) !=
        static_cast<uint64_t>(m.k)) {
        throw std::runtime_error("vision meta.json k_groups * k_grp != K in: " + meta_path);
    }
    if ((m.n_total % m.n_blk) != 0) {
        throw std::runtime_error("vision meta.json n_total not divisible by n_blk in: " + meta_path);
    }
    return m;
}

NpuVisionGemm NpuVisionGemm::load(NpuHsaContext& ctx, const std::string& kernel_dir) {
    VisionKernelMeta meta = load_vision_meta(kernel_dir + "/meta.json");
    NpuKernel kernel = ctx.load_pdi_insts(kernel_dir + "/main.pdi", kernel_dir + "/insts.bin");
    return NpuVisionGemm(meta, std::move(kernel));
}

void NpuVisionGemm::run(NpuHsaContext& ctx, const VisionDispatchDesc& desc,
                        uint32_t doorbell_batch, uint64_t timeout_ns) const {
    std::vector<ArgPair> args_scratch;
    std::vector<DispatchItem> items_scratch;
    run_with_scratch(ctx, desc, args_scratch, items_scratch, doorbell_batch, timeout_ns);
}

void NpuVisionGemm::run_with_scratch(NpuHsaContext& ctx, const VisionDispatchDesc& desc,
                                     std::vector<ArgPair>& args_scratch,
                                     std::vector<DispatchItem>& items_scratch,
                                     uint32_t doorbell_batch, uint64_t timeout_ns) const {
    if (!valid()) {
        throw std::runtime_error("NpuVisionGemm::run called on unloaded kernel");
    }
    if (!desc.w_data || !desc.w_scale || !desc.x_bf16 || !desc.y_bf16) {
        throw std::invalid_argument("NpuVisionGemm::run received null pointer");
    }
    if (meta_.mode == VisionQuantMode::INT4_AFFINE_GS32 && !desc.w_min) {
        throw std::invalid_argument("NpuVisionGemm::run int4_affine requires w_min");
    }
    const uint32_t y_stride = desc.y_stride == 0 ? meta_.n_total : desc.y_stride;
    if (y_stride != meta_.n_total) {
        throw std::invalid_argument("NpuVisionGemm::run y_stride must match meta.n_total");
    }
    if (desc.m == 0 || (desc.m % meta_.m_tile) != 0) {
        throw std::invalid_argument("NpuVisionGemm::run m must be a positive multiple of meta.m_tile");
    }
    if (desc.n_count == 0 || (desc.n_count % meta_.n_blk) != 0 || (desc.n_begin % meta_.n_blk) != 0) {
        throw std::invalid_argument("NpuVisionGemm::run n_begin/n_count must be multiples of meta.n_blk");
    }
    if (desc.n_begin > meta_.n_total || desc.n_count > meta_.n_total - desc.n_begin) {
        throw std::invalid_argument("NpuVisionGemm::run n_begin + n_count exceeds meta.n_total");
    }

    const uint32_t m_tiles = desc.m / meta_.m_tile;
    const uint32_t n_strips = desc.n_count / meta_.n_blk;
    const std::size_t total = static_cast<std::size_t>(m_tiles) * n_strips;

    constexpr std::size_t kNumArgs = 5;
    args_scratch.resize(total * kNumArgs);
    items_scratch.resize(total);

    const uint64_t row_bytes = (meta_.mode == VisionQuantMode::INT4_AFFINE_GS32)
                                   ? static_cast<uint64_t>(meta_.k / 2)
                                   : static_cast<uint64_t>(meta_.k);
    const uint64_t w_strip_bytes = static_cast<uint64_t>(meta_.n_blk) * row_bytes;
    const uint64_t w_meta_strip_bytes =
        static_cast<uint64_t>(meta_.n_blk) * meta_.k_groups * sizeof(uint16_t);
    const uint64_t x_tile_bytes =
        static_cast<uint64_t>(meta_.m_tile) * meta_.k * sizeof(uint16_t);
    const uint64_t y_strip_bytes =
        (static_cast<uint64_t>(meta_.m_tile - 1) * y_stride + meta_.n_blk) * sizeof(uint16_t);

    // For int8_sym, pass w_scale VA as dummy arg2 (never read by kernel).
    const uint16_t* min_base = desc.w_min ? desc.w_min : desc.w_scale;

    std::size_t idx = 0;
    for (uint32_t mt = 0; mt < m_tiles; ++mt) {
        const uint32_t m_off = mt * meta_.m_tile;
        const uint64_t x_va =
            reinterpret_cast<uint64_t>(desc.x_bf16 + static_cast<std::size_t>(m_off) * meta_.k);
        for (uint32_t ns = 0; ns < n_strips; ++ns) {
            const uint32_t n_off = desc.n_begin + ns * meta_.n_blk;
            const uint64_t wd_va =
                reinterpret_cast<uint64_t>(desc.w_data + static_cast<std::size_t>(n_off) * row_bytes);
            const uint64_t ws_va =
                reinterpret_cast<uint64_t>(desc.w_scale + static_cast<std::size_t>(n_off) * meta_.k_groups);
            const uint64_t wm_va =
                reinterpret_cast<uint64_t>(min_base + static_cast<std::size_t>(n_off) * meta_.k_groups);
            const uint64_t y_va =
                reinterpret_cast<uint64_t>(desc.y_bf16 + static_cast<std::size_t>(m_off) * y_stride + n_off);

            ArgPair* ap = &args_scratch[idx * kNumArgs];
            ap[0] = {wd_va, w_strip_bytes};
            ap[1] = {ws_va, w_meta_strip_bytes};
            ap[2] = {wm_va, w_meta_strip_bytes};
            ap[3] = {x_va, x_tile_bytes};
            ap[4] = {y_va, y_strip_bytes};
            items_scratch[idx] = {&kernel_, std::span<const ArgPair>(ap, kNumArgs)};
            ++idx;
        }
    }

    ctx.dispatch_chain_sync(items_scratch, doorbell_batch, timeout_ns);
}

} // namespace glimmer385::npu
