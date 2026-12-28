#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include "glimmer385/g385_format.hpp"
#include "glimmer385/npu_hsa.hpp"

namespace glimmer385 {

enum class G385LoadMode {
    // Allocate a single zero-copy {CPU, gfx1151, aie2p} pinned buffer via
    // NpuHsaContext::alloc_shared_buffer() and pread payloads directly into it.
    SHARED_POOL,
    // Read-only demand-paged POSIX mmap (used for lazy vision encoder shard or CPU-only tests).
    MMAP_READONLY,
};

struct G385LoadOptions {
    G385LoadMode mode = G385LoadMode::SHARED_POOL;
    bool verify_payload_crc = false;
    bool verify_tensor_crc = false;
};

struct FQ4TensorView {
    const uint8_t* weight_packed = nullptr;  // [N, packed_row_stride_bytes] uint8, low_nibble_even_col
    const __half* weight_scale = nullptr;    // [N, K/group_size] fp16
    const __half* weight_offset = nullptr;   // [N, K/group_size] fp16 fractional zero-point: (q + offset) * scale
    uint64_t n = 0;
    uint64_t k = 0;
    uint32_t group_size = 0;
    uint32_t packed_row_stride_bytes = 0;    // K/2 normally; K/2 + 128 on pow2 >= 1024 B (e.g. o_proj: 2176)
    uint32_t flags = 0;
    G385DType dtype = G385DType::INVALID;

    bool valid() const noexcept {
        return weight_packed != nullptr && weight_scale != nullptr && weight_offset != nullptr &&
               n > 0 && k > 0 && group_size > 0 && packed_row_stride_bytes >= k / 2 &&
               g385_is_fq4(dtype);
    }

    // Zero-copy row-slice view (e.g., extract q/k/v/gate from fused qkv_gate_proj).
    // Clears fused flags when returning a strict sub-range.
    FQ4TensorView slice_rows(uint64_t row_start, uint64_t row_count) const;
};

// Dedicated view for Meta vision INT4_AFFINE_GS32: dequant = q * weight_scale + weight_min.
// Kept distinct from FQ4TensorView so callers can never confuse weight_min with fractional weight_offset.
struct Int4AffineTensorView {
    const uint8_t* weight_packed = nullptr;  // [N, packed_row_stride_bytes] uint8, low_nibble_even_col
    const __half* weight_scale = nullptr;    // [N, K/32] fp16
    const __half* weight_min = nullptr;      // [N, K/32] fp16 additive bias: q * scale + min
    uint64_t n = 0;
    uint64_t k = 0;
    uint32_t group_size = 0;
    uint32_t packed_row_stride_bytes = 0;
    uint32_t flags = 0;

    bool valid() const noexcept {
        return weight_packed != nullptr && weight_scale != nullptr && weight_min != nullptr &&
               n > 0 && k > 0 && group_size == 32 && packed_row_stride_bytes >= k / 2;
    }
};

struct Int8SymTensorView {
    const int8_t* weight = nullptr;        // [N, K] int8
    const __half* weight_scale = nullptr;  // [N, K/group_size] fp16
    uint64_t n = 0;
    uint64_t k = 0;
    uint32_t group_size = 0;
    uint32_t flags = 0;

    bool valid() const noexcept {
        return weight != nullptr && weight_scale != nullptr && n > 0 && k > 0 && group_size > 0;
    }
};

struct BF16TensorView {
    const __hip_bfloat16* data = nullptr;
    uint64_t shape[kG385MaxDims] = {};
    uint32_t ndims = 0;
    uint32_t flags = 0;

    bool valid() const noexcept { return data != nullptr && ndims > 0; }
    bool needs_plus_one() const noexcept { return (flags & G385_TENSOR_FLAG_PLUS_ONE_NORM) != 0; }
    uint64_t numel() const noexcept {
        if (ndims == 0) return 0;
        uint64_t total = 1;
        for (uint32_t i = 0; i < ndims; ++i) total *= shape[i];
        return total;
    }
};

struct TargetLayerView {
    BF16TensorView input_layernorm;
    BF16TensorView post_attention_layernorm;
    BF16TensorView pre_feedforward_layernorm;
    BF16TensorView post_feedforward_layernorm;
    FQ4TensorView qkv_gate_proj;  // [8704, 6656] = [q(4096), k(256), v(256), gate(4096)]
    FQ4TensorView o_proj;
    FQ4TensorView mlp_gate_proj;
    FQ4TensorView mlp_up_proj;
    FQ4TensorView mlp_down_proj;
    bool is_global_nope = false;
};

struct TargetModelView {
    FQ4TensorView embed_tokens;
    FQ4TensorView lm_head;
    BF16TensorView final_norm;  // Note: final norm does NOT get +1!
    std::vector<TargetLayerView> layers;
};

struct DFlash2LayerView {
    BF16TensorView input_layernorm;
    BF16TensorView post_attention_layernorm;
    BF16TensorView q_norm;
    BF16TensorView k_norm;
    BF16TensorView attention_conv_base;
    BF16TensorView attention_conv_proj;
    BF16TensorView mlp_conv_base;
    BF16TensorView mlp_conv_proj;
    FQ4TensorView qkv_proj;  // [6144, 6656] = [q(4096), k(1024), v(1024)]
    FQ4TensorView o_proj;
    FQ4TensorView mlp_gate_proj;
    FQ4TensorView mlp_up_proj;
    FQ4TensorView mlp_down_proj;
};

struct DFlash2ModelView {
    FQ4TensorView fc;
    BF16TensorView hidden_norm;
    BF16TensorView final_norm;
    BF16TensorView selector_hidden_proj;
    BF16TensorView selector_prev_codebook;
    BF16TensorView selector_next_codebook;
    std::vector<DFlash2LayerView> layers;
};

struct VisionLayerView {
    BF16TensorView norm1_weight;
    BF16TensorView norm1_bias;
    BF16TensorView norm2_weight;
    BF16TensorView norm2_bias;
    Int4AffineTensorView q_proj;  // INT4_AFFINE_GS32
    BF16TensorView q_bias;
    Int4AffineTensorView k_proj;  // INT4_AFFINE_GS32
    BF16TensorView k_bias;
    Int8SymTensorView v_proj;     // INT8_SYM_GS32
    BF16TensorView v_bias;
    Int4AffineTensorView out_proj;  // INT4_AFFINE_GS32
    BF16TensorView out_bias;
    Int4AffineTensorView fc1;     // INT4_AFFINE_GS32
    BF16TensorView fc1_bias;
    Int8SymTensorView fc2;        // INT8_SYM_GS32
    BF16TensorView fc2_bias;
};

struct VisionModelView {
    BF16TensorView ln_pre_weight;
    BF16TensorView ln_pre_bias;
    BF16TensorView ln_post_weight;
    BF16TensorView ln_post_bias;
    BF16TensorView patch_embedding;
    BF16TensorView position_embedding_table;
    BF16TensorView adapter_fc1;
    BF16TensorView adapter_fc2;
    BF16TensorView vision_projection;
    std::vector<VisionLayerView> layers;
};

class G385Model {
public:
    G385Model() = default;
    ~G385Model();

    G385Model(const G385Model&) = delete;
    G385Model& operator=(const G385Model&) = delete;
    G385Model(G385Model&& other) noexcept;
    G385Model& operator=(G385Model&& other) noexcept;

    // Load into zero-copy {CPU, gfx1151, aie2p} shared pool (requires npu_ctx != nullptr
    // when opts.mode == G385LoadMode::SHARED_POOL).
    // Lifetime requirement: any G385Model loaded with SHARED_POOL holds an NpuBuffer referencing
    // npu_ctx and MUST be destroyed before npu_ctx.
    static G385Model load(const std::string& path,
                          npu::NpuHsaContext* npu_ctx = nullptr,
                          G385LoadOptions opts = {});

    // Convenience: lazy read-only mmap (does not allocate GPU/NPU pool memory).
    static G385Model load_mmap(const std::string& path, G385LoadOptions opts = {});

    bool valid() const noexcept { return payload_base_ != nullptr; }
    const G385Header& header() const noexcept { return header_; }
    const G385ModelParams& params() const noexcept { return header_.params; }
    G385Role role() const noexcept { return static_cast<G385Role>(header_.role); }
    G385LoadMode load_mode() const noexcept { return mode_; }
    std::size_t payload_bytes() const noexcept { return payload_bytes_; }
    const void* payload_base() const noexcept { return payload_base_; }
    std::span<const G385TensorDesc> tensors() const noexcept { return descs_; }

    // HSA shared buffer argument pair (valid when load_mode() == SHARED_POOL).
    npu::ArgPair shared_arg() const noexcept { return shared_buf_.as_arg(); }
    const npu::NpuBuffer& shared_buffer() const noexcept { return shared_buf_; }

    const G385TensorDesc* find_desc(std::string_view name) const noexcept;
    const void* ptr_at_file_offset(uint64_t file_offset) const;

    FQ4TensorView get_fq4(std::string_view name) const;
    Int4AffineTensorView get_int4_affine(std::string_view name) const;
    Int8SymTensorView get_int8_sym(std::string_view name) const;
    BF16TensorView get_bf16(std::string_view name) const;

    // Typed full-model views (throw std::runtime_error on role mismatch or missing tensor).
    TargetModelView target_view() const;
    DFlash2ModelView dflash2_view() const;
    VisionModelView vision_view() const;

    // Verify per-tensor CRC-32 values recorded in descriptors (for tests/diagnostics).
    void verify_all_tensor_crcs() const;

private:
    void reset() noexcept;
    void build_index();

    G385Header header_{};
    std::vector<G385TensorDesc> descs_;
    std::unordered_map<std::string_view, std::size_t> name_index_;

    G385LoadMode mode_ = G385LoadMode::MMAP_READONLY;
    npu::NpuBuffer shared_buf_;
    void* mmap_ptr_ = nullptr;
    std::size_t mmap_len_ = 0;
    const uint8_t* payload_base_ = nullptr;
    std::size_t payload_bytes_ = 0;
};

}  // namespace glimmer385
