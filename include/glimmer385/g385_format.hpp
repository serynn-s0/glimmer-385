#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

namespace glimmer385 {

// Little-endian binary container format for Muse Glimmer 1.5 (30B) + DFlash-2 + Vision.
// Layout:
//   [0, sizeof(G385Header))                         G385Header (512 bytes)
//   [tensor_table_offset, table_end)                G385TensorDesc[tensor_count] (256 bytes each)
//   [table_end, data_offset)                        zero padding to 4096-byte boundary
//   [data_offset, total_file_bytes)                 tensor payloads:
//     - primary payload (data_offset) aligned to 4096 bytes (ShimDMA / page-aligned direct IO)
//     - scale / offset payloads aligned to 64 bytes (>= uint4 128-bit GPU vector loads)
inline constexpr std::array<uint8_t, 8> kG385Magic = {'G', '3', '8', '5', 0x00, 0x01, 0x00, 0x00};
inline constexpr uint32_t kG385Version = 1;
inline constexpr std::size_t kG385PageAlign = 4096;
inline constexpr std::size_t kG385TensorAlign = 64;
inline constexpr std::size_t kG385Pow2StridePadBytes = 128;
inline constexpr std::size_t kG385MaxNameLen = 128;
inline constexpr std::size_t kG385MaxDims = 4;
inline constexpr std::size_t kG385MaxTargetLayers = 8;
inline constexpr std::size_t kG385LayerMaskWords = 4;  // Supports up to 256 layers.

enum class G385Role : uint32_t {
    INVALID = 0,
    TARGET_LLM = 1,
    DFLASH2_DRAFTER = 2,
    VISION_ENCODER = 3,
};

enum class G385DType : uint32_t {
    INVALID = 0,
    FQ4_GS256 = 1,         // uint8[N, K/2] + fp16 scale[N, K/256] + fp16 offset[N, K/256]: (q+offset)*scale
    FQ4_GS64 = 2,          // uint8[N, K/2] + fp16 scale[N, K/64]  + fp16 offset[N, K/64]:  (q+offset)*scale
    FQ4_GS32 = 3,          // uint8[N, K/2] + fp16 scale[N, K/32]  + fp16 offset[N, K/32]:  (q+offset)*scale
    INT4_AFFINE_GS32 = 4,  // uint8[N, K/2] + fp16 scale[N, K/32]  + fp16 min[N, K/32]:     q*scale+min
    INT8_SYM_GS32 = 5,     // int8[N, K]    + fp16 scale[N, K/32]:                          q*scale
    BF16 = 6,
    FP16 = 7,
    FP32 = 8,
    UINT8 = 9,
    INT8 = 10,
};

enum class G385NormMode : uint32_t {
    // Raw BF16 weights applied directly as w (DFlash-2 & Vision).
    RAW_BF16_DIRECT = 0,
    // Raw BF16 weights from Meta checkpoint: layer norms flagged with
    // G385_TENSOR_FLAG_PLUS_ONE_NORM apply bf16(w + 1); unflagged norms (final norm) apply w.
    RAW_BF16_PLUS_ONE_LAYER_NORMS = 1,
    // Reserved if a future export pre-folds bf16(w + 1) into stored bytes.
    PREFOLDED_BF16_PLUS_ONE = 2,
};

enum G385HeaderFlags : uint32_t {
    G385_HEADER_FLAG_NONE = 0,
    G385_HEADER_FLAG_HAS_PAYLOAD_CRC32 = 1u << 0,
};

enum G385TensorFlags : uint32_t {
    G385_TENSOR_FLAG_NONE = 0,
    G385_TENSOR_FLAG_PLUS_ONE_NORM = 1u << 0,       // Runtime applies bf16(w + 1)
    G385_TENSOR_FLAG_FUSED_QKV_GATE = 1u << 1,      // Stacked [q, k, v, gate] along axis 0
    G385_TENSOR_FLAG_FUSED_QKV = 1u << 2,           // Stacked [q, k, v] along axis 0
    G385_TENSOR_FLAG_ROTATE_HALF_ORDER = 1u << 3,   // HF half-split (NEOX) RoPE row order
    G385_TENSOR_FLAG_PREFOLDED_PLUS_ONE = 1u << 4,  // Stored BF16 bytes already include +1
    G385_TENSOR_FLAG_ROW_PADDED = 1u << 5,          // W_packed rows padded to packed_row_stride_bytes
};

struct alignas(8) G385ModelParams {
    // Core architecture dimensions
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_q_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t sliding_window = 0;
    uint32_t max_position_embeddings = 0;
    uint32_t norm_weight_mode = 0;  // G385NormMode
    uint32_t is_causal = 1;
    uint32_t reserved_arch = 0;

    // Numeric hyperparameters
    double output_multiplier = 1.0;
    float rope_theta = 0.0f;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 1.0f;
    float final_logit_softcapping = 0.0f;
    float reserved_num = 0.0f;

    // Layer attention type bitmask (bit l == 1 => full/global NoPE attention; 0 => sliding/window).
    uint64_t layer_is_global_mask[kG385LayerMaskWords] = {};

    // Special token IDs
    uint32_t bos_token_id = 0;
    uint32_t eos_token_id[2] = {};
    uint32_t pad_token_id = 0;
    uint32_t image_token_id = 0;
    uint32_t video_token_id = 0;

    // DFlash-2 parameters (dflash_target_layer_ids stores HF layer output indices from config.json;
    // these correspond to target layer INPUT residual indices (id + 1)).
    uint32_t dflash_num_target_layers = 0;
    uint32_t dflash_target_layer_ids[kG385MaxTargetLayers] = {};
    uint32_t dflash_block_size = 0;
    uint32_t dflash_mask_token_id = 0;
    uint32_t conv_kernel_size = 0;
    uint32_t conv_group_size = 0;
    uint32_t selector_rank = 0;
    uint32_t selector_top_k = 0;

    // Vision encoder parameters
    uint32_t vision_patch_size = 0;
    uint32_t vision_patch_temporal = 0;
    uint32_t vision_merge_size = 0;
    uint32_t vision_pos_emb_height = 0;
    uint32_t vision_pos_emb_width = 0;
    uint32_t vision_out_hidden_size = 0;
    uint32_t vision_projector_hidden_size = 0;
    uint32_t vision_video_compression_ratio = 0;
    uint32_t vision_use_ij_pos_encoding = 0;
    float vision_rope_theta = 0.0f;
    float vision_layer_norm_eps = 1e-5f;
    uint32_t reserved_tail[52] = {};
};

static_assert(sizeof(G385ModelParams) == 448, "G385ModelParams must be exactly 448 bytes");

struct alignas(8) G385Header {
    uint8_t magic[8] = {};
    uint32_t version = kG385Version;
    uint32_t header_size = sizeof(G385Header);
    uint32_t role = 0;          // G385Role
    uint32_t tensor_count = 0;
    uint64_t tensor_table_offset = sizeof(G385Header);
    uint64_t data_offset = 0;       // 4096-byte aligned start of payload section
    uint64_t total_file_bytes = 0;  // Exact file length
    uint32_t header_flags = 0;      // G385HeaderFlags
    // IEEE CRC-32 over [0, tensor_table_offset + tensor_count * sizeof(G385TensorDesc))
    // computed with this field zeroed.
    uint32_t header_crc32 = 0;
    // IEEE CRC-32 over [data_offset, total_file_bytes) when HAS_PAYLOAD_CRC32 is set.
    uint32_t payload_crc32 = 0;
    uint32_t reserved = 0;
    G385ModelParams params = {};
};

static_assert(sizeof(G385Header) == 512, "G385Header must be exactly 512 bytes");
static_assert(offsetof(G385Header, header_crc32) == 52, "header_crc32 offset mismatch");
static_assert(offsetof(G385Header, params) == 64, "params offset mismatch");

struct alignas(8) G385TensorDesc {
    char name[kG385MaxNameLen] = {};
    uint32_t dtype = 0;       // G385DType
    uint32_t ndims = 0;       // 1..4
    uint64_t shape[kG385MaxDims] = {};
    uint32_t group_size = 0;  // 0 for unquantized; 32, 64, or 256 for grouped quant
    uint32_t flags = 0;       // G385TensorFlags
    uint64_t data_offset = 0;    // Absolute file offset, 4096-byte aligned
    uint64_t data_bytes = 0;     // Primary payload byte count
    uint64_t scale_offset = 0;   // Absolute file offset, 64-byte aligned (0 if unused)
    uint64_t scale_bytes = 0;    // Scale payload byte count (0 if unused)
    uint64_t offset_offset = 0;  // Absolute file offset, 64-byte aligned (weight_offset or weight_min; 0 if unused)
    uint64_t offset_bytes = 0;   // Offset/min payload byte count (0 if unused)
    uint32_t tensor_crc32 = 0;   // Optional IEEE CRC-32 of data + scale + offset (0 if omitted)
    // For 4-bit packed tensors: byte stride between consecutive rows of weight_packed.
    // Default K/2; padded to K/2 + 128 when K/2 is a power of 2 >= 1024 (e.g. o_proj K=4096 -> 2176 B)
    // to eliminate LPDDR5X/MALL channel-bank aliasing on gfx1151. Zero for non-4-bit tensors.
    uint32_t packed_row_stride_bytes = 0;
    uint32_t reserved[6] = {};
};

static_assert(sizeof(G385TensorDesc) == 256, "G385TensorDesc must be exactly 256 bytes");
static_assert(std::endian::native == std::endian::little, ".g385 requires a little-endian host");
static_assert(std::is_trivially_copyable_v<G385Header>, "G385Header must be trivially copyable");
static_assert(std::is_trivially_copyable_v<G385TensorDesc>, "G385TensorDesc must be trivially copyable");

// Helpers
inline bool g385_is_aligned(uint64_t value, std::size_t align) noexcept {
    return (value & (align - 1)) == 0;
}

inline constexpr bool g385_is_pow2(uint64_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

// Recommended W_packed row stride in bytes for a 4-bit matrix with inner dim K:
// pads power-of-2 strides >= 1024 B by +128 B to avoid gfx1151 LPDDR5X/MALL aliasing.
inline constexpr uint32_t g385_recommended_packed_stride(uint64_t k) noexcept {
    const uint64_t active = k / 2;
    return static_cast<uint32_t>(
        (active >= 1024 && g385_is_pow2(active)) ? (active + kG385Pow2StridePadBytes) : active);
}

inline bool g385_is_fq4(G385DType dt) noexcept {
    return dt == G385DType::FQ4_GS256 || dt == G385DType::FQ4_GS64 || dt == G385DType::FQ4_GS32;
}

inline bool g385_is_quantized_4bit(G385DType dt) noexcept {
    return g385_is_fq4(dt) || dt == G385DType::INT4_AFFINE_GS32;
}

inline uint32_t g385_dtype_group_size(G385DType dt) noexcept {
    switch (dt) {
        case G385DType::FQ4_GS256: return 256;
        case G385DType::FQ4_GS64: return 64;
        case G385DType::FQ4_GS32:
        case G385DType::INT4_AFFINE_GS32:
        case G385DType::INT8_SYM_GS32: return 32;
        default: return 0;
    }
}

inline std::size_t g385_scalar_bytes(G385DType dt) noexcept {
    switch (dt) {
        case G385DType::BF16:
        case G385DType::FP16: return 2;
        case G385DType::FP32: return 4;
        case G385DType::UINT8:
        case G385DType::INT8: return 1;
        default: return 0;
    }
}

inline const char* g385_role_name(G385Role role) noexcept {
    switch (role) {
        case G385Role::TARGET_LLM: return "TARGET_LLM";
        case G385Role::DFLASH2_DRAFTER: return "DFLASH2_DRAFTER";
        case G385Role::VISION_ENCODER: return "VISION_ENCODER";
        default: return "INVALID";
    }
}

inline const char* g385_dtype_name(G385DType dt) noexcept {
    switch (dt) {
        case G385DType::FQ4_GS256: return "FQ4_GS256";
        case G385DType::FQ4_GS64: return "FQ4_GS64";
        case G385DType::FQ4_GS32: return "FQ4_GS32";
        case G385DType::INT4_AFFINE_GS32: return "INT4_AFFINE_GS32";
        case G385DType::INT8_SYM_GS32: return "INT8_SYM_GS32";
        case G385DType::BF16: return "BF16";
        case G385DType::FP16: return "FP16";
        case G385DType::FP32: return "FP32";
        case G385DType::UINT8: return "UINT8";
        case G385DType::INT8: return "INT8";
        default: return "INVALID";
    }
}

inline std::string_view g385_tensor_name(const G385TensorDesc& desc) noexcept {
    const void* nul = std::memchr(desc.name, '\0', kG385MaxNameLen);
    const std::size_t len = nul ? static_cast<std::size_t>(static_cast<const char*>(nul) - desc.name)
                                : kG385MaxNameLen;
    return {desc.name, len};
}

inline bool g385_layer_is_global(const G385ModelParams& params, uint32_t layer_idx) noexcept {
    const uint32_t word = layer_idx / 64;
    if (word >= kG385LayerMaskWords) return false;
    return (params.layer_is_global_mask[word] >> (layer_idx % 64)) & 1ull;
}

// DFlash-2 target_layer_ids store HF layer output indices (e.g. [1, 13, 25, 37, 49]),
// which map to target layer INPUT residual indices (id + 1, e.g. [2, 14, 26, 38, 50]).
// Caller must ensure idx < params.dflash_num_target_layers.
inline constexpr uint32_t g385_dflash_target_input_layer(
    const G385ModelParams& params, uint32_t idx) noexcept {
    return (idx < params.dflash_num_target_layers && idx < kG385MaxTargetLayers)
               ? (params.dflash_target_layer_ids[idx] + 1u)
               : 0u;
}

// IEEE 802.3 CRC-32 (matching Python zlib.crc32).
inline uint32_t g385_crc32_update(uint32_t crc, const void* data, std::size_t len) noexcept {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (std::size_t i = 0; i < len; ++i) {
        c = table[(c ^ bytes[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

inline uint32_t g385_crc32(const void* data, std::size_t len) noexcept {
    return g385_crc32_update(0u, data, len);
}

// Validates header fields, magic, version, offsets, and alignments (does not inspect file CRC).
bool g385_validate_header(const G385Header& hdr, uint64_t file_size, std::string& err);

// Validates a single tensor descriptor against expected byte counts and container bounds.
bool g385_validate_tensor_desc(const G385Header& hdr, const G385TensorDesc& desc, std::string& err);

}  // namespace glimmer385
