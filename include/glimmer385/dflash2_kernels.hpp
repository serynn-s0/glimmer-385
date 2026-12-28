#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include "glimmer385/attn_kernels.hpp"

namespace glimmer385::gpu {

// DFlash-2 exact model constants (verified from int4-assistant/config.json)
inline constexpr int kDFlash2NumLayers = 5;
inline constexpr int kDFlash2HiddenSize = 6656;
inline constexpr int kDFlash2NumTargetTaps = 5;  // target HF layer outputs [1, 13, 25, 37, 49]
inline constexpr int kDFlash2ConcatDim = kDFlash2NumTargetTaps * kDFlash2HiddenSize;  // 33280
inline constexpr int kDFlash2NumQHeads = 32;
inline constexpr int kDFlash2NumKvHeads = 8;
inline constexpr int kDFlash2HeadDim = 128;
inline constexpr int kDFlash2SwaWindow = 2048;
inline constexpr int kDFlash2BlockSize = 16;
inline constexpr int kDFlash2MaskTokenId = 201818;
inline constexpr int kDFlash2ConvKernelSize = 2;
inline constexpr int kDFlash2ConvGroupSize = 16;
inline constexpr int kDFlash2ConvNumGroups = kDFlash2HiddenSize / kDFlash2ConvGroupSize;  // 416
inline constexpr int kDFlash2SelectorRank = 256;
inline constexpr int kDFlash2SelectorTopK = 16;

// -----------------------------------------------------------------------------
// D1: Extract & concatenate 5 target hidden states [M, hidden_size] into
//     [M, 5 * hidden_size] BF16 for DFlash-2's `fc` projection.
//
// Device-safe struct of 5 source pointers (passed by value, zero malloc).
// -----------------------------------------------------------------------------
struct DFlash2TapPointers {
    const __hip_bfloat16* tap[kDFlash2NumTargetTaps] = {nullptr, nullptr, nullptr, nullptr, nullptr};
};

hipError_t dflash2_extract_concat_bf16(
    DFlash2TapPointers taps,
    __hip_bfloat16* out,
    int M,
    int hidden_size = kDFlash2HiddenSize,
    hipStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// D2: Exact 2-sided grouped dynamic causal convolution matching
//     llama_model_dflash::build_dflash2_conv (dflash2.cpp:54-112).
//
// Shapes (row-major):
//   hidden  : [n_blocks * block_size, hidden_size] bf16
//   dynamic : [n_blocks * block_size, 2, kernel_size, n_groups] bf16
//             index(tok, side, tap, g) = ((tok * 2 + side) * kernel_size + tap) * n_groups + g
//   base    : [2, kernel_size, hidden_size] bf16
//             index(side, tap, d) = (side * kernel_size + tap) * hidden_size + d
//   out     : [n_blocks * block_size, hidden_size] bf16 (must NOT alias hidden!)
//
// side == 0 -> conv_in (before attention / MLP)
// side == 1 -> conv_out (after attention / MLP)
// Left boundary of every block is zero-padded (tap > pos_in_block contributes 0).
// -----------------------------------------------------------------------------
hipError_t dflash2_conv_bf16(
    const __hip_bfloat16* hidden,
    const __hip_bfloat16* dynamic,
    const __hip_bfloat16* base,
    __hip_bfloat16* out,
    int n_blocks,
    int block_size,
    int hidden_size = kDFlash2HiddenSize,
    int kernel_size = kDFlash2ConvKernelSize,
    int group_size = kDFlash2ConvGroupSize,
    int side = 0,
    hipStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// D3: DFlash-2 Target Context KV Injection + Non-Causal Bidirectional
//     Sliding-Window GQA Attention (32 Q / 8 KV, head_dim = 128, window = 2048).
//
// All DFlash-2 norms use plus_one = false (direct weight multiplication).
// RoPE uses HF half-split with theta = 500000.0f.
// -----------------------------------------------------------------------------

// Inject target context K, V [M, n_kv_heads * head_dim] BF16 at positions
// [start_pos .. start_pos + M - 1]: applies per-head k_norm (plus_one=false),
// HF half-split RoPE to K, and writes K, V into kv_swa ring buffer.
hipError_t dflash2_inject_kv_bf16(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* k_norm_weight,
    SlidingKvCacheView& kv_swa,
    int M,
    int start_pos,
    int n_kv_heads = kDFlash2NumKvHeads,
    int head_dim = kDFlash2HeadDim,
    float rope_theta = kGlimmerRopeTheta,
    float rms_eps = kGlimmerRmsEps,
    hipStream_t stream = nullptr,
    int k_stride = 0,
    int v_stride = 0);

// Workspace bytes for dflash2_block_attn_bf16 (Q_ready, K_blk_ready, plus Split-KV partials).
inline constexpr int dflash2_attn_default_num_splits(int ctx_len) {
    if (ctx_len <= 128) return 1;
    if (ctx_len <= 512) return 2;
    return 4;
}

inline constexpr size_t dflash2_block_attn_workspace_bytes(
    int block_size,
    int n_q_heads = kDFlash2NumQHeads,
    int n_kv_heads = kDFlash2NumKvHeads,
    int head_dim = kDFlash2HeadDim,
    int num_splits = 4) {
    if (block_size <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0u;
    const size_t q_bytes = static_cast<size_t>(block_size) * n_q_heads * head_dim * sizeof(__hip_bfloat16);
    const size_t k_bytes = static_cast<size_t>(block_size) * n_kv_heads * head_dim * sizeof(__hip_bfloat16);
    const size_t base = ((q_bytes + 15u) & ~size_t(15u)) + ((k_bytes + 15u) & ~size_t(15u));
    if (num_splits <= 1) return base;
    const size_t po_bytes = static_cast<size_t>(block_size) * n_q_heads * num_splits * head_dim * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(block_size) * n_q_heads * num_splits * sizeof(float2);
    return base + ((po_bytes + 15u) & ~size_t(15u)) + ((ml_bytes + 15u) & ~size_t(15u));
}

// Non-causal bidirectional sliding-window attention for a single DFlash-2 draft block:
//   - Q_in [block_size, n_q_heads * head_dim] bf16 -> per-head q_norm + RoPE
//   - K_in [block_size, n_kv_heads * head_dim] bf16 -> per-head k_norm + RoPE
//   - V_in [block_size, n_kv_heads * head_dim] bf16
//   - Context KV comes from kv_swa at positions [block_start_pos - ctx_len .. block_start_pos - 1]
//     (filtered by sliding window pos_k >= pos_q - (window - 1)).
//   - Block KV comes directly from K_blk_ready, V_in (all block positions visible bidirectionally).
//   - If write_block_kv == true, also writes K_blk_ready, V_in to kv_swa at block_start_pos..
//   - Output: attn_out [block_size, n_q_heads * head_dim] bf16.
hipError_t dflash2_block_attn_bf16(
    const __hip_bfloat16* q_in,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_weight,
    const __hip_bfloat16* k_norm_weight,
    const SlidingKvCacheView& kv_swa,
    __hip_bfloat16* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int block_size,
    int block_start_pos,
    int ctx_len,
    int n_q_heads = kDFlash2NumQHeads,
    int n_kv_heads = kDFlash2NumKvHeads,
    int head_dim = kDFlash2HeadDim,
    float rope_theta = kGlimmerRopeTheta,
    float kq_scale = kGlimmerKqScale,
    float rms_eps = kGlimmerRmsEps,
    bool write_block_kv = false,
    hipStream_t stream = nullptr,
    int q_stride = 0,
    int k_stride = 0,
    int v_stride = 0,
    int num_splits = 0,
    const int32_t* d_block_start_pos = nullptr,
    const int32_t* d_ctx_len = nullptr);

// -----------------------------------------------------------------------------
// D4: DFlash-2 Candidate Selector Lattice + Greedy Walk
//     Exact match to build_dflash2_selector (dflash2.cpp:116-211) &
//     common_speculative_impl_draft_dflash2 (common/speculative.cpp:1793-1841).
//
// Inputs (single block, n_blocks == 1):
//   logits        : [block_size, vocab_size] float32 (scaled; softcapping applied if !softcap_post)
//   hidden        : [block_size, hidden_size] bf16   (post final RMSNorm)
//   hidden_proj   : [rank, hidden_size] bf16
//   prev_codebook : [vocab_size, rank] bf16
//   next_codebook : [vocab_size, rank] bf16
//   anchor_token  : int32 (token ID at block position 0)
//
// Outputs:
//   cand_ids     : [block_size, top_k] int32   (rows 1..block_size-1 filled; row 0 zeroed)
//   cand_unary   : [block_size, top_k] float32 (rows 1..block_size-1 filled; row 0 zeroed)
//   scores       : [block_size, top_k, top_k] float32
//                  scores[pos, p, s] = unary[pos, s]
//                                    + dot(next_codebook[cand[pos, s]],
//                                          prev_codebook[prev_id[p]] * gate[pos])
//                  (optional tanh softcap if softcap_post && softcap > 0.0f)
//   draft_tokens : optional [block_size - 1] int32 (GPU greedy lattice walk; may be nullptr)
// -----------------------------------------------------------------------------
inline constexpr int kDFlash2SelectorTopKChunks = 16;

inline constexpr size_t dflash2_selector_workspace_bytes(
    int block_size,
    int rank = kDFlash2SelectorRank,
    int top_k = kDFlash2SelectorTopK,
    int n_chunks = kDFlash2SelectorTopKChunks) {
    if (block_size <= 1 || rank <= 0 || top_k <= 0 || n_chunks <= 0) return 0u;
    const size_t n_pos = static_cast<size_t>(block_size - 1);
    const size_t chunk_ids = n_pos * n_chunks * top_k * sizeof(int32_t);
    const size_t chunk_vals = n_pos * n_chunks * top_k * sizeof(float);
    const size_t gate_bytes = static_cast<size_t>(block_size) * rank * sizeof(float);
    return ((chunk_ids + 15u) & ~size_t(15u)) +
           ((chunk_vals + 15u) & ~size_t(15u)) +
           ((gate_bytes + 15u) & ~size_t(15u));
}

hipError_t dflash2_selector_lattice(
    const float* logits,
    const __hip_bfloat16* hidden,
    const __hip_bfloat16* hidden_proj,
    const __hip_bfloat16* prev_codebook,
    const __hip_bfloat16* next_codebook,
    int32_t anchor_token,
    int32_t* cand_ids,
    float* cand_unary,
    float* scores,
    int32_t* draft_tokens,
    void* workspace,
    size_t workspace_bytes,
    int block_size = kDFlash2BlockSize,
    int vocab_size = kGlimmerVocabSize,
    int hidden_size = kDFlash2HiddenSize,
    int rank = kDFlash2SelectorRank,
    int top_k = kDFlash2SelectorTopK,
    bool softcap_post = false,
    float softcap = 0.0f,
    hipStream_t stream = nullptr,
    const int32_t* d_anchor_token = nullptr);

// Exact CPU greedy lattice walk (matching common/speculative.cpp:1793-1841).
// Returns block_size - 1 drafted token IDs.
void dflash2_greedy_walk_cpu(
    const int32_t* cand_ids,
    const float* scores,
    int32_t* draft_tokens_out,
    int block_size = kDFlash2BlockSize,
    int top_k = kDFlash2SelectorTopK);

}  // namespace glimmer385::gpu
