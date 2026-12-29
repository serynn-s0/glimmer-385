#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "glimmer385/attn_kernels.hpp"
#include "glimmer385/dflash2_kernels.hpp"
#include "glimmer385/g385_loader.hpp"

namespace glimmer385 {

// Optional callback allowing M4's HybridPrefillScheduler (GPU+NPU) to execute
// large-M prefill linear layers (M >= 16). Return true if handled, false to fall
// back to the GPU K5 W4A8 prefill GEMM.
//
// Stream synchronization contract:
//   Producer GPU kernels (K1/K2/A3) are enqueued asynchronously on `stream`
//   immediately before this hook is invoked. Any hook that launches NPU DMA
//   (m_npu > 0) MUST synchronize `stream` before reading x_q/x_scale/x_sum on
//   the NPU, and wait for NPU completion before returning so downstream GPU
//   kernels on `stream` observe the completed y_bf16 output.
using PrefillLinearFn = std::function<bool(
    const FQ4TensorView& W,
    const int8_t* x_q,
    const __half* x_scale,
    const int32_t* x_sum,
    __hip_bfloat16* y_bf16,
    int M,
    hipStream_t stream)>;

struct EngineConfig {
    int max_ctx = 4096;
    int prefill_chunk_size = 512;
    gpu::GlobalKvFormat global_kv_format = gpu::GlobalKvFormat::FQ4_GS32;
    bool use_dflash2 = true;
    bool use_hip_graph = true;
    // Optional overrides for DFlash-2 lm_head logit transform (negative = use draft header).
    float dflash_logit_scale_override = -1.0f;
    float dflash_softcap_override = -1.0f;
    // Optional NpuHsaContext for zero-copy M4 hybrid prefill scratch buffers.
    // Must outlive GlimmerEngine (shared buffers are freed in ~GlimmerEngine()).
    npu::NpuHsaContext* shared_scratch_ctx = nullptr;
    bool profile = false;
    hipStream_t stream = nullptr;
};

struct SamplingParams {
    float temperature = 0.0f;  // 0.0 = deterministic greedy argmax
    float top_p = 1.0f;
    int top_k = 0;             // 0 = disabled
    uint64_t seed = 42;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int decode_tokens = 0;  // Excludes the 1st token sampled right after prefill
    int draft_cycles = 0;
    int total_drafted = 0;
    int total_accepted = 0;

    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double target_verify_ms = 0.0;
    double draft_ms = 0.0;
    double inject_ms = 0.0;
    double attn_ms = 0.0;
    double lm_head_ms = 0.0;

    double prefill_tok_per_s() const noexcept {
        return (prefill_ms > 0.0) ? (prompt_tokens * 1000.0 / prefill_ms) : 0.0;
    }
    double decode_tok_per_s() const noexcept {
        return (decode_ms > 0.0) ? (decode_tokens * 1000.0 / decode_ms) : 0.0;
    }
    double avg_tokens_per_cycle() const noexcept {
        return (draft_cycles > 0) ? (static_cast<double>(decode_tokens) / draft_cycles) : 0.0;
    }
    double avg_accepted_per_cycle() const noexcept {
        return (draft_cycles > 0) ? (static_cast<double>(total_accepted) / draft_cycles) : 0.0;
    }
};

inline constexpr int kMaxGpuTopK = 256;

struct TopKEntry {
    int32_t id = 0;
    float logit = 0.0f;
};

// GPU two-stage exact top-K extraction with fused output_multiplier + tanh softcap.
// Deterministic tie-break: smaller token ID wins (matching CPU compute_target_probs).
// chunk_ws must hold >= rows * n_chunks * top_k entries (where n_chunks = (rows == 1) ? 32 : 8).
hipError_t extract_topk_softcap_rows(
    const float* logits,
    TopKEntry* out,
    int rows,
    int V,
    int top_k,
    float out_mul,
    float softcap,
    TopKEntry* chunk_ws,
    hipStream_t stream = nullptr);

// Full 52-layer Muse Glimmer 1.5 + 5-layer DFlash-2 runtime engine targeting gfx1151.
// Holds non-owning views into already-loaded G385Model instances (so callers control
// shared HSA pool vs mmap lifetime, and tests can supply compact synthetic models).
class GlimmerEngine {
public:
    GlimmerEngine(const G385Model& target,
                  const G385Model* draft,
                  EngineConfig cfg = {});
    ~GlimmerEngine();

    GlimmerEngine(const GlimmerEngine&) = delete;
    GlimmerEngine& operator=(const GlimmerEngine&) = delete;

    void set_prefill_hook(PrefillLinearFn fn) { prefill_hook_ = std::move(fn); }
    void reset_kv();
    // Explicitly capture and instantiate steady-state verify/draft hipGraphs ahead of decode.
    void warmup_graphs();

    int cur_pos() const noexcept { return cur_pos_; }
    bool has_dflash2() const noexcept { return draft_ != nullptr && cfg_.use_dflash2; }
    const TargetModelView& target_view() const noexcept { return target_v_; }
    const EngineConfig& config() const noexcept { return cfg_; }

    // Runs target forward on token_ids[0..M-1] at positions [start_pos..start_pos+M-1].
    // When compute_all_logits == false and M > 1, runs lm_head ONLY on the last row (m = M - 1).
    // Captures DFlash-2 tap hidden states into internal device tap buffers when draft != nullptr.
    // Writes scaled/softcapped FP32 logits to internal logits buffer and returns device pointer.
    const float* forward_target(const int32_t* d_tokens,
                                int M,
                                int start_pos,
                                bool compute_all_logits,
                                GenerationStats* stats = nullptr);

    // Projects internal tap buffers [0..M-1] through DFlash-2 fc + hidden_norm and injects
    // K, V into DFlash-2's sliding-window ring buffers at positions [start_pos..start_pos+M-1].
    void inject_dflash2_context(int start_pos, int M, GenerationStats* stats = nullptr);

    // Runs DFlash-2 block forward ([anchor, mask, ..., mask]) attending to context KV
    // [max(0, start_pos - ctx_len) .. start_pos - 1] and writes (block_size - 1) drafted
    // token IDs into out_draft_ids.
    void draft_dflash2_block(int32_t anchor_token,
                             int start_pos,
                             int ctx_len,
                             std::vector<int32_t>& out_draft_ids,
                             GenerationStats* stats = nullptr);

    // Full end-to-end generation loop (prefill + unassisted or DFlash-2 speculative decode).
    // Optional token_cb is invoked for each newly emitted token ID (return false to stop early).
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  int max_new_tokens,
                                  const SamplingParams& sampling = {},
                                  const std::vector<int32_t>& stop_tokens = {},
                                  GenerationStats* stats = nullptr,
                                  std::function<bool(int32_t)> token_cb = nullptr);

private:
    struct DecodeGraphState {
        int32_t start_pos = 0;
        int32_t df_ctx_len = 0;
        int32_t df_pos_offset = 0;
        int32_t pad = 0;
    };

    struct ProfileEventPair {
        hipEvent_t e0 = nullptr;
        hipEvent_t e1 = nullptr;
        double* accum = nullptr;
    };

    struct CandidateDistEntry {
        int32_t id = 0;
        double prob = 0.0;
    };

    void alloc_caches_and_scratch();
    void free_all() noexcept;
    void flush_profile_events() noexcept;
    std::size_t profile_begin(double* accum);
    void profile_end(std::size_t idx);

    void linear_fq4_bf16(const FQ4TensorView& W,
                         const int8_t* x_q,
                         const int8_t* x_even,
                         const int8_t* x_odd,
                         const __half* x_scale,
                         const int32_t* x_sum,
                         __hip_bfloat16* y,
                         int M);

    void linear_fq4_f32(const FQ4TensorView& W,
                        const int8_t* x_q,
                        const int8_t* x_even,
                        const int8_t* x_odd,
                        const __half* x_scale,
                        const int32_t* x_sum,
                        float* y,
                        int M);

    void linear_fq4_w4a16_bf16(const FQ4TensorView& W,
                               const __hip_bfloat16* x,
                               __hip_bfloat16* y,
                               int M);

    void linear_fq4_w4a16_f32(const FQ4TensorView& W,
                              const __hip_bfloat16* x,
                              float* y,
                              int M,
                              float out_mul = 1.0f,
                              float softcap = 0.0f);

    const float* forward_target_internal(const int32_t* d_tokens,
                                         int M,
                                         int start_pos,
                                         bool compute_all_logits,
                                         bool apply_logit_softcap,
                                         GenerationStats* stats);

    const float* run_target_forward_body(const int32_t* d_tokens,
                                         int M,
                                         int start_pos,
                                         const int32_t* d_start_pos,
                                         bool compute_all_logits,
                                         bool apply_logit_softcap,
                                         int forced_swa_splits,
                                         int forced_glob_splits,
                                         GenerationStats* stats);

    void run_draft_body(int32_t anchor_token,
                        const int32_t* d_anchor_ptr,
                        int start_pos,
                        const int32_t* d_start_pos,
                        int ctx_len,
                        const int32_t* d_ctx_len,
                        bool run_greedy_walk,
                        GenerationStats* stats);

    void compute_target_probs(const float* h_logits,
                              const SamplingParams& sp,
                              std::vector<double>& probs_out,
                              std::vector<int32_t>& keep_idx_out);

    void compute_target_probs_from_topk(const TopKEntry* topk,
                                        int k,
                                        const SamplingParams& sp,
                                        std::vector<double>& probs_out,
                                        std::vector<int32_t>& keep_idx_out);

    int32_t sample_from_probs(const std::vector<double>& probs,
                              const std::vector<int32_t>& keep_idx,
                              uint64_t& rng);

    int32_t sample_token(const float* h_logits,
                         const SamplingParams& sp);

    const G385Model& target_;
    const G385Model* draft_ = nullptr;
    TargetModelView target_v_{};
    DFlash2ModelView draft_v_{};
    EngineConfig cfg_{};
    PrefillLinearFn prefill_hook_;
    hipStream_t stream_ = nullptr;
    hipStream_t owned_stream_ = nullptr;

    // Async hipGraph execution for steady-state M=df_block_size_ verify, M=1 decode, & draft
    hipGraphExec_t verify_graph_exec_ = nullptr;
    hipGraphExec_t decode_m1_graph_exec_ = nullptr;
    hipGraphExec_t draft_graph_exec_ = nullptr;
    DecodeGraphState* d_graph_state_ = nullptr;
    DecodeGraphState* h_graph_state_[2] = {nullptr, nullptr};
    int graph_state_slot_ = 0;
    int verify_swa_splits_ = 0;
    int verify_glob_splits_ = 0;
    int m1_swa_splits_ = 4;
    int m1_glob_splits_ = 8;
    int df_attn_splits_ = 0;

    // Pre-allocated async event ring for zero-drain --profile timing
    std::vector<ProfileEventPair> profile_events_;
    std::size_t profile_events_used_ = 0;

    // Target dimensions
    int H_ = 0;
    int I_ = 0;
    int V_ = 0;
    int L_ = 0;
    int n_q_ = 0;
    int n_kv_ = 0;
    int head_dim_ = 0;
    int q_dim_ = 0;
    int kv_dim_ = 0;
    int qkv_gate_dim_ = 0;
    int swa_window_ = 2048;
    int swa_ring_capacity_ = 4096;
    int group_size_ = 256;
    int max_m_ = 512;
    int max_logit_rows_ = 1;
    int cur_pos_ = 0;

    // DFlash-2 dimensions
    int df_L_ = 0;
    int df_n_q_ = 0;
    int df_n_kv_ = 0;
    int df_q_dim_ = 0;
    int df_kv_dim_ = 0;
    int df_qkv_dim_ = 0;
    int df_swa_window_ = 2048;
    int df_block_size_ = 16;
    int df_mask_token_ = 201818;
    int df_conv_k_ = 2;
    int df_conv_g_ = 16;
    int df_n_groups_ = 0;
    int df_rank_ = 256;
    int df_top_k_ = 16;
    int df_n_taps_ = 0;
    int df_group_size_ = 256;
    int df_fc_group_size_ = 256;
    int df_tap_layers_[kG385MaxTargetLayers] = {};

    // Target KV caches (per-layer view + single contiguous backing allocations)
    std::vector<gpu::SlidingKvCacheView> swa_caches_;
    std::vector<gpu::GlobalKvCacheView> glob_caches_;
    std::vector<int> layer_kv_idx_;  // index into swa_caches_ or glob_caches_
    __hip_bfloat16* swa_k_pool_ = nullptr;
    __hip_bfloat16* swa_v_pool_ = nullptr;
    uint8_t* glob_kp_pool_ = nullptr;
    uint8_t* glob_vp_pool_ = nullptr;
    __half* glob_ks_pool_ = nullptr;
    __half* glob_vs_pool_ = nullptr;
    __half* glob_ko_pool_ = nullptr;
    __half* glob_vo_pool_ = nullptr;

    // Optional zero-copy shared HSA scratch buffers (owned here, released before NpuHsaContext)
    std::vector<npu::NpuBuffer> shared_scratch_bufs_;
    bool scratch_is_shared_ = false;

    // Target activation scratch buffers (sized for max_m_)
    int32_t* d_tokens_ = nullptr;
    __hip_bfloat16* d_hidden_ = nullptr;
    __hip_bfloat16* d_qkv_gate_ = nullptr;
    __hip_bfloat16* d_q_ready_ = nullptr;
    __hip_bfloat16* d_proj_ = nullptr;
    __hip_bfloat16* d_gate_ = nullptr;
    __hip_bfloat16* d_up_ = nullptr;
    int8_t* d_xq_ = nullptr;
    int8_t* d_xeven_ = nullptr;
    int8_t* d_xodd_ = nullptr;
    __half* d_xscale_ = nullptr;
    int32_t* d_xsum_ = nullptr;
    float* d_logits_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    float* d_ffn_amax_ = nullptr;
    TopKEntry* d_topk_chunks_ = nullptr;
    TopKEntry* d_topk_out_ = nullptr;
    void* d_attn_ws_ = nullptr;
    size_t attn_ws_bytes_ = 0;
    float* d_splitk_ws_ = nullptr;
    size_t splitk_ws_bytes_ = 0;

    // DFlash-2 KV caches & scratch
    std::vector<gpu::SlidingKvCacheView> df_swa_caches_;
    __hip_bfloat16* df_swa_k_pool_ = nullptr;
    __hip_bfloat16* df_swa_v_pool_ = nullptr;
    __hip_bfloat16* d_tap_pool_ = nullptr;     // [df_n_taps_, max_m_, H_]
    __hip_bfloat16* d_df_concat_ = nullptr;    // [max_m_, df_n_taps_ * H_]
    __hip_bfloat16* d_df_inp_g_ = nullptr;     // [max_m_, H_]
    __hip_bfloat16* d_df_kv_inj_ = nullptr;    // [max_m_, 2 * df_kv_dim_] (fused K|V)
    int32_t* d_df_tokens_ = nullptr;           // [df_block_size_]
    __hip_bfloat16* d_df_hidden_ = nullptr;    // [df_block_size_, H_]
    __hip_bfloat16* d_df_norm_ = nullptr;      // [df_block_size_, H_]
    __hip_bfloat16* d_df_dyn_ = nullptr;       // [df_block_size_, 2 * df_conv_k_ * df_n_groups_]
    __hip_bfloat16* d_df_conv_ = nullptr;      // [df_block_size_, H_]
    __hip_bfloat16* d_df_qkv_ = nullptr;       // [df_block_size_, df_q_dim_ + 2 * df_kv_dim_] (fused Q|K|V)
    __hip_bfloat16* d_df_attn_out_ = nullptr;  // [df_block_size_, df_q_dim_]
    __hip_bfloat16* d_df_proj_ = nullptr;      // [df_block_size_, H_]
    void* d_df_attn_ws_ = nullptr;
    size_t df_attn_ws_bytes_ = 0;
    float* d_df_logits_ = nullptr;             // [df_block_size_, V_]
    int32_t* d_df_cand_ids_ = nullptr;
    float* d_df_cand_unary_ = nullptr;
    float* d_df_scores_ = nullptr;
    int32_t* d_df_draft_ids_ = nullptr;
    void* d_df_sel_ws_ = nullptr;
    size_t df_sel_ws_bytes_ = 0;

    // Pinned host scratch (hipHostMalloc) for zero-overhead H2D/D2H transfers
    int32_t* h_draft_ids_ = nullptr;
    int32_t* h_argmax_ = nullptr;
    int32_t* h_m1_tok_ = nullptr;
    TopKEntry* h_topk_out_ = nullptr;
    int32_t* h_blk_ = nullptr;
    int32_t* h_verify_ids_ = nullptr;
    int32_t* h_cand_ids_ = nullptr;
    float* h_cand_scores_ = nullptr;
    float* h_verify_logits_ = nullptr;  // lazily allocated on first stochastic DFlash-2 step
    std::vector<float> h_logits_;
    std::vector<double> h_probs_;
    std::vector<int32_t> h_top_idx_;
    std::vector<double> h_cand_probs_;
    std::vector<int32_t> h_sorted_k_;
    std::vector<double> h_res_probs_;
    std::vector<int32_t> h_res_idx_;
    uint64_t rng_state_ = 42;
    uint64_t df_rng_state_ = 42 ^ 0x85ebca6bull;
};

}  // namespace glimmer385
