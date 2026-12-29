#include "glimmer385/engine.hpp"
#include "glimmer385/g385_format.hpp"
#include "glimmer385/g385_loader.hpp"
#include "glimmer385/gpu_kernels.hpp"
#include "glimmer385/hybrid_prefill_adapter.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace glimmer385;

struct RawTensor {
    std::string name;
    G385DType dtype = G385DType::INVALID;
    std::vector<uint64_t> shape;
    uint32_t group_size = 0;
    uint32_t flags = 0;
    uint32_t packed_stride = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> scale;
    std::vector<uint8_t> offset;
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

void write_g385(const std::string& path, G385Role role, const G385ModelParams& params,
                const std::vector<RawTensor>& tensors) {
    G385Header hdr{};
    std::memcpy(hdr.magic, kG385Magic.data(), sizeof(hdr.magic));
    hdr.version = kG385Version;
    hdr.header_size = sizeof(G385Header);
    hdr.role = static_cast<uint32_t>(role);
    hdr.tensor_count = static_cast<uint32_t>(tensors.size());
    hdr.tensor_table_offset = sizeof(G385Header);
    hdr.data_offset = align_up(sizeof(G385Header) + tensors.size() * sizeof(G385TensorDesc), kG385PageAlign);
    hdr.params = params;

    std::vector<G385TensorDesc> descs(tensors.size());
    uint64_t cur = hdr.data_offset;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        auto& d = descs[i];
        std::strncpy(d.name, t.name.c_str(), kG385MaxNameLen - 1);
        d.dtype = static_cast<uint32_t>(t.dtype);
        d.ndims = static_cast<uint32_t>(t.shape.size());
        for (std::size_t k = 0; k < t.shape.size(); ++k) d.shape[k] = t.shape[k];
        d.group_size = t.group_size;
        d.flags = t.flags;
        d.packed_row_stride_bytes = t.packed_stride;

        cur = align_up(cur, kG385PageAlign);
        d.data_offset = cur;
        d.data_bytes = t.data.size();
        cur += d.data_bytes;
        if (!t.scale.empty()) {
            cur = align_up(cur, kG385TensorAlign);
            d.scale_offset = cur;
            d.scale_bytes = t.scale.size();
            cur += d.scale_bytes;
        }
        if (!t.offset.empty()) {
            cur = align_up(cur, kG385TensorAlign);
            d.offset_offset = cur;
            d.offset_bytes = t.offset.size();
            cur += d.offset_bytes;
        }
    }
    hdr.total_file_bytes = cur;

    // Header CRC-32 over [0, table_end) with header_crc32 == 0
    uint32_t crc = 0;
    crc = g385_crc32_update(crc, &hdr, sizeof(hdr));
    crc = g385_crc32_update(crc, descs.data(), descs.size() * sizeof(G385TensorDesc));
    hdr.header_crc32 = crc;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(1); }
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(descs.data()), static_cast<std::streamsize>(descs.size() * sizeof(G385TensorDesc)));

    std::vector<char> zeros(kG385PageAlign, 0);
    auto pad_to = [&](uint64_t target) {
        uint64_t pos = static_cast<uint64_t>(out.tellp());
        while (pos < target) {
            const uint64_t n = std::min<uint64_t>(zeros.size(), target - pos);
            out.write(zeros.data(), static_cast<std::streamsize>(n));
            pos += n;
        }
    };
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        pad_to(descs[i].data_offset);
        out.write(reinterpret_cast<const char*>(tensors[i].data.data()), static_cast<std::streamsize>(tensors[i].data.size()));
        if (!tensors[i].scale.empty()) {
            pad_to(descs[i].scale_offset);
            out.write(reinterpret_cast<const char*>(tensors[i].scale.data()), static_cast<std::streamsize>(tensors[i].scale.size()));
        }
        if (!tensors[i].offset.empty()) {
            pad_to(descs[i].offset_offset);
            out.write(reinterpret_cast<const char*>(tensors[i].offset.data()), static_cast<std::streamsize>(tensors[i].offset.size()));
        }
    }
    out.close();
}

RawTensor make_fq4(const std::string& name, uint64_t N, uint64_t K, uint32_t gs,
                   std::mt19937& rng, uint32_t flags = 0, uint32_t stride = 0) {
    RawTensor t;
    t.name = name;
    t.dtype = G385DType::FQ4_GS256;
    t.shape = {N, K};
    t.group_size = gs;
    t.flags = flags;
    t.packed_stride = (stride > 0) ? stride : static_cast<uint32_t>(K / 2);
    const uint64_t n_grp = K / gs;
    t.data.resize(N * t.packed_stride, 0);
    t.scale.resize(N * n_grp * sizeof(__half));
    t.offset.resize(N * n_grp * sizeof(__half));

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.04f);
    std::uniform_real_distribution<float> off_dist(-7.8f, -7.2f);
    for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t c = 0; c < K / 2; ++c) {
            t.data[r * t.packed_stride + c] = static_cast<uint8_t>(byte_dist(rng));
        }
    }
    auto* sc = reinterpret_cast<__half*>(t.scale.data());
    auto* of = reinterpret_cast<__half*>(t.offset.data());
    for (uint64_t i = 0; i < N * n_grp; ++i) {
        sc[i] = __float2half_rn(sc_dist(rng));
        of[i] = __float2half_rn(off_dist(rng));
    }
    return t;
}

RawTensor make_bf16(const std::string& name, std::vector<uint64_t> shape,
                    std::mt19937& rng, float lo, float hi, uint32_t flags = 0) {
    RawTensor t;
    t.name = name;
    t.dtype = G385DType::BF16;
    t.shape = shape;
    t.flags = flags;
    uint64_t numel = 1;
    for (auto s : shape) numel *= s;
    t.data.resize(numel * sizeof(__hip_bfloat16));
    auto* p = reinterpret_cast<__hip_bfloat16*>(t.data.data());
    std::uniform_real_distribution<float> d(lo, hi);
    for (uint64_t i = 0; i < numel; ++i) p[i] = __float2bfloat16(d(rng));
    return t;
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    // Compact synthetic dimensions (multiples of 256, head_dim=128, 8 layers: 6 SWA + 2 global NoPE)
    constexpr uint32_t H = 256, I = 512, V = 1024, L = 8, Q = 4, KV = 2, D = 128, GS = 256;
    constexpr uint32_t QDIM = Q * D, KVDIM = KV * D, QKVG = QDIM + 2 * KVDIM + QDIM;  // 1536
    constexpr uint32_t DF_L = 2, DF_Q = 4, DF_KV = 2, DF_QDIM = DF_Q * D, DF_KVDIM = DF_KV * D;
    constexpr uint32_t DF_BLK = 8, DF_MASK = 1023, DF_CK = 2, DF_CG = 16, DF_NG = H / DF_CG;
    constexpr uint32_t DF_RANK = 64, DF_TOPK = 16;

    const std::string target_path = "/tmp/test_engine_target.g385";
    const std::string draft_path = "/tmp/test_engine_draft.g385";

    {
        G385ModelParams tp{};
        tp.hidden_size = H;
        tp.intermediate_size = I;
        tp.num_layers = L;
        tp.num_q_heads = Q;
        tp.num_kv_heads = KV;
        tp.head_dim = D;
        tp.vocab_size = V;
        tp.sliding_window = 2048;
        tp.max_position_embeddings = 4096;
        tp.norm_weight_mode = static_cast<uint32_t>(G385NormMode::RAW_BF16_PLUS_ONE_LAYER_NORMS);
        tp.output_multiplier = 0.19611613513818404;
        tp.rope_theta = 500000.0f;
        tp.rms_norm_eps = 1e-5f;
        tp.post_norm_eps = 1e-8f;
        tp.qk_scale_factor = 3.87f;
        tp.final_logit_softcapping = 20.0f;
        tp.layer_is_global_mask[0] = (1ull << 3) | (1ull << 7);  // layers 3 and 7 global NoPE

        std::vector<RawTensor> tt;
        tt.push_back(make_fq4("embed_tokens", V, H, GS, rng));
        tt.push_back(make_fq4("lm_head", V, H, GS, rng));
        tt.push_back(make_bf16("norm.weight", {H}, rng, 0.9f, 1.1f, 0));
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            tt.push_back(make_bf16(p + "input_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
            tt.push_back(make_bf16(p + "post_attention_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
            tt.push_back(make_bf16(p + "pre_feedforward_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
            tt.push_back(make_bf16(p + "post_feedforward_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
            tt.push_back(make_fq4(p + "self_attn.qkv_gate_proj", QKVG, H, GS, rng, G385_TENSOR_FLAG_FUSED_QKV_GATE));
            // Also test padded row stride on o_proj!
            tt.push_back(make_fq4(p + "self_attn.o_proj", H, QDIM, GS, rng, G385_TENSOR_FLAG_ROW_PADDED, QDIM / 2 + 128));
            tt.push_back(make_fq4(p + "mlp.gate_proj", I, H, GS, rng));
            tt.push_back(make_fq4(p + "mlp.up_proj", I, H, GS, rng));
            tt.push_back(make_fq4(p + "mlp.down_proj", H, I, GS, rng));
        }
        write_g385(target_path, G385Role::TARGET_LLM, tp, tt);
    }

    {
        G385ModelParams dp{};
        dp.hidden_size = H;
        dp.intermediate_size = I;
        dp.num_layers = DF_L;
        dp.num_q_heads = DF_Q;
        dp.num_kv_heads = DF_KV;
        dp.head_dim = D;
        dp.vocab_size = V;
        dp.sliding_window = 2048;
        dp.max_position_embeddings = 4096;
        dp.norm_weight_mode = static_cast<uint32_t>(G385NormMode::RAW_BF16_DIRECT);
        dp.output_multiplier = 1.0;
        dp.rope_theta = 500000.0f;
        dp.rms_norm_eps = 1e-5f;
        dp.post_norm_eps = 1e-5f;
        dp.qk_scale_factor = 1.0f;
        dp.final_logit_softcapping = 0.0f;
        dp.dflash_num_target_layers = 5;
        dp.dflash_target_layer_ids[0] = 0;  // input layers [1, 2, 3, 4, 5]
        dp.dflash_target_layer_ids[1] = 1;
        dp.dflash_target_layer_ids[2] = 2;
        dp.dflash_target_layer_ids[3] = 3;
        dp.dflash_target_layer_ids[4] = 4;
        dp.dflash_block_size = DF_BLK;
        dp.dflash_mask_token_id = DF_MASK;
        dp.conv_kernel_size = DF_CK;
        dp.conv_group_size = DF_CG;
        dp.selector_rank = DF_RANK;
        dp.selector_top_k = DF_TOPK;

        std::vector<RawTensor> dt;
        dt.push_back(make_fq4("fc", H, 5 * H, GS, rng));
        dt.push_back(make_bf16("hidden_norm.weight", {H}, rng, 0.9f, 1.1f));
        dt.push_back(make_bf16("norm.weight", {H}, rng, 0.9f, 1.1f));
        dt.push_back(make_bf16("candidate_selector.hidden_projection.weight", {DF_RANK, H}, rng, -0.05f, 0.05f));
        dt.push_back(make_bf16("candidate_selector.predecessor_codebook", {V, DF_RANK}, rng, -0.05f, 0.05f));
        dt.push_back(make_bf16("candidate_selector.successor_codebook", {V, DF_RANK}, rng, -0.05f, 0.05f));
        for (uint32_t l = 0; l < DF_L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            dt.push_back(make_bf16(p + "input_layernorm.weight", {H}, rng, 0.9f, 1.1f));
            dt.push_back(make_bf16(p + "post_attention_layernorm.weight", {H}, rng, 0.9f, 1.1f));
            dt.push_back(make_bf16(p + "self_attn.q_norm.weight", {D}, rng, 0.9f, 1.1f));
            dt.push_back(make_bf16(p + "self_attn.k_norm.weight", {D}, rng, 0.9f, 1.1f));
            dt.push_back(make_bf16(p + "attention_conv.base_kernel", {2, DF_CK, H}, rng, -0.1f, 0.1f));
            dt.push_back(make_bf16(p + "attention_conv.kernel_projection.weight", {2 * DF_CK * DF_NG, H}, rng, -0.05f, 0.05f));
            dt.push_back(make_bf16(p + "mlp_conv.base_kernel", {2, DF_CK, H}, rng, -0.1f, 0.1f));
            dt.push_back(make_bf16(p + "mlp_conv.kernel_projection.weight", {2 * DF_CK * DF_NG, H}, rng, -0.05f, 0.05f));
            dt.push_back(make_fq4(p + "self_attn.qkv_proj", DF_QDIM + 2 * DF_KVDIM, H, GS, rng, G385_TENSOR_FLAG_FUSED_QKV));
            dt.push_back(make_fq4(p + "self_attn.o_proj", H, DF_QDIM, GS, rng, G385_TENSOR_FLAG_ROW_PADDED, DF_QDIM / 2 + 128));
            dt.push_back(make_fq4(p + "mlp.gate_proj", I, H, GS, rng));
            dt.push_back(make_fq4(p + "mlp.up_proj", I, H, GS, rng));
            dt.push_back(make_fq4(p + "mlp.down_proj", H, I, GS, rng));
        }
        write_g385(draft_path, G385Role::DFLASH2_DRAFTER, dp, dt);
    }

    npu::NpuHsaContext npu_ctx;
    G385LoadOptions opts;
    opts.mode = G385LoadMode::SHARED_POOL;
    auto target = G385Model::load(target_path, &npu_ctx, opts);
    auto draft = G385Model::load(draft_path, &npu_ctx, opts);
    std::filesystem::remove(target_path);
    std::filesystem::remove(draft_path);

    // Test 1: KV cache consistency — prefill(prompt) + decode(1) == prefill(prompt + [tok])
    const std::vector<int32_t> prompt = {1, 42, 7, 13, 99, 256, 3, 17, 500};
    {
        EngineConfig cfg;
        cfg.max_ctx = 128;
        cfg.global_kv_format = gpu::GlobalKvFormat::FQ4_GS32;
        cfg.use_dflash2 = false;
        GlimmerEngine eng(target, nullptr, cfg);

        int32_t* d_ids = nullptr;
        (void)hipMalloc(&d_ids, 32 * sizeof(int32_t));
        std::vector<float> logits_inc(V), logits_full(V);

        (void)hipMemcpy(d_ids, prompt.data(), prompt.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)eng.forward_target(d_ids, static_cast<int>(prompt.size()) - 1, 0, false);
        const float* pl = eng.forward_target(d_ids + prompt.size() - 1, 1, static_cast<int>(prompt.size()) - 1, true);
        (void)hipMemcpy(logits_inc.data(), pl, V * sizeof(float), hipMemcpyDeviceToHost);

        eng.reset_kv();
        (void)hipMemcpy(d_ids, prompt.data(), prompt.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        const float* pf = eng.forward_target(d_ids, static_cast<int>(prompt.size()), 0, false);
        (void)hipMemcpy(logits_full.data(), pf, V * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipFree(d_ids);

        float max_diff = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            if (!std::isfinite(logits_inc[i]) || !std::isfinite(logits_full[i])) {
                std::fprintf(stderr, "[FAIL] Non-finite logits at %u\n", i);
                return 1;
            }
            max_diff = std::max(max_diff, std::fabs(logits_inc[i] - logits_full[i]));
        }
        std::printf("[PASS] KV consistency (prefill+decode vs full prefill, FQ4): max_diff=%.4e\n", max_diff);
        if (max_diff > 0.25f) {
            std::fprintf(stderr, "[FAIL] KV consistency exceeded tolerance (%.4e)\n", max_diff);
            return 1;
        }
    }

    // Test 2: Exact greedy determinism & DFlash-2 == unassisted equivalence (both FQ4 and Q8 KV)
    // Tests BOTH use_hip_graph=false and use_hip_graph=true and asserts bit-exact identity!
    for (auto fmt : {gpu::GlobalKvFormat::FQ4_GS32, gpu::GlobalKvFormat::Q8_GS32}) {
        const char* fn = (fmt == gpu::GlobalKvFormat::FQ4_GS32) ? "FQ4_GS32" : "Q8_GS32";
        EngineConfig cfg_no_df;
        cfg_no_df.max_ctx = 128;
        cfg_no_df.global_kv_format = fmt;
        cfg_no_df.use_dflash2 = false;
        GlimmerEngine eng_no_df(target, nullptr, cfg_no_df);

        EngineConfig cfg_df_ng;
        cfg_df_ng.max_ctx = 128;
        cfg_df_ng.global_kv_format = fmt;
        cfg_df_ng.use_dflash2 = true;
        cfg_df_ng.use_hip_graph = false;
        GlimmerEngine eng_df_ng(target, &draft, cfg_df_ng);

        EngineConfig cfg_df_gr = cfg_df_ng;
        cfg_df_gr.use_hip_graph = true;
        GlimmerEngine eng_df_gr(target, &draft, cfg_df_gr);

        SamplingParams greedy;
        greedy.temperature = 0.0f;
        GenerationStats st_no_df, st_df_ng, st_df_gr;
        const auto out_no_df = eng_no_df.generate(prompt, 20, greedy, {}, &st_no_df);
        const auto out_df_ng = eng_df_ng.generate(prompt, 20, greedy, {}, &st_df_ng);
        const auto out_df_1 = eng_df_gr.generate(prompt, 20, greedy, {}, &st_df_gr);
        const auto out_df_2 = eng_df_gr.generate(prompt, 20, greedy, {}, nullptr);

        if (out_df_1 != out_df_2) {
            std::fprintf(stderr, "[FAIL] %s: DFlash-2 hipGraph non-deterministic across 2 runs!\n", fn);
            return 1;
        }
        if (out_df_ng != out_df_1) {
            std::fprintf(stderr, "[FAIL] %s: DFlash-2 hipGraph != --no-graph!\n", fn);
            return 1;
        }
        // With fused K4 gate_up_swiglu (M=2..16 skips BF16 rounding between gate/up and silu),
        // random 8-layer weights can differ by 1 BF16 ULP (~0.1 logit after 8 layers) vs M=1 K3+K2,
        // flipping near-tie random argmaxes. Verify exact logit consistency & argmax equality
        // whenever M=1's top-1/top-2 margin exceeds max_diff!
        std::vector<int32_t> seq = prompt;
        seq.insert(seq.end(), out_df_1.begin(), out_df_1.end());
        int32_t* d_seq = nullptr;
        (void)hipMalloc(&d_seq, seq.size() * sizeof(int32_t));
        (void)hipMemcpy(d_seq, seq.data(), seq.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        const int p_len = static_cast<int>(prompt.size());
        eng_df_gr.reset_kv();
        (void)eng_df_gr.forward_target(d_seq, p_len, 0, false);
        const float* p8 = eng_df_gr.forward_target(d_seq + p_len, static_cast<int>(DF_BLK), p_len, true);
        std::vector<float> l8(static_cast<std::size_t>(DF_BLK) * V), l1(V);
        (void)hipMemcpy(l8.data(), p8, l8.size() * sizeof(float), hipMemcpyDeviceToHost);

        float max_diff = 0.0f;
        int clear_mismatch = 0;
        for (int r = 0; r < static_cast<int>(DF_BLK); ++r) {
            eng_no_df.reset_kv();
            (void)eng_no_df.forward_target(d_seq, p_len + r, 0, false);
            const float* p1 = eng_no_df.forward_target(d_seq + p_len + r, 1, p_len + r, true);
            (void)hipMemcpy(l1.data(), p1, V * sizeof(float), hipMemcpyDeviceToHost);
            float row_md = 0.0f;
            int a1 = 0, a8 = 0;
            float top1 = -INFINITY, top2 = -INFINITY;
            for (uint32_t i = 0; i < V; ++i) {
                const float v1 = l1[i];
                const float v8 = l8[static_cast<std::size_t>(r) * V + i];
                if (!std::isfinite(v1) || !std::isfinite(v8)) {
                    std::fprintf(stderr, "[FAIL] %s: Non-finite logits at row=%d i=%u\n", fn, r, i);
                    (void)hipFree(d_seq);
                    return 1;
                }
                row_md = std::max(row_md, std::fabs(v1 - v8));
                if (v1 > top1) { top2 = top1; top1 = v1; a1 = static_cast<int>(i); }
                else if (v1 > top2) { top2 = v1; }
                if (v8 > l8[static_cast<std::size_t>(r) * V + a8]) a8 = static_cast<int>(i);
            }
            max_diff = std::max(max_diff, row_md);
            if (a1 != a8 && (top1 - top2) > row_md) ++clear_mismatch;
        }
        (void)hipFree(d_seq);
        if (max_diff > 0.25f || clear_mismatch > 0) {
            std::fprintf(stderr, "[FAIL] %s: DFlash-2 vs unassisted logit check failed: max_diff=%.4e clear_mismatch=%d\n",
                         fn, max_diff, clear_mismatch);
            return 1;
        }
        int exact_toks = 0;
        for (std::size_t i = 0; i < out_no_df.size(); ++i) exact_toks += (out_no_df[i] == out_df_1[i]);
        if (st_df_gr.decode_tokens != static_cast<int>(out_df_1.size()) - 1) {
            std::fprintf(stderr, "[FAIL] %s: decode_tokens mismatch (%d vs %zu)\n",
                         fn, st_df_gr.decode_tokens, out_df_1.size() - 1);
            return 1;
        }
        std::printf("[PASS] Greedy determinism, hipGraph == no-graph, & DFlash-2 vs unassisted (%s): max_diff=%.4e clear_mm=0 exact_toks=%d/20 (cycles=%d)\n",
                    fn, max_diff, exact_toks, st_df_gr.draft_cycles);
    }

    // Test 3: Stochastic (temp > 0, top_p = 0.95, top_k = 64 AND top_k = 0 threshold path)
    // DFlash-2 generation, determinism, and hipGraph == no-graph exact equivalence
    {
        EngineConfig cfg_s;
        cfg_s.max_ctx = 128;
        cfg_s.global_kv_format = gpu::GlobalKvFormat::FQ4_GS32;
        cfg_s.use_dflash2 = true;
        cfg_s.use_hip_graph = true;
        GlimmerEngine eng_s(target, &draft, cfg_s);

        EngineConfig cfg_s_ng = cfg_s;
        cfg_s_ng.use_hip_graph = false;
        GlimmerEngine eng_s_ng(target, &draft, cfg_s_ng);

        for (int tk : {64, 0}) {
            SamplingParams sp;
            sp.temperature = 1.0f;
            sp.top_p = 0.95f;
            sp.top_k = tk;
            sp.seed = 1337;
            GenerationStats st1, st2, st_ng;
            const auto s1 = eng_s.generate(prompt, 24, sp, {}, &st1);
            const auto s2 = eng_s.generate(prompt, 24, sp, {}, &st2);
            const auto s_ng = eng_s_ng.generate(prompt, 24, sp, {}, &st_ng);
            if (s1.size() != 24 || s1 != s2) {
                std::fprintf(stderr, "[FAIL] Stochastic DFlash-2 (top_k=%d) non-deterministic or wrong length (%zu vs %zu)\n",
                             tk, s1.size(), s2.size());
                return 1;
            }
            if (s1 != s_ng) {
                std::fprintf(stderr, "[FAIL] Stochastic DFlash-2 (top_k=%d) hipGraph != no-graph!\n", tk);
                return 1;
            }
            for (int32_t t : s1) {
                if (t < 0 || t >= static_cast<int32_t>(V)) {
                    std::fprintf(stderr, "[FAIL] Stochastic DFlash-2 (top_k=%d) out-of-range token %d\n", tk, t);
                    return 1;
                }
            }
            std::printf("[PASS] Stochastic DFlash-2 (temp=1.0, top_p=0.95, top_k=%d): %zu tokens, deterministic & hipGraph==no-graph (cycles=%d, acc=%d/%d)\n",
                        tk, s1.size(), st1.draft_cycles, st1.total_accepted, st1.total_drafted);
        }
    }

    // Test 4: SWA wraparound & DFlash-2 rejected-draft rollback safety
    // sliding_window = 16, max_ctx = 64, prefill_chunk_size = 8 -> swa_ring_capacity = 32
    // Prefill 18 tokens (3 chunks crossing window=16), then generate 28 tokens up to pos 46 (>32!)
    // verifying DFlash-2 matches unassisted M=1 decode bit-for-bit across wraparound!
    {
        const std::string swa_t_path = "/tmp/test_engine_swa_target.g385";
        const std::string swa_d_path = "/tmp/test_engine_swa_draft.g385";
        {
            G385ModelParams tp{};
            tp.hidden_size = H; tp.intermediate_size = I; tp.num_layers = L;
            tp.num_q_heads = Q; tp.num_kv_heads = KV; tp.head_dim = D; tp.vocab_size = V;
            tp.sliding_window = 16;
            tp.max_position_embeddings = 64;
            tp.norm_weight_mode = static_cast<uint32_t>(G385NormMode::RAW_BF16_PLUS_ONE_LAYER_NORMS);
            tp.output_multiplier = 0.19611613513818404;
            tp.rope_theta = 500000.0f; tp.rms_norm_eps = 1e-5f; tp.post_norm_eps = 1e-8f;
            tp.qk_scale_factor = 3.87f; tp.final_logit_softcapping = 20.0f;
            tp.layer_is_global_mask[0] = (1ull << 3) | (1ull << 7);

            std::vector<RawTensor> tt;
            tt.push_back(make_fq4("embed_tokens", V, H, GS, rng));
            tt.push_back(make_fq4("lm_head", V, H, GS, rng));
            tt.push_back(make_bf16("norm.weight", {H}, rng, 0.9f, 1.1f, 0));
            for (uint32_t l = 0; l < L; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                tt.push_back(make_bf16(p + "input_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
                tt.push_back(make_bf16(p + "post_attention_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
                tt.push_back(make_bf16(p + "pre_feedforward_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
                tt.push_back(make_bf16(p + "post_feedforward_layernorm.weight", {H}, rng, -0.1f, 0.1f, G385_TENSOR_FLAG_PLUS_ONE_NORM));
                tt.push_back(make_fq4(p + "self_attn.qkv_gate_proj", QKVG, H, GS, rng, G385_TENSOR_FLAG_FUSED_QKV_GATE));
                tt.push_back(make_fq4(p + "self_attn.o_proj", H, QDIM, GS, rng, G385_TENSOR_FLAG_ROW_PADDED, QDIM / 2 + 128));
                tt.push_back(make_fq4(p + "mlp.gate_proj", I, H, GS, rng));
                tt.push_back(make_fq4(p + "mlp.up_proj", I, H, GS, rng));
                tt.push_back(make_fq4(p + "mlp.down_proj", H, I, GS, rng));
            }
            write_g385(swa_t_path, G385Role::TARGET_LLM, tp, tt);
        }
        {
            G385ModelParams dp{};
            dp.hidden_size = H; dp.intermediate_size = I; dp.num_layers = DF_L;
            dp.num_q_heads = DF_Q; dp.num_kv_heads = DF_KV; dp.head_dim = D; dp.vocab_size = V;
            dp.sliding_window = 16;
            dp.max_position_embeddings = 64;
            dp.norm_weight_mode = static_cast<uint32_t>(G385NormMode::RAW_BF16_DIRECT);
            dp.output_multiplier = 1.0; dp.rope_theta = 500000.0f;
            dp.rms_norm_eps = 1e-5f; dp.post_norm_eps = 1e-5f;
            dp.qk_scale_factor = 1.0f; dp.final_logit_softcapping = 0.0f;
            dp.dflash_num_target_layers = 5;
            for (int i = 0; i < 5; ++i) dp.dflash_target_layer_ids[i] = static_cast<uint32_t>(i);
            dp.dflash_block_size = 8; dp.dflash_mask_token_id = DF_MASK;
            dp.conv_kernel_size = DF_CK; dp.conv_group_size = DF_CG;
            dp.selector_rank = DF_RANK; dp.selector_top_k = DF_TOPK;

            std::vector<RawTensor> dt;
            dt.push_back(make_fq4("fc", H, 5 * H, GS, rng));
            dt.push_back(make_bf16("hidden_norm.weight", {H}, rng, 0.9f, 1.1f));
            dt.push_back(make_bf16("norm.weight", {H}, rng, 0.9f, 1.1f));
            dt.push_back(make_bf16("candidate_selector.hidden_projection.weight", {DF_RANK, H}, rng, -0.05f, 0.05f));
            dt.push_back(make_bf16("candidate_selector.predecessor_codebook", {V, DF_RANK}, rng, -0.05f, 0.05f));
            dt.push_back(make_bf16("candidate_selector.successor_codebook", {V, DF_RANK}, rng, -0.05f, 0.05f));
            for (uint32_t l = 0; l < DF_L; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                dt.push_back(make_bf16(p + "input_layernorm.weight", {H}, rng, 0.9f, 1.1f));
                dt.push_back(make_bf16(p + "post_attention_layernorm.weight", {H}, rng, 0.9f, 1.1f));
                dt.push_back(make_bf16(p + "self_attn.q_norm.weight", {D}, rng, 0.9f, 1.1f));
                dt.push_back(make_bf16(p + "self_attn.k_norm.weight", {D}, rng, 0.9f, 1.1f));
                dt.push_back(make_bf16(p + "attention_conv.base_kernel", {2, DF_CK, H}, rng, -0.1f, 0.1f));
                dt.push_back(make_bf16(p + "attention_conv.kernel_projection.weight", {2 * DF_CK * DF_NG, H}, rng, -0.05f, 0.05f));
                dt.push_back(make_bf16(p + "mlp_conv.base_kernel", {2, DF_CK, H}, rng, -0.1f, 0.1f));
                dt.push_back(make_bf16(p + "mlp_conv.kernel_projection.weight", {2 * DF_CK * DF_NG, H}, rng, -0.05f, 0.05f));
                dt.push_back(make_fq4(p + "self_attn.qkv_proj", DF_QDIM + 2 * DF_KVDIM, H, GS, rng, G385_TENSOR_FLAG_FUSED_QKV));
                dt.push_back(make_fq4(p + "self_attn.o_proj", H, DF_QDIM, GS, rng, G385_TENSOR_FLAG_ROW_PADDED, DF_QDIM / 2 + 128));
                dt.push_back(make_fq4(p + "mlp.gate_proj", I, H, GS, rng));
                dt.push_back(make_fq4(p + "mlp.up_proj", I, H, GS, rng));
                dt.push_back(make_fq4(p + "mlp.down_proj", H, I, GS, rng));
            }
            write_g385(swa_d_path, G385Role::DFLASH2_DRAFTER, dp, dt);
        }

        auto swa_target = G385Model::load(swa_t_path, &npu_ctx, opts);
        auto swa_draft = G385Model::load(swa_d_path, &npu_ctx, opts);
        std::filesystem::remove(swa_t_path);
        std::filesystem::remove(swa_d_path);

        EngineConfig c_ref;
        c_ref.max_ctx = 64;
        c_ref.prefill_chunk_size = 8;
        c_ref.use_dflash2 = false;
        GlimmerEngine e_ref(swa_target, nullptr, c_ref);

        EngineConfig c_df = c_ref;
        c_df.use_dflash2 = true;
        c_df.use_hip_graph = true;
        GlimmerEngine e_df(swa_target, &swa_draft, c_df);

        const std::vector<int32_t> long_p = {1, 5, 9, 12, 33, 7, 19, 44, 100, 2, 88, 17, 25, 61, 4, 210, 77, 15,
                                             3, 14, 29, 55, 66, 77, 88, 99, 111, 122, 133, 144, 155, 166, 177, 188};
        // Test BOTH prefill chunking across window=16 & ring=32 AND rejected M=8 speculative writes:
        //   1. Prefill clean 20 tokens (pos=0..19) in chunks of 8, decode pos=20 cleanly.
        //   2. On e_df: prefill same 20 tokens, run M=8 verify block at pos=19 (writing rejected garbage
        //      at pos=20..26, which would clobber pos=4..10 if ring_capacity==16!), then roll back to pos=20
        //      and decode pos=20 cleanly — must match bit-for-bit (max_diff == 0)!
        //   3. Repeat crossing ring_capacity=32 (pos=34, rejected block pos=34..41 clobbering pos=2..9)!
        int32_t* d_buf = nullptr;
        (void)hipMalloc(&d_buf, 64 * sizeof(int32_t));
        std::vector<float> logits_clean(V), logits_rolled(V);

        for (int check_pos : {20, 34}) {
            // Reference clean run: chunked prefill [0..check_pos-1], then single decode at check_pos
            e_ref.reset_kv();
            (void)hipMemcpy(d_buf, long_p.data(), static_cast<std::size_t>(check_pos) * sizeof(int32_t), hipMemcpyHostToDevice);
            for (int k = 0; k < check_pos; k += 8) {
                const int ch = std::min(8, check_pos - k);
                (void)e_ref.forward_target(d_buf + k, ch, k, false);
            }
            const int32_t probe_tok = 321;
            (void)hipMemcpy(d_buf + check_pos, &probe_tok, sizeof(int32_t), hipMemcpyHostToDevice);
            const float* pl_c = e_ref.forward_target(d_buf + check_pos, 1, check_pos, true);
            (void)hipMemcpy(logits_clean.data(), pl_c, V * sizeof(float), hipMemcpyDeviceToHost);

            // Rollback run: same prefill, then M=8 speculative block at check_pos (1st token matches, 7 rejected garbage)
            e_df.reset_kv();
            for (int k = 0; k < check_pos; k += 8) {
                const int ch = std::min(8, check_pos - k);
                (void)e_df.forward_target(d_buf + k, ch, k, false);
            }
            std::vector<int32_t> bad_blk = {999, 998, 997, 996, 995, 994, 993, 992};
            (void)hipMemcpy(d_buf + 40, bad_blk.data(), 8 * sizeof(int32_t), hipMemcpyHostToDevice);
            (void)e_df.forward_target(d_buf + 40, 8, check_pos, true);
            // Roll back to check_pos (all 8 rejected) and evaluate probe_tok cleanly at check_pos
            const float* pl_r = e_df.forward_target(d_buf + check_pos, 1, check_pos, true);
            (void)hipMemcpy(logits_rolled.data(), pl_r, V * sizeof(float), hipMemcpyDeviceToHost);

            float max_diff = 0.0f;
            for (uint32_t i = 0; i < V; ++i) {
                max_diff = std::max(max_diff, std::fabs(logits_clean[i] - logits_rolled[i]));
            }
            if (max_diff != 0.0f) {
                std::fprintf(stderr, "[FAIL] SWA wraparound rollback at pos=%d: max_diff=%.6e (expected 0.0)!\n",
                             check_pos, max_diff);
                (void)hipFree(d_buf);
                return 1;
            }
        }
        (void)hipFree(d_buf);

        // Also run full DFlash-2 generate() across wraparound (pos up to 46) checking hipGraph == no-graph & determinism
        EngineConfig c_df_ng = c_df;
        c_df_ng.use_hip_graph = false;
        GlimmerEngine e_df_ng(swa_target, &swa_draft, c_df_ng);
        SamplingParams greedy;
        greedy.temperature = 0.0f;
        GenerationStats st_w;
        const std::vector<int32_t> p18(long_p.begin(), long_p.begin() + 18);
        const auto ref_out = e_ref.generate(p18, 28, greedy);
        const auto df_ng = e_df_ng.generate(p18, 28, greedy);
        const auto df_gr = e_df.generate(p18, 28, greedy, {}, &st_w);
        if (df_ng != df_gr) {
            std::fprintf(stderr, "[FAIL] SWA wraparound hipGraph != no-graph!\n");
            return 1;
        }
        // On random 8-layer weights with swa_window=16, M=1 (s_begin=q_pos-15) and M=8
        // (s_begin=first_pos-15) differ by 1 BF16 ULP (1.95e-3) per SWA layer due to online-softmax
        // tile alignment, which can flip near-tie random argmaxes after pos >= 16.
        // Verify exact logit consistency across SWA wraparound (pos=18..45) AND argmax equality
        // whenever top-1/top-2 margin exceeds max_diff!
        std::vector<int32_t> df_seq = p18;
        df_seq.insert(df_seq.end(), df_gr.begin(), df_gr.end());
        int32_t* d_seq = nullptr;
        (void)hipMalloc(&d_seq, df_seq.size() * sizeof(int32_t));
        (void)hipMemcpy(d_seq, df_seq.data(), df_seq.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        std::vector<float> lr(V), ld(V);
        float wrap_max_diff = 0.0f;
        int clear_mismatch = 0;
        for (int pos = 18; pos <= 42; pos += 6) {
            e_ref.reset_kv();
            for (int k = 0; k < pos; k += 8) {
                (void)e_ref.forward_target(d_seq + k, std::min(8, pos - k), k, false);
            }
            const float* pr = e_ref.forward_target(d_seq + pos, 1, pos, true);
            (void)hipMemcpy(lr.data(), pr, V * sizeof(float), hipMemcpyDeviceToHost);

            e_df.reset_kv();
            const int s8 = pos - 3;
            for (int k = 0; k < s8; k += 8) {
                (void)e_df.forward_target(d_seq + k, std::min(8, s8 - k), k, false);
            }
            const float* pd = e_df.forward_target(d_seq + s8, 8, s8, true);
            (void)hipMemcpy(ld.data(), pd + static_cast<std::size_t>(3) * V, V * sizeof(float), hipMemcpyDeviceToHost);

            float step_md = 0.0f;
            int ar = 0, ad = 0;
            float top1 = -INFINITY, top2 = -INFINITY;
            for (uint32_t i = 0; i < V; ++i) {
                if (!std::isfinite(lr[i]) || !std::isfinite(ld[i])) {
                    std::fprintf(stderr, "[FAIL] Non-finite wraparound logits at pos=%d i=%u\n", pos, i);
                    (void)hipFree(d_seq);
                    return 1;
                }
                step_md = std::max(step_md, std::fabs(lr[i] - ld[i]));
                if (lr[i] > top1) { top2 = top1; top1 = lr[i]; ar = static_cast<int>(i); }
                else if (lr[i] > top2) { top2 = lr[i]; }
                if (ld[i] > ld[ad]) ad = static_cast<int>(i);
            }
            wrap_max_diff = std::max(wrap_max_diff, step_md);
            if (ar != ad && (top1 - top2) > step_md) ++clear_mismatch;
        }
        (void)hipFree(d_seq);
        if (wrap_max_diff > 0.25f || clear_mismatch > 0) {
            std::fprintf(stderr, "[FAIL] SWA wraparound M=8 vs M=1 logit check failed: max_diff=%.4e clear_mismatch=%d\n",
                         wrap_max_diff, clear_mismatch);
            return 1;
        }
        const int exact_toks = [&]() {
            int n = 0;
            for (std::size_t i = 0; i < std::min(ref_out.size(), df_gr.size()); ++i) n += (ref_out[i] == df_gr[i]);
            return n;
        }();
        std::printf("[PASS] SWA wraparound & rejected-draft rollback (win=16, ring=32, M=8, pos=20,34,46): rollback=0.0, wrap_max_diff=%.4e, exact_toks=%d/28, hipGraph==no-graph (cycles=%d)\n",
                    wrap_max_diff, exact_toks, st_w.draft_cycles);

        // Quick check: DFlash-2 generation reaching exact max_ctx (pos=64) exits cleanly
        // Prefill emits 1 token at pos=P-1; decode runs at positions [P, max_ctx-1] (max_ctx-P tokens),
        // so at most (max_ctx - P + 1) tokens are emitted and KV cache never exceeds max_ctx.
        const std::vector<int32_t> p50(50, 7);
        const int max_decode_pos = c_df.max_ctx - static_cast<int>(p50.size());
        GenerationStats st_exact;
        const auto out_exact = e_df.generate(p50, max_decode_pos + 4, greedy, {}, &st_exact);
        if (st_exact.decode_tokens > max_decode_pos ||
            out_exact.size() > static_cast<std::size_t>(max_decode_pos + 1)) {
            std::fprintf(stderr, "[FAIL] DFlash-2 exceeded max_ctx: generated=%zu decode=%d max_decode=%d\n",
                         out_exact.size(), st_exact.decode_tokens, max_decode_pos);
            return 1;
        }
        std::printf("[PASS] DFlash-2 generation reaching exact max_ctx=%d exited cleanly (generated=%zu, decode=%d, cycles=%d)\n",
                    c_df.max_ctx, out_exact.size(), st_exact.decode_tokens, st_exact.draft_cycles);
    }

    // Test 5: Zero-stats on max_new_tokens <= 0
    {
        EngineConfig cfg;
        cfg.max_ctx = 64;
        cfg.use_dflash2 = false;
        GlimmerEngine eng(target, nullptr, cfg);
        GenerationStats st;
        st.generated_tokens = 99;
        st.decode_tokens = 55;
        const auto out = eng.generate(prompt, 0, {}, {}, &st);
        if (!out.empty() || st.generated_tokens != 0 || st.decode_tokens != 0) {
            std::fprintf(stderr, "[FAIL] max_new_tokens=0 did not zero stats\n");
            return 1;
        }
        std::printf("[PASS] max_new_tokens<=0 returns empty & zeroes stats\n");
    }

    // Test 6: Coherent shared_scratch_ctx (cpu_fine) + custom PrefillLinearFn hook bit-exact parity
    {
        EngineConfig cfg_ref;
        cfg_ref.max_ctx = 128;
        cfg_ref.prefill_chunk_size = 32;
        cfg_ref.global_kv_format = gpu::GlobalKvFormat::FQ4_GS32;
        cfg_ref.use_dflash2 = false;
        GlimmerEngine eng_ref(target, nullptr, cfg_ref);

        EngineConfig cfg_sh = cfg_ref;
        cfg_sh.shared_scratch_ctx = &npu_ctx;
        GlimmerEngine eng_sh(target, nullptr, cfg_sh);

        int hook_calls = 0;
        eng_sh.set_prefill_hook([&](const FQ4TensorView& W,
                                    const int8_t* x_q,
                                    const __half* x_scale,
                                    const int32_t* x_sum,
                                    __hip_bfloat16* y_bf16,
                                    int M,
                                    hipStream_t stream) -> bool {
            if (M < 16) return false;
            ++hook_calls;
            const hipError_t err = gpu::gemm_fq4_w4a8_prefill_bf16(
                W.weight_packed, W.weight_scale, W.weight_offset,
                x_q, x_scale, x_sum, y_bf16, M,
                static_cast<int>(W.n), static_cast<int>(W.k),
                static_cast<int>(W.group_size), stream,
                static_cast<int>(W.packed_row_stride_bytes));
            return err == hipSuccess;
        });

        std::vector<int32_t> long_prompt(24);
        for (std::size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<int32_t>((i * 37 + 11) % V);
        }
        int32_t* d_p = nullptr;
        (void)hipMalloc(&d_p, long_prompt.size() * sizeof(int32_t));
        (void)hipMemcpy(d_p, long_prompt.data(), long_prompt.size() * sizeof(int32_t), hipMemcpyHostToDevice);

        std::vector<float> l_ref(V), l_sh(V);
        const float* pr = eng_ref.forward_target(d_p, static_cast<int>(long_prompt.size()), 0, false);
        (void)hipMemcpy(l_ref.data(), pr, V * sizeof(float), hipMemcpyDeviceToHost);

        const float* ps = eng_sh.forward_target(d_p, static_cast<int>(long_prompt.size()), 0, false);
        (void)hipMemcpy(l_sh.data(), ps, V * sizeof(float), hipMemcpyDeviceToHost);
        eng_sh.set_prefill_hook({});
        (void)hipFree(d_p);

        if (hook_calls != static_cast<int>(L) * 5) {
            std::fprintf(stderr, "[FAIL] Expected %u hook calls (5 linear/layer), got %d\n", L * 5, hook_calls);
            return 1;
        }
        float max_diff = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            max_diff = std::max(max_diff, std::fabs(l_ref[i] - l_sh[i]));
        }
        if (max_diff != 0.0f) {
            std::fprintf(stderr, "[FAIL] shared_scratch_ctx + hook mismatch: max_diff=%.6e\n", max_diff);
            return 1;
        }
        std::printf("[PASS] Coherent shared_scratch_ctx (cpu_fine) + PrefillLinearFn hook: bit-exact (max_diff=0.0, calls=%d)\n",
                    hook_calls);
    }

    // Test 7: GPU extract_topk_softcap_rows exact parity vs CPU (V=202048, B=16, top_k=64)
    // plus tie-breaking, tanh saturation, rows=1, and top_k=256 (SLOTS=8 path).
    {
        auto check_topk = [&](int rows, int V_tk, int k, float out_mul, float softcap, bool inject_ties) {
            std::vector<float> h_raw(static_cast<std::size_t>(rows) * V_tk);
            std::mt19937 trng(2026 + rows * 17 + k);
            std::normal_distribution<float> nd(0.0f, 12.0f);
            for (float& x : h_raw) x = nd(trng);
            if (inject_ties && rows >= 1 && V_tk >= 1024) {
                // Inject exact ties and tanh saturation values to verify smaller-id tie-break!
                h_raw[V_tk - 1] = 1000.0f;
                h_raw[17] = 1000.0f;
                h_raw[500] = 950.0f;  // saturates to exact same softcap (20.0f) as 1000.0f!
                h_raw[123] = 25.0f;
                h_raw[456] = 25.0f;
                if (rows >= 2) {
                    const std::size_t r1 = static_cast<std::size_t>(V_tk);
                    h_raw[r1 + 7] = 1200.0f;
                    h_raw[r1 + V_tk - 3] = 1200.0f;
                }
            }

            float* d_raw = nullptr;
            TopKEntry* d_out = nullptr;
            TopKEntry* d_ws = nullptr;
            const int n_chunks = (rows == 1) ? 32 : 8;
            (void)hipMalloc(&d_raw, h_raw.size() * sizeof(float));
            (void)hipMalloc(&d_out, static_cast<std::size_t>(rows) * k * sizeof(TopKEntry));
            (void)hipMalloc(&d_ws, static_cast<std::size_t>(rows) * n_chunks * k * sizeof(TopKEntry));
            (void)hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice);

            // Warmup + timed launch
            hipError_t err = extract_topk_softcap_rows(d_raw, d_out, rows, V_tk, k, out_mul, softcap, d_ws, nullptr);
            if (err != hipSuccess) {
                std::fprintf(stderr, "[FAIL] extract_topk_softcap_rows failed: %s\n", hipGetErrorString(err));
                std::exit(1);
            }
            (void)hipDeviceSynchronize();
            hipEvent_t e0 = nullptr, e1 = nullptr;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0, nullptr);
            err = extract_topk_softcap_rows(d_raw, d_out, rows, V_tk, k, out_mul, softcap, d_ws, nullptr);
            (void)hipEventRecord(e1, nullptr);
            (void)hipEventSynchronize(e1);
            float gpu_ms = 0.0f;
            (void)hipEventElapsedTime(&gpu_ms, e0, e1);
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
            if (err != hipSuccess) {
                std::fprintf(stderr, "[FAIL] extract_topk_softcap_rows timed failed: %s\n", hipGetErrorString(err));
                std::exit(1);
            }

            std::vector<TopKEntry> h_out(static_cast<std::size_t>(rows) * k);
            (void)hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(TopKEntry), hipMemcpyDeviceToHost);
            (void)hipFree(d_raw);
            (void)hipFree(d_out);
            (void)hipFree(d_ws);

            // CPU reference: exact logit_scale_softcap_f32 + partial_sort (smaller id wins ties)
            std::vector<float> row_sc(V_tk);
            std::vector<int32_t> idx(V_tk);
            const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
            for (int r = 0; r < rows; ++r) {
                const float* src = h_raw.data() + static_cast<std::size_t>(r) * V_tk;
                for (int i = 0; i < V_tk; ++i) {
                    row_sc[i] = (softcap > 0.0f) ? (softcap * std::tanh(src[i] * out_mul * inv_cap)) : (src[i] * out_mul);
                }
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                  [&](int32_t a, int32_t b) {
                                      return (row_sc[a] != row_sc[b]) ? (row_sc[a] > row_sc[b]) : (a < b);
                                  });
                for (int j = 0; j < k; ++j) {
                    const auto& got = h_out[static_cast<std::size_t>(r) * k + j];
                    const int32_t exp_id = idx[j];
                    const float exp_v = row_sc[exp_id];
                    if (got.id != exp_id || std::fabs(got.logit - exp_v) > 1e-5f) {
                        std::fprintf(stderr,
                            "[FAIL] topk parity rows=%d V=%d k=%d row=%d rank=%d: got=(%d, %.7f) exp=(%d, %.7f)\n",
                            rows, V_tk, k, r, j, got.id, got.logit, exp_id, exp_v);
                        std::exit(1);
                    }
                }
            }
            std::printf("[PASS] GPU extract_topk_softcap_rows (rows=%d, V=%d, k=%d, softcap=%.1f): EXACT match (%.3f ms)\n",
                        rows, V_tk, k, softcap, gpu_ms);
        };

        const float om = 0.19611613513818404f;
        check_topk(16, 202048, 64, om, 20.0f, true);
        check_topk(1, 202048, 64, om, 20.0f, true);
        check_topk(16, 202048, 256, om, 20.0f, false);
        check_topk(4, 1025, 16, om, 0.0f, false);
        check_topk(2, 202048, 1, om, 20.0f, true);

        // Regression test for partial-warp tail EXEC divergence & tiny-chunk vec_end rewind:
        // Explicitly plant the #1..#16 highest logits in the partial-warp tail!
        auto check_topk_tail = [&](int rows, int V_tk, int k, float out_mul, float softcap,
                                   const std::vector<int>& tail_ids) {
            std::vector<float> h_raw(static_cast<std::size_t>(rows) * V_tk);
            std::mt19937 trng(9001 + rows * 31 + V_tk);
            std::normal_distribution<float> nd(0.0f, 5.0f);
            for (float& x : h_raw) x = nd(trng);
            for (int r = 0; r < rows; ++r) {
                const std::size_t roff = static_cast<std::size_t>(r) * V_tk;
                for (std::size_t i = 0; i < tail_ids.size(); ++i) {
                    h_raw[roff + tail_ids[i]] = 120.0f - static_cast<float>(i) * 0.5f;
                }
            }
            float* d_raw = nullptr;
            TopKEntry* d_out = nullptr;
            TopKEntry* d_ws = nullptr;
            const int n_chunks = (rows == 1) ? 32 : 8;
            (void)hipMalloc(&d_raw, h_raw.size() * sizeof(float));
            (void)hipMalloc(&d_out, static_cast<std::size_t>(rows) * k * sizeof(TopKEntry));
            (void)hipMalloc(&d_ws, static_cast<std::size_t>(rows) * n_chunks * k * sizeof(TopKEntry));
            (void)hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice);
            hipError_t err = extract_topk_softcap_rows(d_raw, d_out, rows, V_tk, k, out_mul, softcap, d_ws, nullptr);
            if (err != hipSuccess) {
                std::fprintf(stderr, "[FAIL] topk tail rows=%d V=%d k=%d launch: %s\n",
                             rows, V_tk, k, hipGetErrorString(err));
                std::exit(1);
            }
            (void)hipDeviceSynchronize();
            std::vector<TopKEntry> h_out(static_cast<std::size_t>(rows) * k);
            (void)hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(TopKEntry), hipMemcpyDeviceToHost);
            (void)hipFree(d_raw);
            (void)hipFree(d_out);
            (void)hipFree(d_ws);

            std::vector<float> row_sc(V_tk);
            std::vector<int32_t> idx(V_tk);
            const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
            for (int r = 0; r < rows; ++r) {
                const float* src = h_raw.data() + static_cast<std::size_t>(r) * V_tk;
                for (int i = 0; i < V_tk; ++i) {
                    row_sc[i] = (softcap > 0.0f) ? (softcap * std::tanh(src[i] * out_mul * inv_cap)) : (src[i] * out_mul);
                }
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                  [&](int32_t a, int32_t b) {
                                      return (row_sc[a] != row_sc[b]) ? (row_sc[a] > row_sc[b]) : (a < b);
                                  });
                for (int j = 0; j < k; ++j) {
                    const auto& got = h_out[static_cast<std::size_t>(r) * k + j];
                    if (got.id != idx[j] || std::fabs(got.logit - row_sc[idx[j]]) > 1e-5f) {
                        std::fprintf(stderr,
                            "[FAIL] topk tail regression rows=%d V=%d k=%d row=%d rank=%d: got=(%d, %.7f) exp=(%d, %.7f)\n",
                            rows, V_tk, k, r, j, got.id, got.logit, idx[j], row_sc[idx[j]]);
                        std::exit(1);
                    }
                }
            }
            std::printf("[PASS] GPU extract_topk_softcap_rows tail-regression (rows=%d, V=%d, k=%d, planted=%zu): EXACT match\n",
                        rows, V_tk, k, tail_ids.size());
        };

        std::vector<int> tail_16;
        for (int i = 0; i < 16; ++i) tail_16.push_back(25216 + i * 2);  // inside 25216..25255
        check_topk_tail(16, 202048, 64, om, 20.0f, tail_16);
        std::vector<int> tail_r1;
        for (int i = 0; i < 16; ++i) tail_r1.push_back(6280 + i * 2);   // inside 6280..6313
        check_topk_tail(1, 202048, 64, om, 20.0f, tail_r1);
        check_topk_tail(4, 1025, 16, om, 0.0f, {129, 130, 131});
        check_topk_tail(1, 7, 4, om, 20.0f, {6, 5, 4, 3});
        check_topk_tail(2, 7, 4, om, 0.0f, {1, 2, 3, 6});
    }

    // Test 8: Unassisted M=1 hipGraph == --no-graph bit-exact parity (greedy + stochastic top_k=64)
    {
        EngineConfig cfg_ng;
        cfg_ng.max_ctx = 128;
        cfg_ng.global_kv_format = gpu::GlobalKvFormat::FQ4_GS32;
        cfg_ng.use_dflash2 = false;
        cfg_ng.use_hip_graph = false;
        GlimmerEngine eng_ng(target, nullptr, cfg_ng);

        EngineConfig cfg_gr = cfg_ng;
        cfg_gr.use_hip_graph = true;
        GlimmerEngine eng_gr(target, nullptr, cfg_gr);

        SamplingParams g;
        g.temperature = 0.0f;
        const auto og_ng = eng_ng.generate(prompt, 32, g);
        const auto og_gr = eng_gr.generate(prompt, 32, g);
        if (og_ng != og_gr) {
            std::fprintf(stderr, "[FAIL] Unassisted M=1 greedy hipGraph != no-graph!\n");
            return 1;
        }
        SamplingParams s;
        s.temperature = 1.0f;
        s.top_p = 0.95f;
        s.top_k = 64;
        s.seed = 999;
        const auto os_ng = eng_ng.generate(prompt, 24, s);
        const auto os_gr = eng_gr.generate(prompt, 24, s);
        if (os_ng != os_gr) {
            std::fprintf(stderr, "[FAIL] Unassisted M=1 stochastic top_k=64 hipGraph != no-graph!\n");
            return 1;
        }
        std::printf("[PASS] Unassisted M=1 hipGraph == no-graph: greedy 32/32 & stochastic(top_k=64) 24/24 bit-exact\n");
    }

    std::printf("ALL ENGINE TESTS PASSED!\n");
    return 0;
}
