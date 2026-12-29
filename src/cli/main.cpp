#include "glimmer385/engine.hpp"
#include "glimmer385/g385_loader.hpp"
#include "glimmer385/hybrid_prefill_adapter.hpp"
#include "glimmer385/npu_hsa.hpp"
#include "glimmer385/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

std::string normalize_reasoning_effort(std::string re) {
    if (re == "off") return "none";
    if (re == "minimal") return "low";
    if (re == "max") return "xhigh";
    return re;
}

class CliReasoningSplitter {
public:
    explicit CliReasoningSplitter(bool enabled) : state_(enabled ? State::HEADER : State::PASSTHROUGH) {}

    template <typename EmitFn>
    void push(std::string_view piece, EmitFn&& emit) {
        if (piece.empty()) return;
        if (state_ == State::PASSTHROUGH) {
            emit(false, piece);
            return;
        }
        if (piece == "<|eom|>" || piece == "<|start|>") {
            header_.clear();
            state_ = State::HEADER;
            return;
        }
        if (state_ == State::HEADER) {
            if (piece == "<|message|>") {
                const bool is_self = (header_.find("to=self") != std::string::npos);
                header_.clear();
                state_ = is_self ? State::REASONING : State::CONTENT;
                return;
            }
            header_.append(piece);
            const std::size_t msg_pos = header_.find("<|message|>");
            if (msg_pos != std::string::npos) {
                const bool is_self = (header_.substr(0, msg_pos).find("to=self") != std::string::npos);
                std::string rest = header_.substr(msg_pos + 11);
                header_.clear();
                state_ = is_self ? State::REASONING : State::CONTENT;
                if (!rest.empty()) emit(is_self, rest);
                return;
            }
            if (header_.size() > 64) {
                std::string fallback = std::move(header_);
                header_.clear();
                state_ = State::CONTENT;
                emit(false, fallback);
            }
            return;
        }
        if (piece.find("<|eom|>") != std::string_view::npos ||
            piece.find("<|start|>") != std::string_view::npos) {
            header_.clear();
            state_ = State::HEADER;
            return;
        }
        emit(state_ == State::REASONING, piece);
    }

    template <typename EmitFn>
    void flush(EmitFn&& emit) {
        if (state_ == State::HEADER && !header_.empty()) {
            std::string rem = std::move(header_);
            header_.clear();
            emit(false, rem);
        }
    }

private:
    enum class State { PASSTHROUGH, HEADER, REASONING, CONTENT };
    State state_;
    std::string header_;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model <path>         Target .g385 model path (required)\n"
        "  --draft <path>         DFlash-2 .g385 drafter path (optional)\n"
        "  --tokenizer <path>     tokenizer.json path (required)\n"
        "  --prompt <text>        Prompt text\n"
        "  --system <text>        Optional system prompt (enables chat template)\n"
        "  --chat                 Wrap --prompt in Muse Glimmer chat template\n"
        "  --reasoning-effort <e> none|low|medium|high|xhigh (aliases: off,minimal,max; default: xhigh)\n"
        "  --no-bos               Do not prepend <|begin_of_text|>\n"
        "  --max-tokens <n>       Maximum new tokens to generate (default: 4096)\n"
        "  --max-ctx <n>          KV cache capacity (default: 131072)\n"
        "  --prefill-chunk <n>    Prefill chunk size 1..2048 (default: 1024 w/ NPU, 512 GPU-only)\n"
        "  --kv-format fq4|q8     Global NoPE KV format (default: fq4)\n"
        "  --no-dflash            Disable DFlash-2 speculative decoding\n"
        "  --no-graph             Disable hipGraph capture for verify/draft decode\n"
        "  --npu-prefill          Enable zero-copy Hybrid GPU+NPU prefill (default: on)\n"
        "  --no-npu-prefill       Disable Hybrid GPU+NPU prefill (GPU-only prefill)\n"
        "  --npu-kernels <dir>    Directory containing fq4_xstat_* NPU kernels\n"
        "  --npu-m-tile <128|256> NPU M-tile kernel variant (default: 256 if chunk>=768 else 128)\n"
        "  --npu-shapes <mlp|all> NPU shapes to offload (default: mlp, 0 PDI switches)\n"
        "  --npu-split <rows>     Override NPU rows per hybrid GEMM (0 = auto)\n"
        "  --temp <f>             Sampling temperature (0 = greedy, default: 1.0)\n"
        "  --top-p <f>            Nucleus top-p (default: 0.95)\n"
        "  --top-k <n>            Top-k cutoff (0 = disabled, default: 64)\n"
        "  --seed <u64>           PRNG seed (default: 42)\n"
        "  --df-logit-scale <f>   Override DFlash-2 lm_head logit scale\n"
        "  --df-softcap <f>       Override DFlash-2 lm_head softcap\n"
        "  --mmap                 Use MMAP_READONLY instead of HSA SHARED_POOL\n"
        "  --raw-tags             Print raw Muse recipient/special tags without splitting thinking\n"
        "  --print-ids            Print generated token IDs to stderr\n"
        "  --profile              Print per-stage timing breakdown\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string draft_path;
    std::string tok_path;
    std::string prompt;
    std::string system_prompt;
    std::string reasoning_effort = "xhigh";
    std::string npu_kernels_dir;
    bool use_chat = false;
    bool add_bos = true;
    int max_tokens = 4096;
    int max_ctx = 131072;
    int prefill_chunk = 0;  // 0 = auto (1024 w/ NPU prefill, 512 GPU-only)
    auto kv_fmt = glimmer385::gpu::GlobalKvFormat::FQ4_GS32;
    bool use_dflash = true;
    bool use_graph = true;
    bool use_npu_prefill = true;
    bool npu_prefill_explicit = false;
    int npu_m_tile = 0;     // 0 = auto
    int npu_split = 0;
    auto npu_mode = glimmer385::NpuPrefillMode::MLP_ONLY;
    bool use_mmap = false;
    bool raw_tags = false;
    bool print_ids = false;
    bool profile = false;
    float df_logit_scale = -1.0f;
    float df_softcap = -1.0f;
    glimmer385::SamplingParams sampling;
    sampling.temperature = 1.0f;
    sampling.top_p = 0.95f;
    sampling.top_k = 64;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need_val = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string("Missing value for ") + flag);
                }
                return argv[++i];
            };
            if (a == "--model") model_path = need_val("--model");
            else if (a == "--draft") draft_path = need_val("--draft");
            else if (a == "--tokenizer") tok_path = need_val("--tokenizer");
            else if (a == "--prompt") prompt = need_val("--prompt");
            else if (a == "--system") { system_prompt = need_val("--system"); use_chat = true; }
            else if (a == "--chat") use_chat = true;
            else if (a == "--reasoning-effort") { reasoning_effort = normalize_reasoning_effort(need_val("--reasoning-effort")); use_chat = true; }
            else if (a == "--no-bos") add_bos = false;
            else if (a == "--max-tokens") max_tokens = std::stoi(need_val("--max-tokens"));
            else if (a == "--max-ctx" || a == "--ctx") max_ctx = std::stoi(need_val("--ctx"));
            else if (a == "--prefill-chunk") prefill_chunk = std::stoi(need_val("--prefill-chunk"));
            else if (a == "--kv-format") {
                const std::string f = need_val("--kv-format");
                if (f == "fq4") kv_fmt = glimmer385::gpu::GlobalKvFormat::FQ4_GS32;
                else if (f == "q8") kv_fmt = glimmer385::gpu::GlobalKvFormat::Q8_GS32;
                else {
                    std::fprintf(stderr, "Invalid --kv-format: %s (expected fq4|q8)\n", f.c_str());
                    return 2;
                }
            } else if (a == "--no-dflash") use_dflash = false;
            else if (a == "--no-graph") use_graph = false;
            else if (a == "--npu-prefill" || a == "--npu") { use_npu_prefill = true; npu_prefill_explicit = true; }
            else if (a == "--no-npu-prefill" || a == "--no-npu") { use_npu_prefill = false; npu_prefill_explicit = false; }
            else if (a == "--npu-kernels") npu_kernels_dir = need_val("--npu-kernels");
            else if (a == "--npu-m-tile") npu_m_tile = std::stoi(need_val("--npu-m-tile"));
            else if (a == "--npu-split") npu_split = std::stoi(need_val("--npu-split"));
            else if (a == "--npu-shapes") {
                const std::string s = need_val("--npu-shapes");
                if (s == "mlp") npu_mode = glimmer385::NpuPrefillMode::MLP_ONLY;
                else if (s == "all") npu_mode = glimmer385::NpuPrefillMode::ALL_SHAPES;
                else {
                    std::fprintf(stderr, "Invalid --npu-shapes: %s (expected mlp|all)\n", s.c_str());
                    return 2;
                }
            } else if (a == "--temp") sampling.temperature = std::stof(need_val("--temp"));
            else if (a == "--top-p") sampling.top_p = std::stof(need_val("--top-p"));
            else if (a == "--top-k") sampling.top_k = std::stoi(need_val("--top-k"));
            else if (a == "--seed") sampling.seed = std::stoull(need_val("--seed"));
            else if (a == "--df-logit-scale") df_logit_scale = std::stof(need_val("--df-logit-scale"));
            else if (a == "--df-softcap") df_softcap = std::stof(need_val("--df-softcap"));
            else if (a == "--mmap") use_mmap = true;
            else if (a == "--raw-tags") raw_tags = true;
            else if (a == "--print-ids") print_ids = true;
            else if (a == "--profile") profile = true;
            else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
            else {
                std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
                print_usage(argv[0]);
                return 2;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-cli] Invalid argument: %s\n", e.what());
        return 2;
    }

    if (model_path.empty() || tok_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (use_npu_prefill && use_mmap) {
        if (npu_prefill_explicit) {
            std::fprintf(stderr, "[glimmer-cli] ERROR: --npu-prefill cannot be combined with --mmap (requires HSA SHARED_POOL zero-copy weights)\n");
            return 2;
        }
        use_npu_prefill = false;
    }
    const bool auto_prefill_chunk = (prefill_chunk == 0);
    if (auto_prefill_chunk) {
        prefill_chunk = use_npu_prefill ? 1024 : 512;
    }
    if (prefill_chunk < 1 || prefill_chunk > 2048) {
        std::fprintf(stderr, "[glimmer-cli] ERROR: --prefill-chunk must be in [1, 2048] (got %d)\n", prefill_chunk);
        return 2;
    }
    const bool auto_npu_m_tile = (npu_m_tile == 0);
    if (auto_npu_m_tile) {
        npu_m_tile = (prefill_chunk >= 768) ? 256 : 128;
    }
    if (npu_m_tile != 128 && npu_m_tile != 256) {
        std::fprintf(stderr, "[glimmer-cli] ERROR: --npu-m-tile must be 128 or 256 (got %d)\n", npu_m_tile);
        return 2;
    }
    if (npu_split < 0) {
        std::fprintf(stderr, "[glimmer-cli] ERROR: --npu-split must be >= 0 (got %d)\n", npu_split);
        return 2;
    }

    try {
        std::fprintf(stderr, "[glimmer-cli] Loading tokenizer: %s\n", tok_path.c_str());
        const auto tok = glimmer385::Tokenizer::load(tok_path);

        // Strict LIFO lifetime order: engine -> adapter -> draft -> target -> npu_ctx!
        std::unique_ptr<glimmer385::npu::NpuHsaContext> npu_ctx;
        glimmer385::G385LoadOptions load_opts;
        if (use_mmap) {
            load_opts.mode = glimmer385::G385LoadMode::MMAP_READONLY;
        } else {
            npu_ctx = std::make_unique<glimmer385::npu::NpuHsaContext>();
            load_opts.mode = glimmer385::G385LoadMode::SHARED_POOL;
        }

        std::fprintf(stderr, "[glimmer-cli] Loading target (%s): %s\n",
                     use_mmap ? "MMAP" : "SHARED_POOL", model_path.c_str());
        auto target = glimmer385::G385Model::load(model_path, npu_ctx.get(), load_opts);

        glimmer385::G385Model draft;
        const bool load_draft = use_dflash && !draft_path.empty();
        if (load_draft) {
            std::fprintf(stderr, "[glimmer-cli] Loading DFlash-2 draft (%s): %s\n",
                         use_mmap ? "MMAP" : "SHARED_POOL", draft_path.c_str());
            draft = glimmer385::G385Model::load(draft_path, npu_ctx.get(), load_opts);
        }

        std::unique_ptr<glimmer385::HybridPrefillAdapter> hybrid_adapter;
        if (use_npu_prefill) {
            try {
                glimmer385::HybridPrefillConfig npu_cfg;
                npu_cfg.kernels_dir = npu_kernels_dir;
                npu_cfg.mode = npu_mode;
                npu_cfg.m_tile = npu_m_tile;
                npu_cfg.min_m = 512;
                npu_cfg.npu_split_override = npu_split;
                hybrid_adapter = std::make_unique<glimmer385::HybridPrefillAdapter>(*npu_ctx, npu_cfg);
                hybrid_adapter->warmup();
                std::fprintf(stderr, "[glimmer-cli] Hybrid GPU+NPU prefill enabled: dir=%s kernels=%zu mode=%s m_tile=%d chunk=%d\n",
                             hybrid_adapter->resolved_kernels_dir().c_str(),
                             hybrid_adapter->loaded_kernel_count(),
                             npu_mode == glimmer385::NpuPrefillMode::MLP_ONLY ? "mlp" : "all",
                             npu_m_tile, prefill_chunk);
            } catch (const std::exception& e) {
                if (npu_prefill_explicit) throw;
                std::fprintf(stderr, "[glimmer-cli] WARNING: Hybrid NPU prefill unavailable (%s); falling back to GPU-only prefill\n", e.what());
                hybrid_adapter.reset();
                use_npu_prefill = false;
                if (auto_prefill_chunk) prefill_chunk = 512;
            }
        }

        glimmer385::EngineConfig cfg;
        cfg.max_ctx = max_ctx;
        cfg.prefill_chunk_size = prefill_chunk;
        cfg.global_kv_format = kv_fmt;
        cfg.use_dflash2 = load_draft;
        cfg.use_hip_graph = use_graph;
        cfg.dflash_logit_scale_override = df_logit_scale;
        cfg.dflash_softcap_override = df_softcap;
        cfg.shared_scratch_ctx = use_npu_prefill ? npu_ctx.get() : nullptr;
        cfg.profile = profile;

        glimmer385::GenerationStats stats;
        std::vector<int32_t> out_ids;
        uint64_t pdi_switches = 0;

        {
            glimmer385::GlimmerEngine engine(target, load_draft ? &draft : nullptr, cfg);
            if (hybrid_adapter) {
                engine.set_prefill_hook(hybrid_adapter->make_hook());
            }

            const std::string full_prompt = use_chat ? tok.format_chat(prompt, system_prompt, reasoning_effort) : prompt;
            const auto prompt_ids = tok.encode(full_prompt, add_bos);
            std::vector<int32_t> stops = {tok.eos_id()};
            if (tok.eot_id() >= 0 && tok.eot_id() != tok.eos_id()) stops.push_back(tok.eot_id());

            const bool split_reasoning = use_chat && !raw_tags && !reasoning_effort.empty() && reasoning_effort != "none";
            CliReasoningSplitter splitter(split_reasoning);
            const bool stderr_tty = (::isatty(STDERR_FILENO) != 0);
            bool in_thinking = false;

            auto emit_piece = [&](bool is_r, std::string_view piece) {
                if (is_r) {
                    if (!in_thinking) {
                        in_thinking = true;
                        std::fprintf(stderr, "%s[thinking]\n", stderr_tty ? "\033[2m" : "");
                    }
                    std::fwrite(piece.data(), 1, piece.size(), stderr);
                    std::fflush(stderr);
                } else {
                    if (in_thinking) {
                        in_thinking = false;
                        std::fprintf(stderr, "\n[/thinking]%s\n", stderr_tty ? "\033[0m" : "");
                        std::fflush(stderr);
                    }
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
            };

            std::fprintf(stderr, "[glimmer-cli] Prompt tokens: %zu (chunk=%d, dflash2=%s, npu_prefill=%s, reasoning=%s, graph=%s, kv=%s, temp=%.2f)\n",
                         prompt_ids.size(), prefill_chunk, engine.has_dflash2() ? "on" : "off",
                         use_npu_prefill ? "on" : "off",
                         use_chat ? reasoning_effort.c_str() : "raw",
                         (use_graph && !profile) ? "on" : "off",
                         kv_fmt == glimmer385::gpu::GlobalKvFormat::FQ4_GS32 ? "fq4" : "q8",
                         sampling.temperature);

            const uint64_t rec_before = hybrid_adapter ? hybrid_adapter->queue_recreate_count() : 0;
            out_ids = engine.generate(
                prompt_ids, max_tokens, sampling, stops, &stats,
                [&](int32_t id) {
                    if (!tok.is_eos(id)) {
                        const std::string piece = tok.decode_token(id, false);
                        splitter.push(piece, emit_piece);
                    }
                    return true;
                });
            splitter.flush(emit_piece);
            if (in_thinking) {
                std::fprintf(stderr, "\n[/thinking]%s\n", stderr_tty ? "\033[0m" : "");
                std::fflush(stderr);
            }
            if (hybrid_adapter) {
                pdi_switches = hybrid_adapter->queue_recreate_count() - rec_before;
                engine.set_prefill_hook({});
            }
        }
        std::fputc('\n', stdout);
        std::fflush(stdout);

        if (print_ids) {
            std::fprintf(stderr, "[ids] ");
            for (std::size_t i = 0; i < out_ids.size(); ++i) {
                std::fprintf(stderr, "%s%d", i ? "," : "", out_ids[i]);
            }
            std::fputc('\n', stderr);
        }

        std::fprintf(stderr,
            "[stats] prompt=%d tok (%.2f ms, %.1f tok/s) | gen=%d tok (decode=%d tok, %.2f ms, %.2f tok/s)",
            stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_per_s(),
            stats.generated_tokens, stats.decode_tokens, stats.decode_ms, stats.decode_tok_per_s());
        if (stats.draft_cycles > 0) {
            std::fprintf(stderr, " | cycles=%d avg_tok/cycle=%.2f avg_acc=%.2f (%d/%d = %.1f%%)",
                         stats.draft_cycles, stats.avg_tokens_per_cycle(),
                         stats.avg_accepted_per_cycle(), stats.total_accepted, stats.total_drafted,
                         stats.total_drafted > 0 ? (100.0 * stats.total_accepted / stats.total_drafted) : 0.0);
        }
        std::fputc('\n', stderr);

        if (hybrid_adapter) {
            const auto& hs = hybrid_adapter->stats();
            std::fprintf(stderr,
                "[hybrid-prefill] calls=%llu fallbacks=%llu npu_rows=%llu gpu_rows=%llu hybrid_ms=%.2f pdi_switches=%llu\n",
                static_cast<unsigned long long>(hs.hybrid_calls),
                static_cast<unsigned long long>(hs.gpu_fallback_calls),
                static_cast<unsigned long long>(hs.npu_rows_processed),
                static_cast<unsigned long long>(hs.gpu_rows_processed),
                hs.hybrid_ms,
                static_cast<unsigned long long>(pdi_switches));
        }

        if (profile) {
            std::fprintf(stderr,
                "[profile] verify=%.2f ms | draft=%.2f ms | inject=%.2f ms | attn=%.2f ms | lm_head=%.2f ms\n",
                stats.target_verify_ms, stats.draft_ms, stats.inject_ms, stats.attn_ms, stats.lm_head_ms);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-cli] ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
