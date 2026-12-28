#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glimmer385 {

// Minimal zero-dependency byte-level BPE tokenizer for Meta Muse Glimmer 1.5.
// Loads HuggingFace `tokenizer.json` directly (vocab, merges, added_tokens,
// GPT-2 ByteLevel mapping, Unicode-category pre-tokenizer, ignore_merges=true).
class Tokenizer {
public:
    Tokenizer() = default;

    static Tokenizer load(const std::string& tokenizer_json_path);

    bool valid() const noexcept { return !id_to_token_.empty(); }
    int32_t vocab_size() const noexcept { return static_cast<int32_t>(id_to_token_.size()); }

    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t eot_id() const noexcept { return eot_id_; }
    int32_t eom_id() const noexcept { return eom_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }

    bool is_eos(int32_t id) const noexcept {
        return id == eos_id_ || (eot_id_ >= 0 && id == eot_id_);
    }
    bool is_special(int32_t id) const noexcept {
        return special_ids_.find(id) != special_ids_.end();
    }

    std::vector<int32_t> encode(std::string_view text, bool add_bos = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Muse Glimmer 1.5 exact special-token chat prompt wrapper (aligned with chat_template.jinja).
    // reasoning_effort: "" or "none" -> direct-answer mode;
    //                   "low"|"medium"|"high"|"xhigh" -> official Meta system header (8|32|256|512).
    struct ChatMessage {
        std::string role;
        std::string content;
    };

    std::string format_chat(std::string_view user_prompt,
                            std::string_view system_prompt = "",
                            std::string_view reasoning_effort = "") const;

    std::string format_chat_messages(const std::vector<ChatMessage>& messages,
                                     std::string_view reasoning_effort = "") const;

private:
    struct PairHash {
        std::size_t operator()(const std::pair<int32_t, int32_t>& p) const noexcept {
            const uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(p.first)) << 32) |
                               static_cast<uint32_t>(p.second);
            return std::hash<uint64_t>{}(k);
        }
    };

    void encode_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // Merge rank keyed by (left_token_id, right_token_id) -> rank (lower = higher priority).
    std::unordered_map<std::pair<int32_t, int32_t>, int32_t, PairHash> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> added_tokens_;  // sorted longest-first
    std::unordered_map<int32_t, bool> special_ids_;
    // Byte-level lookup tables (GPT-2 style reversible byte <-> Unicode codepoint)
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    bool ignore_merges_ = true;
    int32_t bos_id_ = 200000;
    int32_t eos_id_ = 200001;
    int32_t eom_id_ = 200007;
    int32_t eot_id_ = 200008;
    int32_t pad_id_ = 200018;
};

}  // namespace glimmer385
