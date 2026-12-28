#include "glimmer385/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace glimmer385 {
namespace {

// -----------------------------------------------------------------------------
// UTF-8 encode/decode helpers
// -----------------------------------------------------------------------------
inline void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline uint32_t decode_utf8(std::string_view s, std::size_t& pos) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const uint32_t cp = ((b0 & 0x0Fu) << 12) |
                            ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                            (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const uint32_t cp = ((b0 & 0x07u) << 18) |
                            ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                            ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                            (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return cp;
    }
    ++pos;
    return b0;
}

// -----------------------------------------------------------------------------
// Compact Unicode category classifiers matching Muse Glimmer's regex:
//   \p{L}, \p{Lu}/\p{Lt}/\p{Lm}/\p{Lo}, \p{Ll}, \p{M}, \p{N}, \s
// -----------------------------------------------------------------------------
inline bool is_ws(uint32_t cp) {
    if (cp <= 0x7Fu) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
    return cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

inline bool is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }

inline bool is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    // Common Unicode digits (superscripts, Arabic-Indic, Devanagari, fullwidth)
    return cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
           (cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u) ||
           (cp >= 0x0966u && cp <= 0x096Fu) || (cp >= 0xFF10u && cp <= 0xFF19u);
}

inline bool is_mark(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

inline bool is_upper_title_other(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp < 0x80u) return false;
    // Latin-1 / Extended uppercase ranges (exact parity exceptions at U+0138..U+0149 & U+0178..U+017E)
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu)) return true;
    if (cp >= 0x0100u && cp <= 0x0137u && (cp % 2 == 0)) return true;
    if (cp >= 0x0139u && cp <= 0x0148u && (cp % 2 == 1)) return true;
    if (cp >= 0x014Au && cp <= 0x0177u && (cp % 2 == 0)) return true;
    if (cp == 0x0178u) return true;
    if (cp >= 0x0179u && cp <= 0x017Eu && (cp % 2 == 1)) return true;
    if (cp == 0x017Fu || cp == 0x0180u) return false;
    if (cp >= 0x0181u && cp <= 0x024Fu && (cp % 2 == 0)) return true;
    // Cyrillic uppercase
    if (cp >= 0x0400u && cp <= 0x042Fu) return true;
    // Greek uppercase
    if (cp >= 0x0391u && cp <= 0x03ABu) return true;
    // CJK, Hangul, Kana, Hiragana, Arabic, Hebrew, Thai, Indic -> Lo
    if ((cp >= 0x0590u && cp <= 0x06FFu) || (cp >= 0x0900u && cp <= 0x0E7Fu) ||
        (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0x20000u && cp <= 0x2A6DFu)) return true;
    return false;
}

inline bool is_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp < 0x80u) return false;
    if (cp == 0x00DFu || (cp >= 0x00E0u && cp <= 0x00F6u) || (cp >= 0x00F8u && cp <= 0x00FFu)) return true;
    if (cp >= 0x0100u && cp <= 0x0137u && (cp % 2 == 1)) return true;
    if (cp == 0x0138u) return true;
    if (cp >= 0x0139u && cp <= 0x0148u && (cp % 2 == 0)) return true;
    if (cp == 0x0149u) return true;
    if (cp >= 0x014Au && cp <= 0x0177u && (cp % 2 == 1)) return true;
    if (cp >= 0x0179u && cp <= 0x017Eu && (cp % 2 == 0)) return true;
    if (cp == 0x017Fu || cp == 0x0180u) return true;
    if (cp >= 0x0181u && cp <= 0x024Fu && (cp % 2 == 1)) return true;
    if (cp >= 0x0430u && cp <= 0x045Fu) return true;
    if (cp >= 0x03B1u && cp <= 0x03CEu) return true;
    return false;
}

inline bool is_letter(uint32_t cp) {
    return is_upper_title_other(cp) || is_lower(cp);
}

inline bool is_lm_lo_m(uint32_t cp) {
    return is_mark(cp) ||
           (cp >= 0x0590u && cp <= 0x06FFu) || (cp >= 0x0900u && cp <= 0x0E7Fu) ||
           (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
           (cp >= 0x20000u && cp <= 0x2A6DFu);
}

// Match case-insensitive contraction: (?i:'s|'t|'re|'ve|'m|'ll|'d)
std::size_t match_contraction(const std::vector<uint32_t>& cps, std::size_t i) {
    if (i + 1 >= cps.size() || cps[i] != '\'') return 0;
    const uint32_t c1 = (cps[i + 1] >= 'A' && cps[i + 1] <= 'Z') ? (cps[i + 1] + 32) : cps[i + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (i + 2 < cps.size()) {
        const uint32_t c2 = (cps[i + 2] >= 'A' && cps[i + 2] <= 'Z') ? (cps[i + 2] + 32) : cps[i + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Streaming exact pre-tokenizer matching tokenizer.json Split regex.
std::vector<std::string_view> pretokenize(std::string_view s) {
    std::vector<uint32_t> cps;
    std::vector<std::size_t> offsets;
    cps.reserve(s.size());
    offsets.reserve(s.size() + 1);
    std::size_t p = 0;
    while (p < s.size()) {
        offsets.push_back(p);
        cps.push_back(decode_utf8(s, p));
    }
    offsets.push_back(s.size());

    std::vector<std::string_view> out;
    const std::size_t n = cps.size();
    std::size_t i = 0;
    while (i < n) {
        const std::size_t start = i;
        std::size_t best_end = 0;

        // Alt 1: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ contraction?
        {
            std::size_t j = i;
            if (j < n && !is_nl(cps[j]) && !is_letter(cps[j]) && !is_number(cps[j])) ++j;
            while (j < n && (is_upper_title_other(cps[j]) || is_mark(cps[j]))) ++j;
            const std::size_t ll_start = j;
            while (j < n && (is_lower(cps[j]) || is_lm_lo_m(cps[j]))) ++j;
            if (j > ll_start) {
                j += match_contraction(cps, j);
                best_end = j;
            }
        }
        // Alt 2: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]* contraction?
        if (best_end == 0) {
            std::size_t j = i;
            if (j < n && !is_nl(cps[j]) && !is_letter(cps[j]) && !is_number(cps[j])) ++j;
            const std::size_t lu_start = j;
            while (j < n && (is_upper_title_other(cps[j]) || is_mark(cps[j]))) ++j;
            if (j > lu_start) {
                while (j < n && (is_lower(cps[j]) || is_lm_lo_m(cps[j]))) ++j;
                j += match_contraction(cps, j);
                best_end = j;
            }
        }
        // Alt 3: \p{N}{1,3}
        if (best_end == 0 && is_number(cps[i])) {
            std::size_t j = i;
            while (j < n && j - i < 3 && is_number(cps[j])) ++j;
            best_end = j;
        }
        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (best_end == 0) {
            std::size_t j = i;
            if (j < n && cps[j] == ' ') ++j;
            const std::size_t p_start = j;
            while (j < n && !is_ws(cps[j]) && !is_letter(cps[j]) && !is_number(cps[j])) ++j;
            if (j > p_start) {
                while (j < n && (is_nl(cps[j]) || cps[j] == '/')) ++j;
                best_end = j;
            }
        }
        // Alt 5: \s*[\r\n]+ (greedy through the LAST newline in a whitespace run)
        if (best_end == 0 && is_ws(cps[i])) {
            std::size_t j = i;
            std::size_t last_nl = 0;
            while (j < n && is_ws(cps[j])) {
                if (is_nl(cps[j])) last_nl = j + 1;
                ++j;
            }
            if (last_nl > start) {
                best_end = last_nl;
            }
        }
        // Alt 6: \s+(?!\S)
        if (best_end == 0 && is_ws(cps[i])) {
            std::size_t j = i;
            while (j < n && is_ws(cps[j])) ++j;
            if (j == n) {
                best_end = j;
            } else if (j - i > 1) {
                best_end = j - 1;
            } else {
                // Alt 7: \s+
                best_end = j;
            }
        }
        if (best_end <= start) best_end = start + 1;
        out.push_back(s.substr(offsets[start], offsets[best_end] - offsets[start]));
        i = best_end;
    }
    return out;
}

// -----------------------------------------------------------------------------
// Minimal streaming JSON scanner tailored to HuggingFace tokenizer.json
// -----------------------------------------------------------------------------
class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) : s_(src) {}

    void skip_ws() {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p_;
            else break;
        }
    }

    char peek() {
        skip_ws();
        if (p_ >= s_.size()) throw std::runtime_error("tokenizer.json: unexpected EOF");
        return s_[p_];
    }

    bool consume(char ch) {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ch) { ++p_; return true; }
        return false;
    }

    void expect(char ch) {
        if (!consume(ch)) {
            throw std::runtime_error(std::string("tokenizer.json: expected '") + ch + "'");
        }
    }

    static uint32_t parse_hex4(std::string_view s, std::size_t pos) {
        if (pos + 4 > s.size()) throw std::runtime_error("tokenizer.json: bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[pos + i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json: invalid hex digit");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= s_.size()) throw std::runtime_error("tokenizer.json: truncated escape");
                const char e = s_[p_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4(s_, p_);
                        p_ += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p_ + 6 <= s_.size() &&
                            s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            const uint32_t lo = parse_hex4(s_, p_ + 2);
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                p_ += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default: throw std::runtime_error("tokenizer.json: unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p_ < s_.size() && s_[p_] == '-') { neg = true; ++p_; }
        int64_t v = 0;
        std::size_t digits = 0;
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
            v = v * 10 + (s_[p_++] - '0');
            ++digits;
        }
        if (digits == 0) throw std::runtime_error("tokenizer.json: expected integer");
        return neg ? -v : v;
    }

    bool parse_bool() {
        skip_ws();
        if (s_.substr(p_, 4) == "true")  { p_ += 4; return true; }
        if (s_.substr(p_, 5) == "false") { p_ += 5; return false; }
        throw std::runtime_error("tokenizer.json: expected bool");
    }

    void skip_value() {
        const char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++p_;
            if (consume('}')) return;
            for (;;) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (consume('}')) return;
                expect(',');
            }
        } else if (c == '[') {
            ++p_;
            if (consume(']')) return;
            for (;;) {
                skip_value();
                if (consume(']')) return;
                expect(',');
            }
        } else if (c == 't') {
            p_ += 4;
        } else if (c == 'f') {
            p_ += 5;
        } else if (c == 'n') {
            p_ += 4;
        } else {
            const std::size_t start = p_;
            while (p_ < s_.size()) {
                const char ch = s_[p_];
                if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E') ++p_;
                else break;
            }
            if (p_ == start) throw std::runtime_error("tokenizer.json: unexpected token");
        }
    }

private:
    std::string_view s_;
    std::size_t p_ = 0;
};

}  // namespace

Tokenizer Tokenizer::load(const std::string& tokenizer_json_path) {
    std::ifstream in(tokenizer_json_path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open tokenizer.json: " + tokenizer_json_path);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string buf = ss.str();

    Tokenizer tok;

    // Build exact GPT-2 ByteLevel reversible byte <-> Unicode codepoint table
    {
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
            append_utf8(cp, tok.byte_to_utf8_[b]);
            tok.cp_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    JsonCursor cur(buf);
    cur.expect('{');

    struct RawMerge { std::string a, b; };
    std::vector<RawMerge> raw_merges;
    int32_t max_id = -1;

    if (!cur.consume('}')) {
        for (;;) {
            const std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "added_tokens") {
                cur.expect('[');
                if (!cur.consume(']')) {
                    for (;;) {
                        cur.expect('{');
                        int32_t id = -1;
                        std::string content;
                        bool special = false;
                        if (!cur.consume('}')) {
                            for (;;) {
                                const std::string tk = cur.parse_string();
                                cur.expect(':');
                                if (tk == "id") id = static_cast<int32_t>(cur.parse_int());
                                else if (tk == "content") content = cur.parse_string();
                                else if (tk == "special") special = cur.parse_bool();
                                else cur.skip_value();
                                if (cur.consume('}')) break;
                                cur.expect(',');
                            }
                        }
                        if (id >= 0 && !content.empty()) {
                            tok.added_tokens_.push_back({content, id});
                            tok.token_to_id_[content] = id;
                            if (special) tok.special_ids_[id] = true;
                            max_id = std::max(max_id, id);
                            if (content == "<|begin_of_text|>") tok.bos_id_ = id;
                            else if (content == "<|end_of_text|>") tok.eos_id_ = id;
                            else if (content == "<|eom|>") tok.eom_id_ = id;
                            else if (content == "<|eot|>") tok.eot_id_ = id;
                            else if (content == "<|finetune_right_pad|>") tok.pad_id_ = id;
                        }
                        if (cur.consume(']')) break;
                        cur.expect(',');
                    }
                }
            } else if (key == "model") {
                cur.expect('{');
                if (!cur.consume('}')) {
                    for (;;) {
                        const std::string mk = cur.parse_string();
                        cur.expect(':');
                        if (mk == "ignore_merges") {
                            tok.ignore_merges_ = cur.parse_bool();
                        } else if (mk == "vocab") {
                            cur.expect('{');
                            if (!cur.consume('}')) {
                                tok.token_to_id_.reserve(210000);
                                for (;;) {
                                    std::string piece = cur.parse_string();
                                    cur.expect(':');
                                    const int32_t id = static_cast<int32_t>(cur.parse_int());
                                    tok.token_to_id_.emplace(std::move(piece), id);
                                    max_id = std::max(max_id, id);
                                    if (cur.consume('}')) break;
                                    cur.expect(',');
                                }
                            }
                        } else if (mk == "merges") {
                            cur.expect('[');
                            if (!cur.consume(']')) {
                                raw_merges.reserve(450000);
                                for (;;) {
                                    if (cur.peek() == '[') {
                                        cur.expect('[');
                                        std::string a = cur.parse_string();
                                        cur.expect(',');
                                        std::string b = cur.parse_string();
                                        cur.expect(']');
                                        raw_merges.push_back({std::move(a), std::move(b)});
                                    } else {
                                        const std::string pair_s = cur.parse_string();
                                        const auto sp = pair_s.find(' ');
                                        if (sp != std::string::npos) {
                                            raw_merges.push_back({pair_s.substr(0, sp), pair_s.substr(sp + 1)});
                                        }
                                    }
                                    if (cur.consume(']')) break;
                                    cur.expect(',');
                                }
                            }
                        } else {
                            cur.skip_value();
                        }
                        if (cur.consume('}')) break;
                        cur.expect(',');
                    }
                }
            } else {
                cur.skip_value();
            }
            if (cur.consume('}')) break;
            cur.expect(',');
        }
    }

    if (max_id < 0) throw std::runtime_error("tokenizer.json: empty vocab");
    tok.id_to_token_.resize(static_cast<std::size_t>(max_id) + 1);
    for (const auto& [piece, id] : tok.token_to_id_) {
        if (id >= 0 && static_cast<std::size_t>(id) < tok.id_to_token_.size()) {
            tok.id_to_token_[id] = piece;
        }
    }

    // Build merge rank table keyed by (id_a, id_b)
    tok.merge_ranks_.reserve(raw_merges.size() * 2 + 16);
    for (std::size_t r = 0; r < raw_merges.size(); ++r) {
        const auto ita = tok.token_to_id_.find(raw_merges[r].a);
        const auto itb = tok.token_to_id_.find(raw_merges[r].b);
        if (ita != tok.token_to_id_.end() && itb != tok.token_to_id_.end()) {
            tok.merge_ranks_.emplace(std::make_pair(ita->second, itb->second), static_cast<int32_t>(r));
        }
    }

    // Sort added tokens longest-first for greedy special-token matching.
    // encode() uses text.find('<', scan), so every added token must begin with '<'.
    for (const auto& [content, id] : tok.added_tokens_) {
        (void)id;
        if (content.empty() || content[0] != '<') {
            throw std::runtime_error("tokenizer.json: added_token does not start with '<': " + content);
        }
    }
    std::sort(tok.added_tokens_.begin(), tok.added_tokens_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.second < b.second;
              });

    return tok;
}

void Tokenizer::bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (ignore_merges_) {
        const auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Split byte-level UTF-8 piece into initial symbol tokens
    std::vector<int32_t> ids;
    std::vector<std::string> syms;
    std::size_t p = 0;
    while (p < piece.size()) {
        const std::size_t start = p;
        (void)decode_utf8(piece, p);
        std::string ch = piece.substr(start, p - start);
        const auto it = token_to_id_.find(ch);
        if (it == token_to_id_.end()) {
            // Unreachable for valid ByteLevel vocab
            continue;
        }
        ids.push_back(it->second);
        syms.push_back(std::move(ch));
    }

    // HF tokenizers merge_all semantics: pick lowest-rank adjacent pair (a, b),
    // then merge ALL non-overlapping occurrences of (a, b) left-to-right.
    while (ids.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        int32_t best_l = -1;
        int32_t best_r = -1;
        int32_t best_merged_id = -1;
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto mit = merge_ranks_.find({ids[i], ids[i + 1]});
            if (mit != merge_ranks_.end() && mit->second < best_rank) {
                const std::string merged = syms[i] + syms[i + 1];
                const auto vit = token_to_id_.find(merged);
                if (vit != token_to_id_.end()) {
                    best_rank = mit->second;
                    best_l = ids[i];
                    best_r = ids[i + 1];
                    best_merged_id = vit->second;
                }
            }
        }
        if (best_merged_id < 0) break;
        std::size_t w = 0;
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (r + 1 < ids.size() && ids[r] == best_l && ids[r + 1] == best_r) {
                syms[w] = syms[r] + syms[r + 1];
                ids[w] = best_merged_id;
                ++r;
            } else {
                if (w != r) {
                    syms[w] = std::move(syms[r]);
                    ids[w] = ids[r];
                }
            }
            ++w;
        }
        syms.resize(w);
        ids.resize(w);
    }
    for (int32_t id : ids) out.push_back(id);
}

void Tokenizer::encode_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    const auto pieces = pretokenize(seg);
    std::string mapped;
    for (std::string_view pc : pieces) {
        mapped.clear();
        mapped.reserve(pc.size() * 2);
        for (unsigned char b : pc) {
            mapped += byte_to_utf8_[b];
        }
        bpe_encode_piece(mapped, out);
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos && bos_id_ >= 0) out.push_back(bos_id_);

    // Split around added/special tokens (only flush pending text on an actual match
    // so non-special '<' stays intact inside normal punctuation tokens like "<<").
    std::size_t seg_start = 0;
    std::size_t scan = 0;
    while (scan < text.size()) {
        const std::size_t lt = text.find('<', scan);
        if (lt == std::string_view::npos) {
            encode_segment(text.substr(seg_start), out);
            return out;
        }
        bool matched = false;
        const std::string_view tail = text.substr(lt);
        for (const auto& [content, id] : added_tokens_) {
            if (content.size() <= tail.size() && tail.substr(0, content.size()) == content) {
                encode_segment(text.substr(seg_start, lt - seg_start), out);
                out.push_back(id);
                seg_start = lt + content.size();
                scan = seg_start;
                matched = true;
                break;
            }
        }
        if (!matched) {
            scan = lt + 1;
        }
    }
    if (seg_start < text.size()) encode_segment(text.substr(seg_start), out);
    return out;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) return {};
    if (is_special(id)) {
        return skip_special ? std::string{} : id_to_token_[id];
    }
    const std::string& tok = id_to_token_[id];
    std::string out;
    out.reserve(tok.size());
    std::size_t p = 0;
    while (p < tok.size()) {
        const uint32_t cp = decode_utf8(tok, p);
        const auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            append_utf8(cp, out);
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id, skip_special);
    return out;
}

static std::string escape_chat_text(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    std::size_t i = 0;
    while (i < value.size()) {
        if (value[i] == '<') {
            const std::string_view tail = value.substr(i);
            if (tail.starts_with("<|")) {
                out += "< |";
                i += 2;
                continue;
            }
            if (tail.starts_with("<image>")) {
                out += "< image>";
                i += 7;
                continue;
            }
            if (tail.starts_with("<video>")) {
                out += "< video>";
                i += 7;
                continue;
            }
        }
        out.push_back(value[i++]);
    }
    return out;
}

static void replace_all(std::string& s, std::string_view from, std::string_view to) {
    std::size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

std::string Tokenizer::format_chat(std::string_view user_prompt,
                                   std::string_view system_prompt,
                                   std::string_view reasoning_effort) const {
    std::vector<ChatMessage> msgs;
    if (!system_prompt.empty()) {
        msgs.push_back({"system", std::string(system_prompt)});
    }
    msgs.push_back({"user", std::string(user_prompt)});
    return format_chat_messages(msgs, reasoning_effort);
}

std::string Tokenizer::format_chat_messages(const std::vector<ChatMessage>& messages,
                                            std::string_view reasoning_effort) const {
    std::string esc_sys;
    std::size_t first_non_sys = 0;
    if (!messages.empty() &&
        (messages[0].role == "system" || messages[0].role == "developer")) {
        esc_sys = escape_chat_text(messages[0].content);
        first_non_sys = 1;
    }

    const bool direct_mode = reasoning_effort.empty() || reasoning_effort == "none";
    std::string out;

    if (direct_mode) {
        if (!esc_sys.empty()) {
            out += "<|start|>system<|message|>";
            out += esc_sys;
            out += "<|eot|>";
        }
    } else {
        int strength = 0;
        if (reasoning_effort == "low") strength = 8;
        else if (reasoning_effort == "medium") strength = 32;
        else if (reasoning_effort == "high") strength = 256;
        else if (reasoning_effort == "xhigh") strength = 512;
        else {
            throw std::invalid_argument(
                "Unsupported reasoning_effort: " + std::string(reasoning_effort) +
                " (expected none|low|medium|high|xhigh)");
        }

        if (!esc_sys.empty()) {
            replace_all(esc_sys, "Reasoning effort", "Reasoning strength");
            replace_all(esc_sys, "Reasoning Effort", "Reasoning Strength");
            replace_all(esc_sys, "reasoning effort", "reasoning strength");
            replace_all(esc_sys, "REASONING EFFORT", "REASONING STRENGTH");
        }

        std::string sys_lower = esc_sys;
        for (char& c : sys_lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        out += "<|start|>system<|message|>";
        out += "You are an open source large language model trained by Meta Superintelligence Labs\n\n";
        out += "Knowledge cutoff: 2026-02-28.";
        if (!esc_sys.empty()) {
            out += "\n\n";
            out += esc_sys;
        }
        if (sys_lower.find("reasoning strength:") == std::string::npos) {
            out += "\n\nReasoning strength: ";
            out += std::to_string(strength);
            out += ".";
        }
        out += "\n\nUse the appropriate recipient for each message:\n\n"
               "- \"self\": private reasoning and tool planning.\n"
               "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
               "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
               "# Valid recipients: \"self\", \"commentary\", \"user\".";
        out += "<|eot|>";
    }

    for (std::size_t i = first_non_sys; i < messages.size(); ++i) {
        const auto& m = messages[i];
        const std::string esc = escape_chat_text(m.content);
        if (m.role == "assistant") {
            out += "<|start|>assistant to=user<|message|>";
            out += esc;
            out += "<|eot|>";
        } else if (m.role == "system" || m.role == "developer") {
            out += "<|start|>";
            out += m.role;
            out += "<|message|>";
            out += esc;
            out += "<|eot|>";
        } else {
            out += "<|start|>user<|message|>";
            out += esc;
            out += "<|eot|>";
        }
    }

    if (direct_mode) {
        out += "<|start|>assistant to=user<|message|>";
    } else {
        out += "<|start|>assistant";
    }
    return out;
}

}  // namespace glimmer385
