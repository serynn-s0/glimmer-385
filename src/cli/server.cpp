#include "glimmer385/engine.hpp"
#include "glimmer385/g385_loader.hpp"
#include "glimmer385/hybrid_prefill_adapter.hpp"
#include "glimmer385/npu_hsa.hpp"
#include "glimmer385/tokenizer.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kMaxHeaderBytes = 64u * 1024u;
constexpr std::size_t kMaxBodyBytes = 4u * 1024u * 1024u;
constexpr std::size_t kMaxWorkers = 64u;
constexpr int kPollSliceMs = 200;
constexpr auto kReadDeadline = std::chrono::seconds(30);
constexpr auto kSendStallTimeout = std::chrono::seconds(30);
constexpr auto kFastRejectTimeout = std::chrono::milliseconds(250);
constexpr const char* kModelId = "muse-glimmer-1.5-30b-int4";

std::atomic<bool> g_shutdown{false};
static_assert(std::atomic<bool>::is_always_lock_free, "g_shutdown must be lock-free for async-signal safety");

void handle_signal(int /*sig*/) {
    g_shutdown.store(true, std::memory_order_relaxed);
}

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f = -1) noexcept : fd(f) {}
    ~FdGuard() { reset(); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    FdGuard(FdGuard&& other) noexcept : fd(other.fd) { other.fd = -1; }
    FdGuard& operator=(FdGuard&& other) noexcept {
        if (this != &other) {
            reset();
            fd = other.fd;
            other.fd = -1;
        }
        return *this;
    }
    int get() const noexcept { return fd; }
    int release() noexcept {
        const int f = fd;
        fd = -1;
        return f;
    }
    void reset(int next = -1) noexcept {
        if (fd >= 0) {
            ::close(fd);
        }
        fd = next;
    }
};

// -----------------------------------------------------------------------------
// Minimal zero-dependency JSON value / parser / escaper
// -----------------------------------------------------------------------------
struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null() const noexcept { return type == Type::Null; }
    bool is_bool() const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array() const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    const JsonValue* get(const std::string& key) const noexcept {
        if (type != Type::Object) return nullptr;
        const auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

void append_utf8_cp(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : s_(input) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON");
        }
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
        return s_[pos_];
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape in JSON");
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::runtime_error("Invalid hex digit in \\u escape");
        }
        return val;
    }

    std::string parse_string() {
        if (peek() != '"') throw std::runtime_error("Expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20u) throw std::runtime_error("Unescaped control character in JSON string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape sequence");
            const char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            const std::size_t saved_pos = pos_;
                            pos_ += 2;
                            const uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                pos_ = saved_pos;
                                cp = 0xFFFDu;
                            }
                        } else {
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    append_utf8_cp(cp, out);
                    break;
                }
                default:
                    throw std::runtime_error("Invalid escape sequence in JSON string");
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        const std::size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) throw std::runtime_error("Invalid JSON number");
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        } else {
            throw std::runtime_error("Invalid JSON number");
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("Invalid fraction in JSON number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("Invalid exponent in JSON number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string num_str(s_.substr(start, pos_ - start));
        JsonValue v;
        v.type = JsonValue::Type::Number;
        v.num = std::stod(num_str);
        if (!std::isfinite(v.num)) throw std::runtime_error("Non-finite JSON number");
        return v;
    }

    JsonValue parse_value(int depth) {
        if (depth > 64) throw std::runtime_error("JSON nesting depth exceeded");
        skip_ws();
        const char c = peek();
        if (c == '{') {
            ++pos_;
            JsonValue v;
            v.type = JsonValue::Type::Object;
            skip_ws();
            if (peek() == '}') { ++pos_; return v; }
            for (;;) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
                ++pos_;
                v.obj[std::move(k)] = parse_value(depth + 1);
                skip_ws();
                const char d = peek();
                if (d == '}') { ++pos_; break; }
                if (d != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
                ++pos_;
            }
            return v;
        }
        if (c == '[') {
            ++pos_;
            JsonValue v;
            v.type = JsonValue::Type::Array;
            skip_ws();
            if (peek() == ']') { ++pos_; return v; }
            for (;;) {
                v.arr.push_back(parse_value(depth + 1));
                skip_ws();
                const char d = peek();
                if (d == ']') { ++pos_; break; }
                if (d != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
                ++pos_;
            }
            return v;
        }
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.str = parse_string();
            return v;
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            JsonValue v; v.type = JsonValue::Type::Bool; v.b = true; return v;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            JsonValue v; v.type = JsonValue::Type::Bool; v.b = false; return v;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error("Unexpected token in JSON");
    }

    std::string_view s_;
    std::size_t pos_ = 0;
};

// Decodes one valid Unicode scalar value at s[pos]. Returns false (advancing
// pos over the maximal subpart of an ill-formed sequence) on invalid UTF-8:
// overlong encodings, surrogates U+D800..U+DFFF, > U+10FFFF, orphan
// continuations, or truncated sequences.
bool decode_utf8_strict(std::string_view s, std::size_t& pos, uint32_t& cp_out) {
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        cp_out = b0;
        ++pos;
        return true;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (pos + 1 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                cp_out = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                pos += 2;
                return true;
            }
        }
        ++pos;
        return false;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        auto b1_valid = [&](unsigned char b1) {
            if (b0 == 0xE0u) return b1 >= 0xA0u && b1 <= 0xBFu;  // reject overlong
            if (b0 == 0xEDu) return b1 >= 0x80u && b1 <= 0x9Fu;  // reject surrogates
            return (b1 & 0xC0u) == 0x80u;
        };
        if (pos + 1 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
            if (b1_valid(b1)) {
                if (pos + 2 < s.size()) {
                    const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
                    if ((b2 & 0xC0u) == 0x80u) {
                        cp_out = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                        pos += 3;
                        return true;
                    }
                }
                pos += 2;
                return false;
            }
        }
        ++pos;
        return false;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        auto b1_valid = [&](unsigned char b1) {
            if (b0 == 0xF0u) return b1 >= 0x90u && b1 <= 0xBFu;  // reject overlong
            if (b0 == 0xF4u) return b1 >= 0x80u && b1 <= 0x8Fu;  // reject > U+10FFFF
            return (b1 & 0xC0u) == 0x80u;
        };
        if (pos + 1 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
            if (b1_valid(b1)) {
                if (pos + 2 < s.size()) {
                    const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
                    if ((b2 & 0xC0u) == 0x80u) {
                        if (pos + 3 < s.size()) {
                            const unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
                            if ((b3 & 0xC0u) == 0x80u) {
                                cp_out = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                                         ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                                pos += 4;
                                return true;
                            }
                        }
                        pos += 3;
                        return false;
                    }
                }
                pos += 2;
                return false;
            }
        }
        ++pos;
        return false;
    }
    // 0x80..0xC1 (orphan continuation / overlong 2-byte) and 0xF5..0xFF (> U+10FFFF)
    ++pos;
    return false;
}

std::string sanitize_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t start = pos;
        uint32_t cp = 0;
        if (decode_utf8_strict(s, pos, cp)) {
            out.append(s.data() + start, pos - start);
        } else {
            out += "\xEF\xBF\xBD";
        }
    }
    return out;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t start = pos;
        uint32_t cp = 0;
        if (!decode_utf8_strict(s, pos, cp)) {
            out += "\xEF\xBF\xBD";
            continue;
        }
        if (cp < 0x80u) {
            const unsigned char c = static_cast<unsigned char>(cp);
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        } else {
            out.append(s.data() + start, pos - start);
        }
    }
    out.push_back('"');
    return out;
}

std::string format_double(double v, int prec = 2) {
    if (!std::isfinite(v)) return "0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

// Holds trailing incomplete multi-byte UTF-8 sequences across token pieces so
// every SSE JSON chunk is strictly valid UTF-8.
class Utf8StreamBuffer {
public:
    std::string push(std::string_view bytes) {
        buf_.append(bytes.data(), bytes.size());
        const std::size_t safe = find_complete_prefix(buf_);
        std::string ready = buf_.substr(0, safe);
        buf_.erase(0, safe);
        return ready;
    }

    std::string flush() {
        std::string ready = sanitize_utf8(buf_);
        buf_.clear();
        return ready;
    }

private:
    static std::size_t find_complete_prefix(const std::string& s) {
        const std::size_t n = s.size();
        if (n == 0) return 0;
        // Scan backwards up to 3 bytes for a lead byte of an incomplete sequence.
        const std::size_t back_limit = std::min<std::size_t>(n, 3);
        for (std::size_t k = 1; k <= back_limit; ++k) {
            const unsigned char b = static_cast<unsigned char>(s[n - k]);
            if (b < 0x80u) return n;  // ASCII terminates any prior sequence
            if ((b & 0xC0u) == 0x80u) continue;  // continuation byte
            // Lead byte at index n - k; check expected sequence length.
            std::size_t expected = 0;
            if ((b & 0xE0u) == 0xC0u) expected = 2;
            else if ((b & 0xF0u) == 0xE0u) expected = 3;
            else if ((b & 0xF8u) == 0xF0u) expected = 4;
            else return n;  // invalid lead byte: emit immediately
            return (k < expected) ? (n - k) : n;
        }
        return n;
    }

    std::string buf_;
};

// -----------------------------------------------------------------------------
// HTTP/1.1 framing helpers
// -----------------------------------------------------------------------------
struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::map<std::string, std::string> headers;  // lower-cased keys
    std::string body;
};

std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string trim_copy(std::string_view s) {
    std::size_t a = 0;
    std::size_t b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

// Returns: 1 = ready, 0 = deadline timeout, -1 = poll error, -2 = shutdown requested
int wait_fd_ready(int fd, short events, std::chrono::steady_clock::time_point deadline) {
    while (!g_shutdown.load(std::memory_order_relaxed)) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return 0;
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, kPollSliceMs));
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = events;
        const int prc = ::poll(&pfd, 1, slice_ms);
        if (prc < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (prc == 0) continue;
        return 1;
    }
    return -2;
}

bool send_all(int fd, std::string_view data,
              std::chrono::milliseconds stall_timeout = kSendStallTimeout) {
    std::size_t off = 0;
    auto deadline = std::chrono::steady_clock::now() + stall_timeout;
    while (off < data.size()) {
        const int wrc = wait_fd_ready(fd, POLLOUT, deadline);
        if (wrc <= 0) return false;
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off,
                                 MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<std::size_t>(n);
        deadline = std::chrono::steady_clock::now() + stall_timeout;
    }
    return true;
}

void send_http_response(int fd, int status, const char* reason,
                        const char* content_type, std::string_view body,
                        std::chrono::milliseconds stall_timeout = kSendStallTimeout) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << ' ' << reason << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Connection: close\r\n";
    if (content_type && *content_type) {
        oss << "Content-Type: " << content_type << "\r\n";
    }
    oss << "Content-Length: " << body.size() << "\r\n\r\n";
    const std::string hdr = oss.str();
    if (!send_all(fd, hdr, stall_timeout)) return;
    if (!body.empty()) (void)send_all(fd, body, stall_timeout);
}

void send_json_error(int fd, int status, const char* reason, std::string_view message,
                     const char* err_type = "invalid_request_error",
                     std::chrono::milliseconds stall_timeout = kSendStallTimeout) {
    const std::string body = std::string("{\"error\":{\"message\":") + json_escape(message) +
                             ",\"type\":" + json_escape(err_type) + "}}";
    send_http_response(fd, status, reason, "application/json", body, stall_timeout);
}

bool start_sse_response(int fd) {
    static constexpr const char* kHdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, kHdr);
}

// Returns: 1 = OK, 0 = EOF/shutdown/error, 400 = bad request, 408 = timeout,
//          413 = header/body too large, 501 = unsupported Transfer-Encoding
int read_http_request(int fd, HttpRequest& req, std::string& err_msg) {
    const auto deadline = std::chrono::steady_clock::now() + kReadDeadline;
    std::string buf;
    buf.reserve(4096);
    std::size_t hdr_end = std::string::npos;
    char tmp[4096];

    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() >= kMaxHeaderBytes) {
            err_msg = "HTTP headers exceed 64 KiB limit";
            return 413;
        }
        const int wrc = wait_fd_ready(fd, POLLIN, deadline);
        if (wrc == 0) {
            err_msg = "Timed out reading HTTP request headers";
            return 408;
        }
        if (wrc < 0) {
            err_msg = "Failed reading request headers";
            return 0;
        }
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            err_msg = "Failed reading request headers";
            return 0;
        }
        if (n == 0) {
            return 0;
        }
        buf.append(tmp, static_cast<std::size_t>(n));
    }

    if (hdr_end + 4 > kMaxHeaderBytes) {
        err_msg = "HTTP headers exceed 64 KiB limit";
        return 413;
    }

    const std::string_view hdr_block(buf.data(), hdr_end);
    const std::size_t first_eol = hdr_block.find("\r\n");
    const std::string_view req_line = (first_eol == std::string_view::npos)
        ? hdr_block
        : hdr_block.substr(0, first_eol);

    const std::size_t sp1 = req_line.find(' ');
    const std::size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        err_msg = "Malformed HTTP request line";
        return 400;
    }
    req.method = std::string(req_line.substr(0, sp1));
    req.target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    const std::size_t qpos = req.target.find('?');
    req.path = (qpos == std::string::npos) ? req.target : req.target.substr(0, qpos);

    bool has_content_length = false;
    std::string content_length_val;
    bool has_transfer_encoding = false;

    if (first_eol != std::string_view::npos) {
        std::size_t line_start = first_eol + 2;
        while (line_start < hdr_block.size()) {
            std::size_t line_end = hdr_block.find("\r\n", line_start);
            if (line_end == std::string_view::npos) line_end = hdr_block.size();
            const std::string_view line = hdr_block.substr(line_start, line_end - line_start);
            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos) {
                err_msg = "Malformed HTTP header line";
                return 400;
            }
            const std::string_view raw_name = line.substr(0, colon);
            if (raw_name.empty()) {
                err_msg = "malformed header name";
                return 400;
            }
            for (char c : raw_name) {
                if (static_cast<unsigned char>(c) <= 0x20u) {
                    err_msg = "malformed header name";
                    return 400;
                }
            }
            const std::string key = to_lower_copy(raw_name);
            const std::string val = trim_copy(line.substr(colon + 1));
            if (key == "content-length") {
                if (has_content_length) {
                    err_msg = "Duplicate Content-Length header";
                    return 400;
                }
                has_content_length = true;
                content_length_val = val;
            } else if (key == "transfer-encoding") {
                has_transfer_encoding = true;
            }
            req.headers[key] = val;
            line_start = line_end + 2;
        }
    }

    if (has_transfer_encoding && has_content_length) {
        err_msg = "Conflicting Transfer-Encoding and Content-Length headers";
        return 400;
    }
    if (has_transfer_encoding) {
        err_msg = "Transfer-Encoding is not supported; send Content-Length";
        return 501;
    }

    std::size_t content_len = 0;
    if (has_content_length) {
        if (content_length_val.empty()) {
            err_msg = "Invalid Content-Length header";
            return 400;
        }
        std::size_t parsed = 0;
        bool overflow = false;
        for (char c : content_length_val) {
            if (c < '0' || c > '9') {
                err_msg = "Invalid Content-Length header";
                return 400;
            }
            const std::size_t d = static_cast<std::size_t>(c - '0');
            if (parsed > (kMaxBodyBytes - d) / 10u) {
                overflow = true;
                continue;
            }
            parsed = parsed * 10u + d;
        }
        if (overflow) {
            err_msg = "Request body exceeds 4 MiB limit";
            return 413;
        }
        content_len = parsed;
    }

    req.body = buf.substr(hdr_end + 4);
    if (req.body.size() > content_len) {
        req.body.resize(content_len);
    }
    while (req.body.size() < content_len) {
        const int wrc = wait_fd_ready(fd, POLLIN, deadline);
        if (wrc == 0) {
            err_msg = "Timed out reading HTTP request body";
            return 408;
        }
        if (wrc < 0) {
            err_msg = "Connection closed while reading request body";
            return 0;
        }
        const std::size_t need = std::min<std::size_t>(sizeof(tmp), content_len - req.body.size());
        const ssize_t n = ::recv(fd, tmp, need, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            err_msg = "Connection closed while reading request body";
            return 400;
        }
        if (n == 0) {
            err_msg = "Truncated HTTP request body";
            return 400;
        }
        req.body.append(tmp, static_cast<std::size_t>(n));
    }
    return 1;
}

// -----------------------------------------------------------------------------
// Server state & OpenAI response builders
// -----------------------------------------------------------------------------
struct ServerContext {
    const glimmer385::Tokenizer& tok;
    glimmer385::GlimmerEngine& engine;
    glimmer385::HybridPrefillAdapter* hybrid = nullptr;
    bool npu_prefill = false;
    std::string default_reasoning_effort = "xhigh";
    glimmer385::SamplingParams default_sampling;
    std::mutex engine_mu{};
    std::atomic<uint64_t> req_seq{1};

    ServerContext(const glimmer385::Tokenizer& t,
                  glimmer385::GlimmerEngine& e,
                  glimmer385::HybridPrefillAdapter* h,
                  bool npu,
                  std::string def_re,
                  glimmer385::SamplingParams def_sp)
        : tok(t), engine(e), hybrid(h), npu_prefill(npu),
          default_reasoning_effort(std::move(def_re)),
          default_sampling(def_sp) {}
};

std::string normalize_reasoning_effort(std::string re) {
    if (re == "off") return "none";
    if (re == "minimal") return "low";
    if (re == "max") return "xhigh";
    return re;
}

std::string build_timings_json(const glimmer385::GenerationStats& st) {
    std::ostringstream oss;
    oss << "{\"prompt_ms\":" << format_double(st.prefill_ms, 2)
        << ",\"decode_ms\":" << format_double(st.decode_ms, 2)
        << ",\"prompt_tok_per_s\":" << format_double(st.prefill_tok_per_s(), 2)
        << ",\"decode_tok_per_s\":" << format_double(st.decode_tok_per_s(), 2)
        << ",\"avg_tokens_per_cycle\":" << format_double(st.avg_tokens_per_cycle(), 2)
        << ",\"draft_cycles\":" << st.draft_cycles
        << ",\"total_accepted\":" << st.total_accepted
        << ",\"total_drafted\":" << st.total_drafted
        << '}';
    return oss.str();
}

std::string build_usage_json(int prompt_tokens, int completion_tokens) {
    std::ostringstream oss;
    oss << "{\"prompt_tokens\":" << prompt_tokens
        << ",\"completion_tokens\":" << completion_tokens
        << ",\"total_tokens\":" << (prompt_tokens + completion_tokens)
        << '}';
    return oss.str();
}

std::string extract_message_content(const JsonValue& content_val) {
    if (content_val.is_string()) return content_val.str;
    if (content_val.is_array()) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.is_object()) {
                const auto* txt = part.get("text");
                if (txt && txt->is_string()) out += txt->str;
            }
        }
        return out;
    }
    return {};
}

struct ParsedGenParams {
    int max_tokens = 4096;
    glimmer385::SamplingParams sampling;
    bool stream = false;
    std::string reasoning_effort;
};

ParsedGenParams parse_gen_params(const JsonValue& root,
                                 const std::string& default_reasoning_effort,
                                 const glimmer385::SamplingParams& default_sampling) {
    constexpr double kMaxTokensLimit = 1000000.0;
    constexpr double kMaxTopKLimit = 1000000.0;
    constexpr double kMaxSeedLimit = 9007199254740992.0;  // 2^53 exact IEEE-754 integer
    constexpr double kMaxTemperature = 100.0;
    static_assert(kMaxTokensLimit <= static_cast<double>(std::numeric_limits<int>::max()),
                  "kMaxTokensLimit exceeds INT_MAX");
    static_assert(kMaxTopKLimit <= static_cast<double>(std::numeric_limits<int>::max()),
                  "kMaxTopKLimit exceeds INT_MAX");

    ParsedGenParams p;
    p.sampling = default_sampling;
    p.reasoning_effort = default_reasoning_effort;
    const JsonValue* max_tok_v = root.get("max_completion_tokens");
    if (!max_tok_v || !max_tok_v->is_number()) {
        max_tok_v = root.get("max_tokens");
    }
    if (max_tok_v && max_tok_v->is_number()) {
        const double x = max_tok_v->num;
        if (!std::isfinite(x) || x < 1.0 || x > kMaxTokensLimit || std::floor(x) != x) {
            throw std::invalid_argument("max_tokens must be an integer in [1, 1000000]");
        }
        p.max_tokens = static_cast<int>(x);
    }

    if (const auto* v = root.get("temperature"); v && v->is_number()) {
        const double x = v->num;
        if (!std::isfinite(x) || x < 0.0 || x > kMaxTemperature) {
            throw std::invalid_argument("temperature must be a finite number in [0, 100]");
        }
        p.sampling.temperature = static_cast<float>(x);
    }
    if (const auto* v = root.get("top_p"); v && v->is_number()) {
        const double x = v->num;
        if (!std::isfinite(x) || x < 0.0 || x > 1.0) {
            throw std::invalid_argument("top_p must be a finite number in [0, 1]");
        }
        p.sampling.top_p = static_cast<float>(x);
    }
    if (const auto* v = root.get("top_k"); v && v->is_number()) {
        const double x = v->num;
        if (!std::isfinite(x) || x < 0.0 || x > kMaxTopKLimit || std::floor(x) != x) {
            throw std::invalid_argument("top_k must be an integer in [0, 1000000]");
        }
        p.sampling.top_k = static_cast<int>(x);
    }
    if (const auto* v = root.get("seed"); v && v->is_number()) {
        const double x = v->num;
        if (!std::isfinite(x) || x < 0.0 || x > kMaxSeedLimit || std::floor(x) != x) {
            throw std::invalid_argument("seed must be an integer in [0, 9007199254740992]");
        }
        p.sampling.seed = static_cast<uint64_t>(x);
    }
    if (const auto* v = root.get("stream"); v && v->is_bool()) {
        p.stream = v->b;
    }
    if (const auto* v = root.get("reasoning_effort"); v && v->is_string()) {
        p.reasoning_effort = normalize_reasoning_effort(v->str);
    }
    return p;
}

std::vector<int32_t> default_stop_tokens(const glimmer385::Tokenizer& tok) {
    std::vector<int32_t> stops = {tok.eos_id()};
    if (tok.eot_id() >= 0 && tok.eot_id() != tok.eos_id()) stops.push_back(tok.eot_id());
    return stops;
}

// Splits Muse Glimmer recipient-routed turns (` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`)
// into OpenAI `reasoning_content` (self) vs `content` (user/commentary) for both streaming and non-streaming responses.
class MuseReasoningSplitter {
public:
    explicit MuseReasoningSplitter(bool enabled) : state_(enabled ? State::HEADER : State::PASSTHROUGH) {}

    template <typename EmitFn>
    bool push(std::string_view piece, EmitFn&& emit) {
        if (piece.empty()) return true;
        if (state_ == State::PASSTHROUGH) {
            return emit(false, piece);
        }
        if (piece == "<|eom|>" || piece == "<|start|>") {
            header_.clear();
            state_ = State::HEADER;
            return true;
        }
        if (state_ == State::HEADER) {
            if (piece == "<|message|>") {
                const bool is_self = (header_.find("to=self") != std::string::npos);
                header_.clear();
                state_ = is_self ? State::REASONING : State::CONTENT;
                return true;
            }
            header_.append(piece);
            const std::size_t msg_pos = header_.find("<|message|>");
            if (msg_pos != std::string::npos) {
                const bool is_self = (header_.substr(0, msg_pos).find("to=self") != std::string::npos);
                std::string rest = header_.substr(msg_pos + 11);
                header_.clear();
                state_ = is_self ? State::REASONING : State::CONTENT;
                if (!rest.empty()) return emit(is_self, rest);
                return true;
            }
            if (header_.size() > 64) {
                std::string fallback = std::move(header_);
                header_.clear();
                state_ = State::CONTENT;
                return emit(false, fallback);
            }
            return true;
        }
        // In REASONING or CONTENT: check for inline <|eom|> / <|start|> just in case
        if (piece.find("<|eom|>") != std::string_view::npos ||
            piece.find("<|start|>") != std::string_view::npos) {
            header_.clear();
            state_ = State::HEADER;
            return true;
        }
        return emit(state_ == State::REASONING, piece);
    }

    template <typename EmitFn>
    bool flush(EmitFn&& emit) {
        if (state_ == State::HEADER && !header_.empty()) {
            std::string rem = std::move(header_);
            header_.clear();
            return emit(false, rem);
        }
        return true;
    }

private:
    enum class State { PASSTHROUGH, HEADER, REASONING, CONTENT };
    State state_;
    std::string header_;
};

void handle_chat_completions(int fd, ServerContext& srv, const HttpRequest& req) {
    JsonValue root;
    try {
        root = JsonParser(req.body).parse();
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what());
        return;
    }
    if (!root.is_object()) {
        send_json_error(fd, 400, "Bad Request", "Request body must be a JSON object");
        return;
    }

    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
        send_json_error(fd, 400, "Bad Request", "'messages' must be a non-empty array");
        return;
    }

    std::vector<glimmer385::Tokenizer::ChatMessage> messages;
    messages.reserve(msgs_val->arr.size());
    for (const auto& m : msgs_val->arr) {
        if (!m.is_object()) {
            send_json_error(fd, 400, "Bad Request", "Each message must be an object");
            return;
        }
        const auto* role_v = m.get("role");
        const auto* content_v = m.get("content");
        if (!role_v || !role_v->is_string()) {
            send_json_error(fd, 400, "Bad Request", "Each message requires 'role'");
            return;
        }
        messages.push_back({role_v->str, content_v ? extract_message_content(*content_v) : std::string{}});
    }

    ParsedGenParams gp;
    std::string formatted;
    try {
        gp = parse_gen_params(root, srv.default_reasoning_effort, srv.default_sampling);
        formatted = srv.tok.format_chat_messages(messages, gp.reasoning_effort);
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", e.what());
        return;
    }

    const auto prompt_ids = srv.tok.encode(formatted, /*add_bos=*/true);
    const int max_ctx = srv.engine.config().max_ctx;
    if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
        send_json_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
        return;
    }
    const int eff_max_tokens = std::min(gp.max_tokens, max_ctx - static_cast<int>(prompt_ids.size()));
    const auto stops = default_stop_tokens(srv.tok);

    const uint64_t id_num = srv.req_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string resp_id = "chatcmpl-" + std::to_string(id_num);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));

    const bool split_reasoning = !gp.reasoning_effort.empty() && gp.reasoning_effort != "none";

    if (!gp.stream) {
        std::string text;
        std::string reasoning_text;
        MuseReasoningSplitter splitter(split_reasoning);
        glimmer385::GenerationStats stats;
        std::vector<int32_t> out_ids;
        try {
            std::lock_guard<std::mutex> lk(srv.engine_mu);
            if (g_shutdown.load(std::memory_order_relaxed)) return;
            out_ids = srv.engine.generate(
                prompt_ids, eff_max_tokens, gp.sampling, stops, &stats,
                [&](int32_t id) {
                    if (g_shutdown.load(std::memory_order_relaxed)) return false;
                    if (!srv.tok.is_eos(id)) {
                        splitter.push(srv.tok.decode_token(id, false),
                                      [&](bool is_r, std::string_view s) {
                                          (is_r ? reasoning_text : text).append(s);
                                          return true;
                                      });
                    }
                    return true;
                });
        } catch (const std::exception& e) {
            send_json_error(fd, 500, "Internal Server Error", e.what(), "server_error");
            return;
        }
        if (g_shutdown.load(std::memory_order_relaxed)) return;
        splitter.flush([&](bool is_r, std::string_view s) {
            (is_r ? reasoning_text : text).append(s);
            return true;
        });

        const bool hit_stop = !out_ids.empty() && srv.tok.is_eos(out_ids.back());
        const char* finish_reason = hit_stop ? "stop" : "length";
        const int comp_tokens = static_cast<int>(out_ids.size());

        std::ostringstream oss;
        oss << "{\"id\":" << json_escape(resp_id)
            << ",\"object\":\"chat.completion\""
            << ",\"created\":" << created
            << ",\"model\":" << json_escape(kModelId)
            << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
            << json_escape(text);
        if (!reasoning_text.empty()) {
            oss << ",\"reasoning_content\":" << json_escape(reasoning_text);
        }
        oss << "},\"finish_reason\":" << json_escape(finish_reason) << "}]"
            << ",\"usage\":" << build_usage_json(stats.prompt_tokens, comp_tokens)
            << ",\"timings\":" << build_timings_json(stats)
            << '}';
        send_http_response(fd, 200, "OK", "application/json", oss.str());
        return;
    }

    // Streaming SSE response
    std::lock_guard<std::mutex> lk(srv.engine_mu);
    if (!start_sse_response(fd)) return;

    auto send_chunk = [&](const std::string& delta_json, const char* finish_reason,
                          const glimmer385::GenerationStats* st, int comp_tokens) -> bool {
        std::ostringstream oss;
        oss << "data: {\"id\":" << json_escape(resp_id)
            << ",\"object\":\"chat.completion.chunk\""
            << ",\"created\":" << created
            << ",\"model\":" << json_escape(kModelId)
            << ",\"choices\":[{\"index\":0,\"delta\":" << delta_json
            << ",\"finish_reason\":" << (finish_reason ? json_escape(finish_reason) : "null")
            << "}]";
        if (st) {
            oss << ",\"usage\":" << build_usage_json(st->prompt_tokens, comp_tokens)
                << ",\"timings\":" << build_timings_json(*st);
        }
        oss << "}\n\n";
        return send_all(fd, oss.str());
    };

    if (!send_chunk("{\"role\":\"assistant\",\"content\":\"\"}", nullptr, nullptr, 0)) return;

    Utf8StreamBuffer utf8_content;
    Utf8StreamBuffer utf8_reasoning;
    MuseReasoningSplitter splitter(split_reasoning);
    glimmer385::GenerationStats stats;
    std::vector<int32_t> out_ids;
    bool client_alive = true;

    auto emit_piece = [&](bool is_reasoning, std::string_view piece) -> bool {
        Utf8StreamBuffer& buf = is_reasoning ? utf8_reasoning : utf8_content;
        const std::string ready = buf.push(piece);
        if (!ready.empty()) {
            const char* field = is_reasoning ? "{\"reasoning_content\":" : "{\"content\":";
            const std::string delta = std::string(field) + json_escape(ready) + "}";
            if (!send_chunk(delta, nullptr, nullptr, 0)) {
                client_alive = false;
                return false;
            }
        }
        return true;
    };

    try {
        out_ids = srv.engine.generate(
            prompt_ids, eff_max_tokens, gp.sampling, stops, &stats,
            [&](int32_t id) {
                if (g_shutdown.load(std::memory_order_relaxed)) return false;
                if (srv.tok.is_eos(id)) return true;
                return splitter.push(srv.tok.decode_token(id, false), emit_piece);
            });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-server] Stream generation error: %s\n", e.what());
        client_alive = false;
    }

    if (client_alive) {
        client_alive = splitter.flush(emit_piece);
    }
    if (client_alive) {
        const std::string r_tail = utf8_reasoning.flush();
        if (!r_tail.empty()) {
            const std::string delta = std::string("{\"reasoning_content\":") + json_escape(r_tail) + "}";
            client_alive = send_chunk(delta, nullptr, nullptr, 0);
        }
    }
    if (client_alive) {
        const std::string tail = utf8_content.flush();
        if (!tail.empty()) {
            const std::string delta = std::string("{\"content\":") + json_escape(tail) + "}";
            client_alive = send_chunk(delta, nullptr, nullptr, 0);
        }
    }
    if (client_alive) {
        const bool hit_stop = !out_ids.empty() && srv.tok.is_eos(out_ids.back());
        const char* finish_reason = hit_stop ? "stop" : "length";
        if (send_chunk("{}", finish_reason, &stats, static_cast<int>(out_ids.size()))) {
            (void)send_all(fd, "data: [DONE]\n\n");
        }
    }
}

void handle_completions(int fd, ServerContext& srv, const HttpRequest& req) {
    JsonValue root;
    try {
        root = JsonParser(req.body).parse();
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what());
        return;
    }
    if (!root.is_object()) {
        send_json_error(fd, 400, "Bad Request", "Request body must be a JSON object");
        return;
    }

    const auto* prompt_v = root.get("prompt");
    if (!prompt_v || !prompt_v->is_string()) {
        send_json_error(fd, 400, "Bad Request", "'prompt' must be a string");
        return;
    }

    ParsedGenParams gp;
    try {
        gp = parse_gen_params(root, srv.default_reasoning_effort, srv.default_sampling);
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", e.what());
        return;
    }

    const auto prompt_ids = srv.tok.encode(prompt_v->str, /*add_bos=*/true);
    const int max_ctx = srv.engine.config().max_ctx;
    if (prompt_ids.empty() || static_cast<int>(prompt_ids.size()) >= max_ctx) {
        send_json_error(fd, 400, "Bad Request", "Prompt is empty or exceeds max_ctx");
        return;
    }
    const int eff_max_tokens = std::min(gp.max_tokens, max_ctx - static_cast<int>(prompt_ids.size()));
    const auto stops = default_stop_tokens(srv.tok);

    const uint64_t id_num = srv.req_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string resp_id = "cmpl-" + std::to_string(id_num);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));

    if (!gp.stream) {
        std::string text;
        glimmer385::GenerationStats stats;
        std::vector<int32_t> out_ids;
        try {
            std::lock_guard<std::mutex> lk(srv.engine_mu);
            if (g_shutdown.load(std::memory_order_relaxed)) return;
            out_ids = srv.engine.generate(
                prompt_ids, eff_max_tokens, gp.sampling, stops, &stats,
                [&](int32_t id) {
                    if (g_shutdown.load(std::memory_order_relaxed)) return false;
                    if (!srv.tok.is_eos(id)) {
                        text += srv.tok.decode_token(id, false);
                    }
                    return true;
                });
        } catch (const std::exception& e) {
            send_json_error(fd, 500, "Internal Server Error", e.what(), "server_error");
            return;
        }
        if (g_shutdown.load(std::memory_order_relaxed)) return;

        const bool hit_stop = !out_ids.empty() && srv.tok.is_eos(out_ids.back());
        const char* finish_reason = hit_stop ? "stop" : "length";
        const int comp_tokens = static_cast<int>(out_ids.size());

        std::ostringstream oss;
        oss << "{\"id\":" << json_escape(resp_id)
            << ",\"object\":\"text_completion\""
            << ",\"created\":" << created
            << ",\"model\":" << json_escape(kModelId)
            << ",\"choices\":[{\"index\":0,\"text\":" << json_escape(text)
            << ",\"finish_reason\":" << json_escape(finish_reason) << "}]"
            << ",\"usage\":" << build_usage_json(stats.prompt_tokens, comp_tokens)
            << ",\"timings\":" << build_timings_json(stats)
            << '}';
        send_http_response(fd, 200, "OK", "application/json", oss.str());
        return;
    }

    std::lock_guard<std::mutex> lk(srv.engine_mu);
    if (!start_sse_response(fd)) return;

    auto send_chunk = [&](std::string_view text, const char* finish_reason,
                          const glimmer385::GenerationStats* st, int comp_tokens) -> bool {
        std::ostringstream oss;
        oss << "data: {\"id\":" << json_escape(resp_id)
            << ",\"object\":\"text_completion\""
            << ",\"created\":" << created
            << ",\"model\":" << json_escape(kModelId)
            << ",\"choices\":[{\"index\":0,\"text\":" << json_escape(text)
            << ",\"finish_reason\":" << (finish_reason ? json_escape(finish_reason) : "null")
            << "}]";
        if (st) {
            oss << ",\"usage\":" << build_usage_json(st->prompt_tokens, comp_tokens)
                << ",\"timings\":" << build_timings_json(*st);
        }
        oss << "}\n\n";
        return send_all(fd, oss.str());
    };

    Utf8StreamBuffer utf8_buf;
    glimmer385::GenerationStats stats;
    std::vector<int32_t> out_ids;
    bool client_alive = true;

    try {
        out_ids = srv.engine.generate(
            prompt_ids, eff_max_tokens, gp.sampling, stops, &stats,
            [&](int32_t id) {
                if (g_shutdown.load(std::memory_order_relaxed)) return false;
                if (srv.tok.is_eos(id)) return true;
                const std::string ready = utf8_buf.push(srv.tok.decode_token(id, false));
                if (!ready.empty() && !send_chunk(ready, nullptr, nullptr, 0)) {
                    client_alive = false;
                    return false;
                }
                return true;
            });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-server] Completion stream error: %s\n", e.what());
        client_alive = false;
    }

    if (client_alive) {
        const std::string tail = utf8_buf.flush();
        if (!tail.empty()) client_alive = send_chunk(tail, nullptr, nullptr, 0);
    }
    if (client_alive) {
        const bool hit_stop = !out_ids.empty() && srv.tok.is_eos(out_ids.back());
        const char* finish_reason = hit_stop ? "stop" : "length";
        if (send_chunk("", finish_reason, &stats, static_cast<int>(out_ids.size()))) {
            (void)send_all(fd, "data: [DONE]\n\n");
        }
    }
}

void handle_connection(int raw_fd, ServerContext& srv) {
    FdGuard fd_guard(raw_fd);
    const int fd = fd_guard.get();
    try {
        struct timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        HttpRequest req;
        std::string err_msg;
        const int rc = read_http_request(fd, req, err_msg);
        if (rc == 0) return;
        if (rc == 408) {
            send_json_error(fd, 408, "Request Timeout", err_msg);
            return;
        }
        if (rc == 413) {
            send_json_error(fd, 413, "Payload Too Large", err_msg);
            return;
        }
        if (rc == 400) {
            send_json_error(fd, 400, "Bad Request", err_msg);
            return;
        }
        if (rc == 501) {
            send_json_error(fd, 501, "Not Implemented", err_msg);
            return;
        }

        if (req.method == "OPTIONS") {
            send_http_response(fd, 204, "No Content", nullptr, "");
            return;
        }

        if (req.path == "/health") {
            if (req.method != "GET") {
                send_json_error(fd, 405, "Method Not Allowed", "Use GET for /health");
            } else {
                const std::string body =
                    std::string("{\"status\":\"ok\",\"model\":") + json_escape(kModelId) +
                    ",\"dflash2\":" + (srv.engine.has_dflash2() ? "true" : "false") +
                    ",\"npu_prefill\":" + (srv.npu_prefill ? "true" : "false") + "}";
                send_http_response(fd, 200, "OK", "application/json", body);
            }
        } else if (req.path == "/v1/models") {
            if (req.method != "GET") {
                send_json_error(fd, 405, "Method Not Allowed", "Use GET for /v1/models");
            } else {
                const int64_t created = static_cast<int64_t>(std::time(nullptr));
                std::ostringstream oss;
                oss << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape(kModelId)
                    << ",\"object\":\"model\",\"created\":" << created
                    << ",\"owned_by\":\"glimmer-385\"}]}";
                send_http_response(fd, 200, "OK", "application/json", oss.str());
            }
        } else if (req.path == "/v1/chat/completions") {
            if (req.method != "POST") {
                send_json_error(fd, 405, "Method Not Allowed", "Use POST for /v1/chat/completions");
            } else {
                handle_chat_completions(fd, srv, req);
            }
        } else if (req.path == "/v1/completions") {
            if (req.method != "POST") {
                send_json_error(fd, 405, "Method Not Allowed", "Use POST for /v1/completions");
            } else {
                handle_completions(fd, srv, req);
            }
        } else {
            send_json_error(fd, 404, "Not Found", "Unknown endpoint: " + req.path);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-server] Unhandled connection error: %s\n", e.what());
        send_json_error(fd, 500, "Internal Server Error", e.what(), "server_error");
    } catch (...) {
        std::fprintf(stderr, "[glimmer-server] Unhandled unknown connection error\n");
        send_json_error(fd, 500, "Internal Server Error", "internal server error", "server_error");
    }
}

int create_listen_socket(const std::string& host, int port) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    const std::string port_str = std::to_string(port);
    struct addrinfo* res = nullptr;
    const int grc = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (grc != 0) {
        throw std::runtime_error(std::string("getaddrinfo failed: ") + gai_strerror(grc));
    }

    int listen_fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        const int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int opt = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 32) == 0) {
            listen_fd = fd;
            break;
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    if (listen_fd < 0) {
        throw std::runtime_error("Failed to bind/listen on " + host + ":" + port_str +
                                 " (" + std::strerror(errno) + ")");
    }
    return listen_fd;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model <path>         Target .g385 model path (required)\n"
        "  --draft <path>         DFlash-2 .g385 drafter path (optional)\n"
        "  --tokenizer <path>     tokenizer.json path (required)\n"
        "  --host <addr>          Bind address (default: 127.0.0.1)\n"
        "  --port <port>          TCP port (default: 8080)\n"
        "  --max-ctx <n>          KV cache capacity (default: 131072)\n"
        "  --prefill-chunk <n>    Prefill chunk size 1..2048 (default: 1024 w/ NPU, 512 GPU-only)\n"
        "  --kv-format fq4|q8     Global NoPE KV format (default: fq4)\n"
        "  --reasoning-effort <e> Default reasoning effort when request omits it (default: xhigh)\n"
        "  --temp <f>             Default sampling temperature (default: 1.0)\n"
        "  --top-p <f>            Default nucleus top-p (default: 0.95)\n"
        "  --top-k <n>            Default top-k cutoff (default: 64)\n"
        "  --no-dflash            Disable DFlash-2 speculative decoding\n"
        "  --no-graph             Disable hipGraph capture for verify/draft decode\n"
        "  --npu-prefill          Enable zero-copy Hybrid GPU+NPU prefill (default: on)\n"
        "  --no-npu-prefill       Disable Hybrid GPU+NPU prefill (GPU-only prefill)\n"
        "  --npu-kernels <dir>    Directory containing fq4_xstat_* NPU kernels\n"
        "  --npu-m-tile <128|256> NPU M-tile kernel variant (default: 256 if chunk>=768 else 128)\n"
        "  --npu-shapes <mlp|all> NPU shapes to offload (default: mlp, 0 PDI switches)\n"
        "  --npu-split <rows>     Override NPU rows per hybrid GEMM (0 = auto)\n"
        "  --df-logit-scale <f>   Override DFlash-2 lm_head logit scale\n"
        "  --df-softcap <f>       Override DFlash-2 lm_head softcap\n"
        "  --mmap                 Use MMAP_READONLY instead of HSA SHARED_POOL\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string draft_path;
    std::string tok_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string npu_kernels_dir;
    std::string default_reasoning_effort = "xhigh";
    glimmer385::SamplingParams default_sampling;
    default_sampling.temperature = 1.0f;
    default_sampling.top_p = 0.95f;
    default_sampling.top_k = 64;
    int max_ctx = 131072;
    int prefill_chunk = 0;
    auto kv_fmt = glimmer385::gpu::GlobalKvFormat::FQ4_GS32;
    bool use_dflash = true;
    bool use_graph = true;
    bool use_npu_prefill = true;
    bool npu_prefill_explicit = false;
    int npu_m_tile = 0;
    int npu_split = 0;
    auto npu_mode = glimmer385::NpuPrefillMode::MLP_ONLY;
    bool use_mmap = false;
    float df_logit_scale = -1.0f;
    float df_softcap = -1.0f;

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
            else if (a == "--host") host = need_val("--host");
            else if (a == "--port") port = std::stoi(need_val("--port"));
            else if (a == "--max-ctx" || a == "--ctx") max_ctx = std::stoi(need_val("--ctx"));
            else if (a == "--prefill-chunk") prefill_chunk = std::stoi(need_val("--prefill-chunk"));
            else if (a == "--reasoning-effort") default_reasoning_effort = normalize_reasoning_effort(need_val("--reasoning-effort"));
            else if (a == "--temp") default_sampling.temperature = std::stof(need_val("--temp"));
            else if (a == "--top-p") default_sampling.top_p = std::stof(need_val("--top-p"));
            else if (a == "--top-k") default_sampling.top_k = std::stoi(need_val("--top-k"));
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
            } else if (a == "--df-logit-scale") df_logit_scale = std::stof(need_val("--df-logit-scale"));
            else if (a == "--df-softcap") df_softcap = std::stof(need_val("--df-softcap"));
            else if (a == "--mmap") use_mmap = true;
            else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
            else {
                std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
                print_usage(argv[0]);
                return 2;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-server] Invalid argument: %s\n", e.what());
        return 2;
    }

    if (model_path.empty() || tok_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (port < 1 || port > 65535) {
        std::fprintf(stderr, "[glimmer-server] Invalid --port: %d\n", port);
        return 2;
    }
    if (use_npu_prefill && use_mmap) {
        if (npu_prefill_explicit) {
            std::fprintf(stderr, "[glimmer-server] ERROR: --npu-prefill cannot be combined with --mmap\n");
            return 2;
        }
        use_npu_prefill = false;
    }
    const bool auto_prefill_chunk = (prefill_chunk == 0);
    if (auto_prefill_chunk) prefill_chunk = use_npu_prefill ? 1024 : 512;
    if (prefill_chunk < 1 || prefill_chunk > 2048) {
        std::fprintf(stderr, "[glimmer-server] ERROR: --prefill-chunk must be in [1, 2048]\n");
        return 2;
    }
    if (npu_m_tile == 0) npu_m_tile = (prefill_chunk >= 768) ? 256 : 128;
    if (npu_m_tile != 128 && npu_m_tile != 256) {
        std::fprintf(stderr, "[glimmer-server] ERROR: --npu-m-tile must be 128 or 256\n");
        return 2;
    }
    if (npu_split < 0) {
        std::fprintf(stderr, "[glimmer-server] ERROR: --npu-split must be >= 0 (got %d)\n", npu_split);
        return 2;
    }

    ::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    try {
        std::fprintf(stderr, "[glimmer-server] Loading tokenizer: %s\n", tok_path.c_str());
        const auto tok = glimmer385::Tokenizer::load(tok_path);

        // Strict LIFO lifetime: engine -> adapter -> draft -> target -> npu_ctx!
        std::unique_ptr<glimmer385::npu::NpuHsaContext> npu_ctx;
        glimmer385::G385LoadOptions load_opts;
        if (use_mmap) {
            load_opts.mode = glimmer385::G385LoadMode::MMAP_READONLY;
        } else {
            npu_ctx = std::make_unique<glimmer385::npu::NpuHsaContext>();
            load_opts.mode = glimmer385::G385LoadMode::SHARED_POOL;
        }

        std::fprintf(stderr, "[glimmer-server] Loading target (%s): %s\n",
                     use_mmap ? "MMAP" : "SHARED_POOL", model_path.c_str());
        auto target = glimmer385::G385Model::load(model_path, npu_ctx.get(), load_opts);

        glimmer385::G385Model draft;
        const bool load_draft = use_dflash && !draft_path.empty();
        if (load_draft) {
            std::fprintf(stderr, "[glimmer-server] Loading DFlash-2 draft (%s): %s\n",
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
                std::fprintf(stderr, "[glimmer-server] Hybrid GPU+NPU prefill ready: dir=%s kernels=%zu mode=%s m_tile=%d chunk=%d\n",
                             hybrid_adapter->resolved_kernels_dir().c_str(),
                             hybrid_adapter->loaded_kernel_count(),
                             npu_mode == glimmer385::NpuPrefillMode::MLP_ONLY ? "mlp" : "all",
                             npu_m_tile, prefill_chunk);
            } catch (const std::exception& e) {
                if (npu_prefill_explicit) throw;
                std::fprintf(stderr, "[glimmer-server] WARNING: Hybrid NPU prefill unavailable (%s); falling back to GPU-only prefill\n", e.what());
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

        {
            glimmer385::GlimmerEngine engine(target, load_draft ? &draft : nullptr, cfg);
            if (hybrid_adapter) {
                engine.set_prefill_hook(hybrid_adapter->make_hook());
            }

            ServerContext srv{tok, engine, hybrid_adapter.get(), use_npu_prefill,
                              default_reasoning_effort, default_sampling};
            FdGuard listen_guard(create_listen_socket(host, port));

            struct WorkerSlot {
                std::shared_ptr<std::atomic<bool>> done;
                std::thread th;
            };
            struct WorkerPoolGuard {
                FdGuard& listen_fd;
                std::vector<WorkerSlot> workers;

                explicit WorkerPoolGuard(FdGuard& lfd) : listen_fd(lfd) {
                    workers.reserve(kMaxWorkers);
                }
                ~WorkerPoolGuard() { shutdown(); }
                void shutdown() noexcept {
                    g_shutdown.store(true, std::memory_order_relaxed);
                    listen_fd.reset();
                    for (auto& w : workers) {
                        if (w.th.joinable()) w.th.join();
                    }
                    workers.clear();
                }
                void reap_finished() {
                    std::size_t w = 0;
                    for (std::size_t i = 0; i < workers.size(); ++i) {
                        if (workers[i].done->load(std::memory_order_acquire)) {
                            if (workers[i].th.joinable()) workers[i].th.join();
                        } else {
                            if (w != i) workers[w] = std::move(workers[i]);
                            ++w;
                        }
                    }
                    workers.resize(w);
                }
            } pool(listen_guard);

            std::fprintf(stderr, "[glimmer-server] Listening on http://%s:%d (dflash2=%s, npu_prefill=%s, reasoning=%s, max_ctx=%d, chunk=%d, kv=%s, max_workers=%zu)\n",
                         host.c_str(), port, engine.has_dflash2() ? "on" : "off",
                         use_npu_prefill ? "on" : "off", default_reasoning_effort.c_str(),
                         max_ctx, prefill_chunk,
                         kv_fmt == glimmer385::gpu::GlobalKvFormat::FQ4_GS32 ? "fq4" : "q8",
                         kMaxWorkers);
            std::fflush(stderr);

            while (!g_shutdown.load(std::memory_order_relaxed)) {
                pool.reap_finished();
                struct pollfd pfd{};
                pfd.fd = listen_guard.get();
                pfd.events = POLLIN;
                const int prc = ::poll(&pfd, 1, kPollSliceMs);
                if (prc < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (prc == 0) continue;

                struct sockaddr_storage cli_addr{};
                socklen_t cli_len = sizeof(cli_addr);
                const int cli_raw = ::accept(listen_guard.get(),
                                             reinterpret_cast<struct sockaddr*>(&cli_addr), &cli_len);
                if (cli_raw < 0) {
                    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    break;
                }
                FdGuard cli_guard(cli_raw);

                pool.reap_finished();
                if (pool.workers.size() >= kMaxWorkers) {
                    send_json_error(cli_guard.get(), 503, "Service Unavailable",
                                    "Server busy: maximum concurrent connections reached",
                                    "server_error", kFastRejectTimeout);
                    continue;
                }

                try {
                    auto done = std::make_shared<std::atomic<bool>>(false);
                    const int cli_fd = cli_guard.get();
                    std::thread th([cli_fd, &srv, done]() {
                        handle_connection(cli_fd, srv);
                        done->store(true, std::memory_order_release);
                    });
                    (void)cli_guard.release();
                    pool.workers.push_back({std::move(done), std::move(th)});
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[glimmer-server] Worker spawn failed: %s\n", e.what());
                    if (cli_guard.get() >= 0) {
                        send_json_error(cli_guard.get(), 503, "Service Unavailable",
                                        "Server failed to spawn worker thread",
                                        "server_error", kFastRejectTimeout);
                    }
                }
            }

            std::fprintf(stderr, "[glimmer-server] Shutting down cleanly...\n");
            pool.shutdown();
            if (hybrid_adapter) {
                engine.set_prefill_hook({});
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer-server] ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
