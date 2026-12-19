#pragma once
// Shared zero-dependency C++20 strict RFC 8259 JSON parser & serializer (`json_mini.hpp`)
// Extracted from http_server.hpp for shared use across HTTP/SSE, metadata v2, and tokenizer/tool tests.

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace optc {

inline constexpr int kMaxJsonDepth = 64;

struct JsonVal {
    enum Kind { JNull, JBool, JNum, JStr, JArr, JObj } kind = JNull;
    bool b = false;
    double num = 0.0;
    uint64_t u64 = 0;
    bool has_u64 = false;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const char* key) const {
        if (kind != JObj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
            continue;
        }
        // Validate multi-byte UTF-8 sequences; replace any malformed/truncated bytes with U+FFFD
        size_t seq_len = 0;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0) == 0x80) {
                cp = ((c & 0x1Fu) << 6) | (c1 & 0x3Fu);
                if (cp >= 0x80) seq_len = 2;
            }
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                cp = ((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
                if (cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF)) seq_len = 3;
            }
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                cp = ((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
                if (cp >= 0x10000 && cp <= 0x10FFFF) seq_len = 4;
            }
        }
        if (seq_len > 0) {
            out.append(s, i, seq_len);
            i += seq_len;
        } else {
            out += "\xEF\xBF\xBD"; // UTF-8 U+FFFD replacement char
            ++i;
        }
    }
    return out;
}

inline int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline void append_utf8_cp(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size()) {
        char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
        else break;
    }
}

inline bool parse_json_str(const std::string& body, size_t& pos, std::string& out) {
    if (pos >= body.size() || body[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < body.size()) {
        const unsigned char uc = static_cast<unsigned char>(body[pos++]);
        if (uc == '"') return true;
        if (uc < 0x20u) return false; // RFC 8259: unescaped control characters U+0000..U+001F are forbidden
        if (uc == '\\') {
            if (pos >= body.size()) return false;
            const char e = body[pos++];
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
                    if (pos + 4 > body.size()) return false;
                    const int h0 = hex_val(body[pos]);
                    const int h1 = hex_val(body[pos + 1]);
                    const int h2 = hex_val(body[pos + 2]);
                    const int h3 = hex_val(body[pos + 3]);
                    if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) return false;
                    uint32_t cp = static_cast<uint32_t>((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    pos += 4;
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        // Lone low surrogate is invalid
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        // High surrogate must be paired with a valid low surrogate \uDC00..\uDFFF
                        if (pos + 6 > body.size() || body[pos] != '\\' || body[pos + 1] != 'u') {
                            return false;
                        }
                        const int l0 = hex_val(body[pos + 2]);
                        const int l1 = hex_val(body[pos + 3]);
                        const int l2 = hex_val(body[pos + 4]);
                        const int l3 = hex_val(body[pos + 5]);
                        if (l0 < 0 || l1 < 0 || l2 < 0 || l3 < 0) return false;
                        const uint32_t lo = static_cast<uint32_t>((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (lo < 0xDC00u || lo > 0xDFFFu) return false;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        pos += 6;
                    }
                    append_utf8_cp(cp, out);
                    break;
                }
                default:
                    // RFC 8259: reject any invalid escape sequence
                    return false;
            }
        } else {
            out.push_back(static_cast<char>(uc));
        }
    }
    return false;
}

namespace detail {

inline bool is_json_token_delim(const std::string& s, size_t pos) {
    if (pos >= s.size()) return true;
    const char c = s[pos];
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == ']' || c == '}';
}

inline bool parse_json_number(const std::string& s, size_t& pos, JsonVal& out) {
    const size_t n = s.size();
    const size_t start = pos;
    size_t p = pos;

    bool neg = false;
    if (p < n && s[p] == '-') {
        neg = true;
        ++p;
    }
    if (p >= n) return false;

    // Integer part: either single '0' (not followed by another digit) or [1-9][0-9]*
    if (s[p] == '0') {
        ++p;
        if (p < n && s[p] >= '0' && s[p] <= '9') {
            return false; // Reject leading zeros (e.g. 0123, -01, 00)
        }
    } else if (s[p] >= '1' && s[p] <= '9') {
        ++p;
        while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
    } else {
        return false;
    }

    // Optional fractional part: '.' [0-9]+
    bool has_frac = false;
    if (p < n && s[p] == '.') {
        has_frac = true;
        ++p;
        if (p >= n || s[p] < '0' || s[p] > '9') return false;
        while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
    }

    // Optional exponent part: ('e' | 'E') ['+' | '-'] [0-9]+
    bool has_exp = false;
    if (p < n && (s[p] == 'e' || s[p] == 'E')) {
        has_exp = true;
        ++p;
        if (p < n && (s[p] == '+' || s[p] == '-')) ++p;
        if (p >= n || s[p] < '0' || s[p] > '9') return false;
        while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
    }

    // Next byte must be a legal JSON delimiter (rejects C99 hex floats 0x10, 1.2.3, 123abc, etc.)
    if (!is_json_token_delim(s, p)) return false;

    const size_t len = p - start;
    std::string tok(s, start, len);

    errno = 0;
    char* endp = nullptr;
    const double d = std::strtod(tok.c_str(), &endp);
    if (endp != tok.c_str() + len || errno == ERANGE || !std::isfinite(d)) {
        return false;
    }

    out.kind = JsonVal::JNum;
    out.num = d;
    out.u64 = 0;
    out.has_u64 = false;
    out.str = std::move(tok);

    // Populate u64 strictly on non-negative pure integer tokens (never floats or scientific notation like 1e7)
    if (!neg && !has_frac && !has_exp) {
        errno = 0;
        char* uend = nullptr;
        const unsigned long long u = std::strtoull(out.str.c_str(), &uend, 10);
        if (errno == 0 && uend == out.str.c_str() + len) {
            out.u64 = static_cast<uint64_t>(u);
            out.has_u64 = true;
        }
        // If errno == ERANGE (> UINT64_MAX), leave u64 = 0 and has_u64 = false (never silently clamp)
    }

    pos = p;
    return true;
}

} // namespace detail

inline bool parse_json_value(const std::string& s, size_t& pos, JsonVal& out, int depth) {
    if (depth > kMaxJsonDepth) return false;
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    out = JsonVal{};
    const char c = s[pos];
    if (c == '"') {
        out.kind = JsonVal::JStr;
        return parse_json_str(s, pos, out.str);
    }
    if (c == '{') {
        out.kind = JsonVal::JObj;
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            skip_ws(s, pos);
            std::string key;
            if (!parse_json_str(s, pos, key)) return false;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            JsonVal val;
            if (!parse_json_value(s, pos, val, depth + 1)) return false;
            out.obj.emplace_back(std::move(key), std::move(val));
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        out.kind = JsonVal::JArr;
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            JsonVal elem;
            if (!parse_json_value(s, pos, elem, depth + 1)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            return false;
        }
        return false;
    }
    if (s.size() - pos >= 4 && s.compare(pos, 4, "true") == 0 && detail::is_json_token_delim(s, pos + 4)) {
        out.kind = JsonVal::JBool;
        out.b = true;
        pos += 4;
        return true;
    }
    if (s.size() - pos >= 5 && s.compare(pos, 5, "false") == 0 && detail::is_json_token_delim(s, pos + 5)) {
        out.kind = JsonVal::JBool;
        out.b = false;
        pos += 5;
        return true;
    }
    if (s.size() - pos >= 4 && s.compare(pos, 4, "null") == 0 && detail::is_json_token_delim(s, pos + 4)) {
        out.kind = JsonVal::JNull;
        pos += 4;
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return detail::parse_json_number(s, pos, out);
    }
    return false;
}

inline bool parse_json_root_public(const std::string& s, JsonVal& out) {
    size_t pos = 0;
    if (!parse_json_value(s, pos, out, 0)) return false;
    skip_ws(s, pos);
    return pos == s.size();
}

inline std::string json_val_to_string(const JsonVal& v) {
    switch (v.kind) {
        case JsonVal::JNull: return "null";
        case JsonVal::JBool: return v.b ? "true" : "false";
        case JsonVal::JNum:
            if (!v.str.empty()) return v.str;
            {
                char nb[64];
                std::snprintf(nb, sizeof(nb), "%.15g", v.num);
                return std::string(nb);
            }
        case JsonVal::JStr: return "\"" + json_escape(v.str) + "\"";
        case JsonVal::JArr: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out += ",";
                out += json_val_to_string(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JsonVal::JObj: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i > 0) out += ",";
                out += "\"" + json_escape(v.obj[i].first) + "\":" + json_val_to_string(v.obj[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

} // namespace optc
