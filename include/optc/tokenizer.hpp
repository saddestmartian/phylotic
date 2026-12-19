#pragma once
// Option C Milestone M5 — Zero-Dependency Pure C++20 Tokenizer Interface & Qwen4 Byte-Level BPE (`tokenizer.hpp`)
// Loads official `Qwen/Qwen4-35B-A3B` `tokenizer-compat/tokenizer.json` directly with ZERO Python & ZERO external deps!
// Implements:
//   - `ITokenizer` abstract interface + `create_tokenizer()` factory
//   - Exact Qwen4 special-token splitter (added_tokens with `"special": true`)
//   - Exact Qwen4 Unicode UTF-8 pre-tokenizer (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|...`)
//   - Exact GPT-2 ByteLevel UTF-8 <-> printable-Unicode mapping (`bytes_to_unicode`)
//   - O(N log N) linked-list + priority-queue BPE merge engine
//   - Exact streaming UTF-8 carry decoder (`decode_stream_piece`)

#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {

class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    virtual bool load_from_file(const std::string& path) = 0;
    virtual std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool parse_special = true) const = 0;
    virtual std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const = 0;
    virtual std::string decode_token(int32_t id) const = 0;
    virtual std::string decode_stream_piece(int32_t id, std::string& utf8_carry) const = 0;
    virtual size_t vocab_size() const = 0;
    virtual int32_t token_to_id(const std::string& tok) const = 0;
    virtual bool is_special_token(int32_t id) const = 0;
    virtual int32_t bos_token_id() const = 0;
    virtual std::vector<int32_t> eos_token_ids() const = 0;
    virtual const char* tokenizer_kind() const noexcept = 0;
};

namespace detail {

// Appends raw decoded bytes into `utf8_carry`, emits all complete valid UTF-8 sequences
// (and any non-completable invalid bytes), and retains only a valid incomplete trailing UTF-8
// prefix (1..3 bytes) in `utf8_carry` so split multi-byte tokens never corrupt into U+FFFD.
inline std::string flush_utf8_stream_carry(std::string& utf8_carry, std::string_view new_bytes) {
    utf8_carry.append(new_bytes.data(), new_bytes.size());
    std::string out;
    out.reserve(utf8_carry.size());
    const size_t n = utf8_carry.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(utf8_carry[i]);
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 >= n) break; // Incomplete 2-byte sequence at tail
            const uint8_t c1 = static_cast<uint8_t>(utf8_carry[i + 1]);
            if ((c1 & 0xC0u) == 0x80u) {
                out.append(utf8_carry, i, 2);
                i += 2;
            } else {
                out.push_back(static_cast<char>(c));
                ++i;
            }
            continue;
        }
        if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 1 < n) {
                const uint8_t c1 = static_cast<uint8_t>(utf8_carry[i + 1]);
                const bool c1_ok = ((c1 & 0xC0u) == 0x80u) &&
                                   !(c == 0xE0u && c1 < 0xA0u) &&
                                   !(c == 0xEDu && c1 > 0x9Fu);
                if (!c1_ok) {
                    out.push_back(static_cast<char>(c));
                    ++i;
                    continue;
                }
            }
            if (i + 2 >= n) break; // Incomplete 3-byte sequence at tail
            const uint8_t c2 = static_cast<uint8_t>(utf8_carry[i + 2]);
            if ((c2 & 0xC0u) == 0x80u) {
                out.append(utf8_carry, i, 3);
                i += 3;
            } else {
                out.push_back(static_cast<char>(c));
                ++i;
            }
            continue;
        }
        if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 1 < n) {
                const uint8_t c1 = static_cast<uint8_t>(utf8_carry[i + 1]);
                const bool c1_ok = ((c1 & 0xC0u) == 0x80u) &&
                                   !(c == 0xF0u && c1 < 0x90u) &&
                                   !(c == 0xF4u && c1 > 0x8Fu);
                if (!c1_ok) {
                    out.push_back(static_cast<char>(c));
                    ++i;
                    continue;
                }
            }
            if (i + 2 < n) {
                const uint8_t c2 = static_cast<uint8_t>(utf8_carry[i + 2]);
                if ((c2 & 0xC0u) != 0x80u) {
                    out.push_back(static_cast<char>(c));
                    ++i;
                    continue;
                }
            }
            if (i + 3 >= n) break; // Incomplete 4-byte sequence at tail
            const uint8_t c3 = static_cast<uint8_t>(utf8_carry[i + 3]);
            if ((c3 & 0xC0u) == 0x80u) {
                out.append(utf8_carry, i, 4);
                i += 4;
            } else {
                out.push_back(static_cast<char>(c));
                ++i;
            }
            continue;
        }
        // Invalid lead or orphan continuation byte: flush immediately so carry never stalls
        out.push_back(static_cast<char>(c));
        ++i;
    }
    if (i == n) {
        utf8_carry.clear();
    } else if (i > 0) {
        utf8_carry.erase(0, i);
    }
    return out;
}

} // namespace detail

class ByteLevelBpeTokenizer : public ITokenizer {
public:
    bool load_from_file(const std::string& path) override {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + path);
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        vocab_.clear();
        id_to_token_.clear();
        special_tokens_.clear();
        non_special_added_tokens_.clear();
        all_added_tokens_.clear();
        is_special_id_.clear();
        is_added_id_.clear();
        merges_.clear();
        bos_id_ = -1;
        eos_ids_.clear();

        init_byte_tables();
        parse_tokenizer_json(buf);

        // Sort added-token match tables longest-first for greedy matching
        auto by_len_desc = [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); };
        std::sort(special_tokens_.begin(), special_tokens_.end(), by_len_desc);
        std::sort(non_special_added_tokens_.begin(), non_special_added_tokens_.end(), by_len_desc);
        all_added_tokens_.reserve(special_tokens_.size() + non_special_added_tokens_.size());
        all_added_tokens_.insert(all_added_tokens_.end(), special_tokens_.begin(), special_tokens_.end());
        all_added_tokens_.insert(all_added_tokens_.end(), non_special_added_tokens_.begin(), non_special_added_tokens_.end());
        std::sort(all_added_tokens_.begin(), all_added_tokens_.end(), by_len_desc);

        build_added_lookup(all_added_tokens_, lookup_all_);
        build_added_lookup(non_special_added_tokens_, lookup_nonspec_);

        configure_special_ids();
        return true;
    }

    // Legacy compatibility alias
    bool load_from_json(const std::string& path) {
        return load_from_file(path);
    }

    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool parse_special = true) const override {
        std::vector<int32_t> out;
        if (add_bos && bos_id_ >= 0) {
            out.push_back(bos_id_);
        }
        const AddedLookup& lookup = parse_special ? lookup_all_ : lookup_nonspec_;
        if (lookup.empty) {
            encode_normal_segment(text, out);
            return out;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            if (match_added_at(lookup, text, pos, matched_id, matched_len)) {
                out.push_back(matched_id);
                pos += matched_len;
                continue;
            }
            // Single O(N) forward scan to the next active added-token boundary (avoids O(N * 2048)!)
            size_t next_added = pos + 1;
            while (next_added < text.size()) {
                if (lookup.lead_mask[static_cast<uint8_t>(text[next_added])]) {
                    int32_t tmp_id = -1;
                    size_t tmp_len = 0;
                    if (match_added_at(lookup, text, next_added, tmp_id, tmp_len)) {
                        break;
                    }
                }
                ++next_added;
            }
            encode_normal_segment(text.substr(pos, next_added - pos), out);
            pos = next_added;
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const override {
        std::string out;
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
            if (skip_special && is_special_token(id)) continue;
            const std::string& tok = id_to_token_[static_cast<size_t>(id)];
            if (is_added_id_.find(id) != is_added_id_.end()) {
                out += tok;
            } else {
                decode_byte_level(tok, out);
            }
        }
        return out;
    }

    std::string decode_token(int32_t id) const override {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
        const std::string& tok = id_to_token_[static_cast<size_t>(id)];
        if (is_added_id_.find(id) != is_added_id_.end()) return tok;
        std::string out;
        decode_byte_level(tok, out);
        return out;
    }

    std::string decode_stream_piece(int32_t id, std::string& utf8_carry) const override {
        const std::string raw = decode_token(id);
        return detail::flush_utf8_stream_carry(utf8_carry, raw);
    }

    size_t vocab_size() const override { return id_to_token_.size(); }

    int32_t token_to_id(const std::string& tok) const override {
        auto it = vocab_.find(tok);
        return (it != vocab_.end()) ? it->second : -1;
    }

    bool is_special_token(int32_t id) const override {
        return is_special_id_.find(id) != is_special_id_.end();
    }

    int32_t bos_token_id() const override { return bos_id_; }

    std::vector<int32_t> eos_token_ids() const override { return eos_ids_; }

protected:
    struct AddedLookup {
        bool empty = true;
        std::array<bool, 256> lead_mask{};
        // O(1) fast path for standard `<|...|>` added tokens (2,048 tokens in Muse-Glimmer!)
        std::unordered_map<std::string, int32_t> pipe_map;
        size_t max_pipe_len = 0;
        // All other added tokens bucketed by lead byte, sorted longest-first
        std::array<std::vector<std::pair<std::string, int32_t>>, 256> buckets;
    };

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::vector<std::pair<std::string, int32_t>> non_special_added_tokens_;
    std::vector<std::pair<std::string, int32_t>> all_added_tokens_;
    AddedLookup lookup_all_;
    AddedLookup lookup_nonspec_;
    std::unordered_map<int32_t, bool> is_special_id_;
    std::unordered_map<int32_t, bool> is_added_id_;
    // Merge rank map: key = (uint64_t(left_id) << 32) | right_id -> (rank, merged_id)
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;
    int32_t bos_id_ = -1;
    std::vector<int32_t> eos_ids_;

    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    virtual void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const = 0;
    virtual void configure_special_ids() = 0;

    static bool is_simple_pipe_token(const std::string& tok) {
        if (tok.size() < 5) return false;
        if (tok[0] != '<' || tok[1] != '|') return false;
        if (tok[tok.size() - 2] != '|' || tok[tok.size() - 1] != '>') return false;
        // Ensure no inner `|>` so scanning for first `|>` is exact
        return tok.find("|>", 2) == tok.size() - 2;
    }

    static void build_added_lookup(const std::vector<std::pair<std::string, int32_t>>& sorted_desc, AddedLookup& dst) {
        dst = AddedLookup{};
        dst.empty = sorted_desc.empty();
        dst.lead_mask.fill(false);
        for (const auto& [tok, id] : sorted_desc) {
            if (tok.empty()) continue;
            const uint8_t lead = static_cast<uint8_t>(tok[0]);
            dst.lead_mask[lead] = true;
            if (is_simple_pipe_token(tok)) {
                if (dst.pipe_map.find(tok) == dst.pipe_map.end()) {
                    dst.pipe_map.emplace(tok, id);
                    if (tok.size() > dst.max_pipe_len) dst.max_pipe_len = tok.size();
                }
            } else {
                dst.buckets[lead].emplace_back(tok, id);
            }
        }
    }

    static bool match_added_at(const AddedLookup& lookup, std::string_view text, size_t pos, int32_t& out_id, size_t& out_len) {
        const uint8_t lead = static_cast<uint8_t>(text[pos]);
        if (!lookup.lead_mask[lead]) return false;

        int32_t best_id = -1;
        size_t best_len = 0;

        // 1. Check O(1) `<|...|>` hash table when text starts with `<|`
        if (lead == static_cast<uint8_t>('<') && !lookup.pipe_map.empty() &&
            pos + 4 < text.size() && text[pos + 1] == '|') {
            const size_t search_lim = (std::min)(text.size(), pos + lookup.max_pipe_len);
            const std::string_view window = text.substr(pos + 2, search_lim - (pos + 2));
            const size_t rel_close = window.find("|>");
            if (rel_close != std::string_view::npos) {
                const size_t cand_len = rel_close + 4;
                std::string key(text.substr(pos, cand_len));
                auto it = lookup.pipe_map.find(key);
                if (it != lookup.pipe_map.end()) {
                    best_id = it->second;
                    best_len = cand_len;
                }
            }
        }

        // 2. Check bucket for `lead` (already sorted longest-first)
        const auto& bkt = lookup.buckets[lead];
        for (const auto& [tok_str, tok_id] : bkt) {
            if (tok_str.size() <= best_len) break;
            if (pos + tok_str.size() <= text.size() &&
                text.compare(pos, tok_str.size(), tok_str) == 0) {
                best_id = tok_id;
                best_len = tok_str.size();
                break;
            }
        }

        if (best_len > 0) {
            out_id = best_id;
            out_len = best_len;
            return true;
        }
        return false;
    }

    static void append_utf8(uint32_t cp, std::string& dst) {
        append_utf8_cp(cp, dst);
    }

    static uint32_t next_utf8(std::string_view s, size_t& i) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80) { ++i; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((c & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                          ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            i += 4; return cp;
        }
        ++i; return c;
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            byte_to_utf8_[b].clear();
            append_utf8(cp, byte_to_utf8_[b]);
            cp_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    void decode_byte_level(const std::string& tok, std::string& out) const {
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = next_utf8(tok, i);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) out.push_back(static_cast<char>(it->second));
            else append_utf8(cp, out);
        }
    }

    // Minimal Unicode category helpers covering ASCII, Latin, Greek, Cyrillic, CJK, Kana, Hangul, Arabic, Combining Marks
    static bool is_unicode_space(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
               cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }
    static bool is_unicode_number(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0xFF10 && cp <= 0xFF19);
    }
    static bool is_unicode_mark(uint32_t cp) {
        return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0xFE20 && cp <= 0xFE2F);
    }
    static bool is_unicode_upper_or_title(uint32_t cp) {
        if (cp >= 'A' && cp <= 'Z') return true;
        if (cp < 0x80) return false;
        if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return true; // Latin-1 Lu
        if (cp >= 0x0100 && cp <= 0x0137) return (cp & 1u) == 0;                           // Latin Ext-A Lu
        if (cp >= 0x0139 && cp <= 0x0148) return (cp & 1u) == 1;
        if (cp >= 0x014A && cp <= 0x0177) return (cp & 1u) == 0;
        if (cp == 0x0178) return true;
        if (cp >= 0x0179 && cp <= 0x017E) return (cp & 1u) == 1;
        if (cp == 0x0386 || (cp >= 0x0388 && cp <= 0x038A) || cp == 0x038C ||
            cp == 0x038E || cp == 0x038F || (cp >= 0x0391 && cp <= 0x03AB)) return true;   // Greek Lu
        if (cp >= 0x0400 && cp <= 0x042F) return true;                                     // Cyrillic Lu
        if (cp >= 0x0460 && cp <= 0x0481) return (cp & 1u) == 0;
        if (cp >= 0x048A && cp <= 0x04BF) return (cp & 1u) == 0;
        if (cp >= 0x04C1 && cp <= 0x04CE) return (cp & 1u) == 1;
        if (cp >= 0x04D0 && cp <= 0x04FF) return (cp & 1u) == 0;
        if (cp >= 0x1E00 && cp <= 0x1EFF) return (cp & 1u) == 0;                           // Latin Ext Additional Lu
        return false;
    }
    static bool is_unicode_lower(uint32_t cp) {
        if (cp >= 'a' && cp <= 'z') return true;
        if (cp < 0x80) return false;
        if ((cp >= 0x00DF && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return true; // Latin-1 Ll
        if (cp >= 0x0100 && cp <= 0x0137) return (cp & 1u) == 1;                           // Latin Ext-A Ll
        if (cp == 0x0138 || cp == 0x0149 || cp == 0x017F) return true;
        if (cp >= 0x0139 && cp <= 0x0148) return (cp & 1u) == 0;
        if (cp >= 0x014A && cp <= 0x0177) return (cp & 1u) == 1;
        if (cp >= 0x0179 && cp <= 0x017E) return (cp & 1u) == 0;
        if (cp >= 0x03AC && cp <= 0x03CE) return true;                                     // Greek Ll
        if (cp >= 0x0430 && cp <= 0x045F) return true;                                     // Cyrillic Ll
        if (cp >= 0x0460 && cp <= 0x0481) return (cp & 1u) == 1;
        if (cp >= 0x048A && cp <= 0x04BF) return (cp & 1u) == 1;
        if (cp >= 0x04C1 && cp <= 0x04CE) return (cp & 1u) == 0;
        if (cp >= 0x04D0 && cp <= 0x04FF) return (cp & 1u) == 1;
        if (cp >= 0x1E00 && cp <= 0x1EFF) return (cp & 1u) == 1;                           // Latin Ext Additional Ll
        return false;
    }
    static bool is_unicode_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80) return false;
        if ((cp >= 0x00C0 && cp <= 0x02AF) && cp != 0x00D7 && cp != 0x00F7) return true; // Latin ext
        if ((cp >= 0x0370 && cp <= 0x052F)) return true; // Greek + Cyrillic
        if ((cp >= 0x0590 && cp <= 0x06FF) && !is_unicode_number(cp)) return true; // Hebrew + Arabic
        if ((cp >= 0x3040 && cp <= 0x30FF)) return true; // Hiragana + Katakana
        if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) return true; // CJK Unified
        if ((cp >= 0xAC00 && cp <= 0xD7AF)) return true; // Hangul
        if ((cp >= 0x1E00 && cp <= 0x1EFF)) return true; // Latin Extended Additional (Vietnamese etc.)
        return false;
    }
    static bool is_lm(uint32_t cp) { return is_unicode_letter(cp) || is_unicode_mark(cp); }

    // O(N log N) linked-list + min-heap BPE encoder
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        // Fast path: whole chunk directly in vocab (also satisfies `ignore_merges = true` for Muse)
        std::string mapped;
        mapped.reserve(chunk.size() * 2);
        for (unsigned char b : chunk) mapped += byte_to_utf8_[b];
        auto fast_it = vocab_.find(mapped);
        if (fast_it != vocab_.end()) {
            out.push_back(fast_it->second);
            return;
        }

        // Split into single byte-level tokens
        std::vector<int32_t> sym;
        sym.reserve(chunk.size());
        for (unsigned char b : chunk) {
            auto it = vocab_.find(byte_to_utf8_[b]);
            if (it != vocab_.end()) sym.push_back(it->second);
        }
        const int n = static_cast<int>(sym.size());
        if (n <= 1) {
            for (int32_t s : sym) out.push_back(s);
            return;
        }

        std::vector<int> prev(n), next(n);
        std::vector<bool> alive(n, true);
        for (int i = 0; i < n; ++i) { prev[i] = i - 1; next[i] = (i + 1 < n) ? (i + 1) : -1; }

        struct Entry {
            int32_t rank;
            int left;
            int right;
            int32_t merged;
            bool operator>(const Entry& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
            }
        };
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;

        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym[l])) << 32) | static_cast<uint32_t>(sym[r]);
            auto it = merges_.find(key);
            if (it != merges_.end()) pq.push({it->second.first, l, r, it->second.second});
        };
        for (int i = 0; i + 1 < n; ++i) push_pair(i, i + 1);

        while (!pq.empty()) {
            Entry e = pq.top(); pq.pop();
            if (!alive[e.left] || !alive[e.right] || next[e.left] != e.right) continue;
            // Re-verify symbols haven't mutated since push
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym[e.left])) << 32) | static_cast<uint32_t>(sym[e.right]);
            auto it = merges_.find(key);
            if (it == merges_.end() || it->second.first != e.rank) continue;

            sym[e.left] = e.merged;
            alive[e.right] = false;
            int rn = next[e.right];
            next[e.left] = rn;
            if (rn >= 0) prev[rn] = e.left;
            push_pair(prev[e.left], e.left);
            push_pair(e.left, rn);
        }

        for (int i = 0; i >= 0; i = next[i]) {
            if (alive[i]) out.push_back(sym[i]);
        }
    }

private:
    // Fast zero-dependency streaming JSON helpers for large vocab/merges arrays in HuggingFace `tokenizer.json`
    static std::string parse_json_string(const std::string& s, size_t& i) {
        std::string out;
        if (!parse_json_str(s, i, out)) {
            throw std::runtime_error("Invalid or unterminated JSON string in tokenizer.json");
        }
        return out;
    }

    static int32_t parse_json_int(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) throw std::runtime_error("Unexpected EOF while parsing int in tokenizer.json");
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int32_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i++] - '0'); }
        return neg ? -v : v;
    }

    void add_vocab_entry(const std::string& tok, int32_t id, bool is_added, bool is_special) {
        if (id < 0) return;
        vocab_[tok] = id;
        if (static_cast<size_t>(id) >= id_to_token_.size()) id_to_token_.resize(static_cast<size_t>(id) + 1);
        id_to_token_[static_cast<size_t>(id)] = tok;
        if (is_added) {
            const bool is_new = (is_added_id_.find(id) == is_added_id_.end());
            is_added_id_[id] = true;
            if (is_special) {
                if (is_special_id_.find(id) == is_special_id_.end()) {
                    special_tokens_.emplace_back(tok, id);
                    is_special_id_[id] = true;
                }
            } else if (is_new) {
                non_special_added_tokens_.emplace_back(tok, id);
            }
        }
    }

    void parse_tokenizer_json(const std::string& s) {
        // 1) Parse "added_tokens": [ { "id": ..., "content": ..., "special": ... }, ... ]
        //    Uses quote-aware strict JsonVal parsing (json_mini.hpp) so '}' inside "content" never
        //    truncates the object, and honors `"special": false` (P1-5).
        size_t after_added = 0;
        size_t at_pos = s.find("\"added_tokens\"");
        if (at_pos != std::string::npos) {
            size_t colon = s.find(':', at_pos + 14);
            if (colon != std::string::npos) {
                size_t i = colon + 1;
                skip_ws(s, i);
                if (i < s.size() && s[i] == '[') {
                    ++i;
                    while (i < s.size()) {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] == ']') {
                            if (i < s.size()) ++i;
                            break;
                        }
                        if (s[i] == ',') { ++i; continue; }
                        JsonVal entry;
                        if (!parse_json_value(s, i, entry, 0)) {
                            throw std::runtime_error("Malformed entry in added_tokens of tokenizer.json");
                        }
                        if (entry.kind == JsonVal::JObj) {
                            const JsonVal* id_v = entry.get("id");
                            const JsonVal* ct_v = entry.get("content");
                            const JsonVal* sp_v = entry.get("special");
                            const bool is_spec = (sp_v && sp_v->kind == JsonVal::JBool) ? sp_v->b : false;
                            if (id_v && id_v->kind == JsonVal::JNum && ct_v && ct_v->kind == JsonVal::JStr && !ct_v->str.empty()) {
                                const int32_t id = static_cast<int32_t>(id_v->num);
                                if (id >= 0) {
                                    add_vocab_entry(ct_v->str, id, /*is_added=*/true, is_spec);
                                }
                            }
                        }
                    }
                    after_added = i;
                }
            }
        }

        // 2) Parse "model" -> "vocab": { "tok": id, ... }
        size_t m_pos = s.find("\"model\"", after_added);
        if (m_pos == std::string::npos) m_pos = s.find("\"model\"");
        if (m_pos == std::string::npos) throw std::runtime_error("Missing model section in tokenizer.json");
        size_t v_pos = s.find("\"vocab\"", m_pos);
        if (v_pos == std::string::npos) throw std::runtime_error("Missing vocab section in tokenizer.json");
        size_t v_brace = s.find('{', v_pos);
        if (v_brace == std::string::npos) throw std::runtime_error("Malformed vocab section in tokenizer.json");
        size_t i = v_brace + 1;

        // Scale reservations from file size rather than allocating 260K buckets for small vocabs (P1-5)
        const size_t est_entries = std::clamp<size_t>(s.size() / 40, 256, 300000);
        vocab_.reserve(est_entries);
        id_to_token_.reserve(est_entries);

        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size()) break;
            if (s[i] == '}') { ++i; break; }
            if (s[i] == ',') { ++i; continue; }
            std::string tok = parse_json_string(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            int32_t id = parse_json_int(s, i);
            if (is_added_id_.find(id) == is_added_id_.end()) add_vocab_entry(tok, id, /*is_added=*/false, /*is_special=*/false);
        }

        // 3) Parse "merges": [ "a b" | ["a","b"], ... ]
        size_t mg_pos = s.find("\"merges\"", i);
        if (mg_pos == std::string::npos) throw std::runtime_error("Missing merges section in tokenizer.json");
        size_t mg_brack = s.find('[', mg_pos);
        if (mg_brack == std::string::npos) throw std::runtime_error("Malformed merges section in tokenizer.json");
        i = mg_brack + 1;
        merges_.reserve(est_entries);
        int32_t rank = 0;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size()) break;
            if (s[i] == ']') break;
            if (s[i] == ',') { ++i; continue; }
            std::string a, b;
            if (s[i] == '"') {
                std::string pair_s = parse_json_string(s, i);
                size_t sp = pair_s.find(' ');
                if (sp != std::string::npos) {
                    a = pair_s.substr(0, sp);
                    b = pair_s.substr(sp + 1);
                }
            } else if (s[i] == '[') {
                ++i; skip_ws(s, i);
                a = parse_json_string(s, i);
                skip_ws(s, i); if (i < s.size() && s[i] == ',') ++i; skip_ws(s, i);
                b = parse_json_string(s, i);
                skip_ws(s, i); if (i < s.size() && s[i] == ']') ++i;
            }
            if (!a.empty() && !b.empty()) {
                auto ia = vocab_.find(a);
                auto ib = vocab_.find(b);
                auto im = vocab_.find(a + b);
                if (ia != vocab_.end() && ib != vocab_.end() && im != vocab_.end()) {
                    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) | static_cast<uint32_t>(ib->second);
                    merges_[key] = {rank, im->second};
                }
                ++rank;
            }
        }
    }
};

class Qwen4Tokenizer final : public ByteLevelBpeTokenizer {
public:
    const char* tokenizer_kind() const noexcept override { return "qwen4_bpe"; }

protected:
    void configure_special_ids() override {
        bos_id_ = -1;
        // Populate canonical Qwen4 EOS token IDs if present in the loaded vocabulary
        for (const char* eos_tok : {"<|im_end|>", "<|endoftext|>"}) {
            auto it = vocab_.find(eos_tok);
            if (it != vocab_.end()) {
                eos_ids_.push_back(it->second);
            }
        }
    }

    // Exact Qwen4 pre-tokenizer regex matcher:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const override {
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(seg.size());
        offs.reserve(seg.size() + 1);
        size_t bi = 0;
        while (bi < seg.size()) {
            offs.push_back(bi);
            cps.push_back(next_utf8(seg, bi));
        }
        offs.push_back(seg.size());

        const size_t n = cps.size();
        size_t i = 0;
        auto lower_ascii = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; };

        while (i < n) {
            size_t start = i;
            // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cps[i] == '\'' && i + 1 < n) {
                uint32_t c1 = lower_ascii(cps[i + 1]);
                uint32_t c2 = (i + 2 < n) ? lower_ascii(cps[i + 2]) : 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    i += 2;
                    bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                    continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3;
                    bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                    continue;
                }
            }
            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_lm(cps[i])) {
                while (i < n && is_lm(cps[i])) ++i;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            if (cps[i] != '\r' && cps[i] != '\n' && !is_unicode_letter(cps[i]) && !is_unicode_number(cps[i]) &&
                i + 1 < n && is_lm(cps[i + 1])) {
                ++i;
                while (i < n && is_lm(cps[i])) ++i;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            // Branch 3: \p{N} (single digit!)
            if (is_unicode_number(cps[i])) {
                ++i;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto is_punct = [](uint32_t c) { return !is_unicode_space(c) && !is_lm(c) && !is_unicode_number(c); };
            if (is_punct(cps[i]) || (cps[i] == ' ' && i + 1 < n && is_punct(cps[i + 1]))) {
                if (cps[i] == ' ') ++i;
                while (i < n && is_punct(cps[i])) ++i;
                while (i < n && (cps[i] == '\r' || cps[i] == '\n')) ++i;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_space(cps[i])) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_unicode_space(cps[j])) {
                    if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    i = last_nl + 1; // \s*[\r\n]+
                } else if (j < n && j - i > 1) {
                    i = j - 1; // \s+(?!\S) leaves 1 space before non-space!
                } else {
                    i = j; // \s+
                }
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            // Fallback single codepoint
            ++i;
            bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
        }
    }
};

class MuseTokenizer final : public ByteLevelBpeTokenizer {
public:
    const char* tokenizer_kind() const noexcept override { return "muse_bpe"; }

protected:
    void configure_special_ids() override {
        auto bos_it = vocab_.find("<|begin_of_text|>");
        bos_id_ = (bos_it != vocab_.end()) ? bos_it->second : -1;
        // Canonical Muse-Glimmer stop tokens: <|end_of_text|> (200001) and <|eot|> (200008).
        // NOTE: <|eom|> (200007) is an intra-turn channel separator and MUST NOT be in eos_ids_!
        for (const char* eos_tok : {"<|end_of_text|>", "<|eot|>"}) {
            auto it = vocab_.find(eos_tok);
            if (it != vocab_.end()) {
                eos_ids_.push_back(it->second);
            }
        }
    }

    static bool is_muse_other_letter(uint32_t cp) {
        return is_unicode_letter(cp) && !is_unicode_upper_or_title(cp) && !is_unicode_lower(cp);
    }
    static bool is_muse_U(uint32_t cp) {
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
        return is_unicode_upper_or_title(cp) || is_muse_other_letter(cp) || is_unicode_mark(cp);
    }
    static bool is_muse_L(uint32_t cp) {
        // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
        return is_unicode_lower(cp) || is_muse_other_letter(cp) || is_unicode_mark(cp);
    }
    static bool is_muse_prefix(uint32_t cp) {
        // [^\r\n\p{L}\p{N}]
        return cp != '\r' && cp != '\n' && !is_unicode_letter(cp) && !is_unicode_number(cp);
    }
    static bool is_muse_punct(uint32_t cp) {
        // [^\s\p{L}\p{N}]
        return !is_unicode_space(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
    }

    // Exact Muse-Glimmer (Llama-4 / o200k-style) pre-tokenizer regex:
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // | \p{N}{1,3}
    // |  ?[^\s\p{L}\p{N}]+[\r\n/]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const override {
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(seg.size());
        offs.reserve(seg.size() + 1);
        size_t bi = 0;
        while (bi < seg.size()) {
            offs.push_back(bi);
            cps.push_back(next_utf8(seg, bi));
        }
        offs.push_back(seg.size());

        const size_t n = cps.size();
        size_t i = 0;
        auto lower_ascii = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; };
        auto match_contraction = [&](size_t idx) -> size_t {
            if (idx + 1 >= n || cps[idx] != '\'') return 0;
            const uint32_t c1 = lower_ascii(cps[idx + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
            if (idx + 2 < n) {
                const uint32_t c2 = lower_ascii(cps[idx + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
            }
            return 0;
        };

        auto try_branch1_at = [&](size_t k, size_t& end_out) -> bool {
            size_t j = k;
            while (j < n && is_muse_U(cps[j])) ++j;
            if (j < n && is_muse_L(cps[j])) {
                while (j < n && is_muse_L(cps[j])) ++j;
            } else {
                while (j > k && !is_muse_L(cps[j - 1])) --j;
                if (j == k) return false;
            }
            j += match_contraction(j);
            end_out = j;
            return true;
        };

        auto try_branch2_at = [&](size_t k, size_t& end_out) -> bool {
            if (k >= n || !is_muse_U(cps[k])) return false;
            size_t j = k + 1;
            while (j < n && is_muse_U(cps[j])) ++j;
            while (j < n && is_muse_L(cps[j])) ++j;
            j += match_contraction(j);
            end_out = j;
            return true;
        };

        while (i < n) {
            const size_t start = i;
            size_t end = i;

            // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
            if (is_muse_prefix(cps[i]) && try_branch1_at(i + 1, end)) {
                i = end;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            if (try_branch1_at(i, end)) {
                i = end;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }

            // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
            if (is_muse_prefix(cps[i]) && try_branch2_at(i + 1, end)) {
                i = end;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }
            if (try_branch2_at(i, end)) {
                i = end;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }

            // Branch 3: \p{N}{1,3}
            if (is_unicode_number(cps[i])) {
                size_t cnt = 0;
                while (i < n && cnt < 3 && is_unicode_number(cps[i])) {
                    ++i;
                    ++cnt;
                }
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (is_muse_punct(cps[i]) || (cps[i] == ' ' && i + 1 < n && is_muse_punct(cps[i + 1]))) {
                if (cps[i] == ' ') ++i;
                while (i < n && is_muse_punct(cps[i])) ++i;
                while (i < n && (cps[i] == '\r' || cps[i] == '\n' || cps[i] == '/')) ++i;
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }

            // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_space(cps[i])) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_unicode_space(cps[j])) {
                    if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    i = last_nl + 1; // \s*[\r\n]+
                } else if (j < n && j - i > 1) {
                    i = j - 1; // \s+(?!\S)
                } else {
                    i = j; // \s+
                }
                bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
                continue;
            }

            // Fallback single codepoint
            ++i;
            bpe_encode_chunk(seg.substr(offs[start], offs[i] - offs[start]), out);
        }
    }
};

inline std::unique_ptr<ITokenizer> create_tokenizer(const std::string& tokenizer_type) {
    if (tokenizer_type.empty() || tokenizer_type == "qwen4_bpe") {
        return std::make_unique<Qwen4Tokenizer>();
    }
    if (tokenizer_type == "muse_bpe") {
        return std::make_unique<MuseTokenizer>();
    }
    throw std::invalid_argument("Unknown tokenizer_type: " + tokenizer_type);
}

} // namespace optc
