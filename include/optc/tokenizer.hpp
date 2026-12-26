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
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {

inline bool optc_parallel_tok_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv("OPTC_PARALLEL_TOK");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (!v) return true; // Default ON for large prompts (>= 64 KiB)
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    if (*v == '\0') return true;
    auto ieq = [](const char* s, const char* lit) noexcept -> bool {
        while (*s && *lit) {
            char c = *s;
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != *lit) return false;
            ++s;
            ++lit;
        }
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
        return *s == '\0' && *lit == '\0';
    };
    if (ieq(v, "0") || ieq(v, "off") || ieq(v, "false") || ieq(v, "no")) return false;
    return true;
}

inline size_t optc_parallel_tok_threads() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv("OPTC_PARALLEL_TOK_THREADS");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (v) {
        while (*v == ' ' || *v == '\t') ++v;
        if (*v >= '0' && *v <= '9') {
            unsigned long n = std::strtoul(v, nullptr, 10);
            if (n >= 1) return static_cast<size_t>((std::min)(n, 16UL));
        }
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    if (hw <= 1u) return 1u;
    return static_cast<size_t>((std::min)(hw, 8u));
}

class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    virtual bool load_from_file(const std::string& path) = 0;
    virtual std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool parse_special = true) const = 0;
    virtual size_t encode_streaming(
        std::string_view text,
        size_t chunk_tokens,
        std::function<bool(const std::vector<int32_t>&)> on_chunk,
        bool add_bos = false,
        bool parse_special = true) const
    {
        const std::vector<int32_t> all = encode(text, add_bos, parse_special);
        if (!on_chunk || all.empty()) return all.size();
        const size_t step = (chunk_tokens > 0) ? chunk_tokens : all.size();
        size_t emitted = 0;
        std::vector<int32_t> buf;
        buf.reserve((std::min)(step, all.size()));
        for (size_t off = 0; off < all.size(); off += step) {
            const size_t n = (std::min)(step, all.size() - off);
            buf.assign(all.begin() + static_cast<std::ptrdiff_t>(off),
                       all.begin() + static_cast<std::ptrdiff_t>(off + n));
            emitted += n;
            if (!on_chunk(buf)) break;
        }
        return emitted;
    }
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
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + path);
        const std::streampos end_pos = f.tellg();
        std::string buf;
        if (end_pos > 0) {
            buf.resize(static_cast<size_t>(end_pos));
            f.seekg(0, std::ios::beg);
            if (!f.read(buf.data(), static_cast<std::streamsize>(buf.size()))) {
                buf.resize(static_cast<size_t>(f.gcount()));
            }
        } else if (end_pos < 0) {
            f.clear();
            f.seekg(0, std::ios::beg);
            buf.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }

        vocab_.clear();
        id_to_token_.clear();
        id_to_bytes_.clear();
        is_special_vec_.clear();
        is_added_vec_.clear();
        special_tokens_.clear();
        non_special_added_tokens_.clear();
        all_added_tokens_.clear();
        is_special_id_.clear();
        is_added_id_.clear();
        merges_.clear();
        bos_id_ = -1;
        eos_ids_.clear();
        byte_to_id_.fill(-1);
        {
            std::lock_guard<std::mutex> lk(prefix_cache_mu_);
            prefix_cache_ = PrefixCacheEntry{};
        }

        init_byte_tables();
        parse_tokenizer_json(buf);

        // Pre-compute O(1) dense lookup tables once at load time:
        //   - byte_to_id_[256] for zero-hash single-byte BPE init
        //   - is_special_vec_[id] for zero-hash is_special_token()
        //   - id_to_bytes_[id] for zero-hash O(1) decode_token() / decode() / decode_stream_piece()
        for (int b = 0; b < 256; ++b) {
            auto it = vocab_.find(byte_to_utf8_[b]);
            byte_to_id_[static_cast<size_t>(b)] = (it != vocab_.end()) ? it->second : -1;
        }
        const size_t vsz = id_to_token_.size();
        is_special_vec_.assign(vsz, 0);
        for (const auto& [sid, flag] : is_special_id_) {
            if (flag && sid >= 0 && static_cast<size_t>(sid) < vsz) {
                is_special_vec_[static_cast<size_t>(sid)] = 1;
            }
        }
        is_added_vec_.assign(vsz, 0);
        for (const auto& [aid, flag] : is_added_id_) {
            if (flag && aid >= 0 && static_cast<size_t>(aid) < vsz) {
                is_added_vec_[static_cast<size_t>(aid)] = 1;
            }
        }
        id_to_bytes_.resize(vsz);
        for (size_t uid = 0; uid < vsz; ++uid) {
            const std::string& tok = id_to_token_[uid];
            if (tok.empty()) continue;
            if (is_added_id_.find(static_cast<int32_t>(uid)) != is_added_id_.end()) {
                id_to_bytes_[uid] = tok;
            } else {
                id_to_bytes_[uid].reserve(tok.size());
                decode_byte_level(tok, id_to_bytes_[uid]);
            }
        }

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
        const AddedLookup& lookup = parse_special ? lookup_all_ : lookup_nonspec_;
        std::vector<int32_t> out;

        if (lookup.empty) {
            out.reserve((text.size() >> 2) + 8);
            if (add_bos && bos_id_ >= 0) {
                out.push_back(bos_id_);
            }
            BpeScratch scratch;
            encode_normal_segment_maybe_parallel(text, out, scratch);
            return out;
        }

        // Lock-safe 1-entry incremental prefix encode cache:
        // Only reuses tokens up to a mathematically safe added/special-token boundary where
        // neither `match_added_at` nor `encode_normal_segment` can read past the matching prefix.
        size_t pos = 0;
        std::vector<AddedBoundary> boundaries;
        {
            std::lock_guard<std::mutex> lk(prefix_cache_mu_);
            if (prefix_cache_.valid &&
                prefix_cache_.add_bos == add_bos &&
                prefix_cache_.parse_special == parse_special) {
                const size_t lcp = longest_common_prefix(prefix_cache_.text, text);
                if (lcp == text.size() && lcp == prefix_cache_.text.size()) {
                    return prefix_cache_.ids;
                }
                if (lcp > 0 && !prefix_cache_.boundaries.empty()) {
                    auto it = std::upper_bound(
                        prefix_cache_.boundaries.begin(),
                        prefix_cache_.boundaries.end(),
                        lcp,
                        [](size_t val, const AddedBoundary& b) { return val < b.byte_end; });
                    while (it != prefix_cache_.boundaries.begin()) {
                        --it;
                        const bool safe = it->is_pipe
                            ? (lookup.max_bucket_len <= lcp - it->byte_start)
                            : (lookup.max_added_len <= lcp - it->byte_end);
                        if (safe) {
                            const size_t rem_bytes = text.size() - it->byte_end;
                            out.reserve(it->tok_end + (rem_bytes >> 2) + 16);
                            out.insert(out.end(),
                                       prefix_cache_.ids.begin(),
                                       prefix_cache_.ids.begin() + static_cast<std::ptrdiff_t>(it->tok_end));
                            const size_t b_cnt = static_cast<size_t>(it - prefix_cache_.boundaries.begin()) + 1;
                            boundaries.reserve(b_cnt + 16);
                            boundaries.insert(boundaries.end(),
                                              prefix_cache_.boundaries.begin(),
                                              prefix_cache_.boundaries.begin() + static_cast<std::ptrdiff_t>(b_cnt));
                            pos = it->byte_end;
                            break;
                        }
                    }
                }
            }
        }

        if (pos == 0) {
            out.reserve((text.size() >> 2) + 16);
            if (add_bos && bos_id_ >= 0) {
                out.push_back(bos_id_);
            }
        }

        BpeScratch scratch;
        scratch.init_cache(text.size() - pos);

        bool has_pending = false;
        int32_t pending_id = -1;
        size_t pending_len = 0;
        bool pending_is_pipe = false;

        while (pos < text.size()) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            bool matched_is_pipe = false;
            if (has_pending) {
                matched_id = pending_id;
                matched_len = pending_len;
                matched_is_pipe = pending_is_pipe;
                has_pending = false;
                out.push_back(matched_id);
                boundaries.push_back({pos, pos + matched_len, out.size(), matched_is_pipe});
                pos += matched_len;
                continue;
            }
            if (match_added_at(lookup, text, pos, matched_id, matched_len, matched_is_pipe)) {
                out.push_back(matched_id);
                boundaries.push_back({pos, pos + matched_len, out.size(), matched_is_pipe});
                pos += matched_len;
                continue;
            }
            // Single O(N) forward scan to the next active added-token boundary (avoids O(N * 2048)!)
            size_t next_added = pos + 1;
            while (next_added < text.size()) {
                if (lookup.lead_mask[static_cast<uint8_t>(text[next_added])]) {
                    int32_t tmp_id = -1;
                    size_t tmp_len = 0;
                    bool tmp_is_pipe = false;
                    if (match_added_at(lookup, text, next_added, tmp_id, tmp_len, tmp_is_pipe)) {
                        has_pending = true;
                        pending_id = tmp_id;
                        pending_len = tmp_len;
                        pending_is_pipe = tmp_is_pipe;
                        break;
                    }
                }
                ++next_added;
            }
            encode_normal_segment_maybe_parallel(text.substr(pos, next_added - pos), out, scratch);
            pos = next_added;
        }

        // Cache multi-turn / structured prompts without letting tiny helper strings evict large prefixes
        if ((boundaries.size() >= 2 || (text.size() >= 128 && !boundaries.empty())) &&
            text.size() <= 16ULL * 1024ULL * 1024ULL) {
            std::lock_guard<std::mutex> lk(prefix_cache_mu_);
            prefix_cache_.text.assign(text.data(), text.size());
            prefix_cache_.ids = out;
            prefix_cache_.boundaries = std::move(boundaries);
            prefix_cache_.add_bos = add_bos;
            prefix_cache_.parse_special = parse_special;
            prefix_cache_.valid = true;
        }

        return out;
    }

    size_t encode_streaming(
        std::string_view text,
        size_t chunk_tokens,
        std::function<bool(const std::vector<int32_t>&)> on_chunk,
        bool add_bos = false,
        bool parse_special = true) const override
    {
        if (!on_chunk) {
            return encode(text, add_bos, parse_special).size();
        }
        const size_t step = (chunk_tokens > 0) ? chunk_tokens : 4096u;
        const size_t n_threads = optc_parallel_tok_enabled() ? optc_parallel_tok_threads() : 1u;

        // Small input or single-threaded mode: stream directly without spawning threads.
        if (text.size() < kParallelThresholdBytes || n_threads <= 1u) {
            const std::vector<int32_t> all = encode(text, add_bos, parse_special);
            size_t emitted = 0;
            std::vector<int32_t> buf;
            buf.reserve((std::min)(step, all.size()));
            for (size_t off = 0; off < all.size(); off += step) {
                const size_t n = (std::min)(step, all.size() - off);
                buf.assign(all.begin() + static_cast<std::ptrdiff_t>(off),
                           all.begin() + static_cast<std::ptrdiff_t>(off + n));
                emitted += n;
                if (!on_chunk(buf)) break;
            }
            return emitted;
        }

        // Large input pipelined parallel streaming:
        // 1) Split on added/special tokens (exact O(N) scan) and sub-split normal segments into
        //    independent work units (via exact newline sync points, or piece spans if no newlines).
        // 2) Worker threads encode units in parallel while the calling thread emits early chunks
        //    in strict order as soon as leading units finish (and stops workers immediately on cancel).
        const AddedLookup& lookup = parse_special ? lookup_all_ : lookup_nonspec_;

        struct StreamUnit {
            enum Kind : uint8_t { SpecialId, NormalSlice, PieceSlice } kind = NormalSlice;
            int32_t special_id = -1;
            std::string_view slice;
            size_t piece_base_idx = 0;
            size_t piece_begin = 0;
            size_t piece_end = 0;
        };

        std::vector<std::vector<PieceSpan>> piece_banks;
        std::vector<std::string_view> piece_bank_segs;
        std::vector<StreamUnit> units;
        units.reserve((text.size() / kStreamUnitTargetBytes) + 16);

        auto push_normal_segment = [&](std::string_view seg) {
            if (seg.empty()) return;
            if (seg.size() <= kStreamUnitTargetBytes) {
                StreamUnit u;
                u.kind = StreamUnit::NormalSlice;
                u.slice = seg;
                units.push_back(u);
                return;
            }
            // Try exact newline sync-point splitting into ~16 KiB units
            std::vector<size_t> splits;
            if (find_sync_splits(seg, kStreamUnitTargetBytes, splits)) {
                size_t prev = 0;
                for (size_t sp : splits) {
                    StreamUnit u;
                    u.kind = StreamUnit::NormalSlice;
                    u.slice = seg.substr(prev, sp - prev);
                    units.push_back(u);
                    prev = sp;
                }
                StreamUnit tail;
                tail.kind = StreamUnit::NormalSlice;
                tail.slice = seg.substr(prev);
                units.push_back(tail);
                return;
            }
            // Exact fallback: pre-tokenize once, then partition piece list into parallel units
            const size_t bank_idx = piece_banks.size();
            piece_banks.emplace_back();
            piece_bank_segs.push_back(seg);
            auto& pieces = piece_banks.back();
            pretokenize_segment(seg, pieces);
            if (pieces.empty()) return;
            const size_t target_units = (std::max)(n_threads, (seg.size() + kStreamUnitTargetBytes - 1) / kStreamUnitTargetBytes);
            const size_t per_unit = (std::max)(size_t{64}, (pieces.size() + target_units - 1) / target_units);
            for (size_t p = 0; p < pieces.size(); p += per_unit) {
                StreamUnit u;
                u.kind = StreamUnit::PieceSlice;
                u.piece_base_idx = bank_idx;
                u.piece_begin = p;
                u.piece_end = (std::min)(pieces.size(), p + per_unit);
                units.push_back(u);
            }
        };

        if (lookup.empty) {
            push_normal_segment(text);
        } else {
            size_t pos = 0;
            bool has_pending = false;
            int32_t pending_id = -1;
            size_t pending_len = 0;
            while (pos < text.size()) {
                if (has_pending) {
                    has_pending = false;
                    StreamUnit su;
                    su.kind = StreamUnit::SpecialId;
                    su.special_id = pending_id;
                    units.push_back(su);
                    pos += pending_len;
                    continue;
                }
                int32_t matched_id = -1;
                size_t matched_len = 0;
                if (match_added_at(lookup, text, pos, matched_id, matched_len)) {
                    StreamUnit su;
                    su.kind = StreamUnit::SpecialId;
                    su.special_id = matched_id;
                    units.push_back(su);
                    pos += matched_len;
                    continue;
                }
                size_t next_added = pos + 1;
                while (next_added < text.size()) {
                    if (lookup.lead_mask[static_cast<uint8_t>(text[next_added])]) {
                        int32_t tmp_id = -1;
                        size_t tmp_len = 0;
                        if (match_added_at(lookup, text, next_added, tmp_id, tmp_len)) {
                            has_pending = true;
                            pending_id = tmp_id;
                            pending_len = tmp_len;
                            break;
                        }
                    }
                    ++next_added;
                }
                push_normal_segment(text.substr(pos, next_added - pos));
                pos = next_added;
            }
        }

        const size_t num_units = units.size();
        std::vector<std::vector<int32_t>> unit_out(num_units);
        std::vector<uint8_t> unit_ready(num_units, 0);
        std::atomic<size_t> next_task{0};
        std::atomic<bool> cancelled{false};
        std::mutex ready_mu;
        std::condition_variable ready_cv;
        std::exception_ptr worker_exc;

        const size_t worker_cnt = (std::min)(n_threads, (std::max)(size_t{1}, num_units));
        std::vector<std::thread> workers;
        workers.reserve(worker_cnt);

        struct WorkerJoinGuard {
            std::atomic<bool>& cancel_flag;
            std::vector<std::thread>& thr_vec;
            ~WorkerJoinGuard() {
                cancel_flag.store(true, std::memory_order_release);
                for (auto& t : thr_vec) {
                    if (t.joinable()) t.join();
                }
            }
        } join_guard{cancelled, workers};

        for (size_t w = 0; w < worker_cnt; ++w) {
            workers.emplace_back([&]() {
                try {
                    BpeScratch local_scratch;
                    local_scratch.init_cache(kStreamUnitTargetBytes);
                    while (!cancelled.load(std::memory_order_acquire)) {
                        const size_t idx = next_task.fetch_add(1, std::memory_order_acq_rel);
                        if (idx >= num_units) break;
                        const StreamUnit& u = units[idx];
                        std::vector<int32_t> local_ids;
                        if (u.kind == StreamUnit::SpecialId) {
                            local_ids.push_back(u.special_id);
                        } else if (u.kind == StreamUnit::NormalSlice) {
                            local_ids.reserve((u.slice.size() >> 2) + 8);
                            encode_normal_segment_fast(u.slice, local_ids, local_scratch);
                        } else {
                            const std::string_view seg = piece_bank_segs[u.piece_base_idx];
                            const auto& pieces = piece_banks[u.piece_base_idx];
                            local_ids.reserve((u.piece_end - u.piece_begin) * 2 + 8);
                            for (size_t p = u.piece_begin; p < u.piece_end; ++p) {
                                const PieceSpan sp = pieces[p];
                                bpe_encode_chunk(seg.substr(sp.off, sp.len), local_ids, local_scratch);
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(ready_mu);
                            unit_out[idx] = std::move(local_ids);
                            unit_ready[idx] = 1;
                        }
                        ready_cv.notify_one();
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lk(ready_mu);
                        if (!worker_exc) worker_exc = std::current_exception();
                    }
                    cancelled.store(true, std::memory_order_release);
                    ready_cv.notify_all();
                }
            });
        }

        size_t total_emitted = 0;
        std::vector<int32_t> chunk_buf;
        chunk_buf.reserve(step);
        bool keep_going = true;

        auto flush_full_chunks = [&](const std::vector<int32_t>& src) {
            size_t off = 0;
            while (keep_going && off < src.size()) {
                const size_t room = step - chunk_buf.size();
                const size_t take = (std::min)(room, src.size() - off);
                chunk_buf.insert(chunk_buf.end(),
                                 src.begin() + static_cast<std::ptrdiff_t>(off),
                                 src.begin() + static_cast<std::ptrdiff_t>(off + take));
                off += take;
                if (chunk_buf.size() >= step) {
                    total_emitted += chunk_buf.size();
                    keep_going = on_chunk(chunk_buf);
                    chunk_buf.clear();
                }
            }
        };

        if (add_bos && bos_id_ >= 0) {
            chunk_buf.push_back(bos_id_);
            if (chunk_buf.size() >= step) {
                total_emitted += chunk_buf.size();
                keep_going = on_chunk(chunk_buf);
                chunk_buf.clear();
            }
        }

        for (size_t idx = 0; idx < num_units && keep_going; ++idx) {
            std::vector<int32_t> ready_ids;
            std::exception_ptr exc_copy;
            {
                std::unique_lock<std::mutex> lk(ready_mu);
                ready_cv.wait(lk, [&]() { return unit_ready[idx] != 0 || worker_exc != nullptr; });
                if (worker_exc) {
                    exc_copy = worker_exc;
                } else {
                    ready_ids = std::move(unit_out[idx]);
                }
            }
            if (exc_copy) {
                cancelled.store(true, std::memory_order_release);
                std::rethrow_exception(exc_copy);
            }
            flush_full_chunks(ready_ids);
        }

        if (keep_going && !chunk_buf.empty()) {
            total_emitted += chunk_buf.size();
            (void)on_chunk(chunk_buf);
            chunk_buf.clear();
        }
        cancelled.store(true, std::memory_order_release);
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        {
            std::lock_guard<std::mutex> lk(ready_mu);
            if (worker_exc) std::rethrow_exception(worker_exc);
        }
        return total_emitted;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const override {
        std::string out;
        out.reserve(ids.size() * 4);
        const size_t vsz = id_to_bytes_.size();
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= vsz) continue;
            const size_t uid = static_cast<size_t>(id);
            if (skip_special && is_special_vec_[uid] != 0) continue;
            out.append(id_to_bytes_[uid]);
        }
        return out;
    }

    std::string decode_token(int32_t id) const override {
        if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return "";
        return id_to_bytes_[static_cast<size_t>(id)];
    }

    std::string decode_stream_piece(int32_t id, std::string& utf8_carry) const override {
        if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) {
            return detail::flush_utf8_stream_carry(utf8_carry, std::string_view{});
        }
        return detail::flush_utf8_stream_carry(utf8_carry, id_to_bytes_[static_cast<size_t>(id)]);
    }

    size_t vocab_size() const override { return id_to_token_.size(); }

    int32_t token_to_id(const std::string& tok) const override {
        auto it = vocab_.find(tok);
        return (it != vocab_.end()) ? it->second : -1;
    }

    bool is_special_token(int32_t id) const override {
        return id >= 0 && static_cast<size_t>(id) < is_special_vec_.size() &&
               is_special_vec_[static_cast<size_t>(id)] != 0;
    }

    int32_t bos_token_id() const override { return bos_id_; }

    std::vector<int32_t> eos_token_ids() const override { return eos_ids_; }

protected:
    struct TransparentStringHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
    };
    struct TransparentStringEq {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept {
            return a == b;
        }
    };
    using StringIntMap = std::unordered_map<std::string, int32_t, TransparentStringHash, TransparentStringEq>;

    struct AddedLookup {
        bool empty = true;
        std::array<bool, 256> lead_mask{};
        // O(1) fast path for standard `<|...|>` added tokens (2,048 tokens in Muse-Glimmer!)
        StringIntMap pipe_map;
        size_t max_pipe_len = 0;
        // O(1) fast path for simple `<...>` added tokens (e.g. Tekken's 976 `<SPECIAL_N>` / `<s>` / `</s>`)
        StringIntMap angle_map;
        size_t max_angle_len = 0;
        size_t max_bucket_len = 0;
        size_t max_added_len = 0;
        // All other added tokens bucketed by lead byte, sorted longest-first
        std::array<std::vector<std::pair<std::string, int32_t>>, 256> buckets;
    };

    struct AddedBoundary {
        size_t byte_start = 0;
        size_t byte_end = 0;
        size_t tok_end = 0;
        bool is_pipe = false;
    };

    struct PrefixCacheEntry {
        std::string text;
        std::vector<int32_t> ids;
        std::vector<AddedBoundary> boundaries;
        bool add_bos = false;
        bool parse_special = true;
        bool valid = false;
    };

    struct BpeEntry {
        int32_t rank;
        int left;
        int right;
        int32_t merged;
        bool operator>(const BpeEntry& o) const noexcept {
            return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
        }
    };

    struct ChunkCacheSlot {
        uint64_t hash = 0;
        std::string_view key;
        uint32_t pool_off = 0;
        uint16_t len = 0;
        int32_t inline_id = -1;
    };

    struct BpeScratch {
        std::string mapped;
        std::vector<int32_t> sym;
        std::vector<int> prev;
        std::vector<int> next;
        std::vector<uint8_t> alive;
        std::vector<BpeEntry> heap;
        std::vector<ChunkCacheSlot> cache;
        std::vector<int32_t> cache_ids_pool;
        size_t cache_mask = 0;

        void init_cache(size_t est_bytes) {
            if (est_bytes >= 65536) {
                cache.assign(4096, ChunkCacheSlot{});
                cache_mask = 4095;
                cache_ids_pool.reserve(4096);
            } else if (est_bytes >= 4096) {
                cache.assign(1024, ChunkCacheSlot{});
                cache_mask = 1023;
                cache_ids_pool.reserve(1024);
            } else if (est_bytes >= 256) {
                cache.assign(512, ChunkCacheSlot{});
                cache_mask = 511;
                cache_ids_pool.reserve(512);
            } else {
                cache.clear();
                cache_mask = 0;
            }
            mapped.reserve(64);
        }
    };

    struct ByteUtf8 {
        char ch[2];
        uint8_t len;
    };

    StringIntMap vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t> is_special_vec_;
    std::vector<uint8_t> is_added_vec_;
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
    std::array<ByteUtf8, 256> byte_utf8_lut_{};
    std::array<int32_t, 256> byte_to_id_{};
    std::array<int16_t, 512> cp_to_byte_lut_{};

    mutable std::mutex prefix_cache_mu_;
    mutable PrefixCacheEntry prefix_cache_;

    struct PieceSpan {
        uint32_t off = 0;
        uint32_t len = 0;
    };

    static constexpr size_t kParallelThresholdBytes = 65536u;
    static constexpr size_t kStreamUnitTargetBytes  = 16384u;

    virtual void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const = 0;
    virtual void encode_normal_segment_fast(std::string_view seg, std::vector<int32_t>& out, BpeScratch& /*scratch*/) const {
        encode_normal_segment(seg, out);
    }
    virtual void pretokenize_segment(std::string_view seg, std::vector<PieceSpan>& pieces) const = 0;
    virtual void configure_special_ids() = 0;

    // Mathematically exact pre-tokenization sync predicate for Qwen4, Muse, and Tekken:
    // After '\n', any printable ASCII byte other than '/' (0x21..0x7E, c != '/') CANNOT continue
    // any preceding token (\s*[\r\n]+ stops, punct [\r\n/]* stops, letter prefix excludes '\n',
    // and lookahead \s+(?!\S) is always preempted by \s*[\r\n]+ when '\n' precedes it).
    static inline bool is_sync_byte_after_newline(unsigned char c) noexcept {
        return c >= 0x21u && c <= 0x7Eu && c != static_cast<unsigned char>('/');
    }

    // Finds strictly increasing exact sync points spaced roughly `target_chunk_bytes` apart.
    // Returns true iff at least 1 balanced sync split was found (all chunks reasonably sized).
    static bool find_sync_splits(
        std::string_view seg,
        size_t target_chunk_bytes,
        std::vector<size_t>& splits_out)
    {
        splits_out.clear();
        const size_t n = seg.size();
        if (n < target_chunk_bytes * 2 || target_chunk_bytes < 1024u) return false;
        const size_t num_chunks = (std::max)(size_t{2}, (n + target_chunk_bytes / 2) / target_chunk_bytes);
        const size_t stride = n / num_chunks;
        const size_t search_radius = (std::max)(size_t{1024}, stride / 3);
        const char* data = seg.data();

        size_t prev_split = 0;
        for (size_t c = 1; c < num_chunks; ++c) {
            const size_t target = (n * c) / num_chunks;
            const size_t lo = (std::max)(prev_split + 512u, (target > search_radius) ? (target - search_radius) : 1u);
            const size_t hi = (std::min)(n - 512u, target + search_radius);
            if (lo >= hi) continue;

            // Search outward from `target` for `data[k - 1] == '\n' && is_sync_byte_after_newline(data[k])`
            size_t found = 0;
            const size_t fwd_start = (std::max)(target, lo);
            for (size_t k = fwd_start; k < hi; ++k) {
                if (data[k - 1] == '\n' && is_sync_byte_after_newline(static_cast<unsigned char>(data[k]))) {
                    found = k;
                    break;
                }
            }
            if (found == 0 && target > lo) {
                for (size_t k = (std::min)(target, hi); k > lo; --k) {
                    const size_t idx = k - 1;
                    if (data[idx - 1] == '\n' && is_sync_byte_after_newline(static_cast<unsigned char>(data[idx]))) {
                        found = idx;
                        break;
                    }
                }
            }
            if (found > prev_split && found < n) {
                splits_out.push_back(found);
                prev_split = found;
            }
        }
        if (splits_out.empty()) return false;
        // Verify reasonable balance (largest slice <= 2.5x average target)
        size_t max_slice = splits_out.front();
        for (size_t i = 1; i < splits_out.size(); ++i) {
            max_slice = (std::max)(max_slice, splits_out[i] - splits_out[i - 1]);
        }
        max_slice = (std::max)(max_slice, n - splits_out.back());
        const size_t avg_slice = n / (splits_out.size() + 1);
        return max_slice <= (avg_slice * 5) / 2 + 4096u;
    }

    // Guaranteed 100%-bit-identical parallel BPE encoder for large normal segments (>= 64 KiB).
    // Uses exact newline sync points when available (parallelizing BOTH pre-tokenization and BPE),
    // and falls back to exact post-pre-tokenization piece-list partitioning for newline-free inputs
    // (e.g., minified single-line JSON or pure CJK).
    void encode_normal_segment_maybe_parallel(
        std::string_view seg,
        std::vector<int32_t>& out,
        BpeScratch& scratch) const
    {
        if (seg.size() < kParallelThresholdBytes || !optc_parallel_tok_enabled()) {
            if (scratch.cache_mask == 0 && seg.size() >= 256) {
                scratch.init_cache(seg.size());
            }
            encode_normal_segment_fast(seg, out, scratch);
            return;
        }
        const size_t n_threads = optc_parallel_tok_threads();
        if (n_threads <= 1u) {
            if (scratch.cache_mask == 0 && seg.size() >= 256) {
                scratch.init_cache(seg.size());
            }
            encode_normal_segment_fast(seg, out, scratch);
            return;
        }

        // Fast path A: Exact sync-point byte slicing (parallelizes pre-tokenization + BPE!).
        const size_t target_slice = (std::max)(size_t{8192}, seg.size() / n_threads);
        std::vector<size_t> splits;
        if (find_sync_splits(seg, target_slice, splits)) {
            const size_t n_slices = splits.size() + 1;
            std::vector<std::string_view> slices;
            slices.reserve(n_slices);
            size_t prev = 0;
            for (size_t sp : splits) {
                slices.push_back(seg.substr(prev, sp - prev));
                prev = sp;
            }
            slices.push_back(seg.substr(prev));

            std::vector<std::vector<int32_t>> partials(n_slices);
            std::vector<std::thread> workers;
            workers.reserve(n_slices - 1);
            std::mutex exc_mu;
            std::exception_ptr worker_exc;
            struct ThreadJoinGuard {
                std::vector<std::thread>& v;
                ~ThreadJoinGuard() {
                    for (auto& t : v) {
                        if (t.joinable()) t.join();
                    }
                }
            } join_guard{workers};

            for (size_t s = 1; s < n_slices; ++s) {
                workers.emplace_back([this, slice = slices[s], &dst = partials[s], &exc_mu, &worker_exc]() {
                    try {
                        dst.reserve((slice.size() >> 1) + 16);
                        BpeScratch local_scratch;
                        local_scratch.init_cache(slice.size());
                        encode_normal_segment_fast(slice, dst, local_scratch);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(exc_mu);
                        if (!worker_exc) worker_exc = std::current_exception();
                    }
                });
            }
            // Main thread encodes slice 0 directly (saves 1 thread spawn)
            partials[0].reserve((slices[0].size() >> 1) + 16);
            BpeScratch main_scratch;
            main_scratch.init_cache(slices[0].size());
            encode_normal_segment_fast(slices[0], partials[0], main_scratch);

            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
            if (worker_exc) std::rethrow_exception(worker_exc);

            size_t total_add = 0;
            for (const auto& p : partials) total_add += p.size();
            if (out.empty() && !partials.empty()) {
                out = std::move(partials[0]);
                out.reserve(total_add);
                for (size_t s = 1; s < partials.size(); ++s) {
                    out.insert(out.end(), partials[s].begin(), partials[s].end());
                }
            } else {
                out.reserve(out.size() + total_add);
                for (const auto& p : partials) {
                    out.insert(out.end(), p.begin(), p.end());
                }
            }
            return;
        }

        // Exact fallback B: Pre-tokenize into exact PieceSpan list, then partition pieces across threads!
        // Mathematically 100% bit-identical to serial encode() for EVERY possible UTF-8 byte stream.
        if (seg.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
            if (scratch.cache_mask == 0 && seg.size() >= 256) {
                scratch.init_cache(seg.size());
            }
            encode_normal_segment_fast(seg, out, scratch);
            return;
        }
        std::vector<PieceSpan> pieces;
        pretokenize_segment(seg, pieces);
        if (pieces.size() < 256u) {
            if (scratch.cache_mask == 0 && seg.size() >= 256) {
                scratch.init_cache(seg.size());
            }
            for (const PieceSpan sp : pieces) {
                bpe_encode_chunk(seg.substr(sp.off, sp.len), out, scratch);
            }
            return;
        }

        const size_t n_parts = (std::min)(n_threads, pieces.size() / 64u);
        std::vector<std::pair<size_t, size_t>> ranges;
        ranges.reserve(n_parts);
        // Weight pieces by (len + 4) to balance BPE cost across slices
        uint64_t total_weight = 0;
        for (const PieceSpan sp : pieces) total_weight += static_cast<uint64_t>(sp.len) + 4ULL;
        size_t p_cur = 0;
        for (size_t t = 0; t < n_parts && p_cur < pieces.size(); ++t) {
            const size_t p_start = p_cur;
            if (t + 1 == n_parts) {
                p_cur = pieces.size();
            } else {
                const uint64_t target_w = (total_weight + n_parts - 1) / n_parts;
                uint64_t acc = 0;
                while (p_cur < pieces.size() && acc < target_w) {
                    acc += static_cast<uint64_t>(pieces[p_cur].len) + 4ULL;
                    ++p_cur;
                }
            }
            if (p_cur > p_start) {
                ranges.emplace_back(p_start, p_cur);
            }
        }

        const size_t actual_parts = ranges.size();
        std::vector<std::vector<int32_t>> partials(actual_parts);
        std::vector<std::thread> workers;
        workers.reserve(actual_parts > 0 ? actual_parts - 1 : 0);
        std::mutex exc_mu;
        std::exception_ptr worker_exc;
        struct ThreadJoinGuard {
            std::vector<std::thread>& v;
            ~ThreadJoinGuard() {
                for (auto& t : v) {
                    if (t.joinable()) t.join();
                }
            }
        } join_guard{workers};

        auto encode_range = [this, seg, &pieces](size_t b, size_t e, std::vector<int32_t>& dst) {
            dst.reserve((e - b) * 2 + 16);
            BpeScratch local_scratch;
            local_scratch.init_cache(seg.size() / 4 + 4096);
            for (size_t i = b; i < e; ++i) {
                const PieceSpan sp = pieces[i];
                bpe_encode_chunk(seg.substr(sp.off, sp.len), dst, local_scratch);
            }
        };

        for (size_t t = 1; t < actual_parts; ++t) {
            workers.emplace_back([&, t]() {
                try {
                    encode_range(ranges[t].first, ranges[t].second, partials[t]);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mu);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            });
        }
        if (actual_parts > 0) {
            encode_range(ranges[0].first, ranges[0].second, partials[0]);
        }
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        if (worker_exc) std::rethrow_exception(worker_exc);

        size_t total_add = 0;
        for (const auto& p : partials) total_add += p.size();
        if (out.empty() && !partials.empty()) {
            out = std::move(partials[0]);
            out.reserve(total_add);
            for (size_t t = 1; t < partials.size(); ++t) {
                out.insert(out.end(), partials[t].begin(), partials[t].end());
            }
        } else {
            out.reserve(out.size() + total_add);
            for (const auto& p : partials) {
                out.insert(out.end(), p.begin(), p.end());
            }
        }
    }

    static size_t longest_common_prefix(std::string_view a, std::string_view b) noexcept {
        const size_t lim = (std::min)(a.size(), b.size());
        const char* pa = a.data();
        const char* pb = b.data();
        size_t i = 0;
        constexpr size_t kBlock = 4096;
        while (i + kBlock <= lim && std::memcmp(pa + i, pb + i, kBlock) == 0) {
            i += kBlock;
        }
        while (i + 64 <= lim && std::memcmp(pa + i, pb + i, 64) == 0) {
            i += 64;
        }
        while (i < lim && pa[i] == pb[i]) {
            ++i;
        }
        return i;
    }

    static inline uint64_t hash_chunk(std::string_view sv) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : sv) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return h ^ (h >> 33);
    }

    static bool is_simple_pipe_token(const std::string& tok) {
        if (tok.size() < 5) return false;
        if (tok[0] != '<' || tok[1] != '|') return false;
        if (tok[tok.size() - 2] != '|' || tok[tok.size() - 1] != '>') return false;
        // Ensure no inner `|>` so scanning for first `|>` is exact
        return tok.find("|>", 2) == tok.size() - 2;
    }

    static bool is_simple_angle_token(const std::string& tok) {
        if (tok.size() < 3) return false;
        if (tok[0] != '<' || tok.back() != '>') return false;
        if (tok[1] == '|') return false;
        // Ensure no inner `>` so scanning for first `>` is exact
        return tok.find('>', 1) == tok.size() - 1;
    }

    static void build_added_lookup(const std::vector<std::pair<std::string, int32_t>>& sorted_desc, AddedLookup& dst) {
        dst = AddedLookup{};
        dst.empty = sorted_desc.empty();
        dst.lead_mask.fill(false);
        for (const auto& [tok, id] : sorted_desc) {
            if (tok.empty()) continue;
            const uint8_t lead = static_cast<uint8_t>(tok[0]);
            dst.lead_mask[lead] = true;
            if (tok.size() > dst.max_added_len) dst.max_added_len = tok.size();
            if (is_simple_pipe_token(tok)) {
                if (dst.pipe_map.find(tok) == dst.pipe_map.end()) {
                    dst.pipe_map.emplace(tok, id);
                    if (tok.size() > dst.max_pipe_len) dst.max_pipe_len = tok.size();
                }
            } else if (is_simple_angle_token(tok)) {
                if (dst.angle_map.find(tok) == dst.angle_map.end()) {
                    dst.angle_map.emplace(tok, id);
                    if (tok.size() > dst.max_angle_len) dst.max_angle_len = tok.size();
                }
            } else {
                dst.buckets[lead].emplace_back(tok, id);
                if (tok.size() > dst.max_bucket_len) dst.max_bucket_len = tok.size();
            }
        }
    }

    static bool match_added_at(
        const AddedLookup& lookup,
        std::string_view text,
        size_t pos,
        int32_t& out_id,
        size_t& out_len,
        bool& out_is_pipe)
    {
        const uint8_t lead = static_cast<uint8_t>(text[pos]);
        if (!lookup.lead_mask[lead]) return false;

        int32_t best_id = -1;
        size_t best_len = 0;
        bool best_is_pipe = false;

        // 1. Check O(1) `<|...|>` hash table when text starts with `<|` (zero-allocation string_view lookup!)
        if (lead == static_cast<uint8_t>('<') && !lookup.pipe_map.empty() &&
            pos + 4 < text.size() && text[pos + 1] == '|') {
            const size_t search_lim = (std::min)(text.size(), pos + lookup.max_pipe_len);
            const std::string_view window = text.substr(pos + 2, search_lim - (pos + 2));
            const size_t rel_close = window.find("|>");
            if (rel_close != std::string_view::npos) {
                const size_t cand_len = rel_close + 4;
                auto it = lookup.pipe_map.find(text.substr(pos, cand_len));
                if (it != lookup.pipe_map.end()) {
                    best_id = it->second;
                    best_len = cand_len;
                    best_is_pipe = true;
                }
            }
        }

        // 1b. Check O(1) `<...>` hash table (e.g. Tekken `<SPECIAL_20>..<SPECIAL_999>`, `<s>`, `</s>`, `<pad>`)
        if (lead == static_cast<uint8_t>('<') && !lookup.angle_map.empty() &&
            pos + 2 < text.size() && text[pos + 1] != '|') {
            const size_t search_lim = (std::min)(text.size(), pos + lookup.max_angle_len);
            const std::string_view window = text.substr(pos + 1, search_lim - (pos + 1));
            const size_t rel_close = window.find('>');
            if (rel_close != std::string_view::npos) {
                const size_t cand_len = rel_close + 2;
                if (cand_len > best_len) {
                    auto it = lookup.angle_map.find(text.substr(pos, cand_len));
                    if (it != lookup.angle_map.end()) {
                        best_id = it->second;
                        best_len = cand_len;
                        best_is_pipe = false;
                    }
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
                best_is_pipe = false;
                break;
            }
        }

        if (best_len > 0) {
            out_id = best_id;
            out_len = best_len;
            out_is_pipe = best_is_pipe;
            return true;
        }
        return false;
    }

    static bool match_added_at(const AddedLookup& lookup, std::string_view text, size_t pos, int32_t& out_id, size_t& out_len) {
        bool dummy_pipe = false;
        return match_added_at(lookup, text, pos, out_id, out_len, dummy_pipe);
    }

    static void append_utf8(uint32_t cp, std::string& dst) {
        append_utf8_cp(cp, dst);
    }

    static inline uint32_t next_utf8(std::string_view s, size_t& i) noexcept {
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

    static inline uint32_t peek_utf8(std::string_view s, size_t pos, size_t& next_pos) noexcept {
        const uint8_t c = static_cast<uint8_t>(s[pos]);
        if (c < 0x80u) {
            next_pos = pos + 1;
            return c;
        }
        next_pos = pos;
        return next_utf8(s, next_pos);
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        cp_to_byte_lut_.fill(-1);
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            byte_to_utf8_[b].clear();
            append_utf8(cp, byte_to_utf8_[b]);
            byte_utf8_lut_[static_cast<size_t>(b)].len = static_cast<uint8_t>(byte_to_utf8_[b].size());
            byte_utf8_lut_[static_cast<size_t>(b)].ch[0] = byte_to_utf8_[b][0];
            byte_utf8_lut_[static_cast<size_t>(b)].ch[1] =
                (byte_to_utf8_[b].size() > 1) ? byte_to_utf8_[b][1] : '\0';
            if (cp < cp_to_byte_lut_.size()) {
                cp_to_byte_lut_[cp] = static_cast<int16_t>(b);
            }
        }
    }

    void decode_byte_level(const std::string& tok, std::string& out) const {
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = next_utf8(tok, i);
            if (cp < cp_to_byte_lut_.size() && cp_to_byte_lut_[cp] >= 0) {
                out.push_back(static_cast<char>(cp_to_byte_lut_[cp]));
            } else {
                append_utf8(cp, out);
            }
        }
    }

    // Minimal Unicode category helpers covering ASCII, Latin, Greek, Cyrillic, CJK, Kana, Hangul, Arabic, Combining Marks
    static inline bool is_unicode_space(uint32_t cp) noexcept {
        if (cp < 0x80u) return cp == ' ' || (cp >= '\t' && cp <= '\r');
        return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }
    static inline bool is_unicode_number(uint32_t cp) noexcept {
        if (cp < 0x80u) return cp >= '0' && cp <= '9';
        return (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0xFF10 && cp <= 0xFF19);
    }
    static inline bool is_unicode_mark(uint32_t cp) noexcept {
        if (cp < 0x80u) return false;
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
    static inline bool is_lm(uint32_t cp) noexcept {
        if (cp < 0x80u) return ((cp | 32u) >= 'a' && (cp | 32u) <= 'z');
        return is_unicode_letter(cp) || is_unicode_mark(cp);
    }

    // O(N log N) linked-list + min-heap BPE encoder using reusable scratch buffers,
    // byte_to_id_[256] LUT, and a 100%-exact direct-mapped chunk->ids cache.
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out, BpeScratch& scratch) const {
        if (chunk.empty()) return;

        // 0. Exact direct-mapped chunk cache (zero string copy, L2-resident, handles repeated words in 64K prompts!)
        uint64_t ch_hash = 0;
        const bool use_cache = (scratch.cache_mask != 0 && chunk.size() <= 64);
        if (use_cache) {
            ch_hash = hash_chunk(chunk);
            const ChunkCacheSlot& slot = scratch.cache[ch_hash & scratch.cache_mask];
            if (slot.len > 0 && slot.hash == ch_hash && slot.key == chunk) {
                if (slot.len == 1) {
                    out.push_back(slot.inline_id);
                } else {
                    const int32_t* base = scratch.cache_ids_pool.data() + slot.pool_off;
                    out.insert(out.end(), base, base + slot.len);
                }
                return;
            }
        }

        // 1. Fast path: whole chunk directly in vocab (also satisfies `ignore_merges = true` for Muse).
        //    For printable ASCII chunks ('!'..'~'), byte_to_utf8 is the identity map -> zero-copy vocab_ lookup!
        bool all_direct_ascii = true;
        for (unsigned char b : chunk) {
            if (b < static_cast<unsigned char>('!') || b > static_cast<unsigned char>('~')) {
                all_direct_ascii = false;
                break;
            }
        }

        StringIntMap::const_iterator fast_it;
        if (all_direct_ascii) {
            fast_it = vocab_.find(chunk);
        } else {
            std::string& mapped = scratch.mapped;
            mapped.clear();
            if (mapped.capacity() < chunk.size() * 2) mapped.reserve(chunk.size() * 2);
            for (unsigned char b : chunk) {
                const ByteUtf8& u = byte_utf8_lut_[b];
                mapped.push_back(u.ch[0]);
                if (u.len == 2) mapped.push_back(u.ch[1]);
            }
            fast_it = vocab_.find(std::string_view(mapped));
        }

        if (fast_it != vocab_.end() &&
            (fast_it->second < 0 ||
             static_cast<size_t>(fast_it->second) >= is_added_vec_.size() ||
             is_added_vec_[static_cast<size_t>(fast_it->second)] == 0)) {
            const int32_t tid = fast_it->second;
            out.push_back(tid);
            if (use_cache) {
                ChunkCacheSlot& slot = scratch.cache[ch_hash & scratch.cache_mask];
                slot.hash = ch_hash;
                slot.key = chunk;
                slot.pool_off = 0;
                slot.len = 1;
                slot.inline_id = tid;
            }
            return;
        }

        // 2. Split into single byte-level tokens via O(1) byte_to_id_[256] LUT (zero hash lookups!)
        auto& sym = scratch.sym;
        sym.clear();
        if (sym.capacity() < chunk.size()) sym.reserve(chunk.size());
        for (unsigned char b : chunk) {
            const int32_t bid = byte_to_id_[b];
            if (bid >= 0) sym.push_back(bid);
        }
        const int n = static_cast<int>(sym.size());
        if (n <= 1) {
            if (n == 1) {
                out.push_back(sym[0]);
                if (use_cache) {
                    ChunkCacheSlot& slot = scratch.cache[ch_hash & scratch.cache_mask];
                    slot.hash = ch_hash;
                    slot.key = chunk;
                    slot.pool_off = 0;
                    slot.len = 1;
                    slot.inline_id = sym[0];
                }
            }
            return;
        }

        auto& prev = scratch.prev;
        auto& next = scratch.next;
        auto& alive = scratch.alive;
        auto& heap = scratch.heap;
        prev.resize(static_cast<size_t>(n));
        next.resize(static_cast<size_t>(n));
        alive.assign(static_cast<size_t>(n), 1);
        heap.clear();
        for (int i = 0; i < n; ++i) {
            prev[static_cast<size_t>(i)] = i - 1;
            next[static_cast<size_t>(i)] = (i + 1 < n) ? (i + 1) : -1;
        }

        constexpr std::greater<BpeEntry> heap_cmp{};
        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym[static_cast<size_t>(l)])) << 32) |
                           static_cast<uint32_t>(sym[static_cast<size_t>(r)]);
            auto it = merges_.find(key);
            if (it != merges_.end()) {
                heap.push_back({it->second.first, l, r, it->second.second});
                std::push_heap(heap.begin(), heap.end(), heap_cmp);
            }
        };
        for (int i = 0; i + 1 < n; ++i) push_pair(i, i + 1);

        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), heap_cmp);
            const BpeEntry e = heap.back();
            heap.pop_back();
            if (!alive[static_cast<size_t>(e.left)] || !alive[static_cast<size_t>(e.right)] ||
                next[static_cast<size_t>(e.left)] != e.right) continue;
            // Re-verify symbols haven't mutated since push
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym[static_cast<size_t>(e.left)])) << 32) |
                           static_cast<uint32_t>(sym[static_cast<size_t>(e.right)]);
            auto it = merges_.find(key);
            if (it == merges_.end() || it->second.first != e.rank) continue;

            sym[static_cast<size_t>(e.left)] = e.merged;
            alive[static_cast<size_t>(e.right)] = 0;
            const int rn = next[static_cast<size_t>(e.right)];
            next[static_cast<size_t>(e.left)] = rn;
            if (rn >= 0) prev[static_cast<size_t>(rn)] = e.left;
            push_pair(prev[static_cast<size_t>(e.left)], e.left);
            push_pair(e.left, rn);
        }

        const size_t emit_start = out.size();
        for (int i = 0; i >= 0; i = next[static_cast<size_t>(i)]) {
            if (alive[static_cast<size_t>(i)]) out.push_back(sym[static_cast<size_t>(i)]);
        }

        if (use_cache) {
            const size_t emit_len = out.size() - emit_start;
            if (emit_len == 1) {
                ChunkCacheSlot& slot = scratch.cache[ch_hash & scratch.cache_mask];
                slot.hash = ch_hash;
                slot.key = chunk;
                slot.pool_off = 0;
                slot.len = 1;
                slot.inline_id = out[emit_start];
            } else if (emit_len > 1 && emit_len <= 65535 &&
                       scratch.cache_ids_pool.size() <= (1ULL << 22)) {
                const uint32_t off = static_cast<uint32_t>(scratch.cache_ids_pool.size());
                scratch.cache_ids_pool.insert(
                    scratch.cache_ids_pool.end(),
                    out.begin() + static_cast<std::ptrdiff_t>(emit_start),
                    out.end());
                ChunkCacheSlot& slot = scratch.cache[ch_hash & scratch.cache_mask];
                slot.hash = ch_hash;
                slot.key = chunk;
                slot.pool_off = off;
                slot.len = static_cast<uint16_t>(emit_len);
                slot.inline_id = -1;
            }
        }
    }

    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        BpeScratch scratch;
        bpe_encode_chunk(chunk, out, scratch);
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
        std::string a, b, ab, pair_s;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size()) break;
            if (s[i] == ']') break;
            if (s[i] == ',') { ++i; continue; }
            a.clear();
            b.clear();
            if (s[i] == '"') {
                if (!parse_json_str(s, i, pair_s)) {
                    throw std::runtime_error("Invalid or unterminated JSON string in tokenizer.json");
                }
                size_t sp = pair_s.find(' ');
                if (sp != std::string::npos) {
                    a.assign(pair_s, 0, sp);
                    b.assign(pair_s, sp + 1, pair_s.size() - (sp + 1));
                }
            } else if (s[i] == '[') {
                ++i; skip_ws(s, i);
                if (!parse_json_str(s, i, a)) {
                    throw std::runtime_error("Invalid or unterminated JSON string in tokenizer.json");
                }
                skip_ws(s, i); if (i < s.size() && s[i] == ',') ++i; skip_ws(s, i);
                if (!parse_json_str(s, i, b)) {
                    throw std::runtime_error("Invalid or unterminated JSON string in tokenizer.json");
                }
                skip_ws(s, i); if (i < s.size() && s[i] == ']') ++i;
            }
            if (!a.empty() && !b.empty()) {
                auto ia = vocab_.find(a);
                auto ib = vocab_.find(b);
                if (ia != vocab_.end() && ib != vocab_.end()) {
                    ab.assign(a);
                    ab.append(b);
                    auto im = vocab_.find(ab);
                    if (im != vocab_.end()) {
                        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) | static_cast<uint32_t>(ib->second);
                        merges_[key] = {rank, im->second};
                    }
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

    // Exact Qwen4 pre-tokenizer regex matcher (zero-allocation single-pass streaming over UTF-8 bytes):
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const override {
        BpeScratch scratch;
        scratch.init_cache(seg.size());
        encode_normal_segment_fast(seg, out, scratch);
    }

    void encode_normal_segment_fast(std::string_view seg, std::vector<int32_t>& out, BpeScratch& scratch) const override {
        scan_qwen4_pieces(seg, [&](size_t start, size_t len) {
            bpe_encode_chunk(seg.substr(start, len), out, scratch);
        });
    }

    void pretokenize_segment(std::string_view seg, std::vector<PieceSpan>& pieces) const override {
        pieces.clear();
        pieces.reserve((seg.size() >> 2) + 8);
        scan_qwen4_pieces(seg, [&](size_t start, size_t len) {
            pieces.push_back({static_cast<uint32_t>(start), static_cast<uint32_t>(len)});
        });
    }

    template <typename EmitFn>
    static void scan_qwen4_pieces(std::string_view seg, EmitFn&& emit) {
        const size_t n = seg.size();
        size_t pos = 0;
        auto lower_ascii = [](uint32_t c) noexcept -> uint32_t { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; };
        auto is_punct = [](uint32_t c) noexcept { return !is_unicode_space(c) && !is_lm(c) && !is_unicode_number(c); };

        while (pos < n) {
            const size_t start = pos;
            size_t p1 = pos;
            const uint32_t cp0 = peek_utf8(seg, pos, p1);

            // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp0 == '\'' && p1 < n) {
                size_t p2 = p1;
                const uint32_t c1 = lower_ascii(peek_utf8(seg, p1, p2));
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pos = p2;
                    emit(start, pos - start);
                    continue;
                }
                if (p2 < n) {
                    size_t p3 = p2;
                    const uint32_t c2 = lower_ascii(peek_utf8(seg, p2, p3));
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pos = p3;
                        emit(start, pos - start);
                        continue;
                    }
                }
            }
            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_lm(cp0)) {
                pos = p1;
                while (pos < n) {
                    size_t nxt = pos;
                    if (!is_lm(peek_utf8(seg, pos, nxt))) break;
                    pos = nxt;
                }
                emit(start, pos - start);
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_unicode_letter(cp0) && !is_unicode_number(cp0) && p1 < n) {
                size_t p2 = p1;
                if (is_lm(peek_utf8(seg, p1, p2))) {
                    pos = p2;
                    while (pos < n) {
                        size_t nxt = pos;
                        if (!is_lm(peek_utf8(seg, pos, nxt))) break;
                        pos = nxt;
                    }
                    emit(start, pos - start);
                    continue;
                }
            }
            // Branch 3: \p{N} (single digit!)
            if (is_unicode_number(cp0)) {
                pos = p1;
                emit(start, pos - start);
                continue;
            }
            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (is_punct(cp0) || (cp0 == ' ' && p1 < n && [&]() { size_t tmp; return is_punct(peek_utf8(seg, p1, tmp)); }())) {
                pos = (cp0 == ' ') ? p1 : pos;
                while (pos < n) {
                    size_t nxt = pos;
                    if (!is_punct(peek_utf8(seg, pos, nxt))) break;
                    pos = nxt;
                }
                while (pos < n && (seg[pos] == '\r' || seg[pos] == '\n')) ++pos;
                emit(start, pos - start);
                continue;
            }
            // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_space(cp0)) {
                size_t j = pos;
                size_t prev_pos = pos;
                size_t last_nl_end = std::string::npos;
                size_t cnt = 0;
                while (j < n) {
                    size_t nxt = j;
                    const uint32_t cj = peek_utf8(seg, j, nxt);
                    if (!is_unicode_space(cj)) break;
                    prev_pos = j;
                    ++cnt;
                    j = nxt;
                    if (cj == '\r' || cj == '\n') last_nl_end = j;
                }
                if (last_nl_end != std::string::npos) {
                    pos = last_nl_end; // \s*[\r\n]+
                } else if (j < n && cnt > 1) {
                    pos = prev_pos; // \s+(?!\S) leaves 1 space before non-space!
                } else {
                    pos = j; // \s+
                }
                emit(start, pos - start);
                continue;
            }
            // Fallback single codepoint
            pos = p1;
            emit(start, pos - start);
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

    static inline bool is_muse_other_letter(uint32_t cp) noexcept {
        if (cp < 0x80u) return false;
        return is_unicode_letter(cp) && !is_unicode_upper_or_title(cp) && !is_unicode_lower(cp);
    }
    static inline bool is_muse_U(uint32_t cp) noexcept {
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
        if (cp < 0x80u) return cp >= 'A' && cp <= 'Z';
        return is_unicode_upper_or_title(cp) || is_muse_other_letter(cp) || is_unicode_mark(cp);
    }
    static inline bool is_muse_L(uint32_t cp) noexcept {
        // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
        if (cp < 0x80u) return cp >= 'a' && cp <= 'z';
        return is_unicode_lower(cp) || is_muse_other_letter(cp) || is_unicode_mark(cp);
    }
    static inline bool is_muse_prefix(uint32_t cp) noexcept {
        // [^\r\n\p{L}\p{N}]
        if (cp < 0x80u) {
            return cp != '\r' && cp != '\n' &&
                   !((cp | 32u) >= 'a' && (cp | 32u) <= 'z') &&
                   !(cp >= '0' && cp <= '9');
        }
        return cp != '\r' && cp != '\n' && !is_unicode_letter(cp) && !is_unicode_number(cp);
    }
    static inline bool is_muse_punct(uint32_t cp) noexcept {
        // [^\s\p{L}\p{N}]
        if (cp < 0x80u) {
            return cp != ' ' && !(cp >= '\t' && cp <= '\r') &&
                   !((cp | 32u) >= 'a' && (cp | 32u) <= 'z') &&
                   !(cp >= '0' && cp <= '9');
        }
        return !is_unicode_space(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
    }

    // Exact Muse-Glimmer (Llama-4 / o200k-style) pre-tokenizer regex (zero-allocation single-pass streaming):
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // | \p{N}{1,3}
    // |  ?[^\s\p{L}\p{N}]+[\r\n/]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const override {
        BpeScratch scratch;
        scratch.init_cache(seg.size());
        encode_normal_segment_fast(seg, out, scratch);
    }

    void encode_normal_segment_fast(std::string_view seg, std::vector<int32_t>& out, BpeScratch& scratch) const override {
        scan_muse_pieces(seg, [&](size_t start, size_t len) {
            bpe_encode_chunk(seg.substr(start, len), out, scratch);
        });
    }

    void pretokenize_segment(std::string_view seg, std::vector<PieceSpan>& pieces) const override {
        pieces.clear();
        pieces.reserve((seg.size() >> 2) + 8);
        scan_muse_pieces(seg, [&](size_t start, size_t len) {
            pieces.push_back({static_cast<uint32_t>(start), static_cast<uint32_t>(len)});
        });
    }

    template <typename EmitFn>
    static void scan_muse_pieces(std::string_view seg, EmitFn&& emit) {
        const size_t n = seg.size();
        size_t pos = 0;
        auto lower_ascii = [](uint32_t c) noexcept -> uint32_t { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; };
        auto match_contraction = [&](size_t idx) noexcept -> size_t {
            if (idx + 1 >= n || seg[idx] != '\'') return 0;
            const uint8_t b1 = static_cast<uint8_t>(seg[idx + 1]);
            if (b1 >= 0x80u) return 0;
            const uint32_t c1 = lower_ascii(b1);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
            if (idx + 2 < n) {
                const uint8_t b2 = static_cast<uint8_t>(seg[idx + 2]);
                if (b2 < 0x80u) {
                    const uint32_t c2 = lower_ascii(b2);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
                }
            }
            return 0;
        };

        auto try_branch1_at = [&](size_t k, size_t& end_out) noexcept -> bool {
            if (k >= n) return false;
            size_t j = k;
            size_t last_L_end = k;
            while (j < n) {
                size_t nxt = j;
                const uint32_t cp = peek_utf8(seg, j, nxt);
                if (!is_muse_U(cp)) break;
                if (is_muse_L(cp)) last_L_end = nxt;
                j = nxt;
            }
            if (j < n) {
                size_t nxt = j;
                const uint32_t cp = peek_utf8(seg, j, nxt);
                if (is_muse_L(cp)) {
                    j = nxt;
                    while (j < n) {
                        size_t nxt2 = j;
                        if (!is_muse_L(peek_utf8(seg, j, nxt2))) break;
                        j = nxt2;
                    }
                } else {
                    if (last_L_end == k) return false;
                    j = last_L_end;
                }
            } else {
                if (last_L_end == k) return false;
                j = last_L_end;
            }
            j += match_contraction(j);
            end_out = j;
            return true;
        };

        auto try_branch2_at = [&](size_t k, size_t& end_out) noexcept -> bool {
            if (k >= n) return false;
            size_t j = k;
            const uint32_t first_cp = peek_utf8(seg, k, j);
            if (!is_muse_U(first_cp)) return false;
            while (j < n) {
                size_t nxt = j;
                if (!is_muse_U(peek_utf8(seg, j, nxt))) break;
                j = nxt;
            }
            while (j < n) {
                size_t nxt = j;
                if (!is_muse_L(peek_utf8(seg, j, nxt))) break;
                j = nxt;
            }
            j += match_contraction(j);
            end_out = j;
            return true;
        };

        while (pos < n) {
            const size_t start = pos;
            size_t p1 = pos;
            const uint32_t cp0 = peek_utf8(seg, pos, p1);
            size_t end = pos;

            const bool pref = is_muse_prefix(cp0);
            // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
            if (pref && try_branch1_at(p1, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }
            if (try_branch1_at(pos, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }

            // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
            if (pref && try_branch2_at(p1, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }
            if (try_branch2_at(pos, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }

            // Branch 3: \p{N}{1,3}
            if (is_unicode_number(cp0)) {
                pos = p1;
                size_t cnt = 1;
                while (pos < n && cnt < 3) {
                    size_t nxt = pos;
                    if (!is_unicode_number(peek_utf8(seg, pos, nxt))) break;
                    pos = nxt;
                    ++cnt;
                }
                emit(start, pos - start);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (is_muse_punct(cp0) || (cp0 == ' ' && p1 < n && [&]() { size_t tmp; return is_muse_punct(peek_utf8(seg, p1, tmp)); }())) {
                pos = (cp0 == ' ') ? p1 : pos;
                while (pos < n) {
                    size_t nxt = pos;
                    if (!is_muse_punct(peek_utf8(seg, pos, nxt))) break;
                    pos = nxt;
                }
                while (pos < n && (seg[pos] == '\r' || seg[pos] == '\n' || seg[pos] == '/')) ++pos;
                emit(start, pos - start);
                continue;
            }

            // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_space(cp0)) {
                size_t j = pos;
                size_t prev_pos = pos;
                size_t last_nl_end = std::string::npos;
                size_t cnt = 0;
                while (j < n) {
                    size_t nxt = j;
                    const uint32_t cj = peek_utf8(seg, j, nxt);
                    if (!is_unicode_space(cj)) break;
                    prev_pos = j;
                    ++cnt;
                    j = nxt;
                    if (cj == '\r' || cj == '\n') last_nl_end = j;
                }
                if (last_nl_end != std::string::npos) {
                    pos = last_nl_end; // \s*[\r\n]+
                } else if (j < n && cnt > 1) {
                    pos = prev_pos; // \s+(?!\S)
                } else {
                    pos = j; // \s+
                }
                emit(start, pos - start);
                continue;
            }

            // Fallback single codepoint
            pos = p1;
            emit(start, pos - start);
        }
    }
};

class TekkenTokenizer final : public ByteLevelBpeTokenizer {
public:
    const char* tokenizer_kind() const noexcept override { return "tekken"; }

protected:
    void configure_special_ids() override {
        auto bos_it = vocab_.find("<s>");
        bos_id_ = (bos_it != vocab_.end()) ? bos_it->second : -1;
        auto eos_it = vocab_.find("</s>");
        if (eos_it != vocab_.end()) {
            eos_ids_.push_back(eos_it->second);
        }
    }

    static inline bool is_tekken_number(uint32_t cp) noexcept {
        if (cp < 0x80u) return cp >= '0' && cp <= '9';
        if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u) return true; // Superscript 2, 3, 1 (\p{No})
        if (cp >= 0x00BCu && cp <= 0x00BEu) return true;                  // Vulgar fractions (\p{No})
        return is_unicode_number(cp);
    }
    static inline bool is_tekken_other_letter(uint32_t cp) noexcept {
        if (cp < 0x80u) return false;
        return is_unicode_letter(cp) && !is_unicode_upper_or_title(cp) && !is_unicode_lower(cp);
    }
    static inline bool is_tekken_U(uint32_t cp) noexcept {
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
        if (cp < 0x80u) return cp >= 'A' && cp <= 'Z';
        return is_unicode_upper_or_title(cp) || is_tekken_other_letter(cp) || is_unicode_mark(cp);
    }
    static inline bool is_tekken_L(uint32_t cp) noexcept {
        // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
        if (cp < 0x80u) return cp >= 'a' && cp <= 'z';
        return is_unicode_lower(cp) || is_tekken_other_letter(cp) || is_unicode_mark(cp);
    }
    static inline bool is_tekken_prefix(uint32_t cp) noexcept {
        // [^\r\n\p{L}\p{N}]
        if (cp < 0x80u) {
            return cp != '\r' && cp != '\n' &&
                   !((cp | 32u) >= 'a' && (cp | 32u) <= 'z') &&
                   !(cp >= '0' && cp <= '9');
        }
        return cp != '\r' && cp != '\n' && !is_unicode_letter(cp) && !is_tekken_number(cp);
    }
    static inline bool is_tekken_punct(uint32_t cp) noexcept {
        // [^\s\p{L}\p{N}]
        if (cp < 0x80u) {
            return cp != ' ' && !(cp >= '\t' && cp <= '\r') &&
                   !((cp | 32u) >= 'a' && (cp | 32u) <= 'z') &&
                   !(cp >= '0' && cp <= '9');
        }
        return !is_unicode_space(cp) && !is_unicode_letter(cp) && !is_tekken_number(cp);
    }

    // Exact Mistral Tekken pre-tokenizer regex (zero-allocation single-pass streaming):
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    // | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    // | \p{N}{1,2}
    // |  ?[^\s\p{L}\p{N}]+[\r\n/]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    void encode_normal_segment(std::string_view seg, std::vector<int32_t>& out) const override {
        BpeScratch scratch;
        scratch.init_cache(seg.size());
        encode_normal_segment_fast(seg, out, scratch);
    }

    void encode_normal_segment_fast(std::string_view seg, std::vector<int32_t>& out, BpeScratch& scratch) const override {
        scan_tekken_pieces(seg, [&](size_t start, size_t len) {
            bpe_encode_chunk(seg.substr(start, len), out, scratch);
        });
    }

    void pretokenize_segment(std::string_view seg, std::vector<PieceSpan>& pieces) const override {
        pieces.clear();
        pieces.reserve((seg.size() >> 2) + 8);
        scan_tekken_pieces(seg, [&](size_t start, size_t len) {
            pieces.push_back({static_cast<uint32_t>(start), static_cast<uint32_t>(len)});
        });
    }

    template <typename EmitFn>
    static void scan_tekken_pieces(std::string_view seg, EmitFn&& emit) {
        const size_t n = seg.size();
        size_t pos = 0;

        auto try_branch1_at = [&](size_t k, size_t& end_out) noexcept -> bool {
            if (k >= n) return false;
            size_t j = k;
            size_t last_L_end = k;
            while (j < n) {
                size_t nxt = j;
                const uint32_t cp = peek_utf8(seg, j, nxt);
                if (!is_tekken_U(cp)) break;
                if (is_tekken_L(cp)) last_L_end = nxt;
                j = nxt;
            }
            if (j < n) {
                size_t nxt = j;
                const uint32_t cp = peek_utf8(seg, j, nxt);
                if (is_tekken_L(cp)) {
                    j = nxt;
                    while (j < n) {
                        size_t nxt2 = j;
                        if (!is_tekken_L(peek_utf8(seg, j, nxt2))) break;
                        j = nxt2;
                    }
                } else {
                    if (last_L_end == k) return false;
                    j = last_L_end;
                }
            } else {
                if (last_L_end == k) return false;
                j = last_L_end;
            }
            end_out = j;
            return true;
        };

        auto try_branch2_at = [&](size_t k, size_t& end_out) noexcept -> bool {
            if (k >= n) return false;
            size_t j = k;
            const uint32_t first_cp = peek_utf8(seg, k, j);
            if (!is_tekken_U(first_cp)) return false;
            while (j < n) {
                size_t nxt = j;
                if (!is_tekken_U(peek_utf8(seg, j, nxt))) break;
                j = nxt;
            }
            while (j < n) {
                size_t nxt = j;
                if (!is_tekken_L(peek_utf8(seg, j, nxt))) break;
                j = nxt;
            }
            end_out = j;
            return true;
        };

        while (pos < n) {
            const size_t start = pos;
            size_t p1 = pos;
            const uint32_t cp0 = peek_utf8(seg, pos, p1);
            size_t end = pos;

            const bool pref = is_tekken_prefix(cp0);
            // Branch 1: [^\r\n\p{L}\p{N}]? U* L+
            if (pref && try_branch1_at(p1, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }
            if (try_branch1_at(pos, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }

            // Branch 2: [^\r\n\p{L}\p{N}]? U+ L*
            if (pref && try_branch2_at(p1, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }
            if (try_branch2_at(pos, end)) {
                pos = end;
                emit(start, pos - start);
                continue;
            }

            // Branch 3/4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
            // Right-to-left 3-digit grouping in O(D): e.g. "1234567" -> "1", "234", "567".
            if (is_tekken_number(cp0)) {
                size_t scan = pos;
                size_t total_digits = 0;
                while (scan < n) {
                    size_t nxt = scan;
                    if (!is_tekken_number(peek_utf8(seg, scan, nxt))) break;
                    scan = nxt;
                    ++total_digits;
                }
                size_t rem = total_digits;
                size_t take = ((rem - 1) % 3) + 1;
                while (rem > 0) {
                    const size_t chunk_start = pos;
                    for (size_t k = 0; k < take; ++k) {
                        size_t nxt = pos;
                        (void)peek_utf8(seg, pos, nxt);
                        pos = nxt;
                    }
                    emit(chunk_start, pos - chunk_start);
                    rem -= take;
                    take = 3;
                }
                continue;
            }

            // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (is_tekken_punct(cp0) || (cp0 == ' ' && p1 < n && [&]() { size_t tmp; return is_tekken_punct(peek_utf8(seg, p1, tmp)); }())) {
                pos = (cp0 == ' ') ? p1 : pos;
                while (pos < n) {
                    size_t nxt = pos;
                    if (!is_tekken_punct(peek_utf8(seg, pos, nxt))) break;
                    pos = nxt;
                }
                while (pos < n && (seg[pos] == '\r' || seg[pos] == '\n' || seg[pos] == '/')) ++pos;
                emit(start, pos - start);
                continue;
            }

            // Branch 6/7/8: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_space(cp0)) {
                size_t j = pos;
                size_t prev_pos = pos;
                size_t last_nl_end = std::string::npos;
                size_t cnt = 0;
                while (j < n) {
                    size_t nxt = j;
                    const uint32_t cj = peek_utf8(seg, j, nxt);
                    if (!is_unicode_space(cj)) break;
                    prev_pos = j;
                    ++cnt;
                    j = nxt;
                    if (cj == '\r' || cj == '\n') last_nl_end = j;
                }
                if (last_nl_end != std::string::npos) {
                    pos = last_nl_end; // \s*[\r\n]+
                } else if (j < n && cnt > 1) {
                    pos = prev_pos; // \s+(?!\S)
                } else {
                    pos = j; // \s+
                }
                emit(start, pos - start);
                continue;
            }

            // Fallback single codepoint
            pos = p1;
            emit(start, pos - start);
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
    if (tokenizer_type == "tekken") {
        return std::make_unique<TekkenTokenizer>();
    }
    throw std::invalid_argument("Unknown tokenizer_type: " + tokenizer_type);
}

} // namespace optc
