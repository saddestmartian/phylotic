#pragma once
// Option C Milestone M2a — Zero-VRAM CPU `<think>`/Code Suffix Automaton (`SessionSam`)
//
// Lightweight, header-only, zero-VRAM Suffix Automaton for lossless speculative drafting:
//   - O(1) amortized token append (`push_token`)
//   - O(depth + K) tail query (`propose_from_tail`) in < 1 us (no query copy, no root re-walk!)
//   - O(L_query + K) arbitrary suffix query (`propose_extension` / `propose_extension_into`) in < 5 us
//   - Hybrid cache-line-friendly inline edges (kInlineEdges=4, zero per-node heap allocs for >95% of states)
//     + flat open-addressed power-of-2 overflow tables for high-degree hubs (e.g., root state)
//   - Zero memory leaks across `reset()` calls (reuses contiguous arena vectors!)
//   - Indexes prompt + generated tokens (including `<think>` reasoning and code blocks) and proposes
//     up to `K` exact continuation tokens whenever a suffix match of length >= `min_match` occurs.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace optc {

struct SamMatchInfo {
    int match_len = 0;       // length of matched suffix (>= min_match when n_proposed > 0)
    int match_end_pos = -1;  // end index in indexed token stream of the matched occurrence
    int n_proposed = 0;      // number of continuation tokens proposed
};

class SessionSam {
public:
    static constexpr int kInlineEdges = 4;
    static constexpr int32_t kEmptyTok = std::numeric_limits<int32_t>::min();
    static constexpr int kDefaultMaxTokens = 262144;
    static constexpr int kDefaultPropHops = 64;

    struct Edge {
        int32_t tok = kEmptyTok;
        int32_t to = -1;
    };

    struct OverflowTable {
        std::vector<Edge> slots; // power-of-2 size, open-addressed linear probing
        int32_t count = 0;

        void init_pow2(int cap) {
            slots.assign(static_cast<size_t>(cap), Edge{kEmptyTok, -1});
            count = 0;
        }

        static inline uint32_t hash_tok(int32_t tok) {
            return static_cast<uint32_t>(tok) * 2654435761u;
        }

        int find(int32_t tok) const {
            const uint32_t mask = static_cast<uint32_t>(slots.size() - 1);
            uint32_t idx = hash_tok(tok) & mask;
            while (true) {
                const Edge& e = slots[idx];
                if (e.tok == tok) return e.to;
                if (e.tok == kEmptyTok) return -1;
                idx = (idx + 1u) & mask;
            }
        }

        void rehash(int new_cap) {
            std::vector<Edge> old = std::move(slots);
            slots.assign(static_cast<size_t>(new_cap), Edge{kEmptyTok, -1});
            const uint32_t mask = static_cast<uint32_t>(new_cap - 1);
            for (const Edge& e : old) {
                if (e.tok != kEmptyTok) {
                    uint32_t idx = hash_tok(e.tok) & mask;
                    while (slots[idx].tok != kEmptyTok) idx = (idx + 1u) & mask;
                    slots[idx] = e;
                }
            }
        }

        void set(int32_t tok, int32_t to) {
            if ((count + 1) * 2 > static_cast<int32_t>(slots.size())) {
                rehash(static_cast<int>(slots.size()) * 2);
            }
            const uint32_t mask = static_cast<uint32_t>(slots.size() - 1);
            uint32_t idx = hash_tok(tok) & mask;
            while (true) {
                Edge& e = slots[idx];
                if (e.tok == tok) {
                    e.to = to;
                    return;
                }
                if (e.tok == kEmptyTok) {
                    e.tok = tok;
                    e.to = to;
                    ++count;
                    return;
                }
                idx = (idx + 1u) & mask;
            }
        }
    };

    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t latest_pos = -1; // most recent end position in `tokens_`
        int32_t prev_pos = -1;   // second-most-recent end position (strictly < latest_pos)
        int32_t overflow_idx = -1;
        uint8_t n_inline = 0;
        Edge inline_edges[kInlineEdges];
    };

    explicit SessionSam(int max_tokens = kDefaultMaxTokens)
        : max_tokens_(max_tokens > 0 ? max_tokens : kDefaultMaxTokens) {
        reset();
    }

    void reserve(size_t expected_tokens) {
        tokens_.reserve(expected_tokens);
        states_.reserve(expected_tokens * 2 + 16);
        overflows_.reserve(std::max<size_t>(16, expected_tokens / 16));
    }

    void reset() {
        states_.clear();
        tokens_.clear();
        overflows_.clear();
        if (states_.capacity() < 4096) states_.reserve(4096);
        if (tokens_.capacity() < 2048) tokens_.reserve(2048);
        State root;
        root.len = 0;
        root.link = -1;
        root.latest_pos = -1;
        root.prev_pos = -1;
        root.overflow_idx = -1;
        root.n_inline = 0;
        states_.push_back(root);
        last_ = 0;
    }

    size_t size() const { return tokens_.size(); }
    size_t num_states() const { return states_.size(); }
    size_t num_overflows() const { return overflows_.size(); }
    int max_tokens() const { return max_tokens_; }
    const std::vector<int32_t>& tokens() const { return tokens_; }

    size_t memory_bytes() const {
        size_t bytes = states_.capacity() * sizeof(State)
                     + tokens_.capacity() * sizeof(int32_t)
                     + overflows_.capacity() * sizeof(OverflowTable);
        for (const auto& ov : overflows_) {
            bytes += ov.slots.capacity() * sizeof(Edge);
        }
        return bytes;
    }

    // Append one committed token in O(1) amortized time!
    void push_token(int32_t tok) {
        if (tok == kEmptyTok) tok = kEmptyTok + 1;
        if (static_cast<int>(tokens_.size()) >= max_tokens_) return;

        const int32_t pos = static_cast<int32_t>(tokens_.size());
        tokens_.push_back(tok);

        const int32_t cur = static_cast<int32_t>(states_.size());
        State st_cur;
        st_cur.len = states_[last_].len + 1;
        st_cur.link = 0;
        st_cur.latest_pos = pos;
        st_cur.prev_pos = -1;
        st_cur.overflow_idx = -1;
        st_cur.n_inline = 0;
        states_.push_back(st_cur);

        int32_t p = last_;
        while (p != -1 && find_edge(p, tok) == -1) {
            set_edge(p, tok, cur);
            p = states_[p].link;
        }
        if (p == -1) {
            states_[cur].link = 0;
        } else {
            const int32_t q = find_edge(p, tok);
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                State cs = states_[q];
                cs.len = states_[p].len + 1;
                if (cs.overflow_idx >= 0) {
                    const int32_t new_ov = static_cast<int32_t>(overflows_.size());
                    OverflowTable copy_ov = overflows_[cs.overflow_idx];
                    overflows_.push_back(std::move(copy_ov));
                    cs.overflow_idx = new_ov;
                }
                states_.push_back(cs);
                while (p != -1 && find_edge(p, tok) == q) {
                    set_edge(p, tok, clone);
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[cur].link = clone;
            }
        }
        last_ = cur;

        // Propagate latest/prev end-position up suffix links (bounded walk for O(1) amortized append!)
        int32_t v = states_[cur].link;
        int hops = 0;
        while (v > 0 && hops < kDefaultPropHops) {
            if (states_[v].latest_pos != pos) {
                states_[v].prev_pos = states_[v].latest_pos;
                states_[v].latest_pos = pos;
            }
            v = states_[v].link;
            ++hops;
        }
    }

    void push_tokens(const int32_t* toks, size_t count) {
        for (size_t i = 0; i < count; ++i) push_token(toks[i]);
    }

    void push_tokens(const std::vector<int32_t>& toks) {
        push_tokens(toks.data(), toks.size());
    }

    // Ultra-fast O(depth + K) direct tail proposer (< 1 us!):
    // Walks suffix links from `last_` (the live end of `tokens_`) to find the longest earlier
    // occurrence of the current suffix with length >= `min_match`, and writes up to `max_k` exact
    // continuation tokens into `out_buf`.
    int propose_from_tail(
        int32_t* out_buf,
        int max_k,
        int min_match = 3,
        SamMatchInfo* out_info = nullptr
    ) const {
        if (out_info) *out_info = SamMatchInfo{};
        const int n_tok = static_cast<int>(tokens_.size());
        if (max_k <= 0 || min_match <= 0 || n_tok <= min_match) return 0;

        int32_t v = states_[last_].link;
        while (v > 0 && states_[v].len >= min_match) {
            int32_t ep = states_[v].latest_pos;
            if (ep >= n_tok - 1) ep = states_[v].prev_pos;
            if (ep >= 0 && ep + 1 < n_tok) {
                const int avail = std::min(max_k, n_tok - 1 - ep);
                for (int k = 0; k < avail; ++k) {
                    out_buf[k] = tokens_[ep + 1 + k];
                }
                if (out_info) {
                    out_info->match_len = states_[v].len;
                    out_info->match_end_pos = ep;
                    out_info->n_proposed = avail;
                }
                return avail;
            }
            v = states_[v].link;
        }
        return 0;
    }

    std::vector<int32_t> propose_from_tail(
        int max_k,
        int min_match = 3,
        SamMatchInfo* out_info = nullptr
    ) const {
        std::vector<int32_t> out(static_cast<size_t>(std::max(0, max_k)));
        const int n = propose_from_tail(out.data(), max_k, min_match, out_info);
        out.resize(static_cast<size_t>(n));
        return out;
    }

    // Query longest suffix of `query[0..query_len)` (e.g., [committed_tail + neural_draft_k])
    // that occurred earlier in `tokens_` (strictly before `n_tok - 1`), writing up to `max_ext`
    // continuation tokens into `out_buf` if match_len >= `min_match`.
    int propose_extension_into(
        const int32_t* query,
        int query_len,
        int32_t* out_buf,
        int min_match = 3,
        int max_ext = 8,
        SamMatchInfo* out_info = nullptr
    ) const {
        if (out_info) *out_info = SamMatchInfo{};
        const int n_tok = static_cast<int>(tokens_.size());
        if (!query || query_len <= 0 || n_tok <= 1 || max_ext <= 0 || min_match <= 0) return 0;

        const int start = (query_len > 32) ? (query_len - 32) : 0;
        int32_t v = 0;
        int l = 0;
        for (int i = start; i < query_len; ++i) {
            int32_t c = query[i];
            if (c == kEmptyTok) c = kEmptyTok + 1;
            int32_t nxt = find_edge(v, c);
            while (v != 0 && nxt == -1) {
                v = states_[v].link;
                l = states_[v].len;
                nxt = find_edge(v, c);
            }
            if (nxt != -1) {
                v = nxt;
                ++l;
            } else {
                v = 0;
                l = 0;
            }
        }

        while (v > 0 && l >= min_match) {
            int32_t ep = states_[v].latest_pos;
            if (ep >= n_tok - 1) ep = states_[v].prev_pos;
            if (ep >= 0 && ep + 1 < n_tok) {
                const int avail = std::min(max_ext, n_tok - 1 - ep);
                for (int k = 0; k < avail; ++k) {
                    out_buf[k] = tokens_[ep + 1 + k];
                }
                if (out_info) {
                    out_info->match_len = l;
                    out_info->match_end_pos = ep;
                    out_info->n_proposed = avail;
                }
                return avail;
            }
            v = states_[v].link;
            l = (v >= 0) ? states_[v].len : 0;
        }
        return 0;
    }

    // Backward-compatible std::vector overload (used by `drafter.hpp` & `test_engine_m7.cu`)
    std::vector<int32_t> propose_extension(
        const std::vector<int32_t>& query,
        int min_match = 3,
        int max_ext = 8,
        int* out_match_len = nullptr
    ) const {
        if (out_match_len) *out_match_len = 0;
        if (max_ext <= 0) return {};
        std::vector<int32_t> ext(static_cast<size_t>(max_ext));
        SamMatchInfo info;
        const int n = propose_extension_into(
            query.data(), static_cast<int>(query.size()), ext.data(), min_match, max_ext, &info);
        if (out_match_len) *out_match_len = info.match_len;
        ext.resize(static_cast<size_t>(n));
        return ext;
    }

    // Exactness helper: verifies that `tokens_[ep - len + 1 .. ep]` equals `query[query_len - len .. query_len - 1]`
    bool verify_suffix_match(const int32_t* query, int query_len, int ep, int len) const {
        if (len <= 0 || ep - len + 1 < 0 || ep >= static_cast<int>(tokens_.size()) || len > query_len) {
            return false;
        }
        for (int j = 0; j < len; ++j) {
            if (tokens_[ep - j] != query[query_len - 1 - j]) return false;
        }
        return true;
    }

private:
    inline int32_t find_edge(int32_t s_idx, int32_t tok) const {
        const State& st = states_[s_idx];
        if (st.overflow_idx < 0) {
            const int n = static_cast<int>(st.n_inline);
            for (int i = 0; i < n; ++i) {
                if (st.inline_edges[i].tok == tok) return st.inline_edges[i].to;
            }
            return -1;
        }
        return overflows_[st.overflow_idx].find(tok);
    }

    inline void set_edge(int32_t s_idx, int32_t tok, int32_t to) {
        State& st = states_[s_idx];
        if (st.overflow_idx < 0) {
            const int n = static_cast<int>(st.n_inline);
            for (int i = 0; i < n; ++i) {
                if (st.inline_edges[i].tok == tok) {
                    st.inline_edges[i].to = to;
                    return;
                }
            }
            if (n < kInlineEdges) {
                st.inline_edges[n] = Edge{tok, to};
                st.n_inline = static_cast<uint8_t>(n + 1);
                return;
            }
            // Promote inline edges to flat open-addressed table (cap=16 -> <= 31% load)
            const int32_t ov_idx = static_cast<int32_t>(overflows_.size());
            overflows_.emplace_back();
            OverflowTable& ov = overflows_.back();
            ov.init_pow2(16);
            for (int i = 0; i < kInlineEdges; ++i) {
                ov.set(st.inline_edges[i].tok, st.inline_edges[i].to);
            }
            ov.set(tok, to);
            st.overflow_idx = ov_idx;
            return;
        }
        overflows_[st.overflow_idx].set(tok, to);
    }

    int max_tokens_ = kDefaultMaxTokens;
    std::vector<State> states_;
    std::vector<int32_t> tokens_;
    std::vector<OverflowTable> overflows_;
    int32_t last_ = 0;
};

} // namespace optc
