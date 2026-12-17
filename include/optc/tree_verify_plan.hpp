#pragma once
// Option C Stage 3 v3 — Adaptive Tree-32 EAGLE-2/3 Tree Verification Planner (`tree_verify_plan.hpp`)
// Header-only C++17 planner matching `tools/optc-train/drafter_v3_ar.py` (`DraftTree16`/`DraftTree32`) bit-for-bit!
//
// Builds a topological T<=32 rooted speculative verification tree from AR draft top-k candidates:
//   - Node 0 is always the anchor token (`parent_idx[0] == -1`, `depth[0] == 0`, `cum_logp[0] == 0.0`)
//   - Strictly topological ordering: `0 <= parent_idx[i] < i` for all `1 <= i < size`
//   - Exact 32-bit causal `ancestor_mask[i]` (bit j set iff j lies on root->i path, incl. i) for QSA/GDN
//   - Precomputed `gdn_conv_tap[32][3]` (`k=4, d=1`) and `ple_conv_tap[32][3]` (`k=4, d=3`) ancestor lookups
//     (`>= 0` = tree node index; `< 0` = `-r` steps before root into committed ring/history!)
//   - Exact `verify_tree_greedy(preds)` returning winning path, `n_accept`, `n_commit`, `bonus_token`, and `emitted_tokens`!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

static constexpr int32_t kTreeVerifyMaxNodes = 32;

// Candidate node emitted during AR beam/top-k expansion prior to Top-15 pruning.
// Pool index 0 is reserved for the root anchor; non-root candidates occupy indices 1..N-1
// with `0 <= parent_pool_idx < candidate_pool_idx` and `cum_logp <= 0.0f`.
struct DraftTreeCandidate {
    int32_t token_id = 0;
    int32_t parent_pool_idx = -1;
    int32_t depth = 0;
    float   cum_logp = 0.0f;
    bool    is_greedy_spine = false;
};

struct TreeVerifyResult {
    int32_t n_accept = 0; // Accepted draft tokens (0 .. depth_max)
    int32_t n_commit = 1; // Committed tree nodes along winning path = n_accept + 1 (= total emitted tokens)
    int32_t bonus_token = -1;
    std::array<int32_t, kTreeVerifyMaxNodes> win_path{};       // [0 .. n_commit-1] tree node indices (win_path[0] == 0)
    std::array<int32_t, kTreeVerifyMaxNodes> emitted_tokens{}; // [0 .. n_commit-1] accepted draft tokens + bonus_token
};

struct TreeVerifyPlan {
    int32_t size = 0; // Number of active nodes in [1 .. kTreeVerifyMaxNodes]

    std::array<int32_t,  kTreeVerifyMaxNodes> token_ids{};
    std::array<int32_t,  kTreeVerifyMaxNodes> parent_idx{};
    std::array<int32_t,  kTreeVerifyMaxNodes> depth{};
    std::array<float,    kTreeVerifyMaxNodes> cum_logp{};
    std::array<uint32_t, kTreeVerifyMaxNodes> ancestor_mask{};

    // Precomputed causal conv1d tap lookups for GDN (d=1 -> offsets -1,-2,-3) and PLE (d=3 -> offsets -3,-6,-9):
    //   tap >= 0 : tree node index in [0 .. size-1]
    //   tap <  0 : committed history offset `-r` (`r >= 1` steps before root node 0)
    std::array<std::array<int32_t, 3>, kTreeVerifyMaxNodes> gdn_conv_tap{};
    std::array<std::array<int32_t, 3>, kTreeVerifyMaxNodes> ple_conv_tap{};

    // Walk `steps` edges upward from `node`: returns tree node index >= 0, or `-r` (`r >= 1`) if stepping before root 0.
    int32_t walk_ancestor(int32_t node, int32_t steps) const {
        int32_t cur = node;
        for (int32_t s = 0; s < steps; ++s) {
            const int32_t p = parent_idx[static_cast<size_t>(cur)];
            if (p < 0) {
                return -(steps - s);
            }
            cur = p;
        }
        return cur;
    }

    // Recomputes `depth`, `ancestor_mask`, `gdn_conv_tap`, and `ple_conv_tap` from `size` and `parent_idx`,
    // enforcing strict topological invariants (`parent_idx[0] == -1`, `0 <= parent_idx[i] < i`).
    void compute_derived_tables() {
        if (size < 1 || size > kTreeVerifyMaxNodes) {
            throw std::invalid_argument("TreeVerifyPlan: size must be in [1, 32], got " + std::to_string(size));
        }
        for (int32_t i = 0; i < size; ++i) {
            const int32_t p = parent_idx[static_cast<size_t>(i)];
            if (i == 0) {
                if (p != -1) {
                    throw std::invalid_argument("TreeVerifyPlan: root parent_idx[0] must be -1");
                }
                depth[0] = 0;
                ancestor_mask[0] = 1u;
            } else {
                if (p < 0 || p >= i) {
                    throw std::invalid_argument(
                        "TreeVerifyPlan: non-topological parent_idx[" + std::to_string(i) + "] = " + std::to_string(p));
                }
                depth[static_cast<size_t>(i)] = depth[static_cast<size_t>(p)] + 1;
                ancestor_mask[static_cast<size_t>(i)] =
                    ancestor_mask[static_cast<size_t>(p)] | (static_cast<uint32_t>(1u) << i);
            }
        }
        for (int32_t i = 0; i < size; ++i) {
            gdn_conv_tap[static_cast<size_t>(i)] = {
                walk_ancestor(i, 1),
                walk_ancestor(i, 2),
                walk_ancestor(i, 3),
            };
            ple_conv_tap[static_cast<size_t>(i)] = {
                walk_ancestor(i, 3),
                walk_ancestor(i, 6),
                walk_ancestor(i, 9),
            };
        }
    }

    // Builds an adaptive EAGLE-2/3 tree of at most `max_nodes` (default 16) from a full candidate pool.
    // `pool[0]` must be the root anchor (`parent_pool_idx == -1, depth == 0, cum_logp == 0.0f`);
    // every `pool[k]` (`k >= 1`) must satisfy `0 <= pool[k].parent_pool_idx < k` and `cum_logp <= parent.cum_logp`.
    // Selects the Bayes-optimal Top-`(max_nodes - 1)` non-root candidates maximizing sum exp(cum_logp),
    // which is guaranteed to be a connected rooted subtree under `(-cum_logp, depth, pool_idx)` ordering.
    static TreeVerifyPlan build_from_pool(
        const std::vector<DraftTreeCandidate>& pool,
        int32_t max_nodes = kTreeVerifyMaxNodes,
        bool preserve_greedy_spine = true
    ) {
        if (pool.empty()) {
            throw std::invalid_argument("TreeVerifyPlan::build_from_pool: empty candidate pool");
        }
        if (max_nodes < 1 || max_nodes > kTreeVerifyMaxNodes) {
            throw std::invalid_argument("TreeVerifyPlan::build_from_pool: max_nodes must be in [1, 32]");
        }
        if (pool[0].parent_pool_idx != -1 || pool[0].depth != 0) {
            throw std::invalid_argument("TreeVerifyPlan::build_from_pool: pool[0] must be root (parent=-1, depth=0)");
        }

        const int32_t n_pool = static_cast<int32_t>(pool.size());
        std::vector<int32_t> greedy_spine;
        std::vector<int32_t> non_root;
        non_root.reserve(n_pool > 1 ? static_cast<size_t>(n_pool - 1) : 0);
        for (int32_t idx = 1; idx < n_pool; ++idx) {
            const auto& c = pool[static_cast<size_t>(idx)];
            if (c.parent_pool_idx < 0 || c.parent_pool_idx >= idx) {
                throw std::invalid_argument("TreeVerifyPlan::build_from_pool: invalid parent_pool_idx at " + std::to_string(idx));
            }
            if (preserve_greedy_spine && c.is_greedy_spine) {
                greedy_spine.push_back(idx);
            } else {
                non_root.push_back(idx);
            }
        }

        std::sort(greedy_spine.begin(), greedy_spine.end(), [&](int32_t a, int32_t b) {
            const auto& ca = pool[static_cast<size_t>(a)];
            const auto& cb = pool[static_cast<size_t>(b)];
            if (ca.depth != cb.depth) return ca.depth < cb.depth;
            return a < b;
        });

        // Exact Bayes-optimal selection key: (-cum_logp, depth, pool_idx) -> parent strictly precedes child even on ties!
        std::sort(non_root.begin(), non_root.end(), [&](int32_t a, int32_t b) {
            const auto& ca = pool[static_cast<size_t>(a)];
            const auto& cb = pool[static_cast<size_t>(b)];
            if (ca.cum_logp != cb.cum_logp) return ca.cum_logp > cb.cum_logp;
            if (ca.depth != cb.depth) return ca.depth < cb.depth;
            return a < b;
        });

        std::vector<int32_t> selected;
        selected.reserve(static_cast<size_t>(max_nodes));
        selected.push_back(0);

        std::vector<uint8_t> in_sel(static_cast<size_t>(n_pool), 0);
        in_sel[0] = 1;
        for (int32_t idx : greedy_spine) {
            if (static_cast<int32_t>(selected.size()) >= max_nodes) break;
            if (in_sel[static_cast<size_t>(pool[static_cast<size_t>(idx)].parent_pool_idx)]) {
                in_sel[static_cast<size_t>(idx)] = 1;
                selected.push_back(idx);
            }
        }
        for (int32_t idx : non_root) {
            if (static_cast<int32_t>(selected.size()) >= max_nodes) break;
            if (in_sel[static_cast<size_t>(pool[static_cast<size_t>(idx)].parent_pool_idx)]) {
                in_sel[static_cast<size_t>(idx)] = 1;
                selected.push_back(idx);
            }
        }

        // Topological sort: ascending (depth, -cum_logp, pool_idx) -> node 0 is root, parent_idx[i] < i
        std::sort(selected.begin(), selected.end(), [&](int32_t a, int32_t b) {
            const auto& ca = pool[static_cast<size_t>(a)];
            const auto& cb = pool[static_cast<size_t>(b)];
            if (ca.depth != cb.depth) return ca.depth < cb.depth;
            if (ca.cum_logp != cb.cum_logp) return ca.cum_logp > cb.cum_logp;
            return a < b;
        });

        std::vector<int32_t> pool_to_tree(static_cast<size_t>(n_pool), -1);
        for (int32_t ti = 0; ti < static_cast<int32_t>(selected.size()); ++ti) {
            pool_to_tree[static_cast<size_t>(selected[static_cast<size_t>(ti)])] = ti;
        }

        TreeVerifyPlan plan;
        plan.size = static_cast<int32_t>(selected.size());
        for (int32_t ti = 0; ti < plan.size; ++ti) {
            const auto& nd = pool[static_cast<size_t>(selected[static_cast<size_t>(ti)])];
            plan.token_ids[static_cast<size_t>(ti)] = nd.token_id;
            plan.parent_idx[static_cast<size_t>(ti)] = (ti == 0) ? -1 : pool_to_tree[static_cast<size_t>(nd.parent_pool_idx)];
            plan.cum_logp[static_cast<size_t>(ti)] = nd.cum_logp;
        }
        plan.compute_derived_tables();
        return plan;
    }

    // Constructs and validates a plan directly from an explicit topological tree.
    static TreeVerifyPlan from_topology(
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& parents,
        const std::vector<float>& logps = {}
    ) {
        if (tokens.empty() || tokens.size() != parents.size() || tokens.size() > static_cast<size_t>(kTreeVerifyMaxNodes)) {
            throw std::invalid_argument("TreeVerifyPlan::from_topology: invalid token/parent vector sizes");
        }
        TreeVerifyPlan plan;
        plan.size = static_cast<int32_t>(tokens.size());
        for (int32_t i = 0; i < plan.size; ++i) {
            plan.token_ids[static_cast<size_t>(i)] = tokens[static_cast<size_t>(i)];
            plan.parent_idx[static_cast<size_t>(i)] = parents[static_cast<size_t>(i)];
            plan.cum_logp[static_cast<size_t>(i)] = (i < static_cast<int32_t>(logps.size())) ? logps[static_cast<size_t>(i)] : 0.0f;
        }
        plan.compute_derived_tables();
        return plan;
    }

    // Fills `out_pos_ids[0 .. size-1]` with `base_pos + depth[i]` for exact IMRoPE / QSA positioning.
    void fill_position_ids(int32_t base_pos, int32_t* out_pos_ids) const {
        for (int32_t i = 0; i < size; ++i) {
            out_pos_ids[i] = base_pos + depth[static_cast<size_t>(i)];
        }
    }

    // Returns the root-to-node path `[0, ..., node]`.
    std::vector<int32_t> path_to_root(int32_t node) const {
        std::vector<int32_t> p;
        int32_t cur = node;
        while (cur >= 0) {
            p.push_back(cur);
            cur = parent_idx[static_cast<size_t>(cur)];
        }
        std::reverse(p.begin(), p.end());
        return p;
    }

    // Returns all root-to-leaf branch paths in the tree.
    std::vector<std::vector<int32_t>> branch_paths() const {
        std::array<uint8_t, kTreeVerifyMaxNodes> has_child{};
        for (int32_t i = 1; i < size; ++i) {
            has_child[static_cast<size_t>(parent_idx[static_cast<size_t>(i)])] = 1;
        }
        std::vector<std::vector<int32_t>> paths;
        for (int32_t i = 0; i < size; ++i) {
            if (!has_child[static_cast<size_t>(i)]) {
                paths.push_back(path_to_root(i));
            }
        }
        return paths;
    }

    // Exact greedy tree verification against target model predictions `target_preds[0 .. size-1]`.
    // `target_preds[u]` is the target's greedy argmax next-token prediction after evaluating node `u`.
    // Walks from root `u = 0`: whenever node `u` has a child `c` with `token_ids[c] == target_preds[u]`,
    // accepts `c` and advances `u = c`. Terminates at the deepest matching node `u_last` and appends
    // `bonus_token = target_preds[u_last]`, yielding `n_commit = n_accept + 1` emitted tokens.
    TreeVerifyResult verify_tree_greedy(const int32_t* target_preds) const {
        TreeVerifyResult res;
        if (size <= 0 || target_preds == nullptr) {
            res.n_accept = 0;
            res.n_commit = 0;
            return res;
        }

        int32_t cur = 0;
        res.win_path[0] = 0;
        res.n_accept = 0;

        while (true) {
            const int32_t want = target_preds[cur];
            int32_t matched_child = -1;
            for (int32_t c = cur + 1; c < size; ++c) {
                if (parent_idx[static_cast<size_t>(c)] == cur && token_ids[static_cast<size_t>(c)] == want) {
                    matched_child = c;
                    break;
                }
            }
            if (matched_child < 0) {
                res.bonus_token = want;
                res.emitted_tokens[static_cast<size_t>(res.n_accept)] = want;
                break;
            }
            res.emitted_tokens[static_cast<size_t>(res.n_accept)] = want;
            res.n_accept += 1;
            res.win_path[static_cast<size_t>(res.n_accept)] = matched_child;
            cur = matched_child;
        }

        res.n_commit = res.n_accept + 1;
        return res;
    }

    // Returns the maximum tree depth across active nodes [0 .. size-1].
    int32_t max_depth() const {
        int32_t d = 0;
        for (int32_t i = 0; i < size; ++i) {
            if (depth[static_cast<size_t>(i)] > d) d = depth[static_cast<size_t>(i)];
        }
        return d;
    }

    // Rounds a desired active tree node count into verify batch bucket T in {4, 8, ..., 32} (clamped to [1, max_nodes]).
    static int32_t pack_bucket_4(int32_t n_nodes, int32_t max_nodes = kTreeVerifyMaxNodes) {
        const int32_t hi = std::max(1, std::min(max_nodes, kTreeVerifyMaxNodes));
        const int32_t clamped = std::max(1, std::min(n_nodes, hi));
        const int32_t rounded = ((clamped + 3) / 4) * 4;
        if (rounded <= hi) return rounded;
        const int32_t floored = (hi / 4) * 4;
        return (floored >= 1) ? floored : hi;
    }

    // Verifies all topological, ancestor_mask, and GDN/PLE conv-tap invariants.
    bool validate_invariants() const {
        if (size < 1 || size > kTreeVerifyMaxNodes) return false;
        for (int32_t i = 0; i < size; ++i) {
            const int32_t p = parent_idx[static_cast<size_t>(i)];
            if (i == 0) {
                if (p != -1 || depth[0] != 0 || ancestor_mask[0] != 1u) return false;
            } else {
                if (p < 0 || p >= i) return false;
                if (depth[static_cast<size_t>(i)] != depth[static_cast<size_t>(p)] + 1) return false;
                const uint32_t exp_m = ancestor_mask[static_cast<size_t>(p)] | (static_cast<uint32_t>(1u) << i);
                if (ancestor_mask[static_cast<size_t>(i)] != exp_m) return false;
            }
            if (gdn_conv_tap[static_cast<size_t>(i)][0] != walk_ancestor(i, 1)) return false;
            if (gdn_conv_tap[static_cast<size_t>(i)][1] != walk_ancestor(i, 2)) return false;
            if (gdn_conv_tap[static_cast<size_t>(i)][2] != walk_ancestor(i, 3)) return false;
            if (ple_conv_tap[static_cast<size_t>(i)][0] != walk_ancestor(i, 3)) return false;
            if (ple_conv_tap[static_cast<size_t>(i)][1] != walk_ancestor(i, 6)) return false;
            if (ple_conv_tap[static_cast<size_t>(i)][2] != walk_ancestor(i, 9)) return false;
        }
        return true;
    }
};

} // namespace optc
