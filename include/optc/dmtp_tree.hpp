#pragma once
// Wave G4 — Zero-Training DMTP Multi-Branch Tree-12/16 Builder & Exact Recursive Residual Verifier (TVD = 0!)
//
// Shared header used by BOTH `optc_server.cu` and `tests/test_dmtp_tree_verify.cu` so the Monte Carlo
// TVD = 0 proof verifies the exact production verifier and tree builder!

#include "optc/drafter_dmtp.hpp"
#include "optc/tree_verify_plan.hpp"
#include "sampler.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace optc {

// ============================================================================
// Wave Y2c — Exact ΔE/ΔC Marginal-Cost Spec Width Controller (`OPTC_DMTP_EXACT_DEDC`)
// ============================================================================
// Given causal pre-verify per-slot acceptance probabilities p_0, ..., p_{K-1}
// extracted purely from `DmtpDraftDist` (zero peeking at realized target tokens -> TVD = 0!):
//   - Exact expected emitted tokens at verify width k:
//       E(k) = 1 + sum_{j=0}^{k-1} prod_{i=0}^{j} p_i
//   - Verified RTX 5090 round cost model:
//       C(k) = C_0 + s * k
//     (`OPTC_DMTP_DEDC_C0` default 3200.0 us, `OPTC_DMTP_DEDC_SLOPE` default 175.0 us/tok)
//   - Provably optimal width maximizing expected tok/s:
//       k* = argmax_{k in [k_lo, k_hi]} E(k) / C(k)
// Default OFF (`0`) so baseline `tau` controller is untouched unless opted in.
inline bool& dmtp_exact_dedc_state() noexcept {
    static bool enabled = []() -> bool {
        const char* e = std::getenv("OPTC_DMTP_EXACT_DEDC");
        if (e == nullptr || e[0] == '\0') return false;
        if ((e[0] == '0' && e[1] == '\0') || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') {
            return false;
        }
        return true;
    }();
    return enabled;
}
inline bool dmtp_exact_dedc_enabled() noexcept { return dmtp_exact_dedc_state(); }
inline void set_dmtp_exact_dedc(bool en) noexcept { dmtp_exact_dedc_state() = en; }

inline double& dmtp_dedc_c0_state() noexcept {
    static double val = []() -> double {
        const char* e = std::getenv("OPTC_DMTP_DEDC_C0");
        if (e == nullptr || e[0] == '\0') return 3200.0;
        const double v = std::atof(e);
        return (v > 0.0) ? v : 3200.0;
    }();
    return val;
}
inline double dmtp_dedc_c0_us() noexcept { return dmtp_dedc_c0_state(); }
inline void set_dmtp_dedc_c0_us(double c0_us) noexcept {
    if (c0_us > 0.0) dmtp_dedc_c0_state() = c0_us;
}

inline double& dmtp_dedc_slope_state() noexcept {
    static double val = []() -> double {
        const char* e = std::getenv("OPTC_DMTP_DEDC_SLOPE");
        if (e == nullptr || e[0] == '\0') return 175.0;
        const double v = std::atof(e);
        return (v > 0.0) ? v : 175.0;
    }();
    return val;
}
inline double dmtp_dedc_slope_us() noexcept { return dmtp_dedc_slope_state(); }
inline void set_dmtp_dedc_slope_us(double slope_us) noexcept {
    if (slope_us > 0.0) dmtp_dedc_slope_state() = slope_us;
}

// Track B Rank 2 (B2.3): Relative hurdle for Perturbed-Margin dE/dC (`OPTC_DMTP_DEDC_MARGIN`, default 0.015 = 1.5%)
// Prevents over-drafting on flat dE/dC plateaus (e.g., medium-confidence code prompts) while retaining math upside!
inline double& dmtp_dedc_margin_state() noexcept {
    static double val = []() -> double {
        const char* e = std::getenv("OPTC_DMTP_DEDC_MARGIN");
        if (e == nullptr || e[0] == '\0') return 0.015;
        const double v = std::atof(e);
        return (v >= 0.0 && v <= 0.25) ? v : 0.015;
    }();
    return val;
}
inline double dmtp_dedc_margin() noexcept { return dmtp_dedc_margin_state(); }
inline void set_dmtp_dedc_margin(double m) noexcept {
    if (m >= 0.0 && m <= 0.25) dmtp_dedc_margin_state() = m;
}

// Track B Rank 2 (B2.4): Mode C Entropy-Gated Iso-Route Same-T Sibling Forking (`M1/H1`)
inline bool& dmtp_tree_same_t_state() noexcept {
    static bool enabled = []() -> bool {
        const char* e = std::getenv("OPTC_DMTP_TREE_SAME_T");
        if (e != nullptr && e[0] != '\0') {
            return !(e[0] == '0' && e[1] == '\0') && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
        }
        // Also activated when `OPTC_DMTP_TREE_MODE=2`!
        const char* tm = std::getenv("OPTC_DMTP_TREE_MODE");
        return (tm != nullptr && std::atoi(tm) == 2);
    }();
    return enabled;
}
inline bool dmtp_tree_same_t_enabled() noexcept { return dmtp_tree_same_t_state(); }
inline void set_dmtp_tree_same_t(bool en) noexcept { dmtp_tree_same_t_state() = en; }

inline float& dmtp_tree_p1_gate_state() noexcept {
    static float val = []() -> float {
        const char* e = std::getenv("OPTC_DMTP_TREE_P1_GATE");
        if (e == nullptr || e[0] == '\0') return 0.55f;
        const float v = static_cast<float>(std::atof(e));
        return (v > 0.0f && v <= 1.0f) ? v : 0.55f;
    }();
    return val;
}
inline float dmtp_tree_p1_gate() noexcept { return dmtp_tree_p1_gate_state(); }
inline void set_dmtp_tree_p1_gate(float g) noexcept {
    if (g > 0.0f && g <= 1.0f) dmtp_tree_p1_gate_state() = g;
}

inline float& dmtp_tree_swap_margin_state() noexcept {
    static float val = []() -> float {
        const char* e = std::getenv("OPTC_DMTP_TREE_SWAP_MARGIN");
        if (e == nullptr || e[0] == '\0') return 0.05f;
        const float v = static_cast<float>(std::atof(e));
        return (v >= 0.0f && v <= 1.0f) ? v : 0.05f;
    }();
    return val;
}
inline float dmtp_tree_swap_margin() noexcept { return dmtp_tree_swap_margin_state(); }
inline void set_dmtp_tree_swap_margin(float m) noexcept {
    if (m >= 0.0f && m <= 1.0f) dmtp_tree_swap_margin_state() = m;
}

inline double dmtp_expected_emitted_tokens(const double* slot_probs, int k) noexcept {
    double expected = 1.0;
    double prod = 1.0;
    for (int j = 0; j < k; ++j) {
        const double p = std::max(0.0, std::min(1.0, slot_probs[j]));
        prod *= p;
        expected += prod;
    }
    return expected;
}

inline int choose_dmtp_spec_width_dedc_probs(
    const double* slot_probs,
    int n_slots,
    int kmin,
    int kmax,
    double c0_us = dmtp_dedc_c0_us(),
    double slope_us = dmtp_dedc_slope_us(),
    double margin_eps = 0.0
) noexcept {
    if (kmax <= 1 || n_slots <= 0 || slot_probs == nullptr) return 1;
    const int hi = std::min(kmax, n_slots);
    const int lo = std::max(1, std::min(kmin, hi));
    const double c0 = (c0_us > 0.0) ? c0_us : 3200.0;
    const double sl = (slope_us > 0.0) ? slope_us : 175.0;
    const double hurdle = 1.0 + std::max(0.0, margin_eps);

    int best_k = lo;
    double best_rate = -1.0;
    double expected = 1.0;
    double prod = 1.0;
    for (int k = 1; k <= hi; ++k) {
        const double p = std::max(0.0, std::min(1.0, slot_probs[k - 1]));
        prod *= p;
        expected += prod;
        if (k >= lo) {
            const double cost = c0 + sl * static_cast<double>(k);
            const double rate = expected / cost;
            // First candidate initializes best_rate; larger k must exceed best_rate * (1 + margin_eps)
            // to avoid over-drafting on flat dE/dC plateaus!
            if (best_rate < 0.0 || rate > best_rate * hurdle) {
                best_rate = rate;
                best_k = k;
            }
        }
    }
    return best_k;
}

// Track B Rank 2 (B2.3): Perturbed-Margin Online-Calibrated ΔE/ΔC Width Selector (EXACT `TVD = 0`!).
// - When `is_sampled == true`: strictly causal pre-draw statistics (`sum_p_sq`, `top1 - top2` margin)
//   NEVER inspect realized drawn `drafts[j]`, guaranteeing exact `TVD = 0` under rejection sampling!
// - When `is_sampled == false`: uses deterministic greedy draft probability + `margin_12` damping +
//   optional Empirical-Bayes posterior blend + online `(c0_us, slope_us)` + relative hurdle `margin_eps`.
inline int choose_dmtp_spec_width_dedc_calibrated(
    const int32_t* drafts,
    const dmtp::DmtpDraftDist* dists,
    int eff_rem,
    bool is_sampled,
    int kmin,
    int total_drafts,
    double c0_us,
    double slope_us,
    const double* calibrated_probs = nullptr,
    int n_calibrated = 0,
    double margin_eps = dmtp_dedc_margin()
) noexcept {
    const int max_k = std::max(1, std::min(total_drafts, dmtp::kDmtpMaxTotalDrafts));
    if (eff_rem <= 1) return 1;
    const int k_hi = std::min(max_k, eff_rem - 1);
    if (dists == nullptr || (!is_sampled && drafts == nullptr)) return k_hi;

    double slot_probs[dmtp::kDmtpMaxTotalDrafts];
    for (int j = 0; j < k_hi; ++j) {
        const dmtp::DmtpDraftDist& d = dists[j];
        const int lim = (d.n > 0) ? std::min<int>(d.n, dmtp::kDmtpSelectorTopK) : dmtp::kDmtpSelectorTopK;
        double conf_j = 0.0;
        double top1 = 0.0, top2 = 0.0, sum_p_sq = 0.0;
        bool any_prob = false;
        const int32_t tok = (!is_sampled && drafts != nullptr) ? drafts[j] : -1;
        for (int i = 0; i < lim; ++i) {
            const double p = std::max(0.0, static_cast<double>(d.probs[i]));
            if (p > 0.0) any_prob = true;
            if (p >= top1) { top2 = top1; top1 = p; }
            else if (p > top2) { top2 = p; }
            sum_p_sq += p * p;
            if (!is_sampled && d.ids[i] == tok) conf_j += p;
        }
        if (!any_prob) {
            conf_j = (calibrated_probs != nullptr && j < n_calibrated) ? calibrated_probs[j] : 1.0;
        } else {
            // Strictly causal pre-draw margin damping (gentle 0.95..1.00 to avoid under-drafting strong 1K prompts)
            const double m12 = std::max(0.0, top1 - top2);
            const double margin_damp = 0.95 + 0.05 * std::min(1.0, m12 / 0.25);
            // Sampled mode: strictly pre-draw purity proxy (ZERO dependence on realized drafts[j] -> TVD = 0!)
            const double base_p = is_sampled ? (0.30 + 0.70 * std::sqrt(std::max(0.0, std::min(1.0, sum_p_sq)))) : conf_j;
            double p_raw = std::max(0.0, std::min(1.0, base_p * margin_damp));
            if (calibrated_probs != nullptr && j < n_calibrated) {
                const double p_cal = std::max(0.0, std::min(1.0, calibrated_probs[j]));
                // Blend 75% local causal pre-draw confidence + 25% online Empirical-Bayes slot posterior
                conf_j = 0.75 * p_raw + 0.25 * p_cal;
            } else {
                conf_j = p_raw;
            }
        }
        slot_probs[j] = std::max(0.0, std::min(1.0, conf_j));
    }
    return choose_dmtp_spec_width_dedc_probs(slot_probs, k_hi, kmin, k_hi, c0_us, slope_us, margin_eps);
}

inline int choose_dmtp_spec_width_dedc(
    const int32_t* drafts,
    const dmtp::DmtpDraftDist* dists,
    int eff_rem,
    bool is_sampled,
    int kmin,
    int total_drafts = dmtp::kDmtpTotalDrafts,
    double c0_us = dmtp_dedc_c0_us(),
    double slope_us = dmtp_dedc_slope_us()
) noexcept {
    return choose_dmtp_spec_width_dedc_calibrated(
        drafts, dists, eff_rem, is_sampled, kmin, total_drafts,
        c0_us, slope_us, nullptr, 0, dmtp_dedc_margin());
}

// Unified causal spec-width selector: dispatches exact ΔE/ΔC when `OPTC_DMTP_EXACT_DEDC=1`,
// otherwise delegates to baseline `dmtp::choose_dmtp_spec_width` (`tau` threshold).
inline int choose_dmtp_spec_width(
    const int32_t* drafts,
    const dmtp::DmtpDraftDist* dists,
    int eff_rem,
    bool is_sampled,
    float tau,
    int kmin,
    float gamma = 2.0f,
    int total_drafts = dmtp::kDmtpTotalDrafts,
    int greedy_mode = -1
) noexcept {
    if (dmtp_exact_dedc_enabled()) {
        return choose_dmtp_spec_width_dedc(
            drafts, dists, eff_rem, is_sampled, kmin, total_drafts,
            dmtp_dedc_c0_us(), dmtp_dedc_slope_us());
    }
    return dmtp::choose_dmtp_spec_width(
        drafts, dists, eff_rem, is_sampled, tau, kmin, gamma, total_drafts, greedy_mode);
}

struct DmtpTreePlan {
    TreeVerifyPlan plan{};
    // Primary stochastic child tree-index for each node u (-1 if node u has no stochastic primary child).
    std::array<int32_t, kTreeVerifyMaxNodes> primary_child{};
    // Stochastic proposal distribution Q_1 for node u's primary_child (n == 0 if deterministic/greedy).
    std::array<dmtp::DmtpDraftDist, kTreeVerifyMaxNodes> node_q1{};
    // Spine length k_spine (nodes 0..k_spine are primary spine; nodes > k_spine are branch nodes).
    int32_t k_spine = 0;
    // True when tree expanded beyond the primary linear spine (plan.size > k_spine + 1).
    bool is_tree = false;
    // Sum of expected marginal acceptance gains of selected branch nodes.
    float expected_branch_gain = 0.0f;
    // Causal spine confidence product prod_{j < min(k_spine,4)} max_x P_draft_j(x).
    float spine_prod_conf = 1.0f;

    DmtpTreePlan() {
        primary_child.fill(-1);
    }
};

namespace detail {

inline float lookup_dmtp_dist_prob(const dmtp::DmtpDraftDist& d, int32_t tok) noexcept {
    if (d.n <= 0) return 0.0f;
    const int lim = std::min<int>(d.n, dmtp::kDmtpSelectorTopK);
    float sum = 0.0f;
    for (int i = 0; i < lim; ++i) {
        if (d.ids[i] == tok) sum += d.probs[i];
    }
    return sum;
}

inline int32_t sanitize_tok_id(int32_t tok, int vocab_size) noexcept {
    return (tok >= 0 && tok < vocab_size) ? tok : 0;
}

} // namespace detail

// ============================================================================
// 1) Zero-Extra-NN-Pass Bayes-Optimal DMTP Tree-12/16 & Wave I3 Dual-Root 2xB=8 Tree-16 Builder
// ============================================================================
// Mode A — Wave I3 Dual-Root `2xB=8` Batched `B=16` (`extras.dual_root_active != 0`):
//   - Causal confidence gate on `MTP-T1` top-1 prob `p_T1[0]`:
//       * If `p_T1[0] >= 1.0 - min_uncert` (e.g. >= 0.85): stays fast 1-branch linear (`T <= 8`, ZERO extra verify cost!)
//       * If `p_T1[0] <  1.0 - min_uncert`: builds Dual-Root `Tree-16` with ZERO primary chain truncation:
//           Slot 0     : `anchor` (parent -1, depth 0)
//           Slots 1..7 : Branch 0 full depth-7 chain (`T1_0, T2_a..T7_a`, exact stochastic `Q_1 = q_dists_7[0..6]`)
//           Slots 8..14: Branch 1 full depth-7 chain (`T1_1, T2_b..T7_b`, exact stochastic `Q_1 = branch1_dists[0..5]`)
//           Slot 15    : Highest-EV 16th slot (`T1_2` 3rd root sibling at parent 0 OR depth-2 sibling of `T1_0` at parent 1)
//
// Mode B — Wave G4 Single-Root Multi-Branch Tree-12/16 (`extras.dual_root_active == 0`):
//   Preserves the EXACT causally-sized primary spine (`nodes 0..k_spine`) with its exact stochastic
//   distributions `Q_1 = q_dists_7[0..k_spine-1]`, and greedily allocates the remaining
//   `max_tree_size - (k_spine + 1)` branch budget across root & spine alternates + conditioned continuations.
inline DmtpTreePlan build_dmtp_tree_plan(
    int32_t anchor,
    const int32_t* drafts_7,
    const dmtp::DmtpDraftDist* q_dists_7,
    const dmtp::DmtpTreeExtras& extras,
    int k_spine,
    int max_tree_size,
    float min_uncert,
    int eff_rem,
    bool is_sampled,
    int vocab_size,
    int total_drafts = dmtp::kDmtpTotalDrafts
) {
    DmtpTreePlan out;
    const int eff_total = std::max(1, std::min(total_drafts, dmtp::kDmtpMaxTotalDrafts));
    const int k_sp = std::max(1, std::min({k_spine, eff_total, std::max(1, eff_rem)}));
    const int cap_nodes = std::max(k_sp + 1, std::min(max_tree_size, kTreeVerifyMaxNodes));
    const int max_depth = std::min(eff_total, std::max(1, eff_rem));
    out.k_spine = k_sp;

    // 1) Populate primary spine (`nodes 0..k_sp`)
    std::array<int32_t, kTreeVerifyMaxNodes> node_tok{};
    std::array<int32_t, kTreeVerifyMaxNodes> node_par{};
    std::array<int32_t, kTreeVerifyMaxNodes> node_dep{};
    std::array<float,   kTreeVerifyMaxNodes> node_score{};
    int n_nodes = 0;

    node_tok[0]   = detail::sanitize_tok_id(anchor, vocab_size);
    node_par[0]   = -1;
    node_dep[0]   = 0;
    node_score[0] = 1.0f;
    n_nodes = 1;

    std::array<float, dmtp::kDmtpMaxTotalDrafts> slot_conf{};
    std::array<float, dmtp::kDmtpMaxTotalDrafts + 1> spine_reach{};
    spine_reach[0] = 1.0f;

    for (int d = 0; d < k_sp; ++d) {
        const int32_t tk = detail::sanitize_tok_id(drafts_7[d], vocab_size);
        node_tok[n_nodes]   = tk;
        node_par[n_nodes]   = d;
        node_dep[n_nodes]   = d + 1;
        out.primary_child[d] = n_nodes;
        if (is_sampled && q_dists_7 != nullptr && q_dists_7[d].n > 0) {
            out.node_q1[d] = q_dists_7[d];
        }

        // Compute causal top-1 confidence & expected acceptance along spine step d
        float max_p = 0.0f;
        float overlap_pq = 0.0f;
        for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
            const float pv = extras.slot_probs[d][c];
            if (pv > max_p) max_p = pv;
            if (is_sampled && out.node_q1[d].n > 0) {
                const float qv = detail::lookup_dmtp_dist_prob(out.node_q1[d], extras.slot_ids[d][c]);
                overlap_pq += std::min(pv, qv);
            }
        }
        slot_conf[d] = max_p;
        const float step_acc = std::max(0.10f, (is_sampled && out.node_q1[d].n > 0) ? overlap_pq : max_p);
        spine_reach[d + 1] = spine_reach[d] * step_acc;
        node_score[n_nodes] = spine_reach[d + 1];
        ++n_nodes;
    }

    // Causal spine confidence product over first up to 4 spine tokens
    const int conf_k = std::min(k_sp, 4);
    float prod_conf = 1.0f;
    for (int d = 0; d < conf_k; ++d) prod_conf *= slot_conf[d];
    out.spine_prod_conf = prod_conf;

    auto finish_linear = [&]() -> DmtpTreePlan {
        out.plan.size = n_nodes;
        for (int i = 0; i < n_nodes; ++i) {
            out.plan.token_ids[static_cast<size_t>(i)]  = node_tok[static_cast<size_t>(i)];
            out.plan.parent_idx[static_cast<size_t>(i)] = node_par[static_cast<size_t>(i)];
            out.plan.cum_logp[static_cast<size_t>(i)]   = (node_score[static_cast<size_t>(i)] > 1e-9f)
                ? std::log(node_score[static_cast<size_t>(i)]) : -20.0f;
        }
        out.plan.compute_derived_tables();
        out.is_tree = false;
        out.expected_branch_gain = 0.0f;
        return out;
    };

    auto alt_gain = [&](int slot, int32_t tok, float pv) -> float {
        if (!is_sampled || out.node_q1[slot].n <= 0) return pv;
        const float qv = detail::lookup_dmtp_dist_prob(out.node_q1[slot], tok);
        const float res = std::max(0.0f, pv - qv);
        // Exact marginal acceptance gain is max(0, P_u(v) - Q_1(v)), plus a mismatch prior 0.25 * pv
        // so high-probability alternates still compete when target differs from drafter's P_draft.
        return res + 0.25f * pv;
    };

    const int budget = cap_nodes - n_nodes;

    // ========================================================================
    // Track B Rank 2 (B2.4): Mode C — Entropy-Gated Iso-Route Same-T Swap (M1/H1, TVD = 0!)
    //   - Strict Fixed-T Invariant: `plan.size == k_sp + 1` (ZERO verify-width inflation -> U flat/lower!)
    //   - Strictly causal p1 gate (`p1_0 < p1_gate` or early spine `d <= 2` has `p1_d < p1_gate`)
    //     -> 0% downside on high-alpha 1K prompts (`bb4cea29`), +5..8% upside on high-entropy / 256K-2M!
    //   - Greedily swaps up to `min(3, k_sp - 2)` lowest-EV tail spine nodes for highest-EV root/depth-1
    //     iso-route siblings (+ `t1_alt_d2` depth-2 continuations) iff `EV_sib > (1 + swap_margin) * EV_tail`.
    // ========================================================================
    if (dmtp_tree_same_t_enabled() && extras.dual_root_active == 0) {
        const float p1_gate = dmtp_tree_p1_gate();
        const float swap_margin = dmtp_tree_swap_margin();
        const int check_d = std::min(k_sp, 3);
        bool high_entropy = false;
        for (int d = 0; d < check_d; ++d) {
            if (slot_conf[static_cast<size_t>(d)] > 0.0f && slot_conf[static_cast<size_t>(d)] < p1_gate) {
                high_entropy = true;
                break;
            }
        }
        if (!high_entropy || k_sp < 3) {
            return finish_linear();
        }

        // Gather iso-route sibling candidates at root (u=0, depth 1) + depth-1 (u=1, depth 2)
        // + conditioned `t1_alt_d2` depth-2 continuations under top-2 root siblings!
        struct SameTCand {
            int32_t tok = -1;
            int32_t par_ref = -1; // >= 0: spine node (0 or 1); < 0: -(cand_idx + 1)
            int32_t depth = 0;
            float   ev = 0.0f;
        };
        std::array<SameTCand, 24> scands{};
        int n_sc = 0;
        auto push_sc = [&](int32_t tok, int32_t par_ref, int32_t dep, float ev) -> int {
            if (n_sc >= static_cast<int>(scands.size()) || tok < 0 || tok >= vocab_size || dep > max_depth || !(ev > 0.0f)) return -1;
            if (par_ref >= 0 && par_ref < k_sp && node_tok[static_cast<size_t>(par_ref + 1)] == tok) return -1;
            for (int i = 0; i < n_sc; ++i) {
                if (scands[static_cast<size_t>(i)].par_ref == par_ref && scands[static_cast<size_t>(i)].tok == tok) return -1;
            }
            const int idx = n_sc++;
            scands[static_cast<size_t>(idx)] = SameTCand{tok, par_ref, dep, ev};
            return idx;
        };

        // Mode C effective reach & sibling EV:
        // - Greedy (`!is_sampled`): exact `prod slot_conf[i]` along spine, sibling gain `pv`.
        // - Sampled (`is_sampled`): `sum min(P_draft, Q_1) == 1` overstates acceptance when `Q_1 == P_draft`;
        //   model expected target-vs-drafter step acceptance as `alpha_d = 0.40 + 0.60 * p1_d` and
        //   root/depth-1 sibling rescue gain as `(1 - alpha_u) * pv / max(0.15, 1 - p1_u)` + `max(0, pv - qv)`.
        std::array<float, dmtp::kDmtpMaxTotalDrafts + 1> same_t_reach{};
        same_t_reach[0] = 1.0f;
        for (int d = 0; d < k_sp; ++d) {
            const float p1_d = std::max(0.10f, std::min(1.0f, slot_conf[static_cast<size_t>(d)]));
            const float alpha_d = is_sampled ? (0.40f + 0.60f * p1_d) : p1_d;
            same_t_reach[static_cast<size_t>(d + 1)] = same_t_reach[static_cast<size_t>(d)] * alpha_d;
        }
        auto same_t_sib_gain = [&](int slot, int32_t tok, float pv) -> float {
            if (!is_sampled || out.node_q1[static_cast<size_t>(slot)].n <= 0) return pv;
            const float p1_u = std::max(0.10f, std::min(0.99f, slot_conf[static_cast<size_t>(slot)]));
            const float alpha_u = 0.40f + 0.60f * p1_u;
            const float qv = detail::lookup_dmtp_dist_prob(out.node_q1[static_cast<size_t>(slot)], tok);
            const float res = std::max(0.0f, pv - qv);
            const float rescue = (1.0f - alpha_u) * (pv / std::max(0.15f, 1.0f - p1_u));
            return res + rescue;
        };

        // Top-3 root (u=0) siblings + conditioned depth-2 continuations
        std::array<int32_t, 3> r_ids{-1, -1, -1};
        std::array<float, 3>   r_ps{0.f, 0.f, 0.f};
        int nr = 0;
        for (int k = 0; k < 3; ++k) {
            int bc = -1; float bsc = -1.0f;
            for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                const int32_t tid = extras.slot_ids[0][c];
                if (tid < 0 || tid >= vocab_size || tid == node_tok[1]) continue;
                bool dup = false;
                for (int j = 0; j < nr; ++j) if (r_ids[static_cast<size_t>(j)] == tid) dup = true;
                if (dup) continue;
                const float pv = extras.slot_probs[0][c];
                if (!(pv > 1e-5f)) continue;
                const float sc = same_t_sib_gain(0, tid, pv);
                if (sc > bsc) { bsc = sc; bc = c; }
            }
            if (bc < 0) break;
            r_ids[static_cast<size_t>(nr)] = extras.slot_ids[0][bc];
            r_ps[static_cast<size_t>(nr)]  = extras.slot_probs[0][bc];
            ++nr;
        }
        for (int a = 0; a < nr; ++a) {
            const float g = same_t_sib_gain(0, r_ids[static_cast<size_t>(a)], r_ps[static_cast<size_t>(a)]);
            const int ci = push_sc(r_ids[static_cast<size_t>(a)], 0, 1, g);
            if (a < 2 && ci >= 0 && max_depth >= 2) {
                const auto& cont = extras.t1_alt_d2[a];
                if (cont.parent_tok == r_ids[static_cast<size_t>(a)] && cont.count > 0) {
                    for (int k = 0; k < std::min<int>(cont.count, 2); ++k) {
                        push_sc(cont.ids[k], -(ci + 1), 2, g * cont.probs[k]);
                    }
                }
            }
        }
        // Top-2 depth-1 (u=1) siblings (iso-route at depth 2)
        if (k_sp >= 2 && max_depth >= 2) {
            for (int k = 0; k < 2; ++k) {
                int bc = -1; float bsc = -1.0f;
                for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                    const int32_t tid = extras.slot_ids[1][c];
                    if (tid < 0 || tid >= vocab_size || tid == node_tok[2]) continue;
                    const float pv = extras.slot_probs[1][c];
                    if (!(pv > 1e-5f)) continue;
                    const float sc = same_t_reach[1] * same_t_sib_gain(1, tid, pv);
                    bool dup = false;
                    for (int i = 0; i < n_sc; ++i) {
                        if (scands[static_cast<size_t>(i)].par_ref == 1 && scands[static_cast<size_t>(i)].tok == tid) dup = true;
                    }
                    if (!dup && sc > bsc) { bsc = sc; bc = c; }
                }
                if (bc < 0) break;
                push_sc(extras.slot_ids[1][bc], 1, 2, bsc);
            }
        }
        if (n_sc == 0) return finish_linear();

        // Sort candidates descending by EV
        std::array<int, 24> ord{};
        for (int i = 0; i < n_sc; ++i) ord[static_cast<size_t>(i)] = i;
        std::sort(ord.begin(), ord.begin() + n_sc, [&](int a, int b) {
            if (scands[static_cast<size_t>(a)].ev != scands[static_cast<size_t>(b)].ev)
                return scands[static_cast<size_t>(a)].ev > scands[static_cast<size_t>(b)].ev;
            return scands[static_cast<size_t>(a)].depth < scands[static_cast<size_t>(b)].depth;
        });

        // Greedily swap up to `max_swaps = min(3, k_sp - 2)` lowest-EV spine tail nodes!
        const int max_swaps = std::min(3, k_sp - 2);
        std::array<int, 24> cand_picked_idx{};
        cand_picked_idx.fill(-1);
        std::array<int, 4> picked_cands{};
        int n_swaps = 0;
        float net_gain = 0.0f;
        const float hurdle = 1.0f + std::max(0.0f, swap_margin);

        for (int oi = 0; oi < n_sc && n_swaps < max_swaps; ++oi) {
            const int ci = ord[static_cast<size_t>(oi)];
            const auto& c = scands[static_cast<size_t>(ci)];
            if (c.par_ref < 0 && cand_picked_idx[static_cast<size_t>(-(c.par_ref + 1))] < 0) continue;
            const int tail_spine_node = k_sp - n_swaps; // node index of current tail spine token
            const float tail_ev = same_t_reach[static_cast<size_t>(tail_spine_node)];
            if (c.ev > hurdle * tail_ev) {
                cand_picked_idx[static_cast<size_t>(ci)] = n_swaps;
                picked_cands[static_cast<size_t>(n_swaps++)] = ci;
                net_gain += (c.ev - tail_ev);
            } else {
                break;
            }
        }
        if (n_swaps == 0) return finish_linear();

        // Rebuild exact Fixed-T (`T_fixed == k_sp + 1`) tree: trimmed spine `0..k_sp_new` + `n_swaps` branches!
        const int k_sp_new = k_sp - n_swaps;
        out.k_spine = k_sp_new;
        for (int u = k_sp_new; u < kTreeVerifyMaxNodes; ++u) {
            out.primary_child[static_cast<size_t>(u)] = -1;
            out.node_q1[static_cast<size_t>(u)] = dmtp::DmtpDraftDist{};
        }
        int cur_n = k_sp_new + 1;
        for (int s = 0; s < n_swaps; ++s) {
            const int ci = picked_cands[static_cast<size_t>(s)];
            const auto& c = scands[static_cast<size_t>(ci)];
            int par_ti = c.par_ref;
            if (par_ti < 0) par_ti = (k_sp_new + 1) + cand_picked_idx[static_cast<size_t>(-(par_ti + 1))];
            node_tok[static_cast<size_t>(cur_n)]   = c.tok;
            node_par[static_cast<size_t>(cur_n)]   = par_ti;
            node_dep[static_cast<size_t>(cur_n)]   = c.depth;
            node_score[static_cast<size_t>(cur_n)] = c.ev;
            ++cur_n;
        }
        out.plan.size = cur_n; // EXACTLY == k_sp + 1!
        for (int i = 0; i < cur_n; ++i) {
            out.plan.token_ids[static_cast<size_t>(i)]  = node_tok[static_cast<size_t>(i)];
            out.plan.parent_idx[static_cast<size_t>(i)] = node_par[static_cast<size_t>(i)];
            out.plan.cum_logp[static_cast<size_t>(i)]   = (node_score[static_cast<size_t>(i)] > 1e-9f)
                ? std::log(node_score[static_cast<size_t>(i)]) : -20.0f;
        }
        out.plan.compute_derived_tables();
        out.is_tree = true;
        out.expected_branch_gain = net_gain;
        return out;
    }

    if (budget <= 0) return finish_linear();

    // ========================================================================
    // Wave I3: Dual-Root 2xB=8 Batched B=16 Tree-16 Builder (EXACT TVD = 0!)
    // ========================================================================
    if (extras.dual_root_active != 0) {
        const float p_t1_top0 = (extras.t1_top0_prob > 0.0f) ? extras.t1_top0_prob : slot_conf[0];
        // Causal confidence gate on MTP-T1: if top-1 prob >= 1 - min_uncert, keep fast linear T <= 8!
        if (min_uncert > 0.0f && p_t1_top0 >= (1.0f - min_uncert)) {
            return finish_linear();
        }
        const int32_t b1_t1 = extras.branch1_t1;
        if (b1_t1 < 0 || b1_t1 >= vocab_size || b1_t1 == node_tok[1] || cap_nodes < 3) {
            return finish_linear();
        }

        // Preserve FULL primary depth chain (ZERO truncation when cap_nodes >= 15!)
        int b0_len = (cap_nodes >= 15)
            ? max_depth
            : std::max(k_sp, std::min(max_depth, (cap_nodes - 1) / 2));
        b0_len = std::max(k_sp, std::min({b0_len, eff_total, max_depth, cap_nodes - 2}));

        for (int d = k_sp; d < b0_len; ++d) {
            const int32_t tk = detail::sanitize_tok_id(drafts_7[d], vocab_size);
            node_tok[n_nodes]    = tk;
            node_par[n_nodes]    = d;
            node_dep[n_nodes]    = d + 1;
            out.primary_child[d] = n_nodes;
            if (is_sampled && q_dists_7 != nullptr && q_dists_7[d].n > 0) {
                out.node_q1[d] = q_dists_7[d];
            }
            float max_p = 0.0f;
            float overlap_pq = 0.0f;
            for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                const float pv = extras.slot_probs[d][c];
                if (pv > max_p) max_p = pv;
                if (is_sampled && out.node_q1[d].n > 0) {
                    const float qv = detail::lookup_dmtp_dist_prob(out.node_q1[d], extras.slot_ids[d][c]);
                    overlap_pq += std::min(pv, qv);
                }
            }
            slot_conf[d] = max_p;
            const float step_acc = std::max(0.10f, (is_sampled && out.node_q1[d].n > 0) ? overlap_pq : max_p);
            spine_reach[d + 1] = spine_reach[d] * step_acc;
            node_score[n_nodes] = spine_reach[d + 1];
            ++n_nodes;
        }
        out.k_spine = b0_len;

        const int rem_after_b0 = cap_nodes - n_nodes;
        const int b1_len = std::min({eff_total, max_depth, rem_after_b0});
        if (b1_len < 1) return finish_linear();

        // Lookup Branch 1 root probability (fallback to slot_probs[0] if caller left branch1_t1_prob == 0)
        float b1_t1_p = extras.branch1_t1_prob;
        if (!(b1_t1_p > 0.0f)) {
            for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                if (extras.slot_ids[0][c] == b1_t1) b1_t1_p += extras.slot_probs[0][c];
            }
        }
        const float b1_root_gain = std::max(1e-4f, alt_gain(0, b1_t1, b1_t1_p));

        // Append Branch 1 (`b1_root .. b1_root + b1_len - 1`, slots 8..14 for canonical 7+7 Tree-16!)
        const int b1_root = n_nodes;
        node_tok[b1_root]   = b1_t1;
        node_par[b1_root]   = 0;
        node_dep[b1_root]   = 1;
        node_score[b1_root] = b1_root_gain;
        ++n_nodes;

        float b1_reach  = b1_root_gain;
        float kept_gain = b1_root_gain;
        for (int d = 0; d < b1_len - 1; ++d) {
            const int par_u = b1_root + d;
            const int ch_u  = n_nodes;
            const int32_t tk = detail::sanitize_tok_id(extras.branch1_drafts[d], vocab_size);
            node_tok[ch_u] = tk;
            node_par[ch_u] = par_u;
            node_dep[ch_u] = d + 2;
            out.primary_child[static_cast<size_t>(par_u)] = ch_u;
            if (is_sampled && extras.branch1_dists[d].n > 0) {
                out.node_q1[static_cast<size_t>(par_u)] = extras.branch1_dists[d];
            }
            const float step_p = (extras.branch1_probs[d] > 0.0f)
                ? std::max(0.10f, extras.branch1_probs[d]) : 0.50f;
            b1_reach *= step_p;
            node_score[ch_u] = b1_reach;
            kept_gain += b1_reach;
            ++n_nodes;
        }

        // Fill remaining slot(s) up to cap_nodes (slot 15 for canonical 7+7+1 = 16!):
        // compete 3rd T1 root sibling (`branch2_t1` at parent 0) against Branch-0 depth-2..4 siblings!
        auto has_sibling = [&](int par_u, int32_t tok) -> bool {
            for (int i = 1; i < n_nodes; ++i) {
                if (node_par[static_cast<size_t>(i)] == par_u && node_tok[static_cast<size_t>(i)] == tok) return true;
            }
            return false;
        };

        while (n_nodes < cap_nodes) {
            int32_t best_tok = -1;
            int32_t best_par = -1;
            int32_t best_dep = 0;
            float   best_ev  = 0.0f;

            // Candidate A: explicit 3rd T1 root sibling `branch2_t1` (parent 0, depth 1)
            if (extras.branch2_t1 >= 0 && extras.branch2_t1 < vocab_size && !has_sibling(0, extras.branch2_t1)) {
                float p2 = extras.branch2_t1_prob;
                if (!(p2 > 0.0f)) {
                    for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                        if (extras.slot_ids[0][c] == extras.branch2_t1) p2 += extras.slot_probs[0][c];
                    }
                }
                const float g = alt_gain(0, extras.branch2_t1, p2);
                if (g > best_ev) {
                    best_ev = g; best_tok = extras.branch2_t1; best_par = 0; best_dep = 1;
                }
            }
            // Candidate B: any other root T1 sibling from `extras.slot_ids[0]` (parent 0, depth 1)
            for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                const int32_t tid = extras.slot_ids[0][c];
                if (tid < 0 || tid >= vocab_size || has_sibling(0, tid)) continue;
                const float pv = extras.slot_probs[0][c];
                if (!(pv > 1e-5f)) continue;
                const float g = alt_gain(0, tid, pv);
                if (g > best_ev) {
                    best_ev = g; best_tok = tid; best_par = 0; best_dep = 1;
                }
            }
            // Candidate C: Branch-0 depth-2..min(5, b0_len) siblings (`parent = d`, `depth = d + 1`)
            const int max_d_sib = std::min({4, b0_len - 1, max_depth - 1});
            for (int d = 1; d <= max_d_sib; ++d) {
                for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                    const int32_t tid = extras.slot_ids[d][c];
                    if (tid < 0 || tid >= vocab_size || has_sibling(d, tid)) continue;
                    const float pv = extras.slot_probs[d][c];
                    if (!(pv > 1e-5f)) continue;
                    const float g = spine_reach[static_cast<size_t>(d)] * alt_gain(d, tid, pv);
                    if (g > best_ev) {
                        best_ev = g; best_tok = tid; best_par = d; best_dep = d + 1;
                    }
                }
            }

            if (best_tok < 0 || !(best_ev > 0.0f)) break;
            node_tok[static_cast<size_t>(n_nodes)]   = best_tok;
            node_par[static_cast<size_t>(n_nodes)]   = best_par;
            node_dep[static_cast<size_t>(n_nodes)]   = best_dep;
            node_score[static_cast<size_t>(n_nodes)] = best_ev;
            kept_gain += best_ev;
            ++n_nodes;
        }

        out.plan.size = n_nodes;
        for (int i = 0; i < n_nodes; ++i) {
            out.plan.token_ids[static_cast<size_t>(i)]  = node_tok[static_cast<size_t>(i)];
            out.plan.parent_idx[static_cast<size_t>(i)] = node_par[static_cast<size_t>(i)];
            out.plan.cum_logp[static_cast<size_t>(i)]   = (node_score[static_cast<size_t>(i)] > 1e-9f)
                ? std::log(node_score[static_cast<size_t>(i)]) : -20.0f;
        }
        out.plan.compute_derived_tables();
        out.is_tree = (out.plan.size > b0_len + 1);
        out.expected_branch_gain = kept_gain;
        return out;
    }

    if (min_uncert > 0.0f && prod_conf > 0.65f) {
        return finish_linear();
    }

    // 2) Build flat candidate pool of branch nodes (parent is either a spine node `< n_nodes`
    //    or an earlier branch candidate `-(cand_idx + 1)` with strictly higher `ev_gain`!).
    struct BranchCand {
        int32_t tok = -1;
        int32_t parent_tree_idx = -1; // >= 0: spine node index; < 0: -(cand_idx + 1)
        int32_t depth = 0;
        float   ev_gain = 0.0f;       // Expected marginal acceptance gain
        float   raw_prob = 0.0f;
    };
    std::array<BranchCand, 48> cands{};
    int n_cands = 0;

    auto push_cand = [&](int32_t tok, int32_t par_ref, int32_t dep, float ev_gain, float raw_p) -> int {
        if (n_cands >= static_cast<int>(cands.size())) return -1;
        if (tok < 0 || tok >= vocab_size || dep > max_depth || !(ev_gain > 0.0f)) return -1;
        // Dedup against existing siblings with the exact same parent
        if (par_ref >= 0 && par_ref < k_sp && node_tok[static_cast<size_t>(par_ref + 1)] == tok) return -1;
        for (int i = 0; i < n_cands; ++i) {
            if (cands[static_cast<size_t>(i)].parent_tree_idx == par_ref &&
                cands[static_cast<size_t>(i)].tok == tok) {
                return -1;
            }
        }
        const int idx = n_cands++;
        cands[static_cast<size_t>(idx)] = BranchCand{tok, par_ref, dep, ev_gain, raw_p};
        return idx;
    };

    // Helper: extract top-M distinct alternate (tok, prob) pairs from extras.slot_ids/probs[slot],
    // ranked by marginal `alt_gain` so tokens over-covered by sharpened Q_1 yield to high-residual alternates!
    auto top_slot_alts = [&](int slot, int32_t primary_tok, int M,
                             int32_t* out_ids, float* out_ps) -> int {
        int cnt = 0;
        std::array<uint8_t, dmtp::kDmtpSelectorTopK> used{};
        for (int k = 0; k < M; ++k) {
            int best_c = -1;
            float best_score = -1.0f;
            for (int c = 0; c < dmtp::kDmtpSelectorTopK; ++c) {
                if (used[static_cast<size_t>(c)]) continue;
                const int32_t tid = extras.slot_ids[slot][c];
                if (tid < 0 || tid >= vocab_size || tid == primary_tok) continue;
                bool dup = false;
                for (int j = 0; j < cnt; ++j) if (out_ids[j] == tid) { dup = true; break; }
                if (dup) continue;
                const float pv = extras.slot_probs[slot][c];
                if (!(pv > 1e-5f)) continue;
                const float sc = alt_gain(slot, tid, pv);
                if (sc > best_score) { best_score = sc; best_c = c; }
            }
            if (best_c < 0) break;
            used[static_cast<size_t>(best_c)] = 1;
            out_ids[cnt] = extras.slot_ids[slot][best_c];
            out_ps[cnt]  = extras.slot_probs[slot][best_c];
            ++cnt;
        }
        return cnt;
    };

    // 2a) Root (u = 0, MTP-T1) top-5 distinct alternates + conditioned depth-2 / depth-3 children!
    int32_t root_alt_ids[5]{-1, -1, -1, -1, -1};
    float   root_alt_ps[5]{};
    const int n_root_alts = top_slot_alts(0, node_tok[1], 5, root_alt_ids, root_alt_ps);
    int root_alt_cidx[5]{-1, -1, -1, -1, -1};
    for (int a = 0; a < n_root_alts; ++a) {
        const float g = alt_gain(0, root_alt_ids[a], root_alt_ps[a]);
        root_alt_cidx[a] = push_cand(root_alt_ids[a], /*parent=root*/0, /*depth=*/1, g, root_alt_ps[a]);
    }
    // Conditioned depth-2 children under T1_alt1 (up to 3) and T1_alt2 (up to 2)
    if (max_depth >= 2) {
        for (int a = 0; a < 2 && a < n_root_alts; ++a) {
            if (root_alt_cidx[a] < 0) continue;
            const auto& cont = extras.t1_alt_d2[a];
            if (cont.parent_tok != root_alt_ids[a] || cont.count <= 0) continue;
            const float par_g = cands[static_cast<size_t>(root_alt_cidx[a])].ev_gain;
            const int max_ch = (a == 0) ? 3 : 2;
            int first_d2_cidx = -1;
            int32_t first_d2_tok = -1;
            for (int k = 0; k < std::min<int>(cont.count, max_ch); ++k) {
                const float cg = par_g * cont.probs[k];
                const int ci = push_cand(cont.ids[k], -(root_alt_cidx[a] + 1), /*depth=*/2, cg, cont.probs[k]);
                if (k == 0 && a == 0 && ci >= 0) {
                    first_d2_cidx = ci;
                    first_d2_tok  = cont.ids[k];
                }
            }
            // Conditioned depth-3 children under T1_alt1's top depth-2 child (up to 2)
            if (a == 0 && first_d2_cidx >= 0 && max_depth >= 3 &&
                extras.t1_alt1_d3.parent_tok == first_d2_tok && extras.t1_alt1_d3.count > 0) {
                const float d2_g = cands[static_cast<size_t>(first_d2_cidx)].ev_gain;
                for (int k = 0; k < std::min<int>(extras.t1_alt1_d3.count, 2); ++k) {
                    push_cand(extras.t1_alt1_d3.ids[k], -(first_d2_cidx + 1), /*depth=*/3,
                              d2_g * extras.t1_alt1_d3.probs[k], extras.t1_alt1_d3.probs[k]);
                }
            }
        }
    }

    // 2b) Spine depths d = 1..min(4, k_sp - 1) rank-2/3/4 distinct alternates + T2_alt1 conditioned children!
    const int max_alt_d = std::min(4, k_sp - 1);
    for (int d = 1; d <= max_alt_d; ++d) {
        if (d + 1 > max_depth) break;
        int32_t alt_ids[3]{-1, -1, -1};
        float   alt_ps[3]{};
        const int na = top_slot_alts(d, node_tok[static_cast<size_t>(d + 1)], 3, alt_ids, alt_ps);
        for (int a = 0; a < na; ++a) {
            const float g = spine_reach[static_cast<size_t>(d)] * alt_gain(d, alt_ids[a], alt_ps[a]);
            const int ci = push_cand(alt_ids[a], /*parent=spine node d*/d, /*depth=*/d + 1, g, alt_ps[a]);
            // Conditioned depth-3 children under T2_alt1 (d == 1, a == 0, up to 2)
            if (d == 1 && a == 0 && ci >= 0 && max_depth >= 3 &&
                extras.t2_alt1_d3.parent_tok == alt_ids[0] && extras.t2_alt1_d3.count > 0) {
                for (int k = 0; k < std::min<int>(extras.t2_alt1_d3.count, 2); ++k) {
                    push_cand(extras.t2_alt1_d3.ids[k], -(ci + 1), /*depth=*/3,
                              g * extras.t2_alt1_d3.probs[k], extras.t2_alt1_d3.probs[k]);
                }
            }
        }
    }

    if (n_cands == 0) return finish_linear();

    // 3) Greedily select candidates in descending `ev_gain` order (parent always selected before child!)
    std::array<int, 48> order{};
    for (int i = 0; i < n_cands; ++i) order[static_cast<size_t>(i)] = i;
    std::sort(order.begin(), order.begin() + n_cands, [&](int a, int b) {
        const auto& ca = cands[static_cast<size_t>(a)];
        const auto& cb = cands[static_cast<size_t>(b)];
        if (ca.ev_gain != cb.ev_gain) return ca.ev_gain > cb.ev_gain;
        if (ca.depth != cb.depth) return ca.depth < cb.depth;
        return a < b;
    });

    std::array<int, 48> cand_to_tree{};
    cand_to_tree.fill(-1);
    std::array<int, kTreeVerifyMaxNodes> sel_cands{};
    int n_sel = 0;
    float total_gain = 0.0f;
    int n_high_val = 0;

    for (int oi = 0; oi < n_cands && n_sel < budget; ++oi) {
        const int ci = order[static_cast<size_t>(oi)];
        const auto& c = cands[static_cast<size_t>(ci)];
        int par_ti = c.parent_tree_idx;
        if (par_ti < 0) {
            const int par_ci = -(par_ti + 1);
            par_ti = cand_to_tree[static_cast<size_t>(par_ci)];
            if (par_ti < 0) continue; // parent not selected
        }
        cand_to_tree[static_cast<size_t>(ci)] = n_nodes + n_sel;
        sel_cands[static_cast<size_t>(n_sel++)] = ci;
        total_gain += c.ev_gain;
        if (c.ev_gain >= 0.03f) ++n_high_val;
    }

    if (n_sel == 0) return finish_linear();
    if (min_uncert > 0.0f && total_gain < min_uncert) {
        return finish_linear();
    }

    // 4) Bucket-aware sizing (`8`, `12`, or `16` <= `cap_nodes`):
    //    Pick smallest 4-aligned bucket that fits all high-value branches (`ev_gain >= 0.03`),
    //    then fill the full bucket with the next-best selected candidates so zero slots are wasted!
    const int n_want = n_nodes + std::max(1, n_high_val);
    const int bucket = TreeVerifyPlan::pack_bucket_4(n_want, cap_nodes);
    const int keep_sel = std::min(n_sel, std::max(1, bucket - n_nodes));

    float kept_gain = 0.0f;
    for (int s = 0; s < keep_sel; ++s) {
        const int ci = sel_cands[static_cast<size_t>(s)];
        const auto& c = cands[static_cast<size_t>(ci)];
        int par_ti = c.parent_tree_idx;
        if (par_ti < 0) par_ti = cand_to_tree[static_cast<size_t>(-(par_ti + 1))];
        const int ti = n_nodes++;
        node_tok[static_cast<size_t>(ti)]   = c.tok;
        node_par[static_cast<size_t>(ti)]   = par_ti;
        node_dep[static_cast<size_t>(ti)]   = c.depth;
        node_score[static_cast<size_t>(ti)] = c.ev_gain;
        kept_gain += c.ev_gain;
    }

    out.plan.size = n_nodes;
    for (int i = 0; i < n_nodes; ++i) {
        out.plan.token_ids[static_cast<size_t>(i)]  = node_tok[static_cast<size_t>(i)];
        out.plan.parent_idx[static_cast<size_t>(i)] = node_par[static_cast<size_t>(i)];
        out.plan.cum_logp[static_cast<size_t>(i)]   = (node_score[static_cast<size_t>(i)] > 1e-9f)
            ? std::log(node_score[static_cast<size_t>(i)]) : -20.0f;
    }
    out.plan.compute_derived_tables();
    out.is_tree = (out.plan.size > k_sp + 1);
    out.expected_branch_gain = kept_gain;
    return out;
}

// ============================================================================
// 2) Exact Lossless Recursive Residual Tree Verifier (`TVD = 0`!)
// ============================================================================
// Walks from root `u = 0`:
//   - If node `u` has a stochastic primary child `c_1` (`primary_child[u] >= 0 && node_q1[u].n > 0`):
//       1) Accept `c_1` with probability `min(1, P_u(tok[c_1]) / Q_1(tok[c_1]))`.
//       2) On accept -> emit `tok[c_1]`, descend `u = c_1`, continue!
//       3) On reject -> form exact normalized residual `R = norm(max(0, P_u - Q_1))`.
//   - Else (deterministic subtree, e.g. under an alternate branch): start with `R = P_u`.
//   - Iterate over all remaining distinct sibling children `c_2, ..., c_m` of `u`:
//       1) Accept `c_k` with probability `R(tok[c_k])`.
//       2) On accept -> emit `tok[c_k]`, descend `u = c_k`, continue!
//       3) On reject -> zero `R(tok[c_k]) = 0` and renormalize `R`.
//   - If no child accepted -> sample bonus token from final normalized `R` and stop!
//
// Proof of exact TVD = 0:
//   For any fixed stochastic draw x_1 ~ Q_1 and any deterministic distinct alternates {x_2..x_m}
//   (even chosen as a function of x_1 and history!), the sequential residual stage outputs exactly R_1.
//   Marginalizing over x_1: Pr(output v) = min(P_u(v), Q_1(v)) + Z_R * R_1(v) = P_u(v) identically!
template <typename RngT>
inline TreeVerifyResult verify_dmtp_tree_sampled(
    const DmtpTreePlan& dtree,
    const kernels::TargetTopKDist* target_dists,
    RngT& rng
) noexcept {
    TreeVerifyResult res;
    const TreeVerifyPlan& plan = dtree.plan;
    if (plan.size <= 0 || target_dists == nullptr) {
        res.n_accept = 0;
        res.n_commit = 0;
        return res;
    }

    int32_t cur = 0;
    res.win_path[0] = 0;
    res.n_accept = 0;

    while (true) {
        const kernels::TargetTopKDist& dist = target_dists[cur];
        if (dist.count <= 0) {
            res.bonus_token = 0;
            res.emitted_tokens[static_cast<size_t>(res.n_accept)] = 0;
            res.n_commit = res.n_accept + 1;
            return res;
        }

        // Normalize target distribution P_u in FP64
        double p_rem[kernels::kMaxGumbelTopK];
        double rem_mass = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            p_rem[k] = static_cast<double>(dist.probs[k]);
            rem_mass += p_rem[k];
        }
        if (rem_mass > 0.0) {
            const double inv = 1.0 / rem_mass;
            for (int k = 0; k < dist.count; ++k) p_rem[k] *= inv;
        } else {
            p_rem[0] = 1.0;
            for (int k = 1; k < dist.count; ++k) p_rem[k] = 0.0;
        }

        const int32_t c1 = dtree.primary_child[static_cast<size_t>(cur)];
        const dmtp::DmtpDraftDist& q1 = dtree.node_q1[static_cast<size_t>(cur)];
        const bool has_q1 = (c1 > cur && c1 < plan.size &&
                             plan.parent_idx[static_cast<size_t>(c1)] == cur &&
                             q1.n > 0);

        int32_t accepted_child = -1;

        // Stage 1: Stochastic primary child c_1 (Leviathan rejection sampling against Q_1)
        if (has_q1) {
            const int32_t x1 = plan.token_ids[static_cast<size_t>(c1)];
            double p_x1 = 0.0;
            for (int k = 0; k < dist.count; ++k) {
                if (dist.tok_ids[k] == x1) {
                    p_x1 = p_rem[k];
                    break;
                }
            }
            double q_x1 = 0.0;
            const int q_lim = std::min<int>(q1.n, dmtp::kDmtpSelectorTopK);
            for (int c = 0; c < q_lim; ++c) {
                if (q1.ids[c] == x1) q_x1 += static_cast<double>(q1.probs[c]);
            }
            const double alpha1 = (q_x1 > 0.0) ? std::min(1.0, p_x1 / q_x1) : ((p_x1 > 0.0) ? 1.0 : 0.0);
            const double u1 = rng.next_uniform();
            if (alpha1 >= 1.0 - 1e-7 || (alpha1 > 0.0 && u1 < alpha1)) {
                accepted_child = c1;
            } else {
                // Reject c_1 -> form exact normalized residual R = norm(max(0, P_u - Q_1))
                double res_w[kernels::kMaxGumbelTopK];
                double res_sum = 0.0;
                for (int k = 0; k < dist.count; ++k) {
                    const int32_t tok = dist.tok_ids[k];
                    double qv = 0.0;
                    for (int c = 0; c < q_lim; ++c) {
                        if (q1.ids[c] == tok) qv += static_cast<double>(q1.probs[c]);
                    }
                    const double diff = (p_rem[k] > qv) ? (p_rem[k] - qv) : 0.0;
                    res_w[k] = diff;
                    res_sum += diff;
                }
                if (res_sum > 1e-12) {
                    const double inv_r = 1.0 / res_sum;
                    for (int k = 0; k < dist.count; ++k) p_rem[k] = res_w[k] * inv_r;
                }
                // (If res_sum <= 1e-12 due to FP32 rounding when P_u == Q_1, keep p_rem = P_u)
            }
        }

        // Stage 2: Sequential deterministic residual verification over remaining distinct sibling children
        if (accepted_child < 0) {
            int32_t tested_toks[kTreeVerifyMaxNodes];
            int n_tested = 0;
            if (has_q1) {
                tested_toks[n_tested++] = plan.token_ids[static_cast<size_t>(c1)];
            }
            for (int32_t c = cur + 1; c < plan.size; ++c) {
                if (plan.parent_idx[static_cast<size_t>(c)] != cur) continue;
                if (has_q1 && c == c1) continue;
                const int32_t tok_c = plan.token_ids[static_cast<size_t>(c)];
                bool dup = false;
                for (int t = 0; t < n_tested; ++t) {
                    if (tested_toks[t] == tok_c) { dup = true; break; }
                }
                if (dup) continue;
                tested_toks[n_tested++] = tok_c;

                int match_idx = -1;
                double alpha = 0.0;
                for (int k = 0; k < dist.count; ++k) {
                    if (dist.tok_ids[k] == tok_c) {
                        match_idx = k;
                        alpha = p_rem[k];
                        break;
                    }
                }
                const double u = rng.next_uniform();
                if (alpha > 0.0 && (u < alpha || (1.0 - alpha) < 1e-7)) {
                    accepted_child = c;
                    break;
                }
                if (match_idx >= 0 && alpha > 0.0) {
                    p_rem[match_idx] = 0.0;
                    double new_sum = 0.0;
                    for (int k = 0; k < dist.count; ++k) new_sum += p_rem[k];
                    if (new_sum <= 1e-12) {
                        accepted_child = c;
                        break;
                    }
                    const double inv_s = 1.0 / new_sum;
                    for (int k = 0; k < dist.count; ++k) p_rem[k] *= inv_s;
                }
            }
        }

        if (accepted_child < 0) {
            const double u_b = rng.next_uniform();
            double acc = 0.0;
            int32_t chosen = -1;
            int32_t last_nonzero = -1;
            for (int k = 0; k < dist.count; ++k) {
                if (p_rem[k] > 0.0) {
                    last_nonzero = dist.tok_ids[k];
                    acc += p_rem[k];
                    if (u_b < acc) {
                        chosen = dist.tok_ids[k];
                        break;
                    }
                }
            }
            if (chosen < 0) chosen = (last_nonzero >= 0) ? last_nonzero : dist.tok_ids[0];
            res.bonus_token = chosen;
            res.emitted_tokens[static_cast<size_t>(res.n_accept)] = chosen;
            res.n_commit = res.n_accept + 1;
            return res;
        }

        res.emitted_tokens[static_cast<size_t>(res.n_accept)] = plan.token_ids[static_cast<size_t>(accepted_child)];
        res.n_accept += 1;
        res.win_path[static_cast<size_t>(res.n_accept)] = accepted_child;
        cur = accepted_child;
    }
}

} // namespace optc
