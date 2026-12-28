#pragma once
// Phylotic Cross-Model Online Bayesian Confidence-Calibrated Speculation Controller
// (`bayesian_spec_controller.hpp`) — Pure C++20 header-only, ZERO CUDA headers!
//
// Optimizes expected throughput `E[tokens](src, k) / step_latency_ms(src, k)` online across:
//   - PLAIN      (k = 0)
//   - DRAFTER    (Tree / Linear B = 4 / 8 / 16 or custom widths)
//   - SAM_SHORT  (K = 4..15, 0 ms drafter-skip, protected by prose-safety LCB + hysteresis guard)
//   - SAM_BURST  (K = 16..63, 0 ms drafter-skip for long exact suffix matches)
//
// CAUSAL EXACTNESS INVARIANT (TVD = 0):
//   All decision entry points accept ONLY strictly causal pre-draw distributional summaries
//   (`PreDrawSlotFeature`: `top1_prob`, `sum_p_sq`, `p_draft` — NO token IDs!). Realized draft
//   tokens `d_j` are NEVER inspected before deciding slot `j`, preserving exact target-distribution
//   equivalence (TVD = 0) in both greedy and stochastic speculative decoding.
//
// Environment overrides (parsed via `BayesianSpecConfig::from_env()`):
//   - OPTC_SPEC_BAYESIAN=1/0  (default 1: enable Bayesian controller; 0 = static baseline policy)
//   - OPTC_SAM_SHORT_HIT=1/0  (default 1: allow SAM_SHORT K=4..15 drafter-skip when posterior wins)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace optc {

enum class SpecActionKind : uint8_t {
    PLAIN     = 0,
    DRAFTER   = 1,
    SAM_SHORT = 2,
    SAM_BURST = 3,
};

enum class SpecSource : uint8_t {
    DRAFTER   = 0,
    SAM_SHORT = 1,
    SAM_BURST = 2,
    kCount    = 3,
};

inline const char* spec_action_name(SpecActionKind a) noexcept {
    switch (a) {
        case SpecActionKind::PLAIN:     return "PLAIN";
        case SpecActionKind::DRAFTER:   return "DRAFTER";
        case SpecActionKind::SAM_SHORT: return "SAM_SHORT";
        case SpecActionKind::SAM_BURST: return "SAM_BURST";
    }
    return "PLAIN";
}

// Strictly causal pre-draw distributional summary for a single draft slot `j`
// computed strictly BEFORE drawing realized token `d_j`.
// Intentionally contains NO token ID field so realized tokens cannot leak into decisions.
struct PreDrawSlotFeature {
    float top1_prob = 0.0f; // Pre-draw peak probability max_v q_j(v) in [0, 1]
    float sum_p_sq  = 0.0f; // Pre-draw purity / collision probability sum_v q_j(v)^2 in (0, 1]
    float p_draft   = 0.0f; // Pre-draw confidence numerator (set to top1_prob or pre-draw proxy; falls back to top1_prob if <= 0)
    bool  valid     = false;
    float margin_12 = 0.0f; // Track B B2.3: strictly causal top1 - top2 margin in [0, 1] (telemetry / external dE/dC; ZERO token IDs -> TVD=0!)
};

struct BayesianSpecConfig {
    static constexpr int kMaxTrackedSlots = 64;

    bool bayesian_enabled      = true;  // Env: OPTC_SPEC_BAYESIAN=1/0
    bool sam_short_hit_enabled = true;  // Env: OPTC_SAM_SHORT_HIT=1/0

    // Candidate drafter widths (e.g. Tree/Linear B = 4, 8, 16)
    std::vector<int> drafter_widths = {4, 8, 16};
    int default_static_drafter_width = 8;

    // SAM candidate ranges
    int sam_short_min_k         = 4;
    int sam_short_max_k         = 15;
    int sam_burst_min_k         = 16;
    int sam_burst_max_k         = 63;
    int sam_short_min_match_len = 4;
    int sam_burst_min_match_len = 6;
    int sam_strong_match_len    = 10; // High-specificity exact suffix length (prose-safe floor)

    // Prose-safety guard for SAM_SHORT (K=4..15):
    // SAM_SHORT must beat active DRAFTER score by at least `(1 + sam_short_hysteresis_margin)`
    // using a conservative lower-confidence bound `mean - sam_short_lcb_z * stddev` on its Beta posterior.
    double sam_short_hysteresis_margin = 0.08; // +8% required relative tok/ms advantage over drafter
    double sam_short_lcb_z             = 0.75; // Conservative Beta LCB z-factor
    double sam_short_min_post_mean     = 0.35; // Minimum posterior slot-0 mean before short-hit triggers

    // Online Beta posterior dynamics with exponential forgetting
    double forgetting_gamma = 0.96; // Multiplicative decay per step in (0.5, 1.0]
    double min_effective_n  = 2.0;  // Floor on (alpha + beta) to avoid degenerate variance
    double max_effective_n  = 60.0; // Cap on (alpha + beta) for fast regime-shift adaptation

    // Initial weakly-informative Beta priors per source
    double drafter_prior_alpha          = 2.2;  // ~0.55 initial acceptance prior
    double drafter_prior_beta           = 1.8;
    double sam_short_prior_alpha        = 1.1;  // ~0.22 pessimistic prose-safe initial prior!
    double sam_short_prior_beta         = 3.9;
    double sam_short_strong_prior_alpha = 2.0;  // Conservative Beta(2, 2) on strong match; warmed by SAM_BURST hits
    double sam_short_strong_prior_beta  = 2.0;
    double sam_burst_prior_alpha        = 18.0; // ~0.968 sticky long-match prior (prevents width trap & starvation!)
    double sam_burst_prior_beta         = 0.6;
    double sam_burst_depth_decay        = 0.999; // Heavy-tailed continuity across full K=16..63 burst horizon
    int    sam_burst_backoff_min_obs    = 3;    // Only back off from SAM_BURST after >=3 empirical observations

    // Causal confidence feature calibration (greedy `top1 / ema`, sampled `p_draft / sum(p^2)`)
    double feature_ema_alpha     = 0.12;
    double confidence_logit_gain = 1.25; // Bounded log-odds modulation weight from causal confidence

    // Periodic `±1` width calibration probe (0 disables probing)
    int probe_interval_steps = 20;

    // Step latency model (ms), updated online via EWMA when observed_latency_ms > 0
    double latency_ewma_alpha  = 0.15;
    double base_verify_ms      = 2.50; // PLAIN (k=0) single-token step time
    double verify_per_tok_ms   = 0.08; // Marginal target verification ms per extra draft token
    double drafter_fixed_ms    = 1.20; // Drafter launch/setup overhead
    double drafter_per_tok_ms  = 0.06; // Marginal drafter cost per drafted slot
    double sam_fixed_ms        = 0.00; // 0 ms drafter-skip!
    double sam_per_tok_ms      = 0.00; // CPU SAM lookup is < 1 us

    static std::string read_env_str(const char* name) {
#ifdef _WIN32
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return "";
        std::string out(buf);
        std::free(buf);
        return out;
#else
        const char* v = std::getenv(name);
        return v ? std::string(v) : "";
#endif
    }

    static BayesianSpecConfig from_env(BayesianSpecConfig base = {}) {
        if (const std::string v = read_env_str("OPTC_SPEC_BAYESIAN"); !v.empty()) {
            base.bayesian_enabled = (std::atoi(v.c_str()) != 0);
        }
        if (const std::string v = read_env_str("OPTC_SAM_SHORT_HIT"); !v.empty()) {
            base.sam_short_hit_enabled = (std::atoi(v.c_str()) != 0);
        }
        return base;
    }
};

struct SpecStepQuery {
    bool is_sampled           = false;
    bool drafter_available    = true;
    bool drafter_is_tree      = true;
    bool sam_available        = true;
    int  sam_available_k      = 0;   // Continuation tokens available from SAM (0..63)
    int  sam_match_len        = 0;   // Suffix match length on already-committed prefix
    int  max_tokens_remaining = 64;  // Cap candidate k to remaining generation budget

    // Optional strictly causal pre-step / per-slot draft confidence features (NO token IDs!)
    PreDrawSlotFeature        pre_step_feature{};
    const PreDrawSlotFeature* slot_features     = nullptr;
    int                       num_slot_features = 0;
};

struct SpecDecision {
    SpecActionKind action              = SpecActionKind::PLAIN;
    int            width_k             = 0;
    double         expected_tokens     = 1.0;
    double         est_latency_ms      = 1.0;
    double         score_tok_per_ms    = 1.0;
    bool           is_calibration_probe = false;
    int            probe_delta         = 0; // -1, 0, or +1

    // Diagnostics for telemetry & unit tests
    double         best_drafter_score  = 0.0;
    int            best_drafter_k      = 0;
    double         best_sam_short_score = 0.0;
    int            best_sam_short_k    = 0;
    double         best_sam_burst_score = 0.0;
    int            best_sam_burst_k    = 0;
};

struct SpecSlotDecision {
    bool   should_continue         = true;
    double slot_accept_prob        = 0.5;
    double causal_confidence_ratio = 1.0;
    double projected_tok_per_ms    = 0.0;
};

struct SpecStepOutcome {
    SpecActionKind action              = SpecActionKind::PLAIN;
    int            width_k             = 0;
    int            n_accepted          = 0; // Accepted draft tokens in [0..width_k] (excludes bonus token)
    bool           is_sampled          = false;
    int            sam_match_len       = 0;
    double         observed_latency_ms = 0.0; // > 0 updates online latency EWMA

    // Optional strictly causal pre-draw features captured during drafting for online calibration
    const PreDrawSlotFeature* slot_features     = nullptr;
    int                       num_slot_features = 0;
};

class BayesianSpecController {
public:
    static constexpr int kMaxSlots = BayesianSpecConfig::kMaxTrackedSlots;

    explicit BayesianSpecController(BayesianSpecConfig cfg = BayesianSpecConfig::from_env())
        : cfg_(std::move(cfg)) {
        reset();
    }

    void reset() {
        init_bank(source_banks_[static_cast<int>(SpecSource::DRAFTER)],
                  cfg_.drafter_prior_alpha, cfg_.drafter_prior_beta, 0.992);
        // Mode-split drafter posteriors: [0] = greedy, [1] = sampled
        init_bank(drafter_mode_banks_[0], cfg_.drafter_prior_alpha, cfg_.drafter_prior_beta, 0.992);
        init_bank(drafter_mode_banks_[1], cfg_.drafter_prior_alpha, cfg_.drafter_prior_beta, 0.992);

        reset_sam_posteriors();

        ema_greedy_top1_   = 0.70;
        ema_sampled_ratio_ = 1.00;
        conf_gain_greedy_  = cfg_.confidence_logit_gain;
        conf_gain_sampled_ = cfg_.confidence_logit_gain;

        est_base_verify_ms_     = (std::max)(0.05, cfg_.base_verify_ms);
        est_verify_per_tok_ms_  = (std::max)(0.001, cfg_.verify_per_tok_ms);
        est_drafter_fixed_ms_   = (std::max)(0.0, cfg_.drafter_fixed_ms);
        est_drafter_per_tok_ms_ = (std::max)(0.0, cfg_.drafter_per_tok_ms);

        decision_steps_  = 0;
        probe_count_     = 0;
        next_probe_sign_ = +1;
    }

    // Call at the start of every new request: keeps learned hardware step-latency EWMAs
    // (`est_*_ms_`) and drafter calibration across requests while resetting per-request
    // `SAM_BURST` / `SAM_SHORT` acceptance posteriors back to clean initial priors so
    // failed SAM probes on a prose request can NEVER poison a later code-edit request.
    void begin_new_request() {
        reset_sam_posteriors();
    }

    const BayesianSpecConfig& config() const noexcept { return cfg_; }
    void set_config(const BayesianSpecConfig& cfg) { cfg_ = cfg; }

    // Strictly causal feature ratio for slot `j` BEFORE drawing `d_j`:
    //   - Greedy:  `top1 / ema_top1`
    //   - Sampled: `p_draft / sum(p^2)` normalized by online EMA
    double compute_causal_confidence_ratio(const PreDrawSlotFeature& feat, bool is_sampled) const noexcept {
        if (!feat.valid) return 1.0;
        if (!is_sampled) {
            const double top1 = clamp_d(static_cast<double>(feat.top1_prob), 1e-4, 1.0);
            const double denom = (std::max)(0.05, ema_greedy_top1_);
            return clamp_d(top1 / denom, 0.25, 2.50);
        }
        const double num = (feat.p_draft > 0.0f)
            ? static_cast<double>(feat.p_draft)
            : static_cast<double>(feat.top1_prob);
        const double sum_sq = (std::max)(1e-4, static_cast<double>(feat.sum_p_sq));
        const double raw_ratio = clamp_d(num / sum_sq, 0.05, 8.0);
        const double denom = (std::max)(0.10, ema_sampled_ratio_);
        return clamp_d(raw_ratio / denom, 0.25, 2.50);
    }

    // Raw unnormalized causal metric (for telemetry & unit tests):
    //   - Greedy:  `top1_prob / ema_greedy_top1_`
    //   - Sampled: `p_draft / sum(p^2)`
    double raw_causal_metric(const PreDrawSlotFeature& feat, bool is_sampled) const noexcept {
        if (!feat.valid) return 1.0;
        if (!is_sampled) {
            return clamp_d(static_cast<double>(feat.top1_prob) / (std::max)(0.05, ema_greedy_top1_), 0.01, 20.0);
        }
        const double num = (feat.p_draft > 0.0f)
            ? static_cast<double>(feat.p_draft)
            : static_cast<double>(feat.top1_prob);
        return clamp_d(num / (std::max)(1e-4, static_cast<double>(feat.sum_p_sq)), 0.01, 20.0);
    }

    double estimated_latency_ms(SpecActionKind action, int k) const noexcept {
        const int kk = (std::max)(0, k);
        switch (action) {
            case SpecActionKind::PLAIN:
                return (std::max)(0.05, est_base_verify_ms_);
            case SpecActionKind::DRAFTER:
                return (std::max)(0.05,
                    est_base_verify_ms_ + est_verify_per_tok_ms_ * static_cast<double>(kk) +
                    est_drafter_fixed_ms_ + est_drafter_per_tok_ms_ * static_cast<double>(kk));
            case SpecActionKind::SAM_SHORT:
            case SpecActionKind::SAM_BURST:
                // 0 ms drafter-skip! Only target verification cost scales with k.
                return (std::max)(0.05,
                    est_base_verify_ms_ + est_verify_per_tok_ms_ * static_cast<double>(kk) +
                    cfg_.sam_fixed_ms + cfg_.sam_per_tok_ms * static_cast<double>(kk));
        }
        return (std::max)(0.05, est_base_verify_ms_);
    }

    // Hierarchical Empirical-Bayes Beta posterior mean for `(src, slot)`:
    // Combines direct per-slot evidence with the source's pooled hazard prior (so unobserved
    // deeper slots smoothly track empirical acceptance rather than freezing at cold-start prior!).
    double slot_posterior_mean(SpecSource src, int slot, bool is_sampled = false, int sam_match_len = 0) const noexcept {
        double a = 1.0, b = 1.0;
        slot_posterior_ab(src, slot, is_sampled, sam_match_len, a, b);
        return a / (a + b);
    }

    double slot_posterior_var(SpecSource src, int slot, bool is_sampled = false, int sam_match_len = 0) const noexcept {
        double a = 1.0, b = 1.0;
        slot_posterior_ab(src, slot, is_sampled, sam_match_len, a, b);
        const double n = a + b;
        return (a * b) / (n * n * (n + 1.0));
    }

    // Calibrated acceptance probability for slot `j`, optionally modulated by causal pre-draw confidence
    double calibrated_slot_prob(
        SpecSource src,
        int slot,
        bool is_sampled,
        int sam_match_len,
        const PreDrawSlotFeature* feat,
        bool conservative_lcb
    ) const noexcept {
        double p = slot_posterior_mean(src, slot, is_sampled, sam_match_len);
        if (conservative_lcb) {
            const double sd = std::sqrt((std::max)(0.0, slot_posterior_var(src, slot, is_sampled, sam_match_len)));
            p = clamp_prob(p - cfg_.sam_short_lcb_z * sd);
        }
        if (src == SpecSource::DRAFTER && feat && feat->valid) {
            const double ratio = compute_causal_confidence_ratio(*feat, is_sampled);
            const double gain = is_sampled ? conf_gain_sampled_ : conf_gain_greedy_;
            const double delta = gain * clamp_d(std::log(ratio), -1.5, 1.5);
            p = sigmoid(logit(p) + delta);
        }
        return clamp_prob(p);
    }

    // Expected total emitted tokens = 1 (bonus token) + sum_{j=0}^{k-1} prod_{i=0}^{j} p_i
    double expected_tokens(
        SpecSource src,
        int k,
        bool is_sampled,
        int sam_match_len = 0,
        const PreDrawSlotFeature* slot_features = nullptr,
        int num_slot_features = 0,
        const PreDrawSlotFeature* pre_step_feature = nullptr,
        bool conservative_lcb = false
    ) const noexcept {
        if (k <= 0) return 1.0;
        double etok = 1.0;
        double survival = 1.0;
        for (int j = 0; j < k; ++j) {
            const PreDrawSlotFeature* f = nullptr;
            if (slot_features && j < num_slot_features && slot_features[j].valid) {
                f = &slot_features[j];
            } else if (pre_step_feature && pre_step_feature->valid) {
                f = pre_step_feature;
            }
            const double pj = calibrated_slot_prob(src, j, is_sampled, sam_match_len, f, conservative_lcb);
            survival *= pj;
            etok += survival;
        }
        return etok;
    }

    // Strictly causal per-slot early-stop decision BEFORE drawing draft token `d_j`.
    // Returns whether drafting slot `slot_idx` improves marginal tok/ms over stopping at `slot_idx`.
    SpecSlotDecision should_continue_draft_slot(
        int slot_idx,
        const PreDrawSlotFeature& pre_draw_feat,
        bool is_sampled,
        double current_expected_tokens,
        double current_survival_prob
    ) const noexcept {
        SpecSlotDecision out;
        out.causal_confidence_ratio = compute_causal_confidence_ratio(pre_draw_feat, is_sampled);
        out.slot_accept_prob = calibrated_slot_prob(
            SpecSource::DRAFTER, slot_idx, is_sampled, 0,
            pre_draw_feat.valid ? &pre_draw_feat : nullptr, /*conservative_lcb=*/false);

        const double lat_now = estimated_latency_ms(SpecActionKind::DRAFTER, slot_idx);
        const double lat_nxt = estimated_latency_ms(SpecActionKind::DRAFTER, slot_idx + 1);
        const double etok_now = (std::max)(1.0, current_expected_tokens);
        const double etok_nxt = etok_now + (std::max)(0.0, current_survival_prob) * out.slot_accept_prob;

        const double score_now = etok_now / lat_now;
        const double score_nxt = etok_nxt / lat_nxt;
        out.projected_tok_per_ms = score_nxt;
        if (slot_idx == 0) {
            const double plain_score = 1.0 / estimated_latency_ms(SpecActionKind::PLAIN, 0);
            out.should_continue = (score_nxt >= plain_score);
        } else {
            out.should_continue = (score_nxt >= score_now);
        }
        return out;
    }

    // Non-mutating read-only calibrated per-slot acceptance getter (Track B B2.3 dE/dC)
    double calibrated_drafter_slot_prob(
        int slot, bool is_sampled, const PreDrawSlotFeature* feat = nullptr
    ) const noexcept {
        return calibrated_slot_prob(SpecSource::DRAFTER, slot, is_sampled, 0, feat, /*conservative_lcb=*/false);
    }

    // Non-mutating read-only action evaluation (never increments `decision_steps_` or runs calibration probes).
    SpecDecision peek_action_const(const SpecStepQuery& q) const noexcept {
        return evaluate_action_const(q);
    }

    // Const non-mutating check for mid-chunk SPEC_WHILE/WHILE polling:
    // returns true iff `SAM_SHORT` or `SAM_BURST` beats the current alternative without mutating controller state.
    bool would_prefer_sam_const(const SpecStepQuery& q) const noexcept {
        const SpecDecision d = evaluate_action_const(q);
        return d.action == SpecActionKind::SAM_SHORT || d.action == SpecActionKind::SAM_BURST;
    }

    // Select optimal speculative action maximizing `expected_tokens(src, k) / step_latency_ms(src, k)`.
    // Strictly causal: inspects ZERO realized future draft tokens!
    SpecDecision select_action(const SpecStepQuery& q) {
        const int budget = (std::max)(0, q.max_tokens_remaining);
        SpecDecision best = evaluate_action_const(q);

        if (budget <= 0 || !cfg_.bayesian_enabled) {
            return best;
        }

        ++decision_steps_;

        // Periodic `±1` width calibration probe (enables rapid recovery after regime shifts;
        // NEVER perturbs `SAM_BURST` full-horizon width!).
        if (cfg_.probe_interval_steps > 0 && (decision_steps_ % static_cast<uint64_t>(cfg_.probe_interval_steps)) == 0) {
            apply_calibration_probe(q, budget, best);
        }

        return best;
    }

    // Online Bayesian update AFTER target verification completes.
    void observe_outcome(const SpecStepOutcome& out) {
        const int k = (std::max)(0, (std::min)(out.width_k, kMaxSlots));
        const int acc = (std::max)(0, (std::min)(out.n_accepted, k));

        // 1. Update online latency model
        if (out.observed_latency_ms > 0.0) {
            update_latency_model(out.action, k, out.observed_latency_ms);
        }

        // 2. Update causal confidence feature EMAs (strictly from pre-draw features recorded before draw)
        if (out.slot_features && out.num_slot_features > 0) {
            const double a = clamp_d(cfg_.feature_ema_alpha, 0.01, 0.5);
            const int n_f = (std::min)(out.num_slot_features, kMaxSlots);
            for (int j = 0; j < n_f; ++j) {
                const auto& f = out.slot_features[j];
                if (!f.valid) continue;
                if (!out.is_sampled) {
                    const double top1 = clamp_d(static_cast<double>(f.top1_prob), 1e-4, 1.0);
                    ema_greedy_top1_ = (1.0 - a) * ema_greedy_top1_ + a * top1;
                } else {
                    const double num = (f.p_draft > 0.0f) ? static_cast<double>(f.p_draft) : static_cast<double>(f.top1_prob);
                    const double raw = clamp_d(num / (std::max)(1e-4, static_cast<double>(f.sum_p_sq)), 0.05, 8.0);
                    ema_sampled_ratio_ = (1.0 - a) * ema_sampled_ratio_ + a * raw;
                }
            }
        }

        if (out.action == SpecActionKind::PLAIN || k <= 0) {
            return;
        }

        // 3. Survival-exact Hierarchical Empirical-Bayes Beta posterior update with exponential forgetting:
        //    Slots `0 .. acc - 1` succeeded (+1 alpha); if `acc < k`, slot `acc` failed (+1 beta).
        //    Slots `> acc` were right-censored (not reached) and are NOT penalized.
        const double gamma = clamp_d(cfg_.forgetting_gamma, 0.5, 1.0);
        auto update_bank = [&](SlotPosteriorBank& bank) {
            const int n_reached = (acc < k) ? (acc + 1) : k;
            const double successes = static_cast<double>(acc);
            const double failures  = (acc < k) ? 1.0 : 0.0;

            // Update pooled hazard Beta with exponential forgetting
            bank.pool_a = bank.pool_a * gamma + successes;
            bank.pool_b = bank.pool_b * gamma + failures;
            const double pool_n = bank.pool_a + bank.pool_b;
            if (pool_n < cfg_.min_effective_n && pool_n > 1e-9) {
                const double sc = cfg_.min_effective_n / pool_n;
                bank.pool_a *= sc;
                bank.pool_b *= sc;
            } else if (pool_n > cfg_.max_effective_n) {
                const double sc = cfg_.max_effective_n / pool_n;
                bank.pool_a *= sc;
                bank.pool_b *= sc;
            }
            bank.pool_a = (std::max)(0.05, bank.pool_a);
            bank.pool_b = (std::max)(0.05, bank.pool_b);

            // Update per-slot direct evidence
            for (int j = 0; j < n_reached; ++j) {
                const bool accepted = (j < acc);
                double a = bank.slot_a[j] * gamma + (accepted ? 1.0 : 0.0);
                double b = bank.slot_b[j] * gamma + (accepted ? 0.0 : 1.0);
                const double n = a + b;
                if (n > cfg_.max_effective_n) {
                    const double sc = cfg_.max_effective_n / n;
                    a *= sc;
                    b *= sc;
                }
                bank.slot_a[j] = a;
                bank.slot_b[j] = b;
            }
            // Gently decay unreached deeper slot counts so regime shifts clear stale direct evidence
            const double gentle = 0.5 * (1.0 + gamma);
            for (int j = n_reached; j < kMaxSlots; ++j) {
                bank.slot_a[j] *= gentle;
                bank.slot_b[j] *= gentle;
            }
            ++bank.obs_steps;
        };

        if (out.action == SpecActionKind::DRAFTER) {
            const int m = out.is_sampled ? 1 : 0;
            update_bank(drafter_mode_banks_[m]);
            update_bank(source_banks_[static_cast<int>(SpecSource::DRAFTER)]);
        } else if (out.action == SpecActionKind::SAM_SHORT) {
            const int m  = out.is_sampled ? 1 : 0;
            const int bk = (out.sam_match_len >= cfg_.sam_strong_match_len) ? 1 : 0;
            update_bank(sam_short_bucket_banks_[m][bk]);
            update_bank(source_banks_[static_cast<int>(SpecSource::SAM_SHORT)]);
            // Prose-safety fast-backoff: on complete SAM_SHORT miss (acc == 0), accelerate
            // forgetting of stale high-slot optimism so code->prose transitions never linger.
            if (acc == 0) {
                auto decay_miss = [&](SlotPosteriorBank& bank) {
                    bank.pool_a *= 0.72;
                    bank.pool_b += 0.75;
                    for (int j = 0; j < kMaxSlots; ++j) {
                        bank.slot_a[j] *= 0.72;
                    }
                };
                decay_miss(sam_short_bucket_banks_[m][bk]);
                decay_miss(source_banks_[static_cast<int>(SpecSource::SAM_SHORT)]);
            }
            // Do NOT cross-pollute SAM_BURST obs_steps from SAM_SHORT outcomes.
        } else if (out.action == SpecActionKind::SAM_BURST) {
            const int m = out.is_sampled ? 1 : 0;
            auto& burst_mode_bank = sam_burst_mode_banks_[m];
            update_bank(burst_mode_bank);
            if (acc < 4) {
                ++sam_burst_consec_fails_[m];
            } else {
                sam_burst_consec_fails_[m] = 0;
            }
            // Fast backoff on consecutive complete SAM_BURST misses (`acc == 0`) so genuine empirical
            // failures drop below DRAFTER once `sam_burst_consec_fails_[m] >= sam_burst_backoff_min_obs`.
            if (acc == 0) {
                auto decay_burst_miss = [&](SlotPosteriorBank& bk) {
                    bk.pool_a *= 0.60;
                    bk.pool_b += 2.0;
                    for (int j = 0; j < kMaxSlots; ++j) {
                        bk.slot_a[j] *= 0.60;
                    }
                };
                decay_burst_miss(burst_mode_bank);
            }
            // Confirmed SAM_BURST successes warm ONLY the matching mode's strong-match SAM_SHORT bucket
            // (`Beta(2, 2)` -> coding/repetitive sessions unlock calibrated `SAM_SHORT K=4..15` drafter-skip
            // without cross-warming greedy <-> sampled modes!).
            if (acc >= cfg_.sam_short_min_k && out.sam_match_len >= cfg_.sam_burst_min_match_len) {
                auto& sb = sam_short_bucket_banks_[m][1];
                const int share_k = (std::min)(acc, cfg_.sam_short_max_k);
                sb.pool_a = (std::min)(cfg_.max_effective_n, sb.pool_a * gamma + 0.5 * static_cast<double>(share_k));
                sb.pool_b = (std::max)(0.05, sb.pool_b * gamma);
                for (int j = 0; j < share_k; ++j) {
                    sb.slot_a[j] = (std::min)(cfg_.max_effective_n, sb.slot_a[j] * gamma + 0.5);
                    sb.slot_b[j] *= gamma;
                }
            }
        }
    }

    uint64_t source_obs_steps(SpecSource src, bool is_sampled = false, int sam_match_len = 0) const noexcept {
        return select_bank(src, is_sampled, sam_match_len).obs_steps;
    }

    uint64_t decision_count() const noexcept { return decision_steps_; }
    uint64_t probe_count() const noexcept { return probe_count_; }
    double   ema_greedy_top1() const noexcept { return ema_greedy_top1_; }
    double   ema_sampled_ratio() const noexcept { return ema_sampled_ratio_; }
    double   est_base_verify_ms() const noexcept { return est_base_verify_ms_; }
    double   est_verify_per_tok_ms() const noexcept { return est_verify_per_tok_ms_; }
    double   est_drafter_fixed_ms() const noexcept { return est_drafter_fixed_ms_; }
    double   est_drafter_per_tok_ms() const noexcept { return est_drafter_per_tok_ms_; }

private:
    static inline int clamp_slot(int slot) noexcept {
        return (std::max)(0, (std::min)(slot, kMaxSlots - 1));
    }

    static inline double clamp_d(double x, double lo, double hi) noexcept {
        return (std::max)(lo, (std::min)(hi, x));
    }

    static inline double clamp_prob(double p) noexcept {
        return clamp_d(p, 0.01, 0.99);
    }

    static inline double logit(double p) noexcept {
        const double pc = clamp_prob(p);
        return std::log(pc / (1.0 - pc));
    }

    static inline double sigmoid(double x) noexcept {
        if (x >= 0.0) {
            const double e = std::exp(-x);
            return 1.0 / (1.0 + e);
        }
        const double e = std::exp(x);
        return e / (1.0 + e);
    }

    void update_latency_model(SpecActionKind action, int k, double obs_ms) noexcept {
        const double a = clamp_d(cfg_.latency_ewma_alpha, 0.01, 0.5);
        if (action == SpecActionKind::PLAIN || k == 0) {
            est_base_verify_ms_ = (1.0 - a) * est_base_verify_ms_ + a * clamp_d(obs_ms, 0.05, 200.0);
            return;
        }
        if (action == SpecActionKind::SAM_SHORT || action == SpecActionKind::SAM_BURST) {
            const double extra = (std::max)(0.0, obs_ms - est_base_verify_ms_);
            const double per_tok = extra / static_cast<double>(k);
            est_verify_per_tok_ms_ = (1.0 - a) * est_verify_per_tok_ms_ + a * clamp_d(per_tok, 0.001, 2.0);
            return;
        }
        if (action == SpecActionKind::DRAFTER) {
            // OA-3 fix: Update `est_verify_per_tok_ms_` online on DRAFTER rounds too (not only SAM rounds),
            // skipping flat-cost dense models (`cfg_.verify_per_tok_ms <= 0.01`) and clamping the slope
            // around the hardware seed `[0.25*seed, 3.0*seed]` so drafter jitter never collapses verify slope.
            const double kd = static_cast<double>(k);
            const double pred_draft = est_drafter_fixed_ms_ + est_drafter_per_tok_ms_ * kd;

            const double pred_ver = est_base_verify_ms_ + est_verify_per_tok_ms_ * kd;
            const double draft_total = (std::max)(0.0, obs_ms - pred_ver);
            const double draft_err = clamp_d(draft_total - pred_draft, -20.0, 20.0);

            if (cfg_.verify_per_tok_ms > 0.01) {
                const double lo_slope = (std::max)(0.001, 0.25 * cfg_.verify_per_tok_ms);
                const double hi_slope = (std::min)(2.0,   3.0  * cfg_.verify_per_tok_ms);
                const double ver_extra = (std::max)(0.0, obs_ms - est_base_verify_ms_ - pred_draft);
                const double ver_per_tok = clamp_d(ver_extra / kd, lo_slope, hi_slope);
                const double a_ver = a * 0.45;
                est_verify_per_tok_ms_ = clamp_d(
                    (1.0 - a_ver) * est_verify_per_tok_ms_ + a_ver * ver_per_tok, lo_slope, hi_slope);
            }
            est_drafter_fixed_ms_   = clamp_d(est_drafter_fixed_ms_ + a * 0.35 * draft_err, 0.0, 50.0);
            est_drafter_per_tok_ms_ = clamp_d(est_drafter_per_tok_ms_ + a * 0.20 * (draft_err / kd), 0.0, 2.0);
        }
    }

    void apply_calibration_probe(const SpecStepQuery& q, int budget, SpecDecision& best) noexcept {
        const int sign = next_probe_sign_;
        next_probe_sign_ = -next_probe_sign_;

        if (best.action == SpecActionKind::PLAIN) {
            // Probe up from PLAIN -> smallest drafter width to detect acceptance recovery after a hard regime!
            if (q.drafter_available && !cfg_.drafter_widths.empty()) {
                int min_b = cfg_.drafter_widths.front();
                for (int w : cfg_.drafter_widths) min_b = (std::min)(min_b, w);
                const int probe_k = (std::min)(min_b, budget);
                if (probe_k > 0) {
                    best.action = SpecActionKind::DRAFTER;
                    best.width_k = probe_k;
                    best.expected_tokens = expected_tokens(
                        SpecSource::DRAFTER, probe_k, q.is_sampled, 0,
                        q.slot_features, q.num_slot_features,
                        q.pre_step_feature.valid ? &q.pre_step_feature : nullptr, false);
                    best.est_latency_ms = estimated_latency_ms(SpecActionKind::DRAFTER, probe_k);
                    best.score_tok_per_ms = best.expected_tokens / best.est_latency_ms;
                    best.is_calibration_probe = true;
                    best.probe_delta = +1;
                    ++probe_count_;
                }
            }
            return;
        }

        if (best.action == SpecActionKind::DRAFTER) {
            int max_b = 1;
            for (int w : cfg_.drafter_widths) max_b = (std::max)(max_b, w);
            const int hi = (std::min)({max_b, budget, kMaxSlots});
            const int lo = 1;
            int delta = sign;
            int cand = best.width_k + delta;
            if (cand > hi || cand < lo) {
                delta = -delta;
                cand = best.width_k + delta;
            }
            if (cand >= lo && cand <= hi && cand != best.width_k) {
                best.width_k = cand;
                best.expected_tokens = expected_tokens(
                    SpecSource::DRAFTER, cand, q.is_sampled, 0,
                    q.slot_features, q.num_slot_features,
                    q.pre_step_feature.valid ? &q.pre_step_feature : nullptr, false);
                best.est_latency_ms = estimated_latency_ms(SpecActionKind::DRAFTER, cand);
                best.score_tok_per_ms = best.expected_tokens / best.est_latency_ms;
                best.is_calibration_probe = true;
                best.probe_delta = delta;
                ++probe_count_;
            }
            return;
        }

        // Only probe SAM_SHORT; NEVER apply ±1 calibration probe jitter to full-horizon SAM_BURST!
        if (best.action == SpecActionKind::SAM_SHORT) {
            const int lo = cfg_.sam_short_min_k;
            const int hi = (std::min)({cfg_.sam_short_max_k, q.sam_available_k, budget, kMaxSlots});
            int delta = sign;
            int cand = best.width_k + delta;
            if (cand > hi || cand < lo) {
                delta = -delta;
                cand = best.width_k + delta;
            }
            if (cand >= lo && cand <= hi && cand != best.width_k) {
                best.width_k = cand;
                best.expected_tokens = expected_tokens(
                    SpecSource::SAM_SHORT, cand, q.is_sampled, q.sam_match_len,
                    nullptr, 0, nullptr, /*conservative_lcb=*/true);
                best.est_latency_ms = estimated_latency_ms(SpecActionKind::SAM_SHORT, cand);
                best.score_tok_per_ms = best.expected_tokens / best.est_latency_ms;
                best.is_calibration_probe = true;
                best.probe_delta = delta;
                ++probe_count_;
            }
        }
    }

    SpecDecision evaluate_action_const(const SpecStepQuery& q) const noexcept {
        const int budget = (std::max)(0, q.max_tokens_remaining);
        SpecDecision best;

        const double plain_lat = estimated_latency_ms(SpecActionKind::PLAIN, 0);
        best.action = SpecActionKind::PLAIN;
        best.width_k = 0;
        best.expected_tokens = 1.0;
        best.est_latency_ms = plain_lat;
        best.score_tok_per_ms = 1.0 / plain_lat;

        if (budget <= 0) {
            return best;
        }

        // Static fallback when `OPTC_SPEC_BAYESIAN=0`
        if (!cfg_.bayesian_enabled) {
            if (q.sam_available && q.sam_available_k >= cfg_.sam_burst_min_k &&
                q.sam_match_len >= cfg_.sam_burst_min_match_len) {
                const int k = (std::min)({cfg_.sam_burst_max_k, q.sam_available_k, budget, kMaxSlots});
                best.action = SpecActionKind::SAM_BURST;
                best.width_k = k;
                best.est_latency_ms = estimated_latency_ms(SpecActionKind::SAM_BURST, k);
                best.expected_tokens = expected_tokens(SpecSource::SAM_BURST, k, q.is_sampled, q.sam_match_len);
                best.score_tok_per_ms = best.expected_tokens / best.est_latency_ms;
                best.best_sam_burst_score = best.score_tok_per_ms;
                best.best_sam_burst_k = k;
                return best;
            }
            if (q.drafter_available && cfg_.default_static_drafter_width > 0) {
                const int k = (std::min)(cfg_.default_static_drafter_width, budget);
                best.action = SpecActionKind::DRAFTER;
                best.width_k = k;
                best.est_latency_ms = estimated_latency_ms(SpecActionKind::DRAFTER, k);
                best.expected_tokens = expected_tokens(
                    SpecSource::DRAFTER, k, q.is_sampled, 0,
                    q.slot_features, q.num_slot_features,
                    q.pre_step_feature.valid ? &q.pre_step_feature : nullptr, false);
                best.score_tok_per_ms = best.expected_tokens / best.est_latency_ms;
                best.best_drafter_score = best.score_tok_per_ms;
                best.best_drafter_k = k;
                return best;
            }
            return best;
        }

        // 1. Evaluate DRAFTER candidate widths (B = 4 / 8 / 16 or configured list)
        double best_drafter_score = 0.0;
        double best_drafter_etok  = 1.0;
        double best_drafter_lat   = plain_lat;
        int    best_drafter_k     = 0;

        if (q.drafter_available && !cfg_.drafter_widths.empty()) {
            for (int raw_b : cfg_.drafter_widths) {
                const int k = (std::min)(raw_b, budget);
                if (k <= 0) continue;
                const double etok = expected_tokens(
                    SpecSource::DRAFTER, k, q.is_sampled, 0,
                    q.slot_features, q.num_slot_features,
                    q.pre_step_feature.valid ? &q.pre_step_feature : nullptr,
                    /*conservative_lcb=*/false);
                const double lat = estimated_latency_ms(SpecActionKind::DRAFTER, k);
                const double score = etok / lat;
                if (score > best_drafter_score) {
                    best_drafter_score = score;
                    best_drafter_etok  = etok;
                    best_drafter_lat   = lat;
                    best_drafter_k     = k;
                }
            }
        }
        best.best_drafter_score = best_drafter_score;
        best.best_drafter_k     = best_drafter_k;

        if (best_drafter_k > 0 && best_drafter_score > best.score_tok_per_ms) {
            best.action           = SpecActionKind::DRAFTER;
            best.width_k          = best_drafter_k;
            best.expected_tokens  = best_drafter_etok;
            best.est_latency_ms   = best_drafter_lat;
            best.score_tok_per_ms = best_drafter_score;
        }
        const double non_sam_best_score = best.score_tok_per_ms;

        // 2. Evaluate SAM_BURST (K = 16..63, 0 ms drafter-skip) at FULL available horizon FIRST
        //    whenever burst criteria are met (`avail_k >= sam_burst_min_k` & `match_len >= sam_burst_min_match_len`).
        //    Competes directly against non-SAM baseline (`DRAFTER` / `PLAIN`) so `SAM_SHORT (K<=15)` can
        //    NEVER cannibalize/chop a full `K=63` burst into multiple short rounds!
        const bool sam_burst_eligible =
            q.sam_available &&
            q.sam_available_k >= cfg_.sam_burst_min_k &&
            q.sam_match_len >= cfg_.sam_burst_min_match_len &&
            budget >= cfg_.sam_burst_min_k;

        if (sam_burst_eligible) {
            const int k_burst = (std::min)({cfg_.sam_burst_max_k, q.sam_available_k, budget, kMaxSlots});
            const double etok = expected_tokens(
                SpecSource::SAM_BURST, k_burst, q.is_sampled, q.sam_match_len,
                nullptr, 0, nullptr, /*conservative_lcb=*/false);
            const double lat = estimated_latency_ms(SpecActionKind::SAM_BURST, k_burst);
            const double score = etok / lat;

            best.best_sam_burst_score = score;
            best.best_sam_burst_k     = k_burst;

            const int m_burst = q.is_sampled ? 1 : 0;
            const bool burst_not_failed_out =
                (sam_burst_consec_fails_[m_burst] < static_cast<uint64_t>((std::max)(1, cfg_.sam_burst_backoff_min_obs)));
            if (k_burst > 0 && (burst_not_failed_out || score > non_sam_best_score)) {
                best.action           = SpecActionKind::SAM_BURST;
                best.width_k          = k_burst;
                best.expected_tokens  = etok;
                best.est_latency_ms   = lat;
                best.score_tok_per_ms = score;
            }
            return best;
        }

        // 3. Evaluate SAM_SHORT (K = 4..15, 0 ms drafter-skip) with prose-safety LCB + hysteresis guard
        //    for bounded short continuations where `SAM_BURST` is not eligible.
        double best_sam_short_score = 0.0;
        double best_sam_short_etok  = 1.0;
        double best_sam_short_lat   = plain_lat;
        int    best_sam_short_k     = 0;

        if (cfg_.sam_short_hit_enabled && q.sam_available &&
            q.sam_available_k >= cfg_.sam_short_min_k &&
            q.sam_match_len >= cfg_.sam_short_min_match_len &&
            budget >= cfg_.sam_short_min_k) {
            const int k_hi = (std::min)({cfg_.sam_short_max_k, q.sam_available_k, budget, kMaxSlots});
            const double slot0_mean = slot_posterior_mean(SpecSource::SAM_SHORT, 0, q.is_sampled, q.sam_match_len);
            for (int k = cfg_.sam_short_min_k; k <= k_hi; ++k) {
                const double etok = expected_tokens(
                    SpecSource::SAM_SHORT, k, q.is_sampled, q.sam_match_len,
                    nullptr, 0, nullptr, /*conservative_lcb=*/true);
                const double lat = estimated_latency_ms(SpecActionKind::SAM_SHORT, k);
                const double score = etok / lat;
                if (score > best_sam_short_score) {
                    best_sam_short_score = score;
                    best_sam_short_etok  = etok;
                    best_sam_short_lat   = lat;
                    best_sam_short_k     = k;
                }
            }
            best.best_sam_short_score = best_sam_short_score;
            best.best_sam_short_k     = best_sam_short_k;

            // Prose-safety guard: SAM_SHORT must satisfy minimum posterior mean AND
            // strictly beat active drafter E[tok]/ms by the configured hysteresis margin!
            const double required_floor = (best_drafter_k > 0)
                ? best_drafter_score * (1.0 + cfg_.sam_short_hysteresis_margin)
                : non_sam_best_score * (1.0 + cfg_.sam_short_hysteresis_margin);

            if (best_sam_short_k > 0 &&
                slot0_mean >= cfg_.sam_short_min_post_mean &&
                best_sam_short_score > required_floor &&
                best_sam_short_score > non_sam_best_score) {
                best.action           = SpecActionKind::SAM_SHORT;
                best.width_k          = best_sam_short_k;
                best.expected_tokens  = best_sam_short_etok;
                best.est_latency_ms   = best_sam_short_lat;
                best.score_tok_per_ms = best_sam_short_score;
            }
        }

        return best;
    }

    struct SlotPosteriorBank {
        double prior_a0 = 2.0;
        double prior_b0 = 2.0;
        double pool_a = 2.0;
        double pool_b = 2.0;
        double depth_decay = 0.992;
        uint64_t obs_steps = 0;
        std::array<double, kMaxSlots> slot_a{};
        std::array<double, kMaxSlots> slot_b{};
    };

    void init_bank(SlotPosteriorBank& bank, double a0, double b0, double decay) noexcept {
        const double n0 = (std::max)(cfg_.min_effective_n, a0 + b0);
        const double p0 = clamp_prob(a0 / (a0 + b0));
        bank.prior_a0 = p0 * n0;
        bank.prior_b0 = (1.0 - p0) * n0;
        bank.pool_a = bank.prior_a0;
        bank.pool_b = bank.prior_b0;
        bank.depth_decay = decay;
        bank.obs_steps = 0;
        bank.slot_a.fill(0.0);
        bank.slot_b.fill(0.0);
    }

    void reset_sam_posteriors() noexcept {
        sam_burst_consec_fails_.fill(0);
        init_bank(source_banks_[static_cast<int>(SpecSource::SAM_SHORT)],
                  cfg_.sam_short_prior_alpha, cfg_.sam_short_prior_beta, 0.995);
        const double burst_decay = clamp_d(cfg_.sam_burst_depth_decay, 0.999, 1.0);
        init_bank(source_banks_[static_cast<int>(SpecSource::SAM_BURST)],
                  cfg_.sam_burst_prior_alpha, cfg_.sam_burst_prior_beta, burst_decay);
        // Mode-split SAM_BURST posteriors: [0] = greedy, [1] = sampled (prevents cross-mode poisoning!)
        init_bank(sam_burst_mode_banks_[0], cfg_.sam_burst_prior_alpha, cfg_.sam_burst_prior_beta, burst_decay);
        init_bank(sam_burst_mode_banks_[1], cfg_.sam_burst_prior_alpha, cfg_.sam_burst_prior_beta, burst_decay);
        // Mode & specificity-split SAM_SHORT posteriors: [0=greedy, 1=sampled][0=short, 1=strong]
        for (int m = 0; m < 2; ++m) {
            init_bank(sam_short_bucket_banks_[m][0], cfg_.sam_short_prior_alpha, cfg_.sam_short_prior_beta, 0.995);
            init_bank(sam_short_bucket_banks_[m][1], cfg_.sam_short_strong_prior_alpha, cfg_.sam_short_strong_prior_beta, 0.995);
        }
    }

    const SlotPosteriorBank& select_bank(SpecSource src, bool is_sampled, int sam_match_len) const noexcept {
        if (src == SpecSource::DRAFTER) {
            return drafter_mode_banks_[is_sampled ? 1 : 0];
        }
        if (src == SpecSource::SAM_BURST) {
            return sam_burst_mode_banks_[is_sampled ? 1 : 0];
        }
        if (src == SpecSource::SAM_SHORT) {
            const int m  = is_sampled ? 1 : 0;
            const int bk = (sam_match_len >= cfg_.sam_strong_match_len) ? 1 : 0;
            return sam_short_bucket_banks_[m][bk];
        }
        return source_banks_[static_cast<int>(src)];
    }

    // Leave-one-slot-out Hierarchical Empirical Bayes: avoids double-counting slot `j`'s own
    // evidence while still letting unobserved deeper slots inherit the pooled source hazard.
    void slot_posterior_ab(SpecSource src, int slot, bool is_sampled, int sam_match_len, double& a_out, double& b_out) const noexcept {
        const int j = clamp_slot(slot);
        const SlotPosteriorBank& bank = select_bank(src, is_sampled, sam_match_len);
        const double p_prior = bank.prior_a0 / (std::max)(1e-9, bank.prior_a0 + bank.prior_b0);
        const double other_a = (std::max)(0.0, bank.pool_a - bank.slot_a[j]) + 0.25 * p_prior;
        const double other_b = (std::max)(0.0, bank.pool_b - bank.slot_b[j]) + 0.25 * (1.0 - p_prior);
        const double pool_p = clamp_prob((other_a / (other_a + other_b)) *
                                         std::pow(bank.depth_decay, static_cast<double>(j)));
        const double prior_w = (std::min)(6.0, (std::max)(cfg_.min_effective_n, bank.prior_a0 + bank.prior_b0));
        a_out = bank.slot_a[j] + pool_p * prior_w;
        b_out = bank.slot_b[j] + (1.0 - pool_p) * prior_w;
    }

    BayesianSpecConfig cfg_;

    std::array<SlotPosteriorBank, static_cast<size_t>(SpecSource::kCount)> source_banks_{};
    std::array<SlotPosteriorBank, 2> drafter_mode_banks_{};
    std::array<SlotPosteriorBank, 2> sam_burst_mode_banks_{};
    std::array<std::array<SlotPosteriorBank, 2>, 2> sam_short_bucket_banks_{};

    double ema_greedy_top1_   = 0.70;
    double ema_sampled_ratio_ = 1.00;
    double conf_gain_greedy_  = 1.25;
    double conf_gain_sampled_ = 1.25;

    double est_base_verify_ms_     = 2.50;
    double est_verify_per_tok_ms_  = 0.08;
    double est_drafter_fixed_ms_   = 1.20;
    double est_drafter_per_tok_ms_ = 0.06;

    uint64_t decision_steps_ = 0;
    uint64_t probe_count_    = 0;
    std::array<uint64_t, 2> sam_burst_consec_fails_{0, 0};
    int      next_probe_sign_ = +1;
};

} // namespace optc
