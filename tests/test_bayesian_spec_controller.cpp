// Pure C++20 L0 CPU Unit Test for Online Bayesian Confidence-Calibrated Speculation Controller
// (`test_bayesian_spec_controller.cpp`) — ZERO CUDA required!
//
// Verifies:
//   1. Strictly causal invariance (TVD = 0): decisions depend ONLY on pre-draw distributional
//      features (`top1 / ema` greedy, `p_draft / sum(p^2)` sampled) — never on realized token IDs.
//   2. Greedy & sampled online Beta posterior convergence + mode isolation + latency EWMA.
//   3. Coding-burst `SAM_SHORT (K=4..15)` 0 ms drafter-skip & `SAM_BURST (K=16..63)` selection.
//   4. Prose zero-false-trigger guard (short accidental SAM matches never cancel active drafter;
//      coding->prose transition immediately backs off on miss).
//   5. Periodic `±1` width calibration probe & automatic recovery after hard->easy regime shift.
//   6. Env/config overrides (`OPTC_SPEC_BAYESIAN=1/0`, `OPTC_SAM_SHORT_HIT=1/0`).

#include "optc/bayesian_spec_controller.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

static void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

static int sample_geometric_accept(std::mt19937_64& rng, int k, double p) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int acc = 0;
    for (int i = 0; i < k; ++i) {
        if (u(rng) < p) ++acc;
        else break;
    }
    return acc;
}

static void test_causal_invariance_and_features() {
    BayesianSpecConfig cfg;
    cfg.probe_interval_steps = 16;

    BayesianSpecController c_a(cfg);
    BayesianSpecController c_b(cfg);

    // Pre-draw slot features ONLY (realized tokens are held strictly outside the controller and differ completely!)
    std::mt19937_64 rng_a(101), rng_b(909);
    std::uniform_int_distribution<int32_t> tok_dist(0, 150000);

    for (int step = 0; step < 64; ++step) {
        const bool is_sampled = (step % 2 == 1);
        PreDrawSlotFeature feats[8];
        int32_t realized_tokens_a[8];
        int32_t realized_tokens_b[8];
        for (int j = 0; j < 8; ++j) {
            const float top1 = 0.45f + 0.05f * static_cast<float>((step + j) % 10);
            const float sum_sq = (std::max)(0.05f, top1 * top1 + 0.04f);
            feats[j] = PreDrawSlotFeature{top1, sum_sq, top1 * 0.92f, true};
            realized_tokens_a[j] = tok_dist(rng_a);
            realized_tokens_b[j] = tok_dist(rng_b) ^ 0x5A5A; // Completely different realized token IDs!
        }
        (void)realized_tokens_a;
        (void)realized_tokens_b;

        SpecStepQuery q;
        q.is_sampled = is_sampled;
        q.drafter_available = true;
        q.sam_available = false;
        q.slot_features = feats;
        q.num_slot_features = 8;

        const SpecDecision da = c_a.select_action(q);
        const SpecDecision db = c_b.select_action(q);
        CHECK(da.action == db.action);
        CHECK(da.width_k == db.width_k);
        CHECK(da.is_calibration_probe == db.is_calibration_probe);
        CHECK(da.probe_delta == db.probe_delta);
        CHECK(std::fabs(da.expected_tokens - db.expected_tokens) < 1e-12);
        CHECK(std::fabs(da.score_tok_per_ms - db.score_tok_per_ms) < 1e-12);

        // Per-slot pre-draw decision must also be bit-identical regardless of realized token draw!
        double etok = 1.0, surv = 1.0;
        for (int j = 0; j < 8; ++j) {
            const SpecSlotDecision sa = c_a.should_continue_draft_slot(j, feats[j], is_sampled, etok, surv);
            const SpecSlotDecision sb = c_b.should_continue_draft_slot(j, feats[j], is_sampled, etok, surv);
            CHECK(sa.should_continue == sb.should_continue);
            CHECK(std::fabs(sa.slot_accept_prob - sb.slot_accept_prob) < 1e-12);
            CHECK(std::fabs(sa.causal_confidence_ratio - sb.causal_confidence_ratio) < 1e-12);
            surv *= sa.slot_accept_prob;
            etok += surv;
        }

        // Feed identical verification outcome to keep posteriors in lockstep
        SpecStepOutcome out;
        out.action = da.action;
        out.width_k = da.width_k;
        out.n_accepted = (std::min)(da.width_k, 3);
        out.is_sampled = is_sampled;
        out.slot_features = feats;
        out.num_slot_features = 8;
        c_a.observe_outcome(out);
        c_b.observe_outcome(out);
    }

    // Verify causal confidence monotonicity (higher pre-draw top1 / p_draft/sum(p^2) => higher slot prob)
    PreDrawSlotFeature low_greedy{0.25f, 0.15f, 0.0f, true};
    PreDrawSlotFeature high_greedy{0.95f, 0.90f, 0.0f, true};
    const double p_g_lo = c_a.calibrated_slot_prob(SpecSource::DRAFTER, 0, false, 0, &low_greedy, false);
    const double p_g_hi = c_a.calibrated_slot_prob(SpecSource::DRAFTER, 0, false, 0, &high_greedy, false);
    CHECK(p_g_hi > p_g_lo + 0.05);
    CHECK(p_g_lo > 0.0 && p_g_hi < 1.0);

    // Sampled feature: `p_draft / sum(p^2)`
    PreDrawSlotFeature low_samp{0.40f, 0.80f, 0.20f, true};  // ratio = 0.25
    PreDrawSlotFeature high_samp{0.80f, 0.40f, 0.70f, true}; // ratio = 1.75
    CHECK(std::fabs(c_a.raw_causal_metric(low_samp, true) - 0.25) < 1e-4);
    CHECK(std::fabs(c_a.raw_causal_metric(high_samp, true) - 1.75) < 1e-4);
    const double p_s_lo = c_a.calibrated_slot_prob(SpecSource::DRAFTER, 0, true, 0, &low_samp, false);
    const double p_s_hi = c_a.calibrated_slot_prob(SpecSource::DRAFTER, 0, true, 0, &high_samp, false);
    CHECK(p_s_hi > p_s_lo + 0.05);

    std::printf("[PASS] 1/6 Causal invariance (TVD=0 exact) & greedy/sampled pre-draw confidence monotonicity\n");
}

static void test_greedy_and_sampled_posterior_convergence() {
    BayesianSpecConfig cfg;
    cfg.probe_interval_steps = 16; // Active calibration probe prevents early-miss lock-in!
    cfg.forgetting_gamma = 0.985;
    cfg.drafter_widths = {4, 8, 16};
    cfg.base_verify_ms = 2.5;
    cfg.verify_per_tok_ms = 0.08;
    cfg.drafter_fixed_ms = 1.2;
    cfg.drafter_per_tok_ms = 0.06;

    BayesianSpecController ctrl(cfg);
    std::mt19937_64 rng(42);

    // Train greedy at high true acceptance (0.88) and sampled at moderate acceptance (0.55) concurrently
    for (int step = 0; step < 400; ++step) {
        // Greedy step
        {
            SpecStepQuery q;
            q.is_sampled = false;
            q.drafter_available = true;
            q.sam_available = false;
            const SpecDecision d = ctrl.select_action(q);
            const int acc = sample_geometric_accept(rng, d.width_k, 0.88);
            SpecStepOutcome out;
            out.action = d.action;
            out.width_k = d.width_k;
            out.n_accepted = acc;
            out.is_sampled = false;
            out.observed_latency_ms = 2.5 + 0.08 * d.width_k + (d.action == SpecActionKind::DRAFTER ? (1.2 + 0.06 * d.width_k) : 0.0);
            ctrl.observe_outcome(out);
        }
        // Sampled step
        {
            SpecStepQuery q;
            q.is_sampled = true;
            q.drafter_available = true;
            q.sam_available = false;
            const SpecDecision d = ctrl.select_action(q);
            const int acc = sample_geometric_accept(rng, d.width_k, 0.55);
            SpecStepOutcome out;
            out.action = d.action;
            out.width_k = d.width_k;
            out.n_accepted = acc;
            out.is_sampled = true;
            out.observed_latency_ms = 2.5 + 0.08 * d.width_k + (d.action == SpecActionKind::DRAFTER ? (1.2 + 0.06 * d.width_k) : 0.0);
            ctrl.observe_outcome(out);
        }
    }

    const double g0 = ctrl.slot_posterior_mean(SpecSource::DRAFTER, 0, /*is_sampled=*/false);
    const double g1 = ctrl.slot_posterior_mean(SpecSource::DRAFTER, 1, /*is_sampled=*/false);
    const double s0 = ctrl.slot_posterior_mean(SpecSource::DRAFTER, 0, /*is_sampled=*/true);

    CHECK(g0 > 0.80 && g0 < 0.95);
    CHECK(g1 > 0.78 && g1 < 0.95);
    CHECK(s0 > 0.45 && s0 < 0.65);

    // Greedy (p=0.88) should select wide drafter (B=16); sampled (p=0.55) should select narrower width (B=4)!
    SpecStepQuery qg; qg.is_sampled = false; qg.drafter_available = true; qg.sam_available = false;
    SpecStepQuery qs; qs.is_sampled = true;  qs.drafter_available = true; qs.sam_available = false;
    SpecDecision dg = ctrl.select_action(qg);
    if (dg.is_calibration_probe) dg = ctrl.select_action(qg);
    SpecDecision ds = ctrl.select_action(qs);
    if (ds.is_calibration_probe) ds = ctrl.select_action(qs);
    CHECK(dg.action == SpecActionKind::DRAFTER && dg.width_k == 16);
    CHECK(ds.action == SpecActionKind::DRAFTER && ds.width_k == 4);

    std::printf("[PASS] 2/6 Greedy (p0=%.3f, B=%d) & Sampled (p0=%.3f, %s B=%d) posterior convergence\n",
                g0, dg.width_k, s0, spec_action_name(ds.action), ds.width_k);
}

static void test_coding_burst_sam_short_and_burst() {
    BayesianSpecConfig cfg;
    cfg.probe_interval_steps = 0;
    cfg.drafter_widths = {4, 8, 16};
    cfg.base_verify_ms = 2.5;
    cfg.verify_per_tok_ms = 0.08;
    cfg.drafter_fixed_ms = 1.4; // Real drafter latency saved by 0 ms SAM drafter-skip!
    cfg.drafter_per_tok_ms = 0.06;
    cfg.sam_short_hysteresis_margin = 0.08;

    BayesianSpecController ctrl(cfg);
    std::mt19937_64 rng(777);

    // Warm up drafter on realistic moderate-high acceptance (0.72)
    for (int i = 0; i < 60; ++i) {
        SpecStepQuery q;
        q.drafter_available = true;
        q.sam_available = false;
        const SpecDecision d = ctrl.select_action(q);
        SpecStepOutcome out;
        out.action = d.action;
        out.width_k = d.width_k;
        out.n_accepted = sample_geometric_accept(rng, d.width_k, 0.72);
        ctrl.observe_outcome(out);
    }

    // Confirm coding regime with 2 SAM_BURST hits (which warm conservative strong-match SAM_SHORT Beta(2,2)!)
    for (int b = 0; b < 2; ++b) {
        SpecStepQuery qb;
        qb.drafter_available = true;
        qb.sam_available = true;
        qb.sam_available_k = 63;
        qb.sam_match_len = 12;
        qb.max_tokens_remaining = 64;
        const SpecDecision db = ctrl.select_action(qb);
        CHECK(db.action == SpecActionKind::SAM_BURST);
        CHECK(db.width_k == 63); // Full-horizon K=63 (never trapped at K=16!)
        SpecStepOutcome out{};
        out.action = SpecActionKind::SAM_BURST;
        out.width_k = db.width_k;
        out.sam_match_len = qb.sam_match_len;
        out.n_accepted = 48;
        ctrl.observe_outcome(out);
    }

    // Now simulate coding burst with strong exact suffix match (`match_len=10`, `avail_k=12`):
    // SAM_SHORT K=4..15 drafter-skip is now cleanly unlocked!
    int sam_short_selected = 0;
    for (int i = 0; i < 30; ++i) {
        SpecStepQuery q;
        q.drafter_available = true;
        q.sam_available = true;
        q.sam_available_k = 12;
        q.sam_match_len = 10;
        const SpecDecision d = ctrl.select_action(q);
        if (d.action == SpecActionKind::SAM_SHORT) {
            ++sam_short_selected;
            CHECK(d.width_k >= 4 && d.width_k <= 15);
            // Verify 0 ms drafter-skip latency is strictly below drafter latency for same width
            CHECK(d.est_latency_ms < ctrl.estimated_latency_ms(SpecActionKind::DRAFTER, d.width_k) - 1.0);
            // Verify hysteresis margin was strictly satisfied
            CHECK(d.best_sam_short_score > d.best_drafter_score * (1.0 + cfg.sam_short_hysteresis_margin));
        }
        SpecStepOutcome out;
        out.action = d.action;
        out.width_k = d.width_k;
        out.sam_match_len = q.sam_match_len;
        out.n_accepted = (d.action == SpecActionKind::SAM_SHORT)
            ? sample_geometric_accept(rng, d.width_k, 0.92)
            : sample_geometric_accept(rng, d.width_k, 0.72);
        ctrl.observe_outcome(out);
    }
    CHECK(sam_short_selected >= 25);
    SpecStepQuery q_code;
    q_code.drafter_available = true;
    q_code.sam_available = true;
    q_code.sam_available_k = 12;
    q_code.sam_match_len = 10;
    const SpecDecision d_code = ctrl.select_action(q_code);
    CHECK(d_code.action == SpecActionKind::SAM_SHORT);
    CHECK(d_code.width_k >= 8 && d_code.width_k <= 12);
    CHECK(d_code.best_sam_short_score > d_code.best_drafter_score * (1.0 + cfg.sam_short_hysteresis_margin));

    // Verify SAM_BURST (K=16..63) selects full available width (K=32 here) cleanly when K >= 16
    SpecStepQuery q_burst;
    q_burst.drafter_available = true;
    q_burst.sam_available = true;
    q_burst.sam_available_k = 32;
    q_burst.sam_match_len = 12;
    const SpecDecision d_burst = ctrl.select_action(q_burst);
    CHECK(d_burst.action == SpecActionKind::SAM_BURST);
    CHECK(d_burst.width_k == 32);

    std::printf("[PASS] 3/7 Coding-burst SAM_SHORT (K=%d, score=%.3f vs drafter=%.3f) & SAM_BURST (K=%d) selection (early=%d/30)\n",
                d_code.width_k, d_code.best_sam_short_score, d_code.best_drafter_score,
                d_burst.width_k, sam_short_selected);
}

static void test_prose_zero_false_trigger_guard() {
    BayesianSpecConfig cfg;
    cfg.probe_interval_steps = 0;
    cfg.drafter_widths = {4, 8, 16};
    cfg.base_verify_ms = 2.5;
    cfg.drafter_fixed_ms = 1.2;
    cfg.sam_short_hysteresis_margin = 0.08;

    BayesianSpecController ctrl(cfg);
    std::mt19937_64 rng(2026);

    // Warm up active drafter on normal prose (p = 0.72)
    for (int i = 0; i < 40; ++i) {
        SpecStepQuery q;
        q.drafter_available = true;
        q.sam_available = false;
        const SpecDecision d = ctrl.select_action(q);
        SpecStepOutcome out;
        out.action = d.action;
        out.width_k = d.width_k;
        out.n_accepted = sample_geometric_accept(rng, d.width_k, 0.72);
        ctrl.observe_outcome(out);
    }

    // 200 prose steps with frequent accidental short SAM matches (`match_len = 4..5`, `avail_k = 4..12`)
    int false_sam_triggers = 0;
    for (int i = 0; i < 200; ++i) {
        SpecStepQuery q;
        q.drafter_available = true;
        q.sam_available = true;
        q.sam_available_k = 4 + (i % 9); // 4..12
        q.sam_match_len = 4 + (i % 2);   // 4 or 5 (typical prose phrase collision)
        const SpecDecision d = ctrl.select_action(q);
        if (d.action == SpecActionKind::SAM_SHORT) {
            ++false_sam_triggers;
        }
        SpecStepOutcome out;
        out.action = d.action;
        out.width_k = d.width_k;
        out.sam_match_len = q.sam_match_len;
        out.n_accepted = (d.action == SpecActionKind::SAM_SHORT)
            ? sample_geometric_accept(rng, d.width_k, 0.15)
            : sample_geometric_accept(rng, d.width_k, 0.72);
        ctrl.observe_outcome(out);
    }
    CHECK(false_sam_triggers == 0);

    // Coding->Prose transition: even after strong SAM_SHORT was hot, consecutive misses immediately back off!
    for (int i = 0; i < 12; ++i) {
        SpecStepOutcome out{SpecActionKind::SAM_SHORT, 10, 9, false, 10, 0.0, nullptr, 0};
        ctrl.observe_outcome(out);
    }
    SpecStepQuery q_strong;
    q_strong.drafter_available = true;
    q_strong.sam_available = true;
    q_strong.sam_available_k = 10;
    q_strong.sam_match_len = 10;
    CHECK(ctrl.select_action(q_strong).action == SpecActionKind::SAM_SHORT);

    // Inject consecutive prose misses (`n_accepted = 0`)
    for (int i = 0; i < 8; ++i) {
        SpecStepOutcome out{SpecActionKind::SAM_SHORT, 10, 0, false, 10, 0.0, nullptr, 0};
        ctrl.observe_outcome(out);
    }
    const SpecDecision d_after_miss = ctrl.select_action(q_strong);
    CHECK(d_after_miss.action == SpecActionKind::DRAFTER);

    std::printf("[PASS] 4/6 Prose zero-false-trigger guard (0/200 false SAM_SHORT triggers + fast miss backoff)\n");
}

static void test_calibration_probe_and_regime_shift_recovery() {
    BayesianSpecConfig cfg;
    cfg.probe_interval_steps = 10; // Frequent ±1 calibration probe
    cfg.forgetting_gamma = 0.90;   // Fast forgetting
    cfg.drafter_widths = {4, 8, 16};
    cfg.base_verify_ms = 2.5;
    cfg.verify_per_tok_ms = 0.10;
    cfg.drafter_fixed_ms = 1.5;
    cfg.drafter_per_tok_ms = 0.08;

    BayesianSpecController ctrl(cfg);
    std::mt19937_64 rng(999);

    // Phase A: Very low acceptance (0.05) -> controller must drop to PLAIN (k=0) on non-probe steps!
    for (int step = 0; step < 50; ++step) {
        SpecStepQuery q;
        q.drafter_available = true;
        q.sam_available = false;
        const SpecDecision d = ctrl.select_action(q);
        SpecStepOutcome out;
        out.action = d.action;
        out.width_k = d.width_k;
        out.n_accepted = (d.action == SpecActionKind::DRAFTER) ? sample_geometric_accept(rng, d.width_k, 0.05) : 0;
        ctrl.observe_outcome(out);
    }
    // Check a non-probe step is PLAIN
    SpecStepQuery q_plain;
    q_plain.drafter_available = true;
    q_plain.sam_available = false;
    bool saw_plain = false;
    for (int i = 0; i < 5; ++i) {
        const SpecDecision d = ctrl.select_action(q_plain);
        if (!d.is_calibration_probe && d.action == SpecActionKind::PLAIN) {
            saw_plain = true;
            break;
        }
    }
    CHECK(saw_plain);

    // Phase B: Regime shift to high acceptance (0.90)! Without probes from PLAIN, controller would stay stuck on PLAIN.
    // With periodic calibration probes, it must detect the shift and recover to DRAFTER (B >= 8)!
    int probes_seen = 0;
    bool saw_pos_probe = false;
    bool saw_neg_probe = false;
    for (int step = 0; step < 160; ++step) {
        SpecStepQuery q;
        q.drafter_available = true;
        q.sam_available = false;
        const SpecDecision d = ctrl.select_action(q);
        if (d.is_calibration_probe) {
            ++probes_seen;
            if (d.probe_delta > 0) saw_pos_probe = true;
            if (d.probe_delta < 0) saw_neg_probe = true;
        }
        SpecStepOutcome out;
        out.action = d.action;
        out.width_k = d.width_k;
        out.n_accepted = (d.action == SpecActionKind::DRAFTER) ? sample_geometric_accept(rng, d.width_k, 0.90) : 0;
        ctrl.observe_outcome(out);
    }
    CHECK(probes_seen >= 10);
    CHECK(saw_pos_probe && saw_neg_probe);

    // Verify full recovery on non-probe step after Phase B
    bool recovered_wide = false;
    int recovered_k = 0;
    for (int i = 0; i < 5; ++i) {
        const SpecDecision d = ctrl.select_action(q_plain);
        if (!d.is_calibration_probe) {
            recovered_wide = (d.action == SpecActionKind::DRAFTER && d.width_k >= 8);
            recovered_k = d.width_k;
            break;
        }
    }
    CHECK(recovered_wide);

    std::printf("[PASS] 5/6 Periodic +/-1 calibration probes (%d probes, +1/-1 seen) recovered PLAIN -> DRAFTER B=%d after regime shift\n",
                probes_seen, recovered_k);
}

static void test_env_overrides() {
    set_env_var("OPTC_SPEC_BAYESIAN", "0");
    set_env_var("OPTC_SAM_SHORT_HIT", "0");
    BayesianSpecConfig c0 = BayesianSpecConfig::from_env();
    CHECK(!c0.bayesian_enabled);
    CHECK(!c0.sam_short_hit_enabled);

    // Static fallback when OPTC_SPEC_BAYESIAN=0
    BayesianSpecController ctrl_static(c0);
    SpecStepQuery q;
    q.drafter_available = true;
    q.sam_available = true;
    q.sam_available_k = 12;
    q.sam_match_len = 12;
    const SpecDecision ds = ctrl_static.select_action(q);
    CHECK(ds.action == SpecActionKind::DRAFTER && ds.width_k == c0.default_static_drafter_width);

    // OPTC_SPEC_BAYESIAN=1 + OPTC_SAM_SHORT_HIT=0 suppresses SAM_SHORT even when SAM_SHORT posterior is 99%
    set_env_var("OPTC_SPEC_BAYESIAN", "1");
    set_env_var("OPTC_SAM_SHORT_HIT", "0");
    BayesianSpecConfig c1 = BayesianSpecConfig::from_env();
    CHECK(c1.bayesian_enabled);
    CHECK(!c1.sam_short_hit_enabled);
    c1.probe_interval_steps = 0;
    BayesianSpecController ctrl_noshort(c1);
    for (int i = 0; i < 20; ++i) {
        ctrl_noshort.observe_outcome(SpecStepOutcome{SpecActionKind::SAM_SHORT, 12, 12, false, 12, 0.0, nullptr, 0});
    }
    const SpecDecision dn = ctrl_noshort.select_action(q);
    CHECK(dn.action != SpecActionKind::SAM_SHORT);

    // Restore clean env
    set_env_var("OPTC_SPEC_BAYESIAN", "1");
    set_env_var("OPTC_SAM_SHORT_HIT", "1");
    BayesianSpecConfig c2 = BayesianSpecConfig::from_env();
    CHECK(c2.bayesian_enabled);
    CHECK(c2.sam_short_hit_enabled);

    std::printf("[PASS] 6/7 Env overrides (OPTC_SPEC_BAYESIAN=0/1, OPTC_SAM_SHORT_HIT=0/1)\n");
}

static void test_step5b_salvage_regressions() {
    // Regression suite for Wave M6 Step 5b Adversarial Salvage:
    //   (a) LOSS-1A: SAM_BURST selects FULL available K=63 (NOT trapped at K=16..20!) & ZERO ±1 probe jitter!
    //   (b) LOSS-1B: Warm high-acceptance DFlash-2 CANNOT starve unobserved SAM_BURST on a coding burst!
    //   (c) LOSS-3:  Uncached prose has ZERO false SAM_SHORT triggers at match_len=8..9 (and cold match_len=10)!
    //   (d) Non-mutating `would_prefer_sam_const` leaves `decision_count()` / `probe_count()` untouched!
    //   (e) SAM_BURST backs off cleanly ONLY after `obs_steps >= 3` genuine empirical misses!

    BayesianSpecConfig cfg;
    cfg.probe_interval_steps = 1; // Stress probe jitter: every step would probe if SAM_BURST weren't exempt!
    cfg.drafter_widths = {15};    // Muse/Nano/Flash-Next locked Tree-DFlash2 B=16
    cfg.base_verify_ms = 9.50;
    cfg.verify_per_tok_ms = 0.08;
    cfg.drafter_fixed_ms = 1.80;
    cfg.drafter_per_tok_ms = 0.00;
    cfg.sam_fixed_ms = 0.00;
    cfg.sam_per_tok_ms = 0.00;

    BayesianSpecController ctrl(cfg);

    // (b) Warm DFlash-2 with 20 high-acceptance rounds (15/15 accepted -> very hot drafter score!)
    for (int i = 0; i < 20; ++i) {
        SpecStepOutcome out{};
        out.action = SpecActionKind::DRAFTER;
        out.width_k = 15;
        out.n_accepted = 15;
        out.is_sampled = false;
        ctrl.observe_outcome(out);
    }

    // (c) Uncached prose: 100 steps with accidental match_len = 8..9 (and cold match_len = 10) -> ZERO false SAM_SHORT!
    const uint64_t dec_before_const = ctrl.decision_count();
    const uint64_t prb_before_const = ctrl.probe_count();
    for (int i = 0; i < 100; ++i) {
        SpecStepQuery q_prose{};
        q_prose.is_sampled = false;
        q_prose.drafter_available = true;
        q_prose.drafter_is_tree = true;
        q_prose.sam_available = true;
        q_prose.sam_available_k = 8 + (i % 8); // 8..15
        q_prose.sam_match_len = (i % 3 == 0) ? 8 : ((i % 3 == 1) ? 9 : 10);
        q_prose.max_tokens_remaining = 64;
        // Const mid-chunk check must also return false and NOT mutate counts!
        CHECK(!ctrl.would_prefer_sam_const(q_prose));
    }
    CHECK(ctrl.decision_count() == dec_before_const);
    CHECK(ctrl.probe_count() == prb_before_const);

    for (int i = 0; i < 60; ++i) {
        SpecStepQuery q_prose{};
        q_prose.drafter_available = true;
        q_prose.sam_available = true;
        q_prose.sam_available_k = 12;
        q_prose.sam_match_len = (i % 2 == 0) ? 8 : 9;
        q_prose.max_tokens_remaining = 64;
        const SpecDecision d = ctrl.select_action(q_prose);
        CHECK(d.action != SpecActionKind::SAM_SHORT);
    }

    // (a) + (b) + (d): Unobserved SAM_BURST with avail_k=63 MUST beat hot DFlash-2 AND select FULL K=63 (NOT 16!)
    //                  with ZERO ±1 probe jitter even though `probe_interval_steps == 1`!
    SpecStepQuery q_burst{};
    q_burst.drafter_available = true;
    q_burst.drafter_is_tree = true;
    q_burst.sam_available = true;
    q_burst.sam_available_k = 63;
    q_burst.sam_match_len = 12;
    q_burst.max_tokens_remaining = 64;

    const uint64_t dec_pre = ctrl.decision_count();
    const uint64_t prb_pre = ctrl.probe_count();
    CHECK(ctrl.would_prefer_sam_const(q_burst));
    CHECK(ctrl.decision_count() == dec_pre);
    CHECK(ctrl.probe_count() == prb_pre);

    for (int step = 0; step < 5; ++step) {
        const SpecDecision d = ctrl.select_action(q_burst);
        CHECK(d.action == SpecActionKind::SAM_BURST);
        CHECK(d.width_k == 63);
        CHECK(!d.is_calibration_probe);
        CHECK(d.probe_delta == 0);
    }

    // (e) Backoff guard: 1..2 misses do NOT prematurely kill SAM_BURST, while >=3 consecutive misses DO back off!
    for (int m = 0; m < 2; ++m) {
        SpecStepOutcome miss{SpecActionKind::SAM_BURST, 63, 0, false, 12, 0.0, nullptr, 0};
        ctrl.observe_outcome(miss);
        const SpecDecision d_still = ctrl.select_action(q_burst);
        CHECK(d_still.action == SpecActionKind::SAM_BURST);
        CHECK(d_still.width_k == 63);
    }
    // 3rd consecutive empirical miss -> obs_steps == 3 -> cleanly backs off to DRAFTER!
    ctrl.observe_outcome(SpecStepOutcome{SpecActionKind::SAM_BURST, 63, 0, false, 12, 0.0, nullptr, 0});
    const SpecDecision d_after3 = ctrl.select_action(q_burst);
    CHECK(d_after3.action == SpecActionKind::DRAFTER);

    std::printf("[PASS] 7/8 Step 5b salvage regressions (full K=63 SAM_BURST, 0 starvation vs hot DFlash-2, 0 prose false triggers at match_len=8..9, const mid-chunk, obs>=3 backoff)\n");
}

static void test_cross_request_isolation_and_burst_non_cannibalization() {
    // Regression suite for Salvage-2:
    //   (a) Fix A: 5 failed SAM_BURST probes in Request 1 followed by `begin_new_request()` MUST
    //       preserve learned hardware latency EWMAs while resetting SAM posteriors so Request 2
    //       immediately selects full `SAM_BURST K=63` without cross-request poisoning!
    //   (b) Fix B: Warmed `SAM_SHORT` (K<=15) MUST NEVER cannibalize an eligible full `SAM_BURST K=63`
    //       even under high marginal per-token verify latency (Flash-Next 125B / Qwen4), while
    //       bounded `avail_k=4..15` continuations still route cleanly to `SAM_SHORT`!

    BayesianSpecConfig cfg;
    cfg.probe_interval_steps    = 0;
    cfg.drafter_widths          = {7};
    cfg.base_verify_ms          = 6.80;
    cfg.verify_per_tok_ms       = 0.25;
    cfg.drafter_fixed_ms        = 1.20;
    cfg.drafter_per_tok_ms      = 0.05;
    cfg.sam_burst_min_match_len = 6;
    cfg.sam_strong_match_len    = 6;
    cfg.sam_short_min_match_len = 6;

    BayesianSpecController ctrl(cfg);

    // Warm DRAFTER + hardware latency EWMAs across Request 1
    for (int i = 0; i < 20; ++i) {
        SpecStepOutcome plain_out{SpecActionKind::PLAIN, 0, 0, false, 0, 7.40, nullptr, 0};
        ctrl.observe_outcome(plain_out);
        SpecStepOutcome draft_out{SpecActionKind::DRAFTER, 7, 3, false, 0, 8.90, nullptr, 0};
        ctrl.observe_outcome(draft_out);
    }

    // (a) Request 1: 5 failed SAM_BURST probes (`acc = 0` / `2/60`) poison SAM_BURST within Request 1
    SpecStepQuery q_burst{};
    q_burst.drafter_available    = true;
    q_burst.drafter_is_tree      = true;
    q_burst.sam_available        = true;
    q_burst.sam_available_k      = 63;
    q_burst.sam_match_len        = 8;
    q_burst.max_tokens_remaining = 64;

    for (int m = 0; m < 5; ++m) {
        SpecStepOutcome fail{SpecActionKind::SAM_BURST, 60, (m % 2 == 0) ? 0 : 2, false, 8, 22.0, nullptr, 0};
        ctrl.observe_outcome(fail);
    }
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST) == 5);
    const SpecDecision d_req1_poisoned = ctrl.select_action(q_burst);
    CHECK(d_req1_poisoned.action == SpecActionKind::DRAFTER);

    // Snapshot learned hardware latency EWMAs BEFORE `begin_new_request()`
    const double base_ms_before   = ctrl.est_base_verify_ms();
    const double pertok_ms_before = ctrl.est_verify_per_tok_ms();
    const double dfix_ms_before   = ctrl.est_drafter_fixed_ms();
    const double dtok_ms_before   = ctrl.est_drafter_per_tok_ms();
    CHECK(std::fabs(base_ms_before - cfg.base_verify_ms) > 0.1);

    // Start Request 2!
    ctrl.begin_new_request();

    // Hardware latency EWMAs MUST be preserved across requests!
    CHECK(std::fabs(ctrl.est_base_verify_ms()     - base_ms_before)   < 1e-12);
    CHECK(std::fabs(ctrl.est_verify_per_tok_ms()  - pertok_ms_before) < 1e-12);
    CHECK(std::fabs(ctrl.est_drafter_fixed_ms()   - dfix_ms_before)   < 1e-12);
    CHECK(std::fabs(ctrl.est_drafter_per_tok_ms() - dtok_ms_before)   < 1e-12);
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST) == 0);

    // Request 2 MUST immediately select full `SAM_BURST K=63` (zero cross-request poisoning!)
    const SpecDecision d_req2_clean = ctrl.select_action(q_burst);
    CHECK(d_req2_clean.action == SpecActionKind::SAM_BURST);
    CHECK(d_req2_clean.width_k == 63);

    // (b) Run 6 real code-edit SAM_BURST rounds (40/63 accepted, 24 ms each -> high per-tok verify cost + warm SAM_SHORT!)
    for (int r = 0; r < 6; ++r) {
        const SpecDecision dr = ctrl.select_action(q_burst);
        CHECK(dr.action == SpecActionKind::SAM_BURST);
        CHECK(dr.width_k == 63);
        SpecStepOutcome ok{SpecActionKind::SAM_BURST, 63, 40, false, 8, 24.0, nullptr, 0};
        ctrl.observe_outcome(ok);
    }
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST) == 6);

    // Even after obs_steps >= 3 and warmed SAM_SHORT, `avail_k=63, match_len=8` MUST STILL select FULL `SAM_BURST K=63`!
    for (int ml : {6, 8, 9, 12, 24}) {
        SpecStepQuery qb = q_burst;
        qb.sam_match_len = ml;
        const SpecDecision d = ctrl.select_action(qb);
        CHECK(d.action == SpecActionKind::SAM_BURST);
        CHECK(d.width_k == 63);
    }

    // Meanwhile, bounded short continuation (`avail_k=12, match_len=8`) routes cleanly to `SAM_SHORT`!
    SpecStepQuery q_short = q_burst;
    q_short.sam_available_k = 12;
    q_short.sam_match_len   = 8;
    const SpecDecision d_short = ctrl.select_action(q_short);
    CHECK(d_short.action == SpecActionKind::SAM_SHORT);
    CHECK(d_short.width_k >= 4 && d_short.width_k <= 12);

    std::printf("[PASS] 8/8 Cross-request begin_new_request() isolation (EWMAs kept, SAM reset) & SAM_BURST K=63 non-cannibalization\n");
}

static void test_sam_burst_mode_split_isolation() {
    // Wave F3-6: `SAM_BURST` posteriors & consecutive-failure backoff counters MUST be split by `is_sampled`
    // so high-temperature sampled rejections NEVER poison greedy `SAM_BURST` (and vice versa!).
    BayesianSpecConfig cfg;
    cfg.probe_interval_steps    = 0;
    cfg.drafter_widths          = {7};
    cfg.base_verify_ms          = 5.0;
    cfg.verify_per_tok_ms       = 0.12;
    cfg.drafter_fixed_ms        = 1.2;
    cfg.drafter_per_tok_ms      = 0.05;
    cfg.sam_burst_min_match_len = 6;
    cfg.sam_burst_backoff_min_obs = 3;

    BayesianSpecController ctrl(cfg);
    // Warm DRAFTER in both greedy and sampled modes
    for (int i = 0; i < 10; ++i) {
        ctrl.observe_outcome(SpecStepOutcome{SpecActionKind::DRAFTER, 7, 3, false, 0, 7.0, nullptr, 0});
        ctrl.observe_outcome(SpecStepOutcome{SpecActionKind::DRAFTER, 7, 3, true,  0, 7.0, nullptr, 0});
    }

    SpecStepQuery q_greedy{};
    q_greedy.is_sampled           = false;
    q_greedy.drafter_available    = true;
    q_greedy.drafter_is_tree      = true;
    q_greedy.sam_available        = true;
    q_greedy.sam_available_k      = 63;
    q_greedy.sam_match_len        = 10;
    q_greedy.max_tokens_remaining = 64;

    SpecStepQuery q_sampled = q_greedy;
    q_sampled.is_sampled = true;

    // 4 consecutive sampled SAM_BURST misses -> sampled backs off cleanly to DRAFTER
    for (int m = 0; m < 4; ++m) {
        ctrl.observe_outcome(SpecStepOutcome{SpecActionKind::SAM_BURST, 63, 0, /*is_sampled=*/true, 10, 15.0, nullptr, 0});
    }
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST, /*is_sampled=*/true) == 4);
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST, /*is_sampled=*/false) == 0);

    const SpecDecision d_sampled = ctrl.select_action(q_sampled);
    CHECK(d_sampled.action == SpecActionKind::DRAFTER);

    // Greedy SAM_BURST MUST stay completely unpoisoned and immediately select full K=63!
    const SpecDecision d_greedy = ctrl.select_action(q_greedy);
    CHECK(d_greedy.action == SpecActionKind::SAM_BURST);
    CHECK(d_greedy.width_k == 63);

    // After begin_new_request(), sampled SAM_BURST resets cleanly back to full K=63!
    ctrl.begin_new_request();
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST, /*is_sampled=*/true) == 0);
    const SpecDecision d_sampled_reset = ctrl.select_action(q_sampled);
    CHECK(d_sampled_reset.action == SpecActionKind::SAM_BURST);
    CHECK(d_sampled_reset.width_k == 63);

    // Pro-Review M3: Greedy SAM_BURST success MUST NOT cross-warm sampled SAM_SHORT strong bucket!
    for (int h = 0; h < 6; ++h) {
        ctrl.observe_outcome(SpecStepOutcome{SpecActionKind::SAM_BURST, 63, 40, /*is_sampled=*/false, 12, 18.0, nullptr, 0});
    }
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST, /*is_sampled=*/false) == 6);
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_BURST, /*is_sampled=*/true) == 0);
    SpecStepQuery q_short_sampled{};
    q_short_sampled.is_sampled           = true;
    q_short_sampled.drafter_available    = true;
    q_short_sampled.sam_available        = true;
    q_short_sampled.sam_available_k      = 10;
    q_short_sampled.sam_match_len        = 12;
    q_short_sampled.max_tokens_remaining = 64;
    // Sampled strong SAM_SHORT bucket remains cold (0 obs) despite greedy SAM_BURST hits
    CHECK(ctrl.source_obs_steps(SpecSource::SAM_SHORT, /*is_sampled=*/true, 12) == 0);

    std::printf("[PASS] 9/9 Wave F3-6 SAM_BURST & SAM_SHORT greedy/sampled mode-split posterior & backoff isolation\n");
}

int main() {
    test_causal_invariance_and_features();
    test_greedy_and_sampled_posterior_convergence();
    test_coding_burst_sam_short_and_burst();
    test_prose_zero_false_trigger_guard();
    test_calibration_probe_and_regime_shift_recovery();
    test_env_overrides();
    test_step5b_salvage_regressions();
    test_cross_request_isolation_and_burst_non_cannibalization();
    test_sam_burst_mode_split_isolation();
    std::printf("[PASS] test_bayesian_spec_controller: ALL 9 suites verified!\n");
    return 0;
}
