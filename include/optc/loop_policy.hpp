#pragma once
// Generic Recurrent-Depth Elastic Gate & Pass-1 Self-Drafting Policy (`loop_policy.hpp`)
// Model-agnostic configuration, telemetry, and online controllers shared across all
// looped-depth architectures (multi-tier elastic exit + zero-VRAM Pass-1 self-drafting).

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace optc {

inline bool parse_finite_float(const char* raw, float& out) noexcept {
    if (raw == nullptr) return false;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw == '\0') return false;
    char* endp = nullptr;
    const float v = std::strtof(raw, &endp);
    if (endp == raw || !std::isfinite(v)) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return false;
    out = v;
    return true;
}

static constexpr int kLoopGateMaxSlots = 4; // Up to 4 late-core layers tracked per pass
static constexpr int kLoopGateMaxK     = 8; // Top-K experts tracked per layer
static constexpr int kLoopSelfDraftMinK = 2;
static constexpr int kLoopSelfDraftMaxK = 8;

enum class LoopGatePolicy : int {
    Off     = 0, // Static full-depth execution (0-bit parity with un-gated loop)
    Dynamic = 1, // Active per-token multi-tier elastic depth gating
    Auto    = 2, // Alias for Dynamic whenever loop_depth >= 2
};

enum class LoopGateMode : int {
    Hybrid    = 0, // Late-core router entropy + routing novelty/churn + residual drift + optional draft 1-p1
    Router    = 1, // Late-core router entropy + routing novelty/churn + residual drift only
    DraftConf = 2, // Draft uncertainty (1 - p1_draft) when available, else fallback to Hybrid
};

struct LoopGateConfig {
    LoopGatePolicy policy        = LoopGatePolicy::Off;
    LoopGateMode   mode          = LoopGateMode::Hybrid;
    float          tau           = 0.55f;  // Pass-1 -> Pass-2 score threshold (<= -1 all-1, >= 2 all-0)
    float          tau3          = 0.52f;  // Pass-2 -> Pass-3 score threshold (calibrated to cross-pass churn + R_conv)
    float          target_rate   = -1.0f;  // Optional PI target Pass-2 rate in [0.05, 0.85] (<= 0 disables PI)
    float          target_rate3  = -1.0f;  // Optional PI target Pass-3 rate in [0.02, 0.50] (<= 0 auto-derives if target_rate > 0)
    bool           tau3_explicit = false;
    float          w_entropy     = 0.45f;
    float          w_novelty     = 0.25f;
    float          w_draft       = 0.30f;
    float          w_drift       = 0.15f;
    float          pi_lr         = 0.02f;
    int            late_layers   = kLoopGateMaxSlots; // 1..4
    bool           prefill_gate  = false;  // Keep T >= 32 prefill static full-depth

    bool active() const noexcept {
        return policy == LoopGatePolicy::Dynamic || policy == LoopGatePolicy::Auto;
    }

    float effective_target_rate3() const noexcept {
        if (target_rate3 > 0.0f) {
            return std::max(0.02f, std::min(0.50f, target_rate3));
        }
        if (target_rate > 0.0f) {
            return std::max(0.02f, std::min(0.50f, 0.40f * target_rate));
        }
        return -1.0f;
    }

    // Gate 2 only executes on batches that passed Gate 1 (`P(Pass 2) ~= target_rate`), so to achieve
    // overall unconditional `P(Pass 3) = r3`, Gate 2 regulates conditional `P(Pass 3 | Pass 2) = r3 / r2`.
    // When `target_rate <= 0` (Gate 1 uses fixed `tau` without PI), returns `r3` directly as the Gate-2 target.
    float effective_cond_target_rate3() const noexcept {
        const float r3_raw = effective_target_rate3();
        if (r3_raw <= 0.0f) return -1.0f;
        if (target_rate > 0.0f) {
            const float r2 = std::max(0.05f, std::min(0.85f, target_rate));
            const float r3 = std::min(r3_raw, r2);
            return std::max(0.02f, std::min(0.90f, r3 / r2));
        }
        return r3_raw;
    }
};

struct LoopGateStats {
    uint64_t total_tokens     = 0;
    uint64_t pass2_tokens     = 0;
    uint64_t batch_fast_skips = 0; // Batches exiting at Tier 1 (Pass-1 only; skipped Pass-2+)
    uint64_t batch_calls      = 0;
    uint64_t pass3_tokens     = 0;
    uint64_t pass3_fast_skips = 0; // Batches running Pass-2 then exiting at Tier 2 (skipped Pass-3)
    float    current_tau      = 0.55f;
    float    current_tau3     = 0.52f;

    double pass2_rate() const noexcept {
        return (total_tokens > 0ULL) ? (static_cast<double>(pass2_tokens) / static_cast<double>(total_tokens)) : 0.0;
    }

    double pass3_rate() const noexcept {
        return (total_tokens > 0ULL) ? (static_cast<double>(pass3_tokens) / static_cast<double>(total_tokens)) : 0.0;
    }

    double avg_passes(int loop_depth = 2) const noexcept {
        if (total_tokens == 0ULL) return 0.0;
        if (loop_depth <= 1) return 1.0;
        double p = 1.0 + pass2_rate();
        if (loop_depth >= 3) p += pass3_rate();
        return p;
    }
};

inline const char* loop_gate_policy_name(LoopGatePolicy p) noexcept {
    switch (p) {
        case LoopGatePolicy::Dynamic: return "dynamic";
        case LoopGatePolicy::Auto:    return "auto";
        default:                      return "off";
    }
}

inline const char* loop_gate_mode_name(LoopGateMode m) noexcept {
    switch (m) {
        case LoopGateMode::Router:    return "router";
        case LoopGateMode::DraftConf: return "draft-conf";
        default:                      return "hybrid";
    }
}

inline LoopGatePolicy parse_loop_gate_policy(const std::string& raw) noexcept {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (s == "dynamic" || s == "on" || s == "1" || s == "true") return LoopGatePolicy::Dynamic;
    if (s == "auto") return LoopGatePolicy::Auto;
    return LoopGatePolicy::Off;
}

inline LoopGateMode parse_loop_gate_mode(const std::string& raw) noexcept {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (s == "router" || s == "moe") return LoopGateMode::Router;
    if (s == "draft-conf" || s == "draft_conf" || s == "draft") return LoopGateMode::DraftConf;
    return LoopGateMode::Hybrid;
}

// ============================================================================
// Cross-Pass KV Collapse Policy (Recurrent-Depth x LastKV Unified Donor)
// Model-agnostic contract shared across all 4 flagship architectures
// (Qwen4, Muse, Mistral-5-Nano, Flash-Next).
// ============================================================================
enum class LoopKvCollapseMode : int {
    Off      = 0, // Distinct KV slots per pass: base_n_qsa + (loop_depth - 1) * core_n_qsa (bit-exact default)
    Pass0    = 1, // Mode A: Pass 1..D-1 attend directly to Pass-0 KV (skip Pass 1..D-1 K/V proj, scatter & idx-K)
    PassLast = 2, // Mode B: Shared single slot per core QSA layer; each pass overwrites current token(s) in-place
    Adapter  = 3, // Alias normalized to PassLast at load time (composes with LastKV cross-layer donor adapters)
};

inline const char* loop_kv_collapse_mode_name(LoopKvCollapseMode m) noexcept {
    switch (m) {
        case LoopKvCollapseMode::Pass0:    return "pass0";
        case LoopKvCollapseMode::PassLast: return "pass_last";
        case LoopKvCollapseMode::Adapter:  return "adapter";
        default:                           return "off";
    }
}

inline LoopKvCollapseMode parse_loop_kv_collapse_mode(const std::string& raw) noexcept {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (s == "pass0" || s == "pass-0" || s == "pass_0" || s == "p0" || s == "donor0") return LoopKvCollapseMode::Pass0;
    if (s == "pass_last" || s == "pass-last" || s == "passlast" || s == "last" || s == "overwrite" ||
        s == "auto" || s == "on" || s == "1" || s == "true") {
        return LoopKvCollapseMode::PassLast;
    }
    if (s == "adapter" || s == "ridge" || s == "dual" || s == "lastkv") return LoopKvCollapseMode::Adapter;
    return LoopKvCollapseMode::Off;
}

inline bool is_valid_loop_kv_collapse_str(const std::string& raw) noexcept {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return s == "off" || s == "0" || s == "false" || s == "none" ||
           s == "auto" || s == "on" || s == "1" || s == "true" ||
           s == "pass0" || s == "pass-0" || s == "pass_0" || s == "p0" || s == "donor0" ||
           s == "pass_last" || s == "pass-last" || s == "passlast" || s == "last" || s == "overwrite" ||
           s == "adapter" || s == "ridge" || s == "dual" || s == "lastkv";
}

// Rolling FP16 KV tail page policy under Cross-Pass KV Collapse:
// Under in-place PassLast overwrite, `tail_pages == 1` is unsafe when a `2 <= T <= 512` batch
// straddles a 512-token page boundary (Pass 0 flushes page P and writes page P+1 into slot 0,
// then Pass 1 overwrites page P's tail tokens into slot 0 and re-flushes corrupted history).
// Always require either `>= 2` tail pages (when arena headroom allows) or `0` (direct quantized write).
inline int sanitize_loop_kv_tail_pages(
    int want_tp, bool collapse_active, LoopKvCollapseMode mode, bool has_headroom_for_2
) noexcept {
    if (want_tp <= 0) return 0;
    const int clamped = (want_tp == 1) ? 1 : ((want_tp <= 2) ? 2 : 4);
    if (collapse_active && mode != LoopKvCollapseMode::Pass0) {
        if (clamped == 1) return has_headroom_for_2 ? 2 : 0;
        if (clamped >= 2 && !has_headroom_for_2) return 0;
    }
    return clamped;
}

// Model-agnostic physical global-attention KV slot budget across all 4 flagship architectures
// (Qwen4, Muse, Mistral-5-Nano, Flash-Next).
// - Standard looped model (`Off`):      `base_qsa + (loop_depth - 1) * core_qsa` (e.g. Qwen4 T=3: 10 + 8 = 18)
// - Cross-Pass KV Collapse (`!= Off`):  `base_qsa` (e.g. Qwen4 T=3: 10 -> 3.0x looped-core shrink, -44.4% total)
// - Unified ReDAPT x LastKV (`lastkv_donors > 0` & collapse active): `lastkv_donors` physical full-ctx donors (18 -> 1!)
inline int loop_kv_effective_qsa_slots(
    int base_qsa, int core_qsa, int loop_depth, LoopKvCollapseMode mode, int lastkv_donors = 0
) noexcept {
    if (base_qsa <= 0) return 0;
    const int eff_depth = (loop_depth > 1) ? loop_depth : 1;
    if (mode != LoopKvCollapseMode::Off) {
        if (lastkv_donors > 0) return std::min(base_qsa, lastkv_donors);
        return base_qsa;
    }
    return base_qsa + (eff_depth - 1) * std::max(0, core_qsa);
}

struct LoopKvCollapseBudgetSummary {
    int    uncollapsed_slots = 0; // base_qsa + (loop_depth - 1) * core_qsa
    int    collapsed_slots   = 0; // effective full-ctx physical KV slots
    double total_kv_shrink_x = 1.0;
    double vram_saved_pct    = 0.0;
};

inline LoopKvCollapseBudgetSummary compute_loop_kv_collapse_budget(
    int base_qsa, int core_qsa, int loop_depth, LoopKvCollapseMode mode, int lastkv_donors = 0
) noexcept {
    LoopKvCollapseBudgetSummary out{};
    out.uncollapsed_slots = loop_kv_effective_qsa_slots(base_qsa, core_qsa, loop_depth, LoopKvCollapseMode::Off, 0);
    out.collapsed_slots   = loop_kv_effective_qsa_slots(base_qsa, core_qsa, loop_depth, mode, lastkv_donors);
    if (out.uncollapsed_slots > 0 && out.collapsed_slots > 0) {
        out.total_kv_shrink_x = static_cast<double>(out.uncollapsed_slots) / static_cast<double>(out.collapsed_slots);
        out.vram_saved_pct    = 100.0 * static_cast<double>(out.uncollapsed_slots - out.collapsed_slots) /
                                static_cast<double>(out.uncollapsed_slots);
    }
    return out;
}

// ============================================================================
// Pass-1 Self-Drafting Speculative Depth (TVD=0, Zero Extra Drafter Weights)
// ============================================================================
struct LoopSelfDraftConfig {
    bool  enabled          = false;
    int   draft_k          = 6;      // Tokens drafted with Pass-1 per round (clamped to [2, 8])
    bool  adaptive_k       = true;   // Online acceptance-rate controller (shrinks K / pauses on low agreement)
    float min_accept_ratio = 0.45f;  // Below this EMA acceptance ratio, pause & probe periodically
    float ema_alpha        = 0.25f;
    int   pause_steps      = 12;     // Plain full-depth tokens before re-probing after a low-accept pause
};

struct LoopSelfDraftStats {
    uint64_t rounds         = 0;
    uint64_t drafted        = 0;
    uint64_t accepted       = 0;
    uint64_t emitted        = 0;
    uint64_t paused_tokens  = 0;

    double accept_rate() const noexcept {
        return (drafted > 0ULL) ? (static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
    }

    double mean_accepted() const noexcept {
        return (rounds > 0ULL) ? (static_cast<double>(accepted) / static_cast<double>(rounds)) : 0.0;
    }

    double emit_per_round() const noexcept {
        return (rounds > 0ULL) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
    }
};

class LoopSelfDraftController {
public:
    explicit LoopSelfDraftController(const LoopSelfDraftConfig& cfg = {}) {
        configure(cfg);
    }

    void configure(const LoopSelfDraftConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.draft_k = std::max(kLoopSelfDraftMinK, std::min(kLoopSelfDraftMaxK, cfg_.draft_k));
        const float raw_alpha = std::isfinite(cfg_.ema_alpha) ? cfg_.ema_alpha : 0.25f;
        const float raw_min_r = std::isfinite(cfg_.min_accept_ratio) ? cfg_.min_accept_ratio : 0.45f;
        cfg_.ema_alpha = std::max(0.05f, std::min(0.80f, raw_alpha));
        cfg_.min_accept_ratio = std::max(0.10f, std::min(0.95f, raw_min_r));
        cfg_.pause_steps = std::max(1, cfg_.pause_steps);
        reset_sequence();
    }

    void reset_sequence() noexcept {
        cur_k_ = cfg_.draft_k;
        ema_accept_ = 0.85f;
        pause_remaining_ = 0;
    }

    void reset_stats() noexcept {
        stats_ = LoopSelfDraftStats{};
    }

    const LoopSelfDraftConfig& config() const noexcept { return cfg_; }
    const LoopSelfDraftStats&  stats()  const noexcept { return stats_; }
    float ema_accept_rate() const noexcept { return ema_accept_; }
    int   current_k() const noexcept { return cur_k_; }
    bool  is_paused() const noexcept { return pause_remaining_ > 0; }

    // Returns effective draft length K in [2..8], or 0 when controller pauses self-drafting
    // (caller runs 1 plain full-depth step and invokes `note_paused_step()`).
    int select_k(int remaining_budget) const noexcept {
        if (!cfg_.enabled || remaining_budget < kLoopSelfDraftMinK) return 0;
        if (pause_remaining_ > 0) return 0;
        return std::max(kLoopSelfDraftMinK, std::min(cur_k_, remaining_budget));
    }

    void note_paused_step() noexcept {
        if (pause_remaining_ > 0) --pause_remaining_;
        ++stats_.paused_tokens;
    }

    void observe_round(int drafted_k, int accepted_n, int emitted_n) noexcept {
        if (drafted_k <= 0) return;
        const int acc_c = std::max(0, std::min(drafted_k, accepted_n));
        const int em_c  = std::max(1, emitted_n);
        ++stats_.rounds;
        stats_.drafted  += static_cast<uint64_t>(drafted_k);
        stats_.accepted += static_cast<uint64_t>(acc_c);
        stats_.emitted  += static_cast<uint64_t>(em_c);

        const float ratio = static_cast<float>(acc_c) / static_cast<float>(drafted_k);
        ema_accept_ = (1.0f - cfg_.ema_alpha) * ema_accept_ + cfg_.ema_alpha * ratio;

        if (!cfg_.adaptive_k) return;
        if (ema_accept_ < cfg_.min_accept_ratio) {
            if (cur_k_ > kLoopSelfDraftMinK) {
                cur_k_ = std::max(kLoopSelfDraftMinK, cur_k_ - 2);
            } else {
                pause_remaining_ = cfg_.pause_steps;
                ema_accept_ = std::max(ema_accept_, cfg_.min_accept_ratio + 0.05f);
            }
        } else if (ema_accept_ >= 0.88f && cur_k_ < cfg_.draft_k) {
            cur_k_ = std::min(cfg_.draft_k, cur_k_ + 1);
        }
    }

private:
    LoopSelfDraftConfig cfg_{};
    LoopSelfDraftStats  stats_{};
    int   cur_k_           = 6;
    float ema_accept_      = 0.85f;
    int   pause_remaining_ = 0;
};

} // namespace optc
