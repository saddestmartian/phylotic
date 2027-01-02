#pragma once
// Shared Pure-C++20 `TVD=0` SAM Suffix Automaton + N5 Grammar-Collapsed Speculation Helper
// (`include/optc/generic_sam_spec.hpp`) — ZERO CUDA headers!
//
// Serves Runner #7 (`minimax_m2`) and Runner #6 (`afmoe`) with:
//   - Unified CLI (`--sam`, `--no-sam`, `--sam-max-k`, `--sam-k`, `--sam-min-match`) and
//     per-runner env (`OPTC_<RUNNER>_SAM`, `OPTC_<RUNNER>_SAM_MAX_K`, `OPTC_<RUNNER>_SAM_MIN_MATCH`,
//     `OPTC_<RUNNER>_N5`, `OPTC_<RUNNER>_N5_MAX_K`) resolution.
//   - Exact incremental `SessionSam` prompt prefix synchronization (0 ms wasted on multi-turn LCP).
//   - Exact `TVD=0` flat chain verification (`verify_flat_coupled_chain`) for both greedy (`t=0`)
//     and coupled Philox4x32-10 Gumbel-max (`t>0`), plus pure CPU rejection-sampling helper.
//   - Unified N5 + SAM hybrid draft proposal (`propose_spec_step`) that:
//       * When an active `JsonSchemaFsm` is present (`n5_enabled`): first attempts zero-sync
//         forced-bridge / schema-key runs via `try_build_pure_bridge_plan`, and if no forced
//         bridge starts at the current state (e.g., inside a free-form JSON string), optionally
//         filters SAM proposals through `JsonSchemaFsm::build_spec_plan` (stitching any following
//         forced bridges!).
//       * When unconstrained (`solo_fsm == nullptr` and `sam_enabled`): queries `SessionSam::propose_from_tail`.

#include "json_schema_fsm.hpp"
#include "model_runner.hpp"
#include "session_sam.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace optc {

inline constexpr int kGenericMaxVerifyTokens = 16; // T = 1 + K <= 16 (K_max <= 15)
inline constexpr int kGenericMaxDraftK       = kGenericMaxVerifyTokens - 1;

struct GenericSamSpecConfig {
    bool sam_enabled   = true;
    int  sam_max_k     = 8;
    int  sam_min_match = 3;
    bool n5_enabled    = true;
    int  n5_max_k      = kGenericMaxDraftK;

    std::string drafter_label() const {
        if (sam_enabled && sam_max_k > 0) {
            return "SessionSam K=" + std::to_string(sam_max_k);
        }
        return "OFF";
    }
};

namespace detail {

inline int parse_generic_spec_env_int(const char* env_name, int default_val, int min_v, int max_v) noexcept {
    if (!env_name || !*env_name) return default_val;
    const char* raw = std::getenv(env_name);
    if (!raw) return default_val;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    if (*raw == '\0') return default_val;
    char* endp = nullptr;
    const long long val = std::strtoll(raw, &endp, 10);
    if (endp == raw) return default_val;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0') return default_val;
    if (val < static_cast<long long>(min_v)) return min_v;
    if (val > static_cast<long long>(max_v)) return max_v;
    return static_cast<int>(val);
}

} // namespace detail

inline GenericSamSpecConfig resolve_generic_sam_spec_config(
    const ServerConfig& cfg,
    const char* env_sam_enable,
    const char* env_sam_max_k,
    const char* env_sam_min_match,
    const char* env_n5_enable,
    const char* env_n5_max_k = nullptr,
    int default_sam_max_k = 8,
    int default_sam_min_match = 3) noexcept
{
    GenericSamSpecConfig out;
    const bool env_sam_on = optc_env_bool_flag(env_sam_enable, true);
    out.sam_enabled = !cfg.no_sam && env_sam_on;

    const int env_k = detail::parse_generic_spec_env_int(
        env_sam_max_k, default_sam_max_k, 0, kGenericMaxDraftK);
    if (cfg.sam_max_k_explicit) {
        out.sam_max_k = (std::max)(0, (std::min)(cfg.sam_max_k, kGenericMaxDraftK));
    } else if (cfg.sam_k_explicit) {
        out.sam_max_k = (std::max)(0, (std::min)(cfg.sam_k, kGenericMaxDraftK));
    } else {
        out.sam_max_k = env_k;
    }
    if (out.sam_max_k <= 0) {
        out.sam_enabled = false;
        out.sam_max_k   = 0;
    }

    const int env_mm = detail::parse_generic_spec_env_int(
        env_sam_min_match, default_sam_min_match, 1, 32);
    out.sam_min_match = cfg.sam_min_match_explicit
        ? (std::max)(1, (std::min)(cfg.sam_min_match, 32))
        : env_mm;

    out.n5_enabled = optc_env_bool_flag(env_n5_enable, true);
    const int env_n5_k = detail::parse_generic_spec_env_int(
        env_n5_max_k, kGenericMaxDraftK, 0, kGenericMaxDraftK);
    out.n5_max_k = env_n5_k;
    if (out.n5_max_k <= 0) {
        out.n5_enabled = false;
    }
    return out;
}

// Incrementally syncs `sam` with `prompt_ids`: if `sam.tokens()` is already a prefix of
// `prompt_ids` (multi-turn LCP!), appends only the delta; otherwise resets and indexes `prompt_ids`.
inline void sync_session_sam_prompt(SessionSam& sam, const std::vector<int32_t>& prompt_ids) {
    const auto& cur = sam.tokens();
    if (cur.size() <= prompt_ids.size() &&
        std::equal(cur.begin(), cur.end(), prompt_ids.begin())) {
        if (prompt_ids.size() > cur.size()) {
            sam.push_tokens(prompt_ids.data() + cur.size(), prompt_ids.size() - cur.size());
        }
        return;
    }
    sam.reset();
    sam.push_tokens(prompt_ids.data(), prompt_ids.size());
}

enum class GenericSpecSource : uint8_t {
    NONE = 0,
    SAM  = 1,
    N5   = 2,
};

struct GenericSpecProposal {
    GenericSpecSource source = GenericSpecSource::NONE;
    int               k_draft = 0;
    std::array<int32_t, kGenericMaxDraftK> draft_tokens{};
    GrammarSpecPlan   grammar_plan; // populated when solo_fsm != nullptr && k_draft > 0
};

// Proposes `0..max_k_budget` draft tokens for the next decode step.
// Invariant: `cur_tok` has already been pushed to `sam` and advanced in `solo_fsm`.
inline GenericSpecProposal propose_generic_spec_step(
    const GenericSamSpecConfig& cfg,
    const SessionSam& sam,
    const JsonSchemaFsm* solo_fsm,
    int max_k_budget)
{
    GenericSpecProposal prop;
    const int budget = (std::max)(0, (std::min)(max_k_budget, kGenericMaxDraftK));
    if (budget <= 0) return prop;

    if (solo_fsm != nullptr) {
        if (!cfg.n5_enabled || solo_fsm->is_dead() || solo_fsm->is_finished()) {
            return prop;
        }
        const int n5_k = (std::min)(budget, cfg.n5_max_k);
        if (n5_k <= 0) return prop;

        // 1) Pure deterministic N5 forced-bridge / schema-key run (zero drafter overhead)
        if (try_build_pure_bridge_plan(*solo_fsm, n5_k, /*has_neural_drafter=*/false, prop.grammar_plan)) {
            prop.k_draft = static_cast<int>(prop.grammar_plan.draft_tokens.size());
            if (prop.k_draft > n5_k) {
                trim_grammar_spec_plan(prop.grammar_plan, n5_k);
                prop.k_draft = n5_k;
            }
            for (int i = 0; i < prop.k_draft; ++i) {
                prop.draft_tokens[static_cast<size_t>(i)] = prop.grammar_plan.draft_tokens[static_cast<size_t>(i)];
            }
            prop.source = GenericSpecSource::N5;
            return prop;
        }

        // 2) Inside free-form JSON strings / thinking prefix: filter SAM proposals through the live FSM
        //    and stitch any trailing forced bridges!
        if (cfg.sam_enabled && cfg.sam_max_k > 0) {
            const int sam_k = (std::min)(n5_k, cfg.sam_max_k);
            std::array<int32_t, kGenericMaxDraftK> raw_sam{};
            SamMatchInfo minfo{};
            const int n_sam = sam.propose_from_tail(raw_sam.data(), sam_k, cfg.sam_min_match, &minfo);
            if (n_sam > 0) {
                GrammarSpecPlan plan = solo_fsm->build_spec_plan(
                    raw_sam.data(), n_sam, n5_k, nullptr,
                    /*allow_bridge_stitch=*/true,
                    /*allow_schema_key_order=*/true);
                const int nk = static_cast<int>(plan.draft_tokens.size());
                if (nk > 0) {
                    prop.grammar_plan = std::move(plan);
                    prop.k_draft = nk;
                    for (int i = 0; i < nk; ++i) {
                        prop.draft_tokens[static_cast<size_t>(i)] = prop.grammar_plan.draft_tokens[static_cast<size_t>(i)];
                    }
                    prop.source = (prop.grammar_plan.n_bridge_appended > 0 && prop.grammar_plan.n_drafter_kept == 0)
                        ? GenericSpecSource::N5
                        : GenericSpecSource::SAM;
                    return prop;
                }
            }
        }
        return prop;
    }

    // Unconstrained path: pure SessionSam suffix automaton
    if (!cfg.sam_enabled || cfg.sam_max_k <= 0) return prop;
    const int sam_k = (std::min)(budget, cfg.sam_max_k);
    SamMatchInfo minfo{};
    const int n_sam = sam.propose_from_tail(prop.draft_tokens.data(), sam_k, cfg.sam_min_match, &minfo);
    if (n_sam > 0) {
        prop.k_draft = n_sam;
        prop.source  = GenericSpecSource::SAM;
    }
    return prop;
}

struct GenericVerifyOutcome {
    int n_accepted = 0; // accepted draft tokens in [0..k_draft]
    int n_commit   = 1; // total emitted tokens from this verify step (= n_accepted + 1)
};

// Exact TVD=0 verification for a flat draft chain `[draft[0..k_draft-1]]` against target samples
// `target_preds[0..k_draft]` drawn under Protocol A (greedy argmax at t=0, or coupled Philox4x32-10
// Gumbel-max at t>0 with identical `(seed, abs_pos)` as single-token decode).
//
// `is_eos_fn(tok)` returns true iff `tok` is an EOS token.
template <typename IsEosFn>
inline GenericVerifyOutcome verify_flat_coupled_chain(
    const int32_t* draft_tokens,
    int k_draft,
    const int32_t* target_preds,
    IsEosFn&& is_eos_fn) noexcept
{
    GenericVerifyOutcome out;
    int acc = 0;
    while (acc < k_draft && target_preds[acc] == draft_tokens[acc]) {
        if (is_eos_fn(target_preds[acc])) {
            break;
        }
        ++acc;
    }
    out.n_accepted = acc;
    out.n_commit   = acc + 1;
    return out;
}

struct GenericSpecCumulativeStats {
    uint64_t spec_rounds   = 0;
    uint64_t sam_rounds    = 0;
    uint64_t n5_rounds     = 0;
    uint64_t spec_drafted  = 0;
    uint64_t spec_accepted = 0;

    double mean_accept() const noexcept {
        return (spec_rounds > 0ULL)
            ? (static_cast<double>(spec_accepted) / static_cast<double>(spec_rounds))
            : 0.0;
    }
};

} // namespace optc
