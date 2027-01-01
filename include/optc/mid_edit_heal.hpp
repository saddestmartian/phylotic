#pragma once
// Pure C++20 Model-Agnostic Mid-Context Edit Spliced Prefix Healing Policy (`include/optc/mid_edit_heal.hpp`)
// ZERO CUDA headers — 100% L0 CPU unit-testable!
//
// Designed for hybrid recurrent + sparse global attention architectures (e.g. GDN+QSA on Qwen4 and
// Flash-Next, or GDP+Sparse-MQA on Mistral 5 Nano), where an in-place mid-context edit at
// [edit_start, edit_end) inside a long cached prompt [0, N) can be healed by re-prefilling only
// [ckpt_edit_pos .. edit_end + H) and splicing the live VRAM sparse-global KV tail [edit_end + H .. ckpt_tail_pos).
//
// Explicitly opt-in (default OFF -> 0.0% normal-path tax) and fail-closed on:
//   - dense global attention models (which can bake stale bindings into cached tail KV),
//   - length-changing edits (insertions/deletions that shift tail token indices),
//   - multi-span or oversized edits (> max_edit_tokens),
//   - edits too close to the tail (< min_tail_tokens saved or < 2x token reduction).

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace optc {
namespace mid_edit {

static constexpr int32_t kSpliceAlignTokens  = 16;         // Fixed-origin GDN CK=16 & QSA 4-tok block alignment
static constexpr int32_t kTailAnchorMinMatch = 256;        // Consecutive identical tokens required to confirm equal-length tail alignment
static constexpr int32_t kMaxMinTailTokens   = (1 << 24);  // 16M upper bound preventing int32 overflow

struct MidEditHealConfig {
    bool    enabled          = false;
    int32_t heal_buffer      = 0;     // Extra post-edit healing tokens H (multiple of 16, [0..4096])
    int32_t ckpt_stride      = 4096;  // Periodic recurrent checkpoint stride (multiple of 512, [512..32768])
    int32_t max_edit_tokens  = 2048;  // Maximum aligned edit span length eligible for splicing
    int32_t min_tail_tokens  = 4096;  // Minimum skipped tail tokens required to activate splicing
    size_t  max_ram_mb       = 1024;  // Host RAM cap for periodic recurrent checkpoints (0 B VRAM)

    void sanitize() noexcept {
        if (heal_buffer < 0) heal_buffer = 0;
        if (heal_buffer > 4096) heal_buffer = 4096;
        heal_buffer = (heal_buffer / kSpliceAlignTokens) * kSpliceAlignTokens;

        if (ckpt_stride < 512) ckpt_stride = 512;
        if (ckpt_stride > 32768) ckpt_stride = 32768;
        ckpt_stride = (ckpt_stride / 512) * 512;

        if (max_edit_tokens < 64) max_edit_tokens = 64;
        if (max_edit_tokens > 8192) max_edit_tokens = 8192;

        if (min_tail_tokens < 1024) min_tail_tokens = 1024;
        if (min_tail_tokens > kMaxMinTailTokens) min_tail_tokens = kMaxMinTailTokens;
        if (max_ram_mb < 128) max_ram_mb = 128;
        if (max_ram_mb > 16384) max_ram_mb = 16384;
    }
};

struct MidEditHealStats {
    uint64_t attempts          = 0;
    uint64_t hits              = 0;
    uint64_t fallbacks         = 0;
    uint64_t tokens_saved      = 0;
    uint64_t tokens_recomputed = 0;
};

enum class MidEditRejectReason : uint8_t {
    None = 0,
    Disabled,
    PromptTooShort,
    NoDivergenceOrPureExtension,
    NoEditAnchorMatch,
    EditTooLarge,
    NoEditCheckpoint,
    NoTailCheckpoint,
    TailTooShort,
    InsufficientSpeedup,
    SecondEditInTail,
};

inline const char* reject_reason_name(MidEditRejectReason r) noexcept {
    switch (r) {
        case MidEditRejectReason::None:                        return "none";
        case MidEditRejectReason::Disabled:                    return "disabled";
        case MidEditRejectReason::PromptTooShort:              return "prompt_too_short";
        case MidEditRejectReason::NoDivergenceOrPureExtension: return "no_divergence_or_pure_ext";
        case MidEditRejectReason::NoEditAnchorMatch:           return "no_edit_anchor_match";
        case MidEditRejectReason::EditTooLarge:                return "edit_too_large";
        case MidEditRejectReason::NoEditCheckpoint:            return "no_edit_checkpoint";
        case MidEditRejectReason::NoTailCheckpoint:            return "no_tail_checkpoint";
        case MidEditRejectReason::TailTooShort:                return "tail_too_short";
        case MidEditRejectReason::InsufficientSpeedup:         return "insufficient_speedup";
        case MidEditRejectReason::SecondEditInTail:            return "second_edit_in_tail";
    }
    return "unknown";
}

struct MidEditSplicePlan {
    bool                valid                   = false;
    MidEditRejectReason reject_reason           = MidEditRejectReason::Disabled;
    int32_t             lcp_tokens              = 0; // Exact first diverging token index
    int32_t             edit_start              = 0; // 16-aligned edit start <= lcp_tokens
    int32_t             edit_end                = 0; // 16-aligned edit end
    int32_t             heal_end                = 0; // edit_end + heal_buffer (16-aligned)
    int32_t             tail_match_end          = 0; // 16-aligned end of identical tail run
    int32_t             ckpt_edit_pos           = 0; // Chosen checkpoint <= edit_start
    int32_t             ckpt_tail_pos           = 0; // Chosen checkpoint <= tail_match_end
    int32_t             recompute_edit_tokens   = 0; // heal_end - ckpt_edit_pos
    int32_t             recompute_tail_tokens   = 0; // new_len - ckpt_tail_pos
    int32_t             total_recompute_tokens  = 0; // recompute_edit_tokens + recompute_tail_tokens
    int32_t             skipped_tokens          = 0; // ckpt_tail_pos - heal_end
    bool                tail_ckpt_is_exact_end  = false; // True when exact_dmtp_ckpt_pos >= 0 && ckpt_tail_pos == exact_dmtp_ckpt_pos
};

// Fail-closed strict boolean env parser:
//   - empty/unset -> `default_val`
//   - `1/true/on/yes` (case-insensitive, trimmed) -> `true`
//   - `0/false/off/no` or any unrecognized string -> `false` (strict fail-closed).
inline bool parse_env_bool_strict(const char* raw, bool default_val = false) noexcept {
    if (!raw) return default_val;
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    if (sv.empty()) return default_val;
    std::string lower;
    lower.reserve(sv.size());
    for (char c : sv) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lower == "1" || lower == "true" || lower == "on" || lower == "yes") return true;
    if (lower == "0" || lower == "false" || lower == "off" || lower == "no") return false;
    return false; // Fail-closed on unrecognized strings
}

// Fail-closed strict non-negative integer parser (rejects trailing garbage, negatives, overflow).
inline bool parse_nonneg_int_strict(const char* raw, int32_t& out) noexcept {
    if (!raw) return false;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (!*raw || *raw == '-') return false;
    char* endp = nullptr;
    const long long val = std::strtoll(raw, &endp, 10);
    if (endp == raw) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return false;
    if (val < 0 || val > static_cast<long long>((std::numeric_limits<int32_t>::max)())) return false;
    out = static_cast<int32_t>(val);
    return true;
}

// Builds a sanitized `MidEditHealConfig` from CLI overrides + optional environment variables.
// CLI explicit values always take precedence over env vars; default is strictly OFF.
inline MidEditHealConfig resolve_mid_edit_heal_config(
    bool cli_enabled,
    bool cli_enabled_explicit,
    int32_t cli_heal_buf,
    bool cli_heal_buf_explicit,
    int32_t cli_stride,
    bool cli_stride_explicit) noexcept
{
    MidEditHealConfig cfg;
    if (cli_enabled_explicit) {
        cfg.enabled = cli_enabled;
    } else if (const char* ev = std::getenv("OPTC_MID_EDIT_HEAL")) {
        cfg.enabled = parse_env_bool_strict(ev, false);
    }

    if (cli_heal_buf_explicit) {
        cfg.heal_buffer = cli_heal_buf;
    } else if (const char* ev = std::getenv("OPTC_MID_EDIT_HEAL_BUF")) {
        int32_t v = 0;
        if (parse_nonneg_int_strict(ev, v)) cfg.heal_buffer = v;
    }

    if (cli_stride_explicit) {
        cfg.ckpt_stride = cli_stride;
    } else if (const char* ev = std::getenv("OPTC_MID_EDIT_HEAL_STRIDE")) {
        int32_t v = 0;
        if (parse_nonneg_int_strict(ev, v)) cfg.ckpt_stride = v;
    }

    if (const char* ev = std::getenv("OPTC_MID_EDIT_HEAL_MAX_EDIT")) {
        int32_t v = 0;
        if (parse_nonneg_int_strict(ev, v)) cfg.max_edit_tokens = v;
    }
    if (const char* ev = std::getenv("OPTC_MID_EDIT_HEAL_MIN_TAIL")) {
        int32_t v = 0;
        if (parse_nonneg_int_strict(ev, v)) cfg.min_tail_tokens = v;
    }
    if (const char* ev = std::getenv("OPTC_MID_EDIT_HEAL_MAX_RAM_MB")) {
        int32_t v = 0;
        if (parse_nonneg_int_strict(ev, v)) cfg.max_ram_mb = static_cast<size_t>(v);
    }

    cfg.sanitize();
    return cfg;
}

// Detects whether `new_tokens` is a safe single-span equal-length mid-context edit of `old_tokens`
// (optionally followed by a new trailing query suffix after `tail_match_end`), and selects the
// optimal recurrent checkpoint pair `[ckpt_edit_pos, ckpt_tail_pos]` from `available_ckpts`.
//
// `min_tail_recompute_for_drafter`:
//   - Set to 0 when no SWA drafter (DMTP) is active.
//   - Set to `W_dmtp` (e.g. 2048) when DMTP is active so either `ckpt_tail_pos` uses an exact DMTP
//     checkpoint (`exact_dmtp_ckpt_pos`) OR `new_tokens.size() - ckpt_tail_pos >= W_dmtp` freshly
//     populates the entire DMTP SWA ring with zero stale draft state!
inline MidEditSplicePlan detect_mid_edit_splice_plan(
    const std::vector<int32_t>& old_tokens,
    const std::vector<int32_t>& new_tokens,
    const std::vector<int32_t>& available_ckpts,
    const MidEditHealConfig& raw_cfg,
    int32_t min_tail_recompute_for_drafter = 0,
    int32_t exact_dmtp_ckpt_pos = -1) noexcept
{
    MidEditSplicePlan plan;
    MidEditHealConfig cfg = raw_cfg;
    cfg.sanitize();

    if (!cfg.enabled) {
        plan.reject_reason = MidEditRejectReason::Disabled;
        return plan;
    }

    const size_t kMaxI32 = static_cast<size_t>((std::numeric_limits<int32_t>::max)());
    if (old_tokens.size() > kMaxI32 || new_tokens.size() > kMaxI32) {
        plan.reject_reason = MidEditRejectReason::PromptTooShort;
        return plan;
    }

    const int64_t old_n = static_cast<int64_t>(old_tokens.size());
    const int64_t new_n = static_cast<int64_t>(new_tokens.size());
    const int64_t min_n = (std::min)(old_n, new_n);
    if (min_n < static_cast<int64_t>(cfg.min_tail_tokens) + static_cast<int64_t>(kTailAnchorMinMatch)) {
        plan.reject_reason = MidEditRejectReason::PromptTooShort;
        return plan;
    }

    // 1. Exact longest common prefix
    int64_t lcp = 0;
    while (lcp < min_n && old_tokens[static_cast<size_t>(lcp)] == new_tokens[static_cast<size_t>(lcp)]) {
        ++lcp;
    }
    plan.lcp_tokens = static_cast<int32_t>(lcp);
    if (lcp >= old_n || lcp >= new_n) {
        plan.reject_reason = MidEditRejectReason::NoDivergenceOrPureExtension;
        return plan;
    }

    const int64_t edit_start = (lcp / kSpliceAlignTokens) * kSpliceAlignTokens;
    plan.edit_start = static_cast<int32_t>(edit_start);

    // 2. Scan forward up to `max_edit_tokens` for the earliest 16-aligned equal-length anchor
    //    where at least `kTailAnchorMinMatch` consecutive tokens match identically at the same index.
    //    Any insertion/deletion shifts all subsequent indices -> fails anchor match cleanly!
    const int64_t scan_limit = (std::min)(min_n - kTailAnchorMinMatch, edit_start + static_cast<int64_t>(cfg.max_edit_tokens));
    int64_t edit_end = -1;
    const int64_t first_cand = ((lcp + kSpliceAlignTokens) / kSpliceAlignTokens) * kSpliceAlignTokens;
    for (int64_t cand = first_cand; cand <= scan_limit; cand += kSpliceAlignTokens) {
        bool match_anchor = true;
        for (int64_t k = 0; k < kTailAnchorMinMatch; ++k) {
            if (old_tokens[static_cast<size_t>(cand + k)] != new_tokens[static_cast<size_t>(cand + k)]) {
                match_anchor = false;
                break;
            }
        }
        if (match_anchor) {
            edit_end = cand;
            break;
        }
    }
    if (edit_end < 0) {
        plan.reject_reason = (edit_start + static_cast<int64_t>(cfg.max_edit_tokens) < min_n - kTailAnchorMinMatch)
            ? MidEditRejectReason::EditTooLarge
            : MidEditRejectReason::NoEditAnchorMatch;
        return plan;
    }

    if ((edit_end - edit_start) > static_cast<int64_t>(cfg.max_edit_tokens)) {
        plan.reject_reason = MidEditRejectReason::EditTooLarge;
        return plan;
    }
    plan.edit_end = static_cast<int32_t>(edit_end);

    // 3. Extend identical equal-length tail run [edit_end .. tail_end_raw)
    int64_t tail_end_raw = edit_end + kTailAnchorMinMatch;
    while (tail_end_raw < min_n &&
           old_tokens[static_cast<size_t>(tail_end_raw)] == new_tokens[static_cast<size_t>(tail_end_raw)]) {
        ++tail_end_raw;
    }
    const int64_t tail_match_end = (tail_end_raw / kSpliceAlignTokens) * kSpliceAlignTokens;
    plan.tail_match_end = static_cast<int32_t>(tail_match_end);

    // 4. Reject multi-span edits inside the bulk prompt:
    //    If another identical anchor appears well past `tail_end_raw`, there was a 2nd mid-context edit
    //    in the tail rather than a new trailing user query. Fail-closed if a second long identical
    //    block (>512 toks) exists past `tail_end_raw` within `old_tokens`!
    if (tail_end_raw + 512 < min_n) {
        // Quick stride-64 probe for a second unchanged block > 512 tokens later
        for (int64_t p = tail_end_raw + 64; p + 512 <= min_n; p += 64) {
            if (old_tokens[static_cast<size_t>(p)] == new_tokens[static_cast<size_t>(p)] &&
                old_tokens[static_cast<size_t>(p + 255)] == new_tokens[static_cast<size_t>(p + 255)] &&
                old_tokens[static_cast<size_t>(p + 511)] == new_tokens[static_cast<size_t>(p + 511)]) {
                int64_t run = 0;
                while (run < 512 && old_tokens[static_cast<size_t>(p + run)] == new_tokens[static_cast<size_t>(p + run)]) {
                    ++run;
                }
                if (run == 512) {
                    plan.reject_reason = MidEditRejectReason::SecondEditInTail;
                    return plan;
                }
            }
        }
    }

    const int64_t heal_end = edit_end + static_cast<int64_t>(cfg.heal_buffer);
    plan.heal_end = static_cast<int32_t>(heal_end);
    if (tail_match_end < heal_end + static_cast<int64_t>(cfg.min_tail_tokens)) {
        plan.reject_reason = MidEditRejectReason::TailTooShort;
        return plan;
    }

    // 5. Select largest valid `ckpt_edit_pos <= edit_start` (multiple of 16)
    int64_t best_edit_ckpt = -1;
    for (int32_t cp : available_ckpts) {
        if (cp >= 0 && (cp % kSpliceAlignTokens) == 0 && static_cast<int64_t>(cp) <= edit_start) {
            if (static_cast<int64_t>(cp) > best_edit_ckpt) best_edit_ckpt = cp;
        }
    }
    if (best_edit_ckpt < 0) {
        plan.reject_reason = MidEditRejectReason::NoEditCheckpoint;
        return plan;
    }
    plan.ckpt_edit_pos = static_cast<int32_t>(best_edit_ckpt);

    // 6. Select largest valid `ckpt_tail_pos <= tail_match_end` with `ckpt_tail_pos < new_n`
    //    (strict `< new_n` guarantees at least 1 trailing token is freshly prefilled through LM head
    //    attending to the spliced KV cache, so final logits are never stale!).
    int64_t best_tail_ckpt = -1;
    for (int32_t cp : available_ckpts) {
        const int64_t cp64 = static_cast<int64_t>(cp);
        if (cp64 <= heal_end || cp64 > tail_match_end || cp64 >= new_n) continue;
        if ((cp % kSpliceAlignTokens) != 0) continue;
        if (min_tail_recompute_for_drafter > 0) {
            const bool exact_dmtp_ok = (exact_dmtp_ckpt_pos >= 0 && cp == exact_dmtp_ckpt_pos);
            const bool fresh_tail_ok = ((new_n - cp64) >= static_cast<int64_t>(min_tail_recompute_for_drafter));
            if (!exact_dmtp_ok && !fresh_tail_ok) continue;
        }
        if (cp64 > best_tail_ckpt) best_tail_ckpt = cp64;
    }
    if (best_tail_ckpt < 0) {
        plan.reject_reason = MidEditRejectReason::NoTailCheckpoint;
        return plan;
    }
    plan.ckpt_tail_pos = static_cast<int32_t>(best_tail_ckpt);

    // 7. Verify meaningful token savings & speedup margin (>= 2x fewer tokens than re-prefilling from best_edit_ckpt)
    const int64_t recompute_edit  = heal_end - best_edit_ckpt;
    const int64_t recompute_tail  = new_n - best_tail_ckpt;
    const int64_t total_recompute = recompute_edit + recompute_tail;
    const int64_t skipped         = best_tail_ckpt - heal_end;
    const int64_t full_from_edit  = new_n - best_edit_ckpt;

    plan.recompute_edit_tokens  = static_cast<int32_t>(recompute_edit);
    plan.recompute_tail_tokens  = static_cast<int32_t>(recompute_tail);
    plan.total_recompute_tokens = static_cast<int32_t>(total_recompute);
    plan.skipped_tokens         = static_cast<int32_t>(skipped);
    plan.tail_ckpt_is_exact_end = (exact_dmtp_ckpt_pos >= 0 && plan.ckpt_tail_pos == exact_dmtp_ckpt_pos);

    if (skipped < static_cast<int64_t>(cfg.min_tail_tokens)) {
        plan.reject_reason = MidEditRejectReason::TailTooShort;
        return plan;
    }
    if (total_recompute <= 0 || (total_recompute * 2) >= full_from_edit) {
        plan.reject_reason = MidEditRejectReason::InsufficientSpeedup;
        return plan;
    }

    plan.valid         = true;
    plan.reject_reason = MidEditRejectReason::None;
    return plan;
}

// Computes the effective checkpoint stride that keeps total checkpoint RAM within `cfg.max_ram_mb`
// for a prompt of length `prompt_len` when each checkpoint occupies `bytes_per_ckpt`.
// Safe even when called on an unsanitized `MidEditHealConfig`.
inline int32_t compute_effective_ckpt_stride(
    int32_t prompt_len,
    size_t bytes_per_ckpt,
    const MidEditHealConfig& raw_cfg) noexcept
{
    MidEditHealConfig cfg = raw_cfg;
    cfg.sanitize();
    int32_t stride = cfg.ckpt_stride;
    if (bytes_per_ckpt == 0 || prompt_len <= stride) return stride;
    const size_t budget_bytes = cfg.max_ram_mb * 1024ULL * 1024ULL;
    // Reserve 2 slots for exact prompt-end checkpoint & headroom
    const size_t total_slots = budget_bytes / bytes_per_ckpt;
    const size_t max_periodic = (total_slots > 2ULL) ? (total_slots - 2ULL) : 1ULL;
    while (static_cast<size_t>(prompt_len / stride) > max_periodic && stride < 65536) {
        stride *= 2;
    }
    return stride;
}

} // namespace mid_edit
} // namespace optc
