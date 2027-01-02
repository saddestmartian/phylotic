#pragma once
// Pure C++20 Model Runner Seam (`model_runner.hpp`) — ZERO CUDA headers!
// Defines the request/lifecycle boundary (`IModelRunner`), CLI configuration (`ServerConfig`),
// metadata/diagnostics structs, and RAII warmup guard (`RunnerWarmupGuard`).

#include "http_server.hpp"
#include "model_shape.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace optc {

#ifndef OPTC_IMAGE_INPUT_DEFINED
#define OPTC_IMAGE_INPUT_DEFINED
struct ImageInput {
    std::string media_type;   // e.g. "image/png", "image/jpeg", "image/webp", "image/bmp", "image/ppm"
    std::string data_base64;  // raw base64 payload (data URI prefix already stripped)
    std::string detail;       // optional OpenAI "auto" | "low" | "high"
    int32_t     msg_index  = -1;
    int32_t     part_index = -1;
};
#endif

// Forward declaration keeps `model_runner.hpp` free of vision & CUDA headers.
class IVisionEncoder;

using ResponseFormat = ResponseFormatSpec;

enum class RequestedKvMode : uint8_t {
    Auto   = 0,
    Bf16   = 1,
    Fp16   = 2,
    K8v8   = 3,
    Nvfp4  = 4,
    K6v4   = 5,
    K4v4   = 6,
    Defect = 7,
    K4v2   = 8,
};

inline const char* kv_mode_name(RequestedKvMode m) noexcept {
    switch (m) {
        case RequestedKvMode::Auto:   return "auto";
        case RequestedKvMode::Bf16:   return "bf16";
        case RequestedKvMode::Fp16:   return "fp16";
        case RequestedKvMode::K8v8:   return "k8v8";
        case RequestedKvMode::Nvfp4:  return "nvfp4";
        case RequestedKvMode::K6v4:   return "k6v4";
        case RequestedKvMode::K4v4:   return "k4v4";
        case RequestedKvMode::Defect: return "defect";
        case RequestedKvMode::K4v2:   return "k4v2";
    }
    return "unknown";
}

namespace detail {

inline bool kv_mode_iequals(std::string_view s, const char* lower_lit) noexcept {
    size_t i = 0;
    while (i < s.size() && lower_lit[i] != '\0') {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != lower_lit[i]) return false;
        ++i;
    }
    return (i == s.size()) && (lower_lit[i] == '\0');
}

inline const char* kv_arch_family_name(ArchFamily arch) noexcept {
    switch (arch) {
        case ArchFamily::QWEN4_EXP:            return "qwen4_exp";
        case ArchFamily::DENSE_HYBRID:         return "dense_hybrid";
        case ArchFamily::NEMOCHONK_LATENT_MOE: return "nemochonk_latent_moe";
        case ArchFamily::FLASH_NEXT_EXL3:      return "flash_next_exl3";
        case ArchFamily::INKLING2_LOOP:        return "inkling2_loop";
        case ArchFamily::AFMOE:                return "afmoe";
        case ArchFamily::MINIMAX_M2:           return "minimax_m2";
    }
    return "unknown";
}

} // namespace detail

inline bool parse_kv_mode(std::string_view s, RequestedKvMode& out) noexcept {
    if (detail::kv_mode_iequals(s, "auto")) {
        out = RequestedKvMode::Auto;
        return true;
    }
    if (detail::kv_mode_iequals(s, "bf16")) {
        out = RequestedKvMode::Bf16;
        return true;
    }
    if (detail::kv_mode_iequals(s, "fp16")) {
        out = RequestedKvMode::Fp16;
        return true;
    }
    if (detail::kv_mode_iequals(s, "k8v8")) {
        out = RequestedKvMode::K8v8;
        return true;
    }
    if (detail::kv_mode_iequals(s, "nvfp4") ||
        detail::kv_mode_iequals(s, "nvfp4-g16") ||
        detail::kv_mode_iequals(s, "nvfp4_g16")) {
        out = RequestedKvMode::Nvfp4;
        return true;
    }
    if (detail::kv_mode_iequals(s, "k6v4")) {
        out = RequestedKvMode::K6v4;
        return true;
    }
    if (detail::kv_mode_iequals(s, "k4v4")) {
        out = RequestedKvMode::K4v4;
        return true;
    }
    if (detail::kv_mode_iequals(s, "k4v2")) {
        out = RequestedKvMode::K4v2;
        return true;
    }
    if (detail::kv_mode_iequals(s, "defect") ||
        detail::kv_mode_iequals(s, "defect2") ||
        detail::kv_mode_iequals(s, "defect-544")) {
        out = RequestedKvMode::Defect;
        return true;
    }
    return false;
}

inline std::vector<RequestedKvMode> supported_kv_modes_for_arch(ArchFamily arch) {
    switch (arch) {
        case ArchFamily::QWEN4_EXP:
            return {
                RequestedKvMode::Bf16,
                RequestedKvMode::K8v8,
                RequestedKvMode::Nvfp4,
                RequestedKvMode::K6v4,
                RequestedKvMode::K4v4,
                RequestedKvMode::Defect,
            };
        case ArchFamily::DENSE_HYBRID:
            return {
                RequestedKvMode::Bf16,
                RequestedKvMode::K8v8,
                RequestedKvMode::Nvfp4,
                RequestedKvMode::K6v4,
                RequestedKvMode::K4v4,
            };
        case ArchFamily::NEMOCHONK_LATENT_MOE:
            return {
                RequestedKvMode::Fp16,
                RequestedKvMode::K8v8,
                RequestedKvMode::Nvfp4,
                RequestedKvMode::K6v4,
                RequestedKvMode::K4v4,
                RequestedKvMode::Defect,
            };
        case ArchFamily::FLASH_NEXT_EXL3:
            return {
                RequestedKvMode::Nvfp4,
                RequestedKvMode::K6v4,
                RequestedKvMode::K4v4,
                RequestedKvMode::Defect,
            };
        case ArchFamily::INKLING2_LOOP:
            return {
                RequestedKvMode::K8v8,
                RequestedKvMode::Bf16,
            };
        case ArchFamily::AFMOE:
            return {
                RequestedKvMode::K8v8,
                RequestedKvMode::Bf16,
                RequestedKvMode::K4v4,
                RequestedKvMode::K4v2,
                RequestedKvMode::Defect,
            };
        case ArchFamily::MINIMAX_M2:
            return {
                RequestedKvMode::K8v8,
                RequestedKvMode::Bf16,
                RequestedKvMode::K4v4,
                RequestedKvMode::K4v2,
                RequestedKvMode::Defect,
            };
    }
    return {};
}

inline std::vector<std::string> supported_kv_mode_names_for_arch(ArchFamily arch) {
    const std::vector<RequestedKvMode> modes = supported_kv_modes_for_arch(arch);
    std::vector<std::string> names;
    names.reserve(modes.size());
    for (RequestedKvMode m : modes) {
        names.emplace_back(kv_mode_name(m));
    }
    return names;
}

inline bool validate_kv_mode_for_arch(ArchFamily arch, RequestedKvMode req, std::string& err_out) {
    err_out.clear();
    const std::vector<RequestedKvMode> supported = supported_kv_modes_for_arch(arch);
    if (supported.empty()) {
        err_out = "Unsupported or unknown model architecture for KV mode validation.";
        return false;
    }
    if (req == RequestedKvMode::Auto) {
        return true;
    }
    for (RequestedKvMode m : supported) {
        if (m == req) {
            return true;
        }
    }
    std::string list;
    for (size_t i = 0; i < supported.size(); ++i) {
        if (i > 0) list += ", ";
        list += kv_mode_name(supported[i]);
    }
    err_out = std::string("Unsupported KV mode '") + kv_mode_name(req) +
              "' for architecture '" + detail::kv_arch_family_name(arch) +
              "'. Supported modes: " + list + ".";
    return false;
}

inline constexpr uint64_t kWave8BHcNvfp42TMask12L = 0x001fc0000003fULL;
inline constexpr int kServerTreeVerifyMaxNodes = 32;
inline constexpr int kServerMaxFastChainDepth = 16;

#define OPTC_SERVER_CONFIG_HAS_MOE_PRUNE 1

struct ServerConfig {
    std::string model_path;
    std::string drafter_path;
    std::string drafter_v3_path;
    std::string drafter_dmtp_path;
    std::string solospec_lora_path;
    std::string solospec_mode; // "1p_duallane" | "2p_tree32" | "auto" | "off"
    bool solospec_mode_explicit = false;
    int solospec_min_ctx = 2048;
    int solospec_attn_mode = 0; // 0=row0_only, 1=all_ver, 2=causal_pos
    bool solospec_litetree_opt = true;
    bool solospec_litetree_explicit = false;
    bool solospec_soft_carry = true;
    int solospec_shared_topk = 0;
    bool solospec_greedy_only = false;
    bool solospec_supertree = false;
    int solospec_supertree_depth = 3;
    float solospec_supertree_alpha = 0.65f;
    std::string ple_path;
    std::string ple_df11_path;
    std::string ple_hot_path;      // Optional contiguous Zipf-Hot PLE tier (`OPZHv001`, Qwen4 & Flash-Next)
    bool ple_hot_disabled = false; // Disable automatic `<ple_file>.hot` sidecar discovery
    bool ple_int4 = true;
    size_t ple_vram_cache_mb = 0;
    size_t ple_cache_mb = 0;       // Direct NVMe CLOCK / low-RAM host Zipf cache budget in MiB (0 = auto)
    bool ple_low_ram = false;      // Force <128 MB Zipf-pinned low-RAM PLE mode (Qwen4 & Flash-Next)
    bool ple_low_ram_explicit = false;
    std::string reasoning_effort;  // Optional Qwen4/Flash-Next reasoning effort ("xhigh" | "medium" | "low")
    bool sam_enabled = false;
    bool no_sam = false;
    bool sam_tail_only = false;
    int sam_k = 8;
    bool sam_k_explicit = false;
    int sam_max_k = 15;
    bool sam_max_k_explicit = false;
    int sam_min_match = 3;
    bool sam_min_match_explicit = false;
    int sam_max_ext = 4;
    int sam_prefix_min_match = 4;
    bool sam_prefix_min_match_explicit = false;
    int spec_tree_size = 16;
    bool spec_tree_size_explicit = false;
    int v3_max_depth = 10;
    int v3_beam_width = 4;
    int v3_max_nodes = 16;
    bool v3_max_nodes_explicit = false;
    int v3_min_k = 2;
    float v3_conf_thresh = 0.35f;
    bool v3_overlap_ingest = true;
    bool v3_gpu_tree = true;
    bool v3_greedy_only = false;
    bool v3_archb_chain_env = true;
    int v3_archb_depth = 6;
    bool v3_stoch_chain = true;
    float v3_archb_draft_temp = 0.0f;
    float v3_archb_conf_thresh = 0.0f;
    int prefill_skip_head_override = -1;
    int prefill_idx_group_override = 0;
    bool hc_nvfp4_2t_mask_override_set = false;
    uint64_t hc_nvfp4_2t_mask_override = 0;
    std::string tok_path = "tokenizer.json";
    bool tok_path_explicit = false;
    std::string host = "127.0.0.1";
    int port = 8099;
    int max_ctx_override = 0;
    int vram_mb_override = 0;
    int prefill_chunk_override = 0;
    RequestedKvMode requested_kv_mode = RequestedKvMode::Auto;
    bool k8v8_only_kv = false;
    bool k8v8_only_explicit_off = false;
    bool k4v4_only_kv = false;
    bool defect_kv = false;
    bool nvfp4_kv = false;
    bool cold_kv_enabled = false;
    bool cold_kv_prefetch = false; // Track D3b: DeepSelect v2 L-3/L-4 async prefetch + score_resident + adaptive price
    int cold_kv_hot_blocks = 0;
    int kv_retrieve_stride = 1;    // Track D3b: StrideKV batch-synchronized retrieval stride (1=exact, 2=skip odd steps)
    // Track D3a: DeepSelect v2 Tier-3 NVMe spill & RadixPrefixPool host RAM cap
    std::string cold_kv_spill_dir;
    double cold_kv_ram_gb = 0.0;
    double cold_kv_nvme_gb = 0.0;
    size_t prefix_ram_mb = 0;
    bool lsa_indexer_enabled = false;
    bool vocab_block_embed = false;
    std::string defect_kidx_codebook_path;
    std::string defect_kv_codebook_path;
    bool smoke_test = false;
    int k_draft_override = 0;
    float default_temperature = 0.70f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    float default_presence_penalty = 0.0f;
    float default_frequency_penalty = 0.0f;
    float default_repetition_penalty = 1.0f;
    std::string answer_room_mode = "auto"; // "auto" | "0" | "<N>"
    int thinking_loop_tokens = 384;        // 0 = off
    std::string loop_dir;
    int loop_depth = 1;
    bool loop_depth_explicit = false;
    std::string loop_gate = "off";       // "off" | "auto" | "dynamic"
    std::string loop_gate_mode = "hybrid"; // "hybrid" | "router" | "draft-conf"
    float loop_gate_tau = 0.55f;
    float loop_gate_tau3 = 0.52f;
    bool  loop_gate_tau3_explicit = false;
    float loop_gate_target = -1.0f;      // <= 0 disables online PI target rate
    float loop_gate_target3 = -1.0f;     // <= 0 auto-derives when loop_gate_target > 0
    bool  loop_self_draft = false;       // Zero-VRAM Pass-1 self-drafting (auto-off when drafter attached)
    int   loop_self_draft_k = 6;         // Pass-1 self-draft length K in [2..8]
    std::string loop_kv_collapse = "off"; // "off" | "pass0" | "pass_last" | "adapter" | "auto" (cross-pass KV collapse)
    std::string model_id_override;
    std::string kv_cache_dir;
    size_t kv_cache_max_gb = 32;

    // Continuous Batching & Admission Controls (Phylotic v3 D1)
    int         max_slots             = 0;     // 0 = auto per-model/VRAM; 1..64 explicit (--max-slots / --max-concurrency)
    bool        max_slots_explicit    = false;
    std::string kv_floor_mode         = "off"; // "off" | "full" | "<N>" tokens (--kv-floor)
    int         max_queue_depth       = 128;   // Max waiting queue before HTTP 429 (--max-queue)
    int         queue_timeout_s       = 300;   // Queue wait timeout -> HTTP 503 (--queue-timeout)
    int         demote_hysteresis_ms  = 50;    // Continuous solo+empty-queue window before BATCH -> SOLO
    bool        enable_tap_extract    = false; // Opt-in `--enable-tap-extract` for /v1/internal/{embed-rows,extract-taps}
    bool        check_request_only    = false; // Dry-run admission check & exit (--check-request)
    int         check_request_prompt  = 0;     // Prompt tokens for --check-request
    int         check_request_max_gen = 0;     // Max gen tokens for --check-request
    int         check_request_slots   = 1;     // Simulated concurrency for --check-request

    // Pluggable `.jane` sections (Track D4 Vision & Track E10 generic `--section <name>=<path>`)
    std::string                                  vision_section_path;
    std::unordered_map<std::string, std::string> sections;

    // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering (default OFF unless --thinkingless <path> is set)
    std::string thinkingless_path;
    float       thinkingless_scale = 1.0f;
    std::string thinkingless_effort_gate = "high"; // "high" | "xhigh" | "always"
    bool        thinkingless_scale_explicit = false;
    bool        thinkingless_effort_gate_explicit = false;

    // P0 Synergy #2 (B8-0D): Opt-In Mass-Preserving MoE Dynamic Top-P / Relative-Weight Pruning (default OFF)
    float   moe_topp                 = 1.0f; // (0, 1]; >= 1.0 disables Top-P pruning
    float   moe_min_rel_w            = 0.0f; // [0, 1); <= 0.0 disables relative-weight pruning
    int     moe_min_k                = 0;    // 0 -> auto max(1, K/2) when pruning active
    int     moe_prune_min_t          = 2;    // Minimum T to apply pruning (default 2: keep T=1 untouched)
    bool    moe_topp_explicit        = false;
    bool    moe_min_rel_w_explicit   = false;
    bool    moe_min_k_explicit       = false;
    bool    moe_prune_min_t_explicit = false;

    // Opt-in Approximate Mid-Context Edit Spliced Prefix Healing (hybrid GDN+QSA models; default OFF -> 0% tax)
    bool    mid_edit_heal_enabled          = false;
    bool    mid_edit_heal_enabled_explicit = false;
    int32_t mid_edit_heal_buf              = 0;    // Post-edit healing buffer H in [0..4096] (multiple of 16)
    bool    mid_edit_heal_buf_explicit     = false;
    int32_t mid_edit_heal_stride           = 4096; // Periodic recurrent checkpoint stride in [512..32768] (multiple of 512)
    bool    mid_edit_heal_stride_explicit  = false;
};

// Synchronizes `ServerConfig::requested_kv_mode` and all 5 backward-compat KV booleans cleanly.
inline void apply_requested_kv_mode(ServerConfig& cfg, RequestedKvMode mode) noexcept {
    cfg.requested_kv_mode      = mode;
    cfg.nvfp4_kv               = false;
    cfg.defect_kv              = false;
    cfg.k4v4_only_kv           = false;
    cfg.k8v8_only_kv           = false;
    cfg.k8v8_only_explicit_off = false;
    switch (mode) {
        case RequestedKvMode::Auto:
            break;
        case RequestedKvMode::Bf16:
        case RequestedKvMode::Fp16:
        case RequestedKvMode::K6v4:
        case RequestedKvMode::K4v2:
            cfg.k8v8_only_explicit_off = true;
            break;
        case RequestedKvMode::K8v8:
            cfg.k8v8_only_kv = true;
            break;
        case RequestedKvMode::Nvfp4:
            cfg.nvfp4_kv = true;
            cfg.k8v8_only_explicit_off = true;
            break;
        case RequestedKvMode::K4v4:
            cfg.k4v4_only_kv = true;
            cfg.k8v8_only_explicit_off = true;
            break;
        case RequestedKvMode::Defect:
            cfg.defect_kv = true;
            cfg.k8v8_only_explicit_off = true;
            break;
    }
}

// Resolves the effective requested KV mode from `requested_kv_mode` (preferred) or legacy bools.
inline RequestedKvMode effective_requested_kv_mode(const ServerConfig& cfg) noexcept {
    if (cfg.requested_kv_mode != RequestedKvMode::Auto) {
        return cfg.requested_kv_mode;
    }
    if (cfg.defect_kv)    return RequestedKvMode::Defect;
    if (cfg.nvfp4_kv)     return RequestedKvMode::Nvfp4;
    if (cfg.k4v4_only_kv) return RequestedKvMode::K4v4;
    if (cfg.k8v8_only_kv) return RequestedKvMode::K8v8;
    return RequestedKvMode::Auto;
}

struct RunnerInfo {
    std::string model_id;
    std::string arch_family;
    int max_context = 0;
    int vocab_size = 0;
    bool is_gpu_engine = false;
    std::string gpu_label;
    std::string kv_label;
    std::string drafter_label;
    std::vector<std::string> supported_kv_modes;
    bool supports_vision = false;
    std::string vision_arch; // e.g. "muse_vision", "pixtral", "qwen_vl", or ""
};

struct RunnerDiagnostics {
    bool k8v8_or_k4v4_only = false;
    size_t leaked_bf16_snapshot_bytes = 0;
};

struct LiveTelemetryHooks {
    void* ctx = nullptr;
    void (*note_prefill)(void* ctx, int prompt_n, int cache_n) = nullptr;
    void (*add_tokens)(void* ctx, int n_tokens) = nullptr;

    void emit_prefill(int prompt_n, int cache_n) const noexcept {
        if (note_prefill) note_prefill(ctx, prompt_n, cache_n);
    }

    void emit_tokens(int n_tokens) const noexcept {
        if (add_tokens) add_tokens(ctx, n_tokens);
    }
};

inline constexpr int     kMaxBatchSlots        = 64;
inline constexpr int     kKvPageTokens         = 512;
inline constexpr int32_t kCancelNone           = 0;
inline constexpr int32_t kCancelClientAbort    = 1;
inline constexpr int32_t kCancelPromoteToBatch = 2;

inline constexpr int kBatchGraphBuckets[]  = {1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64};
inline constexpr int kNumBatchGraphBuckets = 11;

inline int select_batch_graph_bucket(int n_rows) noexcept {
    for (int b : kBatchGraphBuckets) {
        if (n_rows <= b) return b;
    }
    return kMaxBatchSlots;
}

// Clamps online speculation width to avoid sm_120a Tensor Core collapse at c>=16.
inline int compute_batch_spec_cap(int active_slots, bool heavy_drafter) noexcept {
    if (active_slots <= 1) return 16;
    if (heavy_drafter && active_slots >= 16) return 1;
    if (active_slots >= 16) return (std::max)(1, (std::min)(4, 256 / active_slots));
    if (active_slots >= 8)  return 4;
    return 8;
}

// Per-model hardware auto default for `--max-slots auto` (32 GB / 24 GB tiers).
inline int default_auto_max_slots(const std::string& arch_family, double vram_gib) noexcept {
    const bool tier_32gb = (vram_gib <= 0.0 || vram_gib >= 28.0);
    const bool tier_24gb = (!tier_32gb && vram_gib >= 20.0);
    if (arch_family == "dense_hybrid")         return tier_32gb ? 64 : (tier_24gb ? 32 : 4);
    if (arch_family == "qwen4_exp")            return tier_32gb ? 32 : (tier_24gb ? 16 : 4);
    if (arch_family == "nemochonk_latent_moe") return tier_32gb ? 32 : (tier_24gb ? 8  : 1);
    if (arch_family == "flash_next_exl3")      return tier_32gb ? 12 : (tier_24gb ? 4  : 1);
    return 1;
}

struct BatchCapabilities {
    bool   supports_continuous_batching = false;
    bool   supports_solo_promotion      = false;
    int    max_slots_hardware           = 1;
    int    max_slots_configured         = 1;
    int    context_pool_tokens          = 0;
    int    kv_page_tokens               = kKvPageTokens;
    int    total_kv_pages               = 0;
    size_t kv_bytes_per_page            = 0;
    size_t fixed_state_bytes_per_slot   = 0;
    size_t vram_budget_bytes            = 0;
    size_t vram_weights_and_scratch     = 0;
    // Elastic shared dynamic VRAM budget (0 = legacy fixed `total_kv_pages`).
    // When > 0, `LazySlotStateSlab` (`max(0, active_slots - 1)` dynamic slabs; Slot[0] aliases solo)
    // and `VmmPagedBlockPool` dynamically share this budget so low concurrency gets maximum KV pages
    // while high concurrency smoothly scales up to `max_slots_configured` without OOM or HTTP 500!
    size_t dynamic_vram_budget_bytes    = 0;
    int    recommended_b_tok            = 512;
    int    max_prefill_b_tok            = 512;
    int    max_spec_slots               = 16;
    bool   uses_heavy_drafter           = false;
    int    max_context_per_slot           = 0;     // 0 = fall back to context_pool_tokens
    bool    supports_batch_speculation     = false; // True when drafter is loaded and runner supports batched speculation
    bool    separate_decode_prefill_budget = false;
    int32_t batch_spec_max_slots           = 8;     // Max concurrent decode slots for batch spec in ForceOn mode (default 8)
    int32_t batch_spec_max_k_low           = 7;     // Scheduler upper cap for draft count K at c in [1..4] (B = K+1 <= 8; scheduler ceiling T_verify <= 32, runners may enforce tighter caps e.g. T_verify <= 16 on Qwen4/Muse)
    int32_t batch_spec_max_k_high          = 3;     // Scheduler upper cap for draft count K at c in [5..8] (B = K+1 <= 4; scheduler ceiling T_verify <= 32, runners may enforce tighter caps e.g. T_verify <= 16 on Qwen4/Muse)
    int32_t batch_spec_max_k_c1            = 0;     // Optional c=1 draining-straggler draft count K override when > 0 and OPTC_BATCH_SPEC_K_LOW is unset (0 = use batch_spec_max_k_low)
    int32_t batch_spec_min_decode_ops      = 1;     // Minimum decode ops eligible for batch speculation (1 = keep c=1 draining stragglers speculative; 2 = require c>=2)
    bool    batch_spec_default_on          = true;  // Auto-mode default when OPTC_BATCH_SPEC is unset/"auto" (set false on runners that opt in only under ForceOn)
    int32_t batch_spec_auto_max_slots      = 8;     // Max concurrent decode slots in Auto mode (clamped by batch_spec_max_slots; e.g. 3 on Qwen4)
    bool    supports_batch_logprobs        = false; // True when runner computes per-slot GPU top-K logprobs in submit_batch_step()
    bool    supports_response_format       = false; // True when runner supports constrained JSON/schema decoding
};

// PR #39 Batched Speculation (`c = 1..8`, auto-disabled `c > 8`) unified environment controls.
// Defined here in `model_runner.hpp` so both `BatchScheduler` and all runners share the exact same parser.
enum class BatchSpecEnvMode : uint8_t {
    Auto     = 0,
    ForceOff = 1,
    ForceOn  = 2,
};

namespace detail {

inline bool batch_spec_ascii_iequals(const char* begin, const char* end, const char* lower_lit) noexcept {
    const char* p = begin;
    const char* q = lower_lit;
    while (p < end && *q != '\0') {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != *q) return false;
        ++p;
        ++q;
    }
    return (p == end) && (*q == '\0');
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
inline const char* batch_spec_getenv(const char* name) noexcept {
    return std::getenv(name);
}
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// Parses a non-negative base-10 integer from env var `name`; returns -1 when unset, empty, negative, or invalid.
inline int32_t batch_spec_parse_nonneg_env_int(const char* name) noexcept {
    const char* v = batch_spec_getenv(name);
    if (!v) return -1;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    if (*v == '\0' || *v == '-') return -1;
    if (*v == '+') ++v;
    if (*v < '0' || *v > '9') return -1;
    int64_t acc = 0;
    while (*v >= '0' && *v <= '9') {
        if (acc < static_cast<int64_t>(INT32_MAX)) {
            acc = acc * 10LL + static_cast<int64_t>(*v - '0');
            if (acc > static_cast<int64_t>(INT32_MAX)) acc = static_cast<int64_t>(INT32_MAX);
        }
        ++v;
    }
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    if (*v != '\0') return -1;
    return static_cast<int32_t>(acc);
}

} // namespace detail

inline bool optc_env_bool_flag(const char* name, bool default_val) noexcept {
    const char* v = detail::batch_spec_getenv(name);
    if (!v) return default_val;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    const char* end = v;
    while (*end != '\0') ++end;
    while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    if (v == end) return default_val;
    if (detail::batch_spec_ascii_iequals(v, end, "0") ||
        detail::batch_spec_ascii_iequals(v, end, "off") ||
        detail::batch_spec_ascii_iequals(v, end, "false") ||
        detail::batch_spec_ascii_iequals(v, end, "no")) {
        return false;
    }
    if (detail::batch_spec_ascii_iequals(v, end, "1") ||
        detail::batch_spec_ascii_iequals(v, end, "on") ||
        detail::batch_spec_ascii_iequals(v, end, "true") ||
        detail::batch_spec_ascii_iequals(v, end, "yes")) {
        return true;
    }
    return default_val;
}

inline BatchSpecEnvMode optc_batch_spec_env_mode() noexcept {
    const char* v = detail::batch_spec_getenv("OPTC_BATCH_SPEC");
    if (!v) return BatchSpecEnvMode::Auto;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    const char* end = v;
    while (*end != '\0') ++end;
    while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    if (v == end) return BatchSpecEnvMode::Auto;
    if (detail::batch_spec_ascii_iequals(v, end, "auto")) return BatchSpecEnvMode::Auto;
    if (detail::batch_spec_ascii_iequals(v, end, "0") ||
        detail::batch_spec_ascii_iequals(v, end, "off") ||
        detail::batch_spec_ascii_iequals(v, end, "false") ||
        detail::batch_spec_ascii_iequals(v, end, "no")) {
        return BatchSpecEnvMode::ForceOff;
    }
    if (detail::batch_spec_ascii_iequals(v, end, "1") ||
        detail::batch_spec_ascii_iequals(v, end, "on") ||
        detail::batch_spec_ascii_iequals(v, end, "true") ||
        detail::batch_spec_ascii_iequals(v, end, "yes")) {
        return BatchSpecEnvMode::ForceOn;
    }
    return BatchSpecEnvMode::Auto;
}

inline bool optc_batch_spec_enabled() noexcept {
    return optc_batch_spec_env_mode() != BatchSpecEnvMode::ForceOff;
}

inline bool optc_batch_spec_is_active_for_caps(const BatchCapabilities& caps) noexcept {
    if (!caps.supports_batch_speculation) return false;
    const BatchSpecEnvMode mode = optc_batch_spec_env_mode();
    if (mode == BatchSpecEnvMode::ForceOff) return false;
    if (mode == BatchSpecEnvMode::Auto && !caps.batch_spec_default_on) return false;
    return true;
}

inline int32_t optc_batch_spec_max_slots(int32_t cap_default = 8) noexcept {
    int32_t val = (cap_default > 0) ? cap_default : 8;
    const int32_t parsed = detail::batch_spec_parse_nonneg_env_int("OPTC_BATCH_SPEC_MAX_SLOTS");
    if (parsed > 0) val = parsed;
    return (std::max)(int32_t{2}, (std::min)(val, int32_t{32}));
}

inline int32_t optc_batch_spec_effective_max_slots(const BatchCapabilities& caps) noexcept {
    const BatchSpecEnvMode mode = optc_batch_spec_env_mode();
    const int32_t hw_cap = (caps.batch_spec_max_slots > 0) ? caps.batch_spec_max_slots : 8;
    const int32_t env_override = detail::batch_spec_parse_nonneg_env_int("OPTC_BATCH_SPEC_MAX_SLOTS");
    if (mode == BatchSpecEnvMode::Auto && caps.batch_spec_auto_max_slots == 1 && env_override <= 0) {
        return 1;
    }
    int32_t base = hw_cap;
    if (mode == BatchSpecEnvMode::Auto && caps.batch_spec_auto_max_slots > 0) {
        base = (std::min)(base, caps.batch_spec_auto_max_slots);
    }
    return (std::min)(optc_batch_spec_max_slots(base), hw_cap);
}

// Returns -1 when OPTC_BATCH_SPEC_K_LOW is unset/invalid, or >= 0 (clamped to [0..7]) when explicitly set.
// Setting OPTC_BATCH_SPEC_K_LOW=0 explicitly disables the c=2..4 bucket.
// Scheduler upper ceiling: 4 * (K + 1) <= 32 => K <= 7; runners may enforce tighter per-model caps
// (e.g. T_verify <= 16 on Qwen4/Muse).
inline int32_t optc_batch_spec_k_low_override() noexcept {
    const int32_t parsed = detail::batch_spec_parse_nonneg_env_int("OPTC_BATCH_SPEC_K_LOW");
    if (parsed < 0) return -1;
    return (std::min)(parsed, int32_t{7});
}

// Returns -1 when OPTC_BATCH_SPEC_K_HIGH is unset/invalid, or >= 0 (clamped to [0..3]) when explicitly set.
// Setting OPTC_BATCH_SPEC_K_HIGH=0 explicitly disables the c=5..8 bucket.
// Scheduler upper ceiling: 8 * (K + 1) <= 32 => K <= 3; runners may enforce tighter per-model caps
// (e.g. T_verify <= 16 on Qwen4/Muse).
inline int32_t optc_batch_spec_k_high_override() noexcept {
    const int32_t parsed = detail::batch_spec_parse_nonneg_env_int("OPTC_BATCH_SPEC_K_HIGH");
    if (parsed < 0) return -1;
    return (std::min)(parsed, int32_t{3});
}

inline int32_t optc_batch_spec_k_low(int32_t cap_default = 7) noexcept {
    const int32_t ov = optc_batch_spec_k_low_override();
    const int32_t val = (ov >= 0) ? ov : ((cap_default >= 0) ? cap_default : 7);
    return (std::max)(int32_t{0}, (std::min)(val, int32_t{7}));
}

inline int32_t optc_batch_spec_k_high(int32_t cap_default = 3) noexcept {
    const int32_t ov = optc_batch_spec_k_high_override();
    const int32_t val = (ov >= 0) ? ov : ((cap_default >= 0) ? cap_default : 3);
    return (std::max)(int32_t{0}, (std::min)(val, int32_t{3}));
}

// Adaptive step-level draft count K for batched speculation (0 = disabled).
// Pass `n_active_slots` (total live GPU slots including any backpressured/ring-full slots) so
// concurrency > effective max slots auto-disables speculation even when fewer decode ops are scheduled.
// Note: `n_decode_ops == 1` inside BATCH mode (e.g. draining tail straggler of a concurrent batch or
// post-promotion single active slot) stays speculative (`k_low`) instead of dropping to plain T=1 decode.
// Cold c=1 requests still enter `SchedulerMode::SOLO` directly and never call this function.
inline int32_t compute_adaptive_batch_spec_k(
    const BatchCapabilities& caps,
    int32_t n_decode_ops,
    int32_t prefill_tokens_in_step,
    int32_t n_active_slots = -1) noexcept
{
    if (!optc_batch_spec_is_active_for_caps(caps)) return 0;
    if (prefill_tokens_in_step != 0) return 0;
    const int32_t min_spec_slots     = (caps.batch_spec_min_decode_ops > 1) ? caps.batch_spec_min_decode_ops : 1;
    const int32_t eff_max_spec_slots = optc_batch_spec_effective_max_slots(caps);
    if (n_decode_ops < min_spec_slots || n_decode_ops > eff_max_spec_slots) return 0;
    if (n_active_slots >= 0 && n_active_slots > eff_max_spec_slots) return 0;
    if (n_decode_ops == 1 && caps.batch_spec_max_k_c1 > 0 && optc_batch_spec_k_low_override() < 0) {
        return (std::min)(caps.batch_spec_max_k_c1, int32_t{7});
    }
    if (n_decode_ops <= 4) {
        return optc_batch_spec_k_low(caps.batch_spec_max_k_low);
    }
    return optc_batch_spec_k_high(caps.batch_spec_max_k_high);
}

struct BatchSlotInit {
    int                      slot_id            = -1;
    uint64_t                 req_id             = 0;
    std::vector<int32_t>     prompt_tokens;
    int                      max_tokens         = 8192;
    float                    temperature        = 0.70f;
    float                    top_p              = 0.95f;
    int                      top_k              = 20;
    float                    min_p              = 0.0f;
    uint64_t                 seed               = 0;
    float                    presence_penalty   = 0.0f;
    float                    frequency_penalty  = 0.0f;
    float                    repetition_penalty     = 1.0f;
    bool                     enable_thinking        = true;
    std::string              reasoning_effort;
    bool                     has_thinkingless_scale = false;
    float                    thinkingless_scale     = 0.0f;
    std::vector<std::string> stop;
    bool                     has_temperature        = false;
    bool                     has_top_p              = false;
    bool                     has_top_k              = false;
    bool                     has_min_p              = false;
    bool                     has_seed               = false;
    bool                     has_presence_penalty   = false;
    bool                     has_frequency_penalty  = false;
    bool                     has_repetition_penalty = false;
    bool                     logprobs               = false;
    int                      top_logprobs           = 0;
    bool                     use_raw_prompt         = false;
    ResponseFormatSpec       response_format;
};

struct BatchStepSeqOp {
    int32_t slot_id         = -1; // [0..63] or -1 for dummy bucket padding
    int32_t start_pos       = 0;
    int32_t n_tokens        = 0;
    int32_t token_offset    = 0;  // Offset into BatchStepPlan::flat_token_ids
    bool    is_prefill      = false;
    bool    emit_logits     = false;
    int32_t max_emit_tokens = 1;     // Remaining token budget for this slot (clamps K_i <= max_emit_tokens - 1)
    bool    allow_spec      = false; // Per-slot scheduler permission (false if prefill/penalties/stopped/etc.)
    bool    logprobs        = false; // Request per-token GPU top-K logprobs for emitted tokens
    int32_t top_logprobs    = 0;     // Requested K in [0..kMaxTopLogprobs] when logprobs == true
};

// Compact fixed-size POD for GPU->Host top-K logprob handoff (176 B, 16-byte aligned; C++ & CUDA compatible).
#ifndef OPTC_GPU_TOKEN_LOGPROB_POD_DEFINED
#define OPTC_GPU_TOKEN_LOGPROB_POD_DEFINED
struct alignas(16) GpuTokenLogprobPod {
    int32_t chosen_id      = -1;
    float   chosen_logprob = -100.0f;
    int32_t top_k          = 0;
    int32_t _pad           = 0;
    int32_t top_ids[kMaxTopLogprobs]      = {};
    float   top_logprobs[kMaxTopLogprobs] = {};
};
#endif
static_assert(kMaxTopLogprobs == 20, "GpuTokenLogprobPod expects kMaxTopLogprobs == 20");
static_assert(sizeof(GpuTokenLogprobPod) == 176 && alignof(GpuTokenLogprobPod) == 16,
              "GpuTokenLogprobPod layout mismatch");

struct BatchStepPlan {
    uint64_t                    step_id         = 0;
    int32_t                     total_rows      = 0;
    int32_t                     padded_bucket   = 0; // From kBatchGraphBuckets (0 = ungraphed prefill)
    int32_t                     spec_policy_b   = 1; // Active B_cap(c)
    int32_t                     theta_ref_slots = 1; // Clamped to min(active_slots, 8)
    std::vector<BatchStepSeqOp> seq_ops;
    std::vector<int32_t>        flat_token_ids;
    int32_t                     n_decode_ops    = 0; // Count of decode ops in `seq_ops` (for fast runner guard)
    int32_t                     spec_draft_k    = 0; // Requested batch spec draft count K (0 = disabled; >0 = active batch spec)
};

struct BatchStepSlotOutput {
    int32_t     slot_id            = -1;
    int32_t     n_emitted          = 0;
    int32_t     emitted_tokens[16] = {};
    int32_t     new_pos            = 0;
    int32_t     cache_hit_n        = 0;
    bool        hit_eos            = false;
    bool        failed             = false;
    std::string error_msg;
    int32_t     pages_allocated    = 0; // Exact physical KV pages currently owned by `slot_id` after step (P0-6!)
    std::vector<GpuTokenLogprobPod> emitted_logprobs; // Empty when logprobs == false (0 allocs on hot path)
};

struct BatchStepResult {
    bool                             ok                       = false;
    double                           step_ms                  = 0.0;
    int32_t                          prefill_tokens_processed = 0;
    int32_t                          decode_tokens_emitted    = 0;
    int32_t                          kv_pages_used            = 0;
    int32_t                          kv_pages_total           = 0;
    int32_t                          kv_pages_committed       = 0;
    std::vector<BatchStepSlotOutput> slot_outputs;
    int32_t                          spec_rounds              = 0; // 1 if this step ran batched speculation, else 0
    int32_t                          spec_drafted             = 0; // Sum of drafted tokens K_i across speculated slots
    int32_t                          spec_accepted            = 0; // Sum of accepted draft tokens (n_emitted - 1) across speculated slots
};

struct SoloPromoteHandoff {
    int32_t              slot_id         = 0;
    int32_t              committed_pos   = 0;
    int32_t              prompt_tokens   = 0;
    int32_t              cache_n         = 0;
    int32_t              emitted_tokens  = 0;
    int32_t              next_anchor_tok = -1;
    std::vector<int32_t> live_tokens;
    double               solo_prefill_ms = 0.0;
    double               solo_decode_ms  = 0.0;
    std::string          utf8_carry;
    std::string          pending_stop_text;
};

class IModelRunner {
public:
    virtual ~IModelRunner() = default;

    virtual RunnerInfo info() const = 0;
    virtual GenerateStats generate(const GenerateRequest& req, TokenCallback cb) = 0;
    virtual std::string health_extra_json() const { return ""; }
    virtual std::string telemetry_extra_json() const = 0;
    virtual void set_live_telemetry_hooks(LiveTelemetryHooks hooks) { (void)hooks; }
    virtual void clear_caches_and_reset_sampling() = 0;
    virtual RunnerDiagnostics diagnostics() = 0;
    virtual bool verify_graph_determinism(int steps, int replays, std::string& err_out) = 0;
    virtual void start_background_warmup() = 0;
    virtual void stop_background_warmup() = 0;
    virtual size_t flush_prefix_cache_to_disk() { return 0; }
    virtual size_t warm_prefix_cache_from_disk() { return 0; }

    // --- Optional Multimodal Vision Encoder Hook (Track D4 / E10) ---
    // Default fails closed so text-only runners require zero modifications.
    virtual bool attach_vision_encoder(std::shared_ptr<IVisionEncoder> /*enc*/, std::string& err_out) {
        err_out = "Vision encoder not supported by this runner";
        return false;
    }

    // --- Optional Continuous Batching Seam (Phylotic v3 D1) ---
    // Default stubs keep all 4 GPU runners + TokenizerOnlyRunner compiling untouched in Phase 1.
    virtual bool supports_continuous_batching() const noexcept { return false; }
    virtual BatchCapabilities batch_capabilities() const {
        BatchCapabilities caps;
        const RunnerInfo ri = info();
        caps.supports_continuous_batching = false;
        caps.supports_solo_promotion      = false;
        caps.max_slots_hardware           = 1;
        caps.max_slots_configured         = 1;
        caps.context_pool_tokens          = ri.max_context;
        caps.total_kv_pages               = (ri.max_context + kKvPageTokens - 1) / kKvPageTokens;
        return caps;
    }
    virtual bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const
    {
        (void)req; (void)out_tokens;
        err_out = "tokenize_for_batch not implemented";
        return false;
    }
    virtual bool decode_token_piece(
        int32_t token_id,
        std::string& utf8_carry,
        std::string& out_piece) const
    {
        (void)token_id; (void)utf8_carry; (void)out_piece;
        return false;
    }
    virtual std::string decode_single_token_raw(int32_t token_id) const {
        std::string carry;
        std::string piece;
        decode_token_piece(token_id, carry, piece);
        if (!carry.empty()) piece += carry;
        return piece;
    }
    virtual bool is_eos_token_id(int32_t token_id) const noexcept {
        (void)token_id;
        return false;
    }
    virtual bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) {
        (void)init; out_cache_n = 0;
        err_out = "Continuous batching not supported by active runner";
        return false;
    }
    virtual void batch_release_slot(int32_t slot_id) { (void)slot_id; }
    virtual BatchStepResult submit_batch_step(const BatchStepPlan& plan) {
        (void)plan;
        return BatchStepResult{};
    }
    virtual void signal_solo_promote() noexcept {}
    virtual bool try_promote_solo(SoloPromoteHandoff& out_handoff) {
        (void)out_handoff;
        return false;
    }
    // Trims idle VMM tails while keeping `surviving_slot` live for `submit_batch_step()` and
    // tolerating immediate re-entry into BATCH if a new request arrives during demote.
    virtual bool try_demote_to_solo(int32_t surviving_slot) {
        (void)surviving_slot;
        return false;
    }
    // Live physical VMM bytes currently committed in dynamic per-slot state slabs (incl. pinned holes).
    // Used by BatchScheduler to size elastic KV ceilings against real committed slab memory.
    virtual size_t batch_committed_slab_bytes() const noexcept { return 0; }
    // Minimum physical VMM bytes currently pinned by active (non-evictable) KV pages.
    // Prevents new dynamic slab commits from colliding with pinned high-index KV pages.
    virtual size_t batch_pinned_kv_bytes() const noexcept { return 0; }

    // Opt-in Elastic Desktop VRAM Yielding (`--auto-vram-yield`):
    // Reclaims idle runner-owned solo VMM KV / scratch up to `target_reclaim_bytes` while
    // zero requests are active. Implementations must never block an active request (use
    // `try_lock` + active-slot checks), must synchronize GPU streams before unmapping,
    // invalidate any live/in-place VRAM prefix state referencing unmapped pages, reset
    // cached committed-page watermarks, and preserve host-RAM / pinned prefix caches.
    virtual size_t yield_idle_vram_for_pressure(size_t /*target_reclaim_bytes*/) { return 0; }

    // Opt-in Stage-1 `[5 x H]` hidden-state tap & target `embed_tokens` extraction
    // (exposed ONLY when `--enable-tap-extract` is set on the server CLI).
    struct TapExtractResult {
        int                   n_anchors   = 0;
        int                   n_taps      = 0;
        int                   hidden_size = 0;
        std::vector<uint16_t> anchor_taps_bf16;   // [n_anchors, n_taps, H]
        std::vector<uint16_t> anchor_hidden_bf16; // [n_anchors, H]
        std::string           error;
    };

    virtual bool extract_embed_rows_bf16(
        const std::vector<int32_t>& token_ids,
        int& hidden_size_out,
        std::vector<uint16_t>& out_bf16,
        std::string& err_out)
    {
        (void)token_ids; hidden_size_out = 0; out_bf16.clear();
        err_out = "embed_tokens extraction not implemented for active runner";
        return false;
    }

    virtual TapExtractResult extract_hidden_taps_bf16(
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& anchor_positions,
        const std::vector<int>& tap_layers_override = {},
        const std::string& tap_mode_override = "")
    {
        (void)token_ids; (void)anchor_positions; (void)tap_layers_override; (void)tap_mode_override;
        TapExtractResult r;
        r.error = "hidden-state tap extraction not implemented for active runner";
        return r;
    }
};

// Numerically stable FP32 top-K log-softmax extractor over a single [vocab_size] logits vector.
// Invoked ONLY when `req.logprobs == true` (ZERO overhead on the hot `req.logprobs == false` path!).
// Uses FP64 log-sum-exp for exactness across 248K+ vocabularies and deterministic tie-breaking by token_id.
template <typename DecodeTokenFn>
inline TokenLogprobStep compute_token_logprob_step_from_logits(
    const float* logits,
    int vocab_size,
    int32_t chosen_id,
    int top_k,
    DecodeTokenFn&& decode_token_fn)
{
    TokenLogprobStep step;
    step.token_id = chosen_id;
    step.token    = (chosen_id >= 0 && chosen_id < vocab_size) ? decode_token_fn(chosen_id) : std::string{};
    step.logprob  = -100.0f;
    if (!logits || vocab_size <= 0) return step;

    const int k = (std::max)(0, (std::min)(top_k, kMaxTopLogprobs));

    float   max_logit = -std::numeric_limits<float>::infinity();
    int32_t top_ids[kMaxTopLogprobs];
    float   top_vals[kMaxTopLogprobs];
    int     top_n = 0;
    float   min_top_val = -std::numeric_limits<float>::infinity();
    int     min_top_pos = 0;

    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (v > max_logit) max_logit = v;
        if (k > 0) {
            if (top_n < k) {
                top_ids[top_n]  = static_cast<int32_t>(i);
                top_vals[top_n] = v;
                ++top_n;
                if (top_n == k) {
                    min_top_val = top_vals[0];
                    min_top_pos = 0;
                    for (int j = 1; j < k; ++j) {
                        if (top_vals[j] < min_top_val) {
                            min_top_val = top_vals[j];
                            min_top_pos = j;
                        }
                    }
                }
            } else if (v > min_top_val) {
                top_ids[min_top_pos]  = static_cast<int32_t>(i);
                top_vals[min_top_pos] = v;
                min_top_val = top_vals[0];
                min_top_pos = 0;
                for (int j = 1; j < k; ++j) {
                    if (top_vals[j] < min_top_val) {
                        min_top_val = top_vals[j];
                        min_top_pos = j;
                    }
                }
            }
        }
    }

    if (!std::isfinite(max_logit)) return step;

    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const double d = static_cast<double>(v) - static_cast<double>(max_logit);
        if (d > -80.0) {
            sum_exp += std::exp(d);
        }
    }
    const double lse = static_cast<double>(max_logit) + std::log((sum_exp > 0.0) ? sum_exp : 1.0);

    if (chosen_id >= 0 && chosen_id < vocab_size && std::isfinite(logits[chosen_id])) {
        step.logprob = static_cast<float>(static_cast<double>(logits[chosen_id]) - lse);
    }

    if (top_n > 0) {
        int order[kMaxTopLogprobs];
        for (int j = 0; j < top_n; ++j) order[j] = j;
        std::sort(order, order + top_n, [&](int a, int b) {
            if (top_vals[a] != top_vals[b]) return top_vals[a] > top_vals[b];
            return top_ids[a] < top_ids[b];
        });
        step.top_logprobs.reserve(static_cast<size_t>(top_n));
        for (int j = 0; j < top_n; ++j) {
            const int idx = order[j];
            TopLogprobEntry e;
            e.token_id = top_ids[idx];
            e.token    = decode_token_fn(e.token_id);
            e.logprob  = static_cast<float>(static_cast<double>(top_vals[idx]) - lse);
            step.top_logprobs.push_back(std::move(e));
        }
    }
    return step;
}

// Convert a compact GPU-produced `GpuTokenLogprobPod` into an OpenAI `TokenLogprobStep`
// using the exact same single-token decoding contract as `compute_token_logprob_step_from_logits`.
template <typename DecodeTokenFn>
inline TokenLogprobStep gpu_logprob_pod_to_step(
    const GpuTokenLogprobPod& pod,
    int vocab_size,
    DecodeTokenFn&& decode_token_fn)
{
    TokenLogprobStep step;
    step.token_id = pod.chosen_id;
    step.token    = (pod.chosen_id >= 0 && (vocab_size <= 0 || pod.chosen_id < vocab_size))
                        ? decode_token_fn(pod.chosen_id)
                        : std::string{};
    step.logprob  = std::isfinite(pod.chosen_logprob) ? pod.chosen_logprob : -100.0f;

    const int k = (std::max)(0, (std::min)(static_cast<int>(pod.top_k), kMaxTopLogprobs));
    if (k > 0) {
        step.top_logprobs.reserve(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) {
            const int32_t tid = pod.top_ids[j];
            if (tid < 0 || (vocab_size > 0 && tid >= vocab_size)) continue;
            TopLogprobEntry e;
            e.token_id = tid;
            e.token    = decode_token_fn(tid);
            e.logprob  = std::isfinite(pod.top_logprobs[j]) ? pod.top_logprobs[j] : -100.0f;
            step.top_logprobs.push_back(std::move(e));
        }
    }
    return step;
}

// RAII guard ensuring any background warmup thread is always cleanly stopped on scope exit (P2-3).
struct RunnerWarmupGuard {
    IModelRunner* runner = nullptr;

    explicit RunnerWarmupGuard(IModelRunner* r, bool auto_start = true) : runner(r) {
        if (runner && auto_start) {
            runner->start_background_warmup();
        }
    }

    RunnerWarmupGuard(const RunnerWarmupGuard&) = delete;
    RunnerWarmupGuard& operator=(const RunnerWarmupGuard&) = delete;

    void stop() {
        if (runner) {
            runner->stop_background_warmup();
            runner = nullptr;
        }
    }

    ~RunnerWarmupGuard() {
        stop();
    }
};

} // namespace optc
