#pragma once
// ============================================================================
// Pure C++20 Runtime Loader, Quantized LM-Head Chain Drafter & Batched
// Entropy-Adaptive Tree-Hydra Runtime (`hydra_eagle_archc_v1`, Track B4 + Exp #2/#4)
// Shared across Mistral 5 Nano 95B (`nemochonk_runner.cpp`),
// Qwen 3.8 Flash-Next 125B (`flash_next_runner.cpp`), and
// Muse-Glimmer 30B (`dense_hybrid_runner.cpp`).
//
// Features:
//   - Auto-detects BF16, H64-INT6 (`.qlo/.qhi/.sc`), or NVFP4 (`.q4/.s1/.s2`)
//     `hydra.lm_head` on load (works with both contiguous bulk upload & arena).
//   - Pre-RMSNorms ONCE per depth (eliminates 1,024-1,536x redundant RMSNorms).
//   - `draft_chain_to_host(...)`: 100% API-compatible CUDA-Graphed linear chain.
//   - `draft_tree_to_host(...)`: Batched Tree-Hydra (`B=4/8` single LM-head read
//     per depth) + Training-Free Context-Copy Logit Bias (`OPTC_HYDRA_COPY_BIAS`)
//     + Entropy-Adaptive Tree Shape (`p0 >= 0.85` deep narrow spine depth 5..6,
//     `p0 < 0.55` wide bush Top-4 x Top-2 -> 8..16 nodes), outputting a compact
//     `HydraDraftTree` ready for `TreeVerifyPlan` OR top-1 linear fallback!
//
// Zero `kernels/*.cuh` includes — all CUDA launches route through
// `optc::hydra_launch::*` compiled in `src/runners/hydra_drafter_kernels.cu`.
// ============================================================================

#include "optc/arena.hpp"
#include "optc/container.hpp"
#include "optc/json_mini.hpp"
#include "optc/tree_verify_plan.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace optc {

namespace hydra_launch {

static constexpr int kMaxHydraHeads    = 8;
static constexpr int kMaxHydraTopK     = 4;
static constexpr int kHydraHeadBlkRows = 32;

cudaError_t step(
    const __nv_bfloat16* h_prev,
    const __nv_bfloat16* embed_table,
    const int32_t* d_prev_tok,
    const float* norm_w,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const __nv_bfloat16* W_down,
    const float* final_nw,
    const __nv_bfloat16* lm_head,
    const int32_t* draft_vocab_ids,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* h_next,
    float* d_blk_val,
    int32_t* d_blk_idx,
    int32_t* d_out_tok,
    int H, int R, int V_draft, int V_target,
    cudaStream_t stream,
    float eps
);

cudaError_t step_hidden_batched(
    const __nv_bfloat16* h_prev,
    const int32_t* d_prev_h_idx,
    const __nv_bfloat16* embed_table,
    const int32_t* d_prev_tok,
    const float* norm_w,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const __nv_bfloat16* W_down,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* h_next,
    int B, int H, int R, int V_target,
    bool embed_per_batch,
    cudaStream_t stream,
    float eps
);

cudaError_t lm_head_bf16_batched_topk(
    const __nv_bfloat16* h_all,
    const float* final_nw,
    const __nv_bfloat16* lm_head,
    const int32_t* draft_vocab_ids,
    const uint32_t* d_copy_mask,
    float copy_bias,
    __nv_bfloat16* d_h_norm_bf16,
    float* d_blk_top_val,
    int32_t* d_blk_top_idx,
    float* d_blk_lse_max,
    float* d_blk_lse_sum,
    int32_t* d_out_tok,
    float* d_out_logp,
    float* d_out_logit,
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream,
    float eps
);

cudaError_t lm_head_h64_batched_topk(
    const __nv_bfloat16* h_all,
    const float* final_nw,
    const uint32_t* W_qlo,
    const uint16_t* W_qhi,
    const __half* W_sc,
    const int32_t* draft_vocab_ids,
    const uint32_t* d_copy_mask,
    float copy_bias,
    __half* d_h_rot_fp16,
    float* d_blk_top_val,
    int32_t* d_blk_top_idx,
    float* d_blk_lse_max,
    float* d_blk_lse_sum,
    int32_t* d_out_tok,
    float* d_out_logp,
    float* d_out_logit,
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream,
    float eps
);

cudaError_t lm_head_nvfp4_batched_topk(
    const __nv_bfloat16* h_all,
    const float* final_nw,
    const uint64_t* W_q4,
    const uint8_t* W_s1,
    const float* W_s2,
    const int32_t* draft_vocab_ids,
    const uint32_t* d_copy_mask,
    float copy_bias,
    __half* d_h_norm_fp16,
    float* d_blk_top_val,
    int32_t* d_blk_top_idx,
    float* d_blk_lse_max,
    float* d_blk_lse_sum,
    int32_t* d_out_tok,
    float* d_out_logp,
    float* d_out_logit,
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream,
    float eps
);

cudaError_t select_row_bf16(
    const __nv_bfloat16* d_src,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
);

cudaError_t extract_hc4_mean_row_bf16(
    const __nv_bfloat16* d_x_hc4,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
);

cudaError_t extract_wide_res_row_bf16(
    const float* d_streams,
    const float* d_readout_logit,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
);

} // namespace hydra_launch

enum class HydraLmHeadFormat : uint8_t {
    BF16     = 0,
    H64_INT6 = 1,
    NVFP4    = 2,
};

inline const char* hydra_lm_head_format_name(HydraLmHeadFormat fmt) noexcept {
    switch (fmt) {
        case HydraLmHeadFormat::H64_INT6: return "h64_int6";
        case HydraLmHeadFormat::NVFP4:    return "nvfp4";
        default:                          return "bf16";
    }
}

enum class HydraTreeShape : uint8_t {
    DEEP_SPINE = 0, // p0 >= p0_high_thresh (0.85): deep narrow spine (depth 5..6)
    BALANCED   = 1, // p0_low_thresh <= p0 < p0_high_thresh: moderate tree
    WIDE_BUSH  = 2, // p0 < p0_low_thresh (0.55): wide bush (Top-4 depth 1 x Top-2 depth 2 -> 8..16 nodes)
};

struct HydraTreeConfig {
    int   max_nodes             = 16;    // Max output nodes incl. root (<= kTreeVerifyMaxNodes = 32)
    int   spine_depth           = 6;     // Target depth for DEEP_SPINE (clamped to n_heads; 5..6 typical)
    float p0_high_thresh        = 0.85f; // p0 >= this -> DEEP_SPINE
    float p0_low_thresh         = 0.55f; // p0 <  this -> WIDE_BUSH
    float copy_bias             = -1.0f; // < 0 -> use OPTC_HYDRA_COPY_BIAS env (default 0.0f); >= 0 overrides
    bool  expand_bush_depth3    = true;  // In WIDE_BUSH, if max_nodes > 13 and n_heads >= 3, add B=4 depth-3 leaves
    bool  preserve_greedy_spine = true;  // Preserve greedy spine in TreeVerifyPlan::build_from_pool
};

inline HydraTreeShape classify_hydra_tree_shape(float p0, const HydraTreeConfig& cfg) noexcept {
    if (p0 >= cfg.p0_high_thresh) return HydraTreeShape::DEEP_SPINE;
    if (p0 < cfg.p0_low_thresh)   return HydraTreeShape::WIDE_BUSH;
    return HydraTreeShape::BALANCED;
}

struct HydraDraftTree {
    int32_t size = 0; // Active nodes [0..size-1], node 0 is root anchor
    std::array<int32_t, kTreeVerifyMaxNodes> nodes{};
    std::array<int32_t, kTreeVerifyMaxNodes> parent{};
    std::array<int32_t, kTreeVerifyMaxNodes> depth{};
    std::array<float,   kTreeVerifyMaxNodes> cum_logp{};
    HydraTreeShape shape = HydraTreeShape::BALANCED;
    float p0 = 0.0f;
    int32_t lm_head_reads = 0;

    // Convert directly into runner `TreeVerifyPlan` (precomputing ancestor_mask & GDN/PLE conv taps).
    TreeVerifyPlan to_tree_verify_plan() const {
        if (size <= 0) {
            return TreeVerifyPlan{};
        }
        std::vector<int32_t> toks(static_cast<size_t>(size));
        std::vector<int32_t> pars(static_cast<size_t>(size));
        std::vector<float>   lps(static_cast<size_t>(size));
        for (int32_t i = 0; i < size; ++i) {
            toks[static_cast<size_t>(i)] = nodes[static_cast<size_t>(i)];
            pars[static_cast<size_t>(i)] = parent[static_cast<size_t>(i)];
            lps[static_cast<size_t>(i)]  = cum_logp[static_cast<size_t>(i)];
        }
        return TreeVerifyPlan::from_topology(toks, pars, lps);
    }

    // Top-1 linear chain fallback: walks highest-`cum_logp` child from root 0 into `out_cands[0..k-1]`.
    int extract_greedy_chain(int32_t* out_cands, int max_k) const noexcept {
        if (!out_cands || max_k <= 0 || size <= 1) return 0;
        int out_k = 0;
        int32_t cur = 0;
        while (out_k < max_k) {
            int32_t best_c = -1;
            float best_lp = -1e30f;
            for (int32_t i = cur + 1; i < size; ++i) {
                if (parent[static_cast<size_t>(i)] == cur) {
                    const float lp = cum_logp[static_cast<size_t>(i)];
                    if (best_c < 0 || lp > best_lp) {
                        best_c = i;
                        best_lp = lp;
                    }
                }
            }
            if (best_c < 0) break;
            out_cands[out_k++] = nodes[static_cast<size_t>(best_c)];
            cur = best_c;
        }
        return out_k;
    }
};

struct HydraEagleArchCConfig {
    int hidden_size = 0;
    int rank = 0;
    int n_heads = 0;
    int active_k = 0;
    int draft_vocab_size = 0;
    int target_vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float default_copy_bias = 0.0f;
    HydraLmHeadFormat lm_head_format = HydraLmHeadFormat::BF16;
    std::string target_family;
    std::string tap_mode;
};

struct HydraHeadWeights {
    const float*         norm_w = nullptr; // [H] FP32
    const __nv_bfloat16* w_gate = nullptr; // [R, H] BF16
    const __nv_bfloat16* w_up   = nullptr; // [R, H] BF16
    const __nv_bfloat16* w_down = nullptr; // [H, R] BF16
};

inline bool is_hydra_archc_metadata(const std::string& meta_json) {
    if (meta_json.empty()) return false;
    JsonVal root;
    if (parse_json_root_public(meta_json, root) && root.kind == JsonVal::JObj) {
        if (const auto* av = root.get("arch"); av && av->kind == JsonVal::JStr) {
            return av->str == "hydra_eagle_archc_v1";
        }
        return false;
    }
    return false;
}

class HydraEagleArchCRuntime {
public:
    using Embed1TokFn = std::function<void(const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st)>;

    HydraEagleArchCRuntime() = default;
    ~HydraEagleArchCRuntime() { release(); }

    HydraEagleArchCRuntime(const HydraEagleArchCRuntime&) = delete;
    HydraEagleArchCRuntime& operator=(const HydraEagleArchCRuntime&) = delete;

    void destroy_graph() noexcept {
        if (draft_graph_exec_) {
            (void)cudaGraphExecDestroy(draft_graph_exec_);
            draft_graph_exec_ = nullptr;
        }
        captured_embed_ptr_ = nullptr;
        captured_used_cb_   = false;
        captured_stream_    = nullptr;
        captured_copy_bias_ = -1.0f;
        captured_has_mask_  = false;
    }

    void release() {
        destroy_graph();
        if (ev_draft_done_) {
            (void)cudaEventDestroy(ev_draft_done_);
            ev_draft_done_ = nullptr;
        }
        if (h_pinned_raw_) {
            (void)cudaFreeHost(h_pinned_raw_);
            h_pinned_raw_ = nullptr;
            h_anchor_tok_ = nullptr;
            h_prev_h_idx_ = nullptr;
            h_prev_toks_  = nullptr;
            h_out_toks_   = nullptr;
            h_out_logps_  = nullptr;
            h_copy_mask_  = nullptr;
        }
        target_to_draft_.clear();
        scratch_arena_.reset();
        weight_arena_.reset();
        d_lm_head_bf16_ = nullptr;
        d_lm_head_qlo_  = nullptr;
        d_lm_head_qhi_  = nullptr;
        d_lm_head_sc_   = nullptr;
        d_lm_head_q4_   = nullptr;
        d_lm_head_s1_   = nullptr;
        d_lm_head_s2_   = nullptr;
        d_draft_vocab_ids_ = nullptr;
        d_final_norm_w_ = nullptr;
        copy_mask_words_ = 0;
        copy_mask_active_ = false;
        loaded_ = false;
        h0_valid_ = false;
        graph_capture_failed_ = false;
    }

    void load(
        const OptcReader& rd,
        int expected_H,
        int expected_V,
        const std::string& expected_tap_mode = "",
        uint8_t* contiguous_base = nullptr,
        uint64_t contiguous_fstart = 0ULL,
        size_t contiguous_payload_bytes = 0ULL,
        cudaStream_t st = nullptr
    ) {
        release();
        JsonVal root;
        if (!parse_json_root_public(rd.metadata_json(), root) || root.kind != JsonVal::JObj) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid metadata JSON");
        }
        const auto* arch_v = root.get("arch");
        if (!arch_v || arch_v->kind != JsonVal::JStr || arch_v->str != "hydra_eagle_archc_v1") {
            throw std::runtime_error("HydraEagleArchCRuntime: expected arch='hydra_eagle_archc_v1'");
        }
        auto jint = [&](const char* k, int def) -> int {
            if (const auto* v = root.get(k); v && v->kind == JsonVal::JNum) {
                if (!std::isfinite(v->num) || v->num < 0.0 || v->num > static_cast<double>(INT_MAX)) {
                    throw std::runtime_error(std::string("HydraEagleArchCRuntime: out-of-range integer for ") + k);
                }
                return static_cast<int>(v->num);
            }
            return def;
        };
        auto jdbl = [&](const char* k, double def) -> double {
            if (const auto* v = root.get(k); v && v->kind == JsonVal::JNum) return v->num;
            return def;
        };
        auto jstr = [&](const char* k, const std::string& def) -> std::string {
            if (const auto* v = root.get(k); v && v->kind == JsonVal::JStr) return v->str;
            return def;
        };

        cfg_.hidden_size       = jint("hidden_size", 0);
        cfg_.rank              = jint("rank", 0);
        cfg_.n_heads           = jint("n_heads", 0);
        cfg_.draft_vocab_size  = jint("draft_vocab_size", 0);
        cfg_.target_vocab_size = expected_V;
        cfg_.rms_norm_eps      = static_cast<float>(jdbl("rms_norm_eps", 1e-6));
        cfg_.target_family     = jstr("target_family", "");
        cfg_.tap_mode          = jstr("tap_mode", "");

        if (cfg_.hidden_size <= 0 || cfg_.hidden_size != expected_H || (cfg_.hidden_size & 7) != 0 || cfg_.hidden_size > 12288) {
            throw std::runtime_error(
                "HydraEagleArchCRuntime: hidden_size mismatch or invalid (" +
                std::to_string(cfg_.hidden_size) + " vs expected " + std::to_string(expected_H) + ")");
        }
        if (expected_V <= 0) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid expected_V " + std::to_string(expected_V));
        }
        if (cfg_.rank <= 0 || (cfg_.rank & 7) != 0 || cfg_.rank > 12288) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid rank " + std::to_string(cfg_.rank));
        }
        if (cfg_.n_heads <= 0 || cfg_.n_heads > hydra_launch::kMaxHydraHeads) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid n_heads " + std::to_string(cfg_.n_heads));
        }
        if (cfg_.draft_vocab_size <= 0) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid draft_vocab_size");
        }
        if (!(cfg_.rms_norm_eps > 0.0f) || !std::isfinite(cfg_.rms_norm_eps)) {
            cfg_.rms_norm_eps = 1e-6f;
        }
        if (!expected_tap_mode.empty() && !cfg_.tap_mode.empty()) {
            const bool tap_ok = (cfg_.tap_mode == expected_tap_mode) ||
                (expected_tap_mode == "block_readout" && cfg_.tap_mode == "readout");
            if (!tap_ok) {
                throw std::runtime_error(
                    "HydraEagleArchCRuntime: tap_mode mismatch ('" + cfg_.tap_mode +
                    "' vs expected '" + expected_tap_mode + "')");
            }
        }

        // Configurable active chain depth via OPTC_HYDRA_K (default min(n_heads, 4))
        int eff_k = (std::min)(cfg_.n_heads, 4);
        if (const char* env_k = std::getenv("OPTC_HYDRA_K"); env_k && *env_k) {
            char* endp = nullptr;
            const long parsed = std::strtol(env_k, &endp, 10);
            if (endp != env_k && *endp == '\0' && parsed >= 1) {
                eff_k = (std::min)(cfg_.n_heads, static_cast<int>(parsed));
            }
        }
        cfg_.active_k = eff_k;

        // Configurable training-free context-copy logit bias via OPTC_HYDRA_COPY_BIAS (default 0.0f)
        cfg_.default_copy_bias = 0.0f;
        if (const char* env_cb = std::getenv("OPTC_HYDRA_COPY_BIAS"); env_cb && *env_cb) {
            char* endp = nullptr;
            const float parsed = std::strtof(env_cb, &endp);
            if (endp != env_cb && std::isfinite(parsed) && parsed >= 0.0f && parsed <= 20.0f) {
                cfg_.default_copy_bias = parsed;
            }
        }

        use_graph_ = (std::getenv("OPTC_HYDRA_NO_GRAPH") == nullptr);

        // Auto-detect quantized (H64-INT6 / NVFP4) vs BF16 hydra.lm_head
        if (rd.has("hydra.lm_head.qlo") && rd.has("hydra.lm_head.qhi") && rd.has("hydra.lm_head.sc")) {
            if ((cfg_.hidden_size & 63) != 0) {
                throw std::runtime_error("HydraEagleArchCRuntime: H64-INT6 lm_head requires H % 64 == 0");
            }
            cfg_.lm_head_format = HydraLmHeadFormat::H64_INT6;
        } else if (rd.has("hydra.lm_head.q4") && rd.has("hydra.lm_head.s1") && rd.has("hydra.lm_head.s2")) {
            if ((cfg_.hidden_size & 15) != 0) {
                throw std::runtime_error("HydraEagleArchCRuntime: NVFP4 lm_head requires H % 16 == 0");
            }
            cfg_.lm_head_format = HydraLmHeadFormat::NVFP4;
        } else {
            cfg_.lm_head_format = HydraLmHeadFormat::BF16;
        }

        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t R = static_cast<size_t>(cfg_.rank);
        const size_t V = static_cast<size_t>(cfg_.draft_vocab_size);

        std::vector<std::string> req_names;
        req_names.reserve(static_cast<size_t>(cfg_.n_heads) * 4ULL + 5ULL);
        for (int k = 0; k < cfg_.n_heads; ++k) {
            const std::string p = "hydra.head." + std::to_string(k);
            req_names.push_back(p + ".norm.weight");
            req_names.push_back(p + ".w_gate.weight");
            req_names.push_back(p + ".w_up.weight");
            req_names.push_back(p + ".w_down.weight");
        }
        req_names.push_back("hydra.final_norm.weight");
        if (cfg_.lm_head_format == HydraLmHeadFormat::H64_INT6) {
            req_names.push_back("hydra.lm_head.qlo");
            req_names.push_back("hydra.lm_head.qhi");
            req_names.push_back("hydra.lm_head.sc");
        } else if (cfg_.lm_head_format == HydraLmHeadFormat::NVFP4) {
            req_names.push_back("hydra.lm_head.q4");
            req_names.push_back("hydra.lm_head.s1");
            req_names.push_back("hydra.lm_head.s2");
        } else {
            req_names.push_back("hydra.lm_head.weight");
        }

        const bool has_vocab_ids = rd.has("hydra.draft_vocab_ids");
        if (has_vocab_ids) {
            req_names.push_back("hydra.draft_vocab_ids");
        } else if (cfg_.draft_vocab_size > expected_V) {
            throw std::runtime_error(
                "HydraEagleArchCRuntime: identity draft_vocab_size exceeds target vocab_size");
        }

        size_t total_w_bytes = 4096ULL;
        size_t max_tensor_bytes = 0ULL;
        for (const auto& nm : req_names) {
            if (!rd.has(nm)) {
                throw std::runtime_error("HydraEagleArchCRuntime: missing tensor '" + nm + "'");
            }
            const auto& e = rd.entry(nm);
            total_w_bytes += ((static_cast<size_t>(e.nbytes) + 255ULL) & ~255ULL);
            if (static_cast<size_t>(e.nbytes) > max_tensor_bytes) max_tensor_bytes = static_cast<size_t>(e.nbytes);
        }

        // Validate every `hydra.draft_vocab_ids` entry against `[0, expected_V)` AND build inverse lookup map for copy bias!
        target_to_draft_.clear();
        if (has_vocab_ids) {
            const auto& ve = rd.entry("hydra.draft_vocab_ids");
            if (ve.format != static_cast<uint8_t>(QuantFormat::FP32)) {
                throw std::runtime_error("HydraEagleArchCRuntime: hydra.draft_vocab_ids must use FMT_FP32 tag");
            }
            if (static_cast<size_t>(ve.nbytes) != V * sizeof(int32_t)) {
                throw std::runtime_error("HydraEagleArchCRuntime: hydra.draft_vocab_ids byte size mismatch");
            }
            std::vector<int32_t> h_vids(V);
            rd.read_tensor_into("hydra.draft_vocab_ids", h_vids.data(), /*verify_checksum=*/false);
            target_to_draft_.reserve(V * 2ULL);
            for (size_t i = 0; i < V; ++i) {
                if (h_vids[i] < 0 || h_vids[i] >= expected_V) {
                    throw std::runtime_error(
                        "HydraEagleArchCRuntime: hydra.draft_vocab_ids[" + std::to_string(i) +
                        "]=" + std::to_string(h_vids[i]) + " out of target vocab [0, " +
                        std::to_string(expected_V) + ")");
                }
                target_to_draft_.emplace(h_vids[i], static_cast<int32_t>(i));
            }
        }

        std::vector<uint8_t> host_stage;
        if (!contiguous_base) {
            weight_arena_ = std::make_unique<StaticVramArena>(total_w_bytes);
            host_stage.resize(max_tensor_bytes);
        }

        auto bind_tensor = [&](const std::string& nm, size_t expected_bytes, QuantFormat expected_fmt) -> void* {
            const auto& e = rd.entry(nm);
            if (e.format != static_cast<uint8_t>(expected_fmt)) {
                throw std::runtime_error(
                    "HydraEagleArchCRuntime: tensor '" + nm + "' unexpected format " + std::to_string(e.format));
            }
            if (static_cast<size_t>(e.nbytes) != expected_bytes) {
                throw std::runtime_error(
                    "HydraEagleArchCRuntime: tensor '" + nm + "' nbytes=" +
                    std::to_string(e.nbytes) + " != expected " + std::to_string(expected_bytes));
            }
            if (contiguous_base) {
                if (e.data_offset < contiguous_fstart) {
                    throw std::runtime_error("HydraEagleArchCRuntime: tensor offset before contiguous_fstart: " + nm);
                }
                const uint64_t rel = e.data_offset - contiguous_fstart;
                if (contiguous_payload_bytes > 0ULL &&
                    (rel > contiguous_payload_bytes || expected_bytes > contiguous_payload_bytes - rel)) {
                    throw std::runtime_error("HydraEagleArchCRuntime: tensor exceeds contiguous_payload_bytes: " + nm);
                }
                return contiguous_base + rel;
            }
            uint8_t* dst = weight_arena_->alloc_typed<uint8_t>(static_cast<size_t>(e.nbytes));
            rd.read_tensor_into(nm, host_stage.data(), /*verify_checksum=*/false);
            const cudaError_t err = cudaMemcpy(dst, host_stage.data(), static_cast<size_t>(e.nbytes), cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("HydraEagleArchCRuntime: cudaMemcpy failed for ") + nm + ": " + cudaGetErrorString(err));
            }
            return dst;
        };

        for (int k = 0; k < cfg_.n_heads; ++k) {
            const std::string p = "hydra.head." + std::to_string(k);
            heads_[static_cast<size_t>(k)].norm_w =
                static_cast<const float*>(bind_tensor(p + ".norm.weight", H * sizeof(float), QuantFormat::FP32));
            heads_[static_cast<size_t>(k)].w_gate =
                static_cast<const __nv_bfloat16*>(bind_tensor(p + ".w_gate.weight", R * H * sizeof(__nv_bfloat16), QuantFormat::BF16));
            heads_[static_cast<size_t>(k)].w_up =
                static_cast<const __nv_bfloat16*>(bind_tensor(p + ".w_up.weight", R * H * sizeof(__nv_bfloat16), QuantFormat::BF16));
            heads_[static_cast<size_t>(k)].w_down =
                static_cast<const __nv_bfloat16*>(bind_tensor(p + ".w_down.weight", H * R * sizeof(__nv_bfloat16), QuantFormat::BF16));
        }
        d_final_norm_w_ = static_cast<const float*>(bind_tensor("hydra.final_norm.weight", H * sizeof(float), QuantFormat::FP32));

        if (cfg_.lm_head_format == HydraLmHeadFormat::H64_INT6) {
            d_lm_head_qlo_ = static_cast<const uint32_t*>(bind_tensor("hydra.lm_head.qlo", V * (H / 8ULL) * sizeof(uint32_t), QuantFormat::H64_INT6_G64));
            d_lm_head_qhi_ = static_cast<const uint16_t*>(bind_tensor("hydra.lm_head.qhi", V * (H / 8ULL) * sizeof(uint16_t), QuantFormat::H64_INT6_G64));
            d_lm_head_sc_  = static_cast<const __half*>(bind_tensor("hydra.lm_head.sc",  V * (H / 64ULL) * sizeof(__half),   QuantFormat::H64_INT6_G64));
        } else if (cfg_.lm_head_format == HydraLmHeadFormat::NVFP4) {
            d_lm_head_q4_ = static_cast<const uint64_t*>(bind_tensor("hydra.lm_head.q4", V * (H / 16ULL) * sizeof(uint64_t), QuantFormat::NVFP4_UE4M3_G16));
            d_lm_head_s1_ = static_cast<const uint8_t*>(bind_tensor("hydra.lm_head.s1",  V * (H / 16ULL) * sizeof(uint8_t),  QuantFormat::NVFP4_UE4M3_G16));
            d_lm_head_s2_ = static_cast<const float*>(bind_tensor("hydra.lm_head.s2",    sizeof(float),                      QuantFormat::FP32));
        } else {
            d_lm_head_bf16_ = static_cast<const __nv_bfloat16*>(bind_tensor("hydra.lm_head.weight", V * H * sizeof(__nv_bfloat16), QuantFormat::BF16));
        }

        if (has_vocab_ids) {
            d_draft_vocab_ids_ = static_cast<const int32_t*>(bind_tensor("hydra.draft_vocab_ids", V * sizeof(int32_t), QuantFormat::FP32));
        } else {
            d_draft_vocab_ids_ = nullptr;
        }

        // Allocate compact runtime scratch arena (<2 MiB, supports BOTH chain and batched B<=8 Top-4 tree!)
        const size_t B_max = static_cast<size_t>(hydra_launch::kMaxHydraHeads);
        const size_t K_max = static_cast<size_t>(hydra_launch::kMaxHydraTopK);
        const size_t n_blks = static_cast<size_t>((cfg_.draft_vocab_size + hydra_launch::kHydraHeadBlkRows - 1) / hydra_launch::kHydraHeadBlkRows);
        copy_mask_words_ = static_cast<size_t>((cfg_.draft_vocab_size + 31) / 32);

        const size_t scratch_bytes =
            (H + 4ULL * B_max * H + B_max * R) * sizeof(__nv_bfloat16) +
            B_max * n_blks * (4ULL * sizeof(float) + 4ULL * sizeof(int32_t) + 2ULL * sizeof(float)) +
            copy_mask_words_ * sizeof(uint32_t) +
            (2ULL * B_max + 2ULL * B_max * K_max + B_max * K_max + 8ULL) * sizeof(int32_t) +
            16384ULL;

        scratch_arena_   = std::make_unique<StaticVramArena>(scratch_bytes);
        d_h0_bf16_       = scratch_arena_->alloc_typed<__nv_bfloat16>(H);
        d_h_a_           = scratch_arena_->alloc_typed<__nv_bfloat16>(B_max * H);
        d_h_b_           = scratch_arena_->alloc_typed<__nv_bfloat16>(B_max * H);
        d_h_norm_raw_    = scratch_arena_->alloc_typed<uint16_t>(B_max * H);
        d_emb_rows_bf16_ = scratch_arena_->alloc_typed<__nv_bfloat16>(B_max * H);
        d_mid_           = scratch_arena_->alloc_typed<__nv_bfloat16>(B_max * R);
        d_blk_top_val_   = scratch_arena_->alloc_typed<float>(B_max * n_blks * 4ULL);
        d_blk_top_idx_   = scratch_arena_->alloc_typed<int32_t>(B_max * n_blks * 4ULL);
        d_blk_lse_max_   = scratch_arena_->alloc_typed<float>(B_max * n_blks);
        d_blk_lse_sum_   = scratch_arena_->alloc_typed<float>(B_max * n_blks);
        d_copy_mask_     = scratch_arena_->alloc_typed<uint32_t>(copy_mask_words_);
        d_prev_h_idx_    = scratch_arena_->alloc_typed<int32_t>(B_max);
        d_prev_toks_     = scratch_arena_->alloc_typed<int32_t>(B_max);
        d_zero_idx_      = scratch_arena_->alloc_typed<int32_t>(1);
        d_anchor_tok_    = scratch_arena_->alloc_typed<int32_t>(1);
        d_out_toks_      = scratch_arena_->alloc_typed<int32_t>(B_max * K_max);
        d_out_logps_     = scratch_arena_->alloc_typed<float>(B_max * K_max);
        d_out_logits_    = scratch_arena_->alloc_typed<float>(B_max * K_max);

        // Single pinned host allocation for all small H2D/D2H transfers (tokens, logps, copy bitmask)
        const size_t pinned_words =
            1ULL + B_max + B_max + (B_max * K_max) + (B_max * K_max) + copy_mask_words_;
        check_cuda(cudaHostAlloc(&h_pinned_raw_, pinned_words * sizeof(uint32_t), cudaHostAllocDefault), "cudaHostAlloc");
        std::memset(h_pinned_raw_, 0, pinned_words * sizeof(uint32_t));
        uint32_t* p = h_pinned_raw_;
        h_anchor_tok_ = reinterpret_cast<int32_t*>(p); p += 1ULL;
        h_prev_h_idx_ = reinterpret_cast<int32_t*>(p); p += B_max;
        h_prev_toks_  = reinterpret_cast<int32_t*>(p); p += B_max;
        h_out_toks_   = reinterpret_cast<int32_t*>(p); p += B_max * K_max;
        h_out_logps_  = reinterpret_cast<float*>(p);   p += B_max * K_max;
        h_copy_mask_  = p;

        check_cuda(cudaMemcpyAsync(d_zero_idx_, h_anchor_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, st), "init d_zero_idx");
        check_cuda(cudaMemsetAsync(d_h0_bf16_, 0, H * sizeof(__nv_bfloat16), st), "init d_h0_bf16");
        check_cuda(cudaMemsetAsync(d_copy_mask_, 0, copy_mask_words_ * sizeof(uint32_t), st), "init d_copy_mask");
        check_cuda(st ? cudaStreamSynchronize(st) : cudaDeviceSynchronize(), "init sync");

        check_cuda(cudaEventCreateWithFlags(&ev_draft_done_, cudaEventDisableTiming), "cudaEventCreateWithFlags");

        loaded_ = true;
        h0_valid_ = false;
        copy_mask_active_ = false;
        vram_bytes_ = total_w_bytes + scratch_bytes;

        std::printf(
            "[HYDRA-ARCHC] Loaded hydra_eagle_archc_v1 (family=%s H=%d R=%d K=%d/%d V=%d/%d lm_head=%s copy_bias=%.2f eps=%.1e vram=%.1f MiB)\n",
            cfg_.target_family.c_str(), cfg_.hidden_size, cfg_.rank,
            cfg_.active_k, cfg_.n_heads, cfg_.draft_vocab_size, cfg_.target_vocab_size,
            hydra_lm_head_format_name(cfg_.lm_head_format), cfg_.default_copy_bias,
            cfg_.rms_norm_eps, static_cast<double>(vram_bytes_) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    // Upload a recent-context target-vocab token set into the compact GPU bitmask (~4-6 KiB)
    // for Training-Free Context-Copy Logit Bias (`OPTC_HYDRA_COPY_BIAS`).
    void set_copy_context(const int32_t* target_toks, int n_toks, cudaStream_t st) {
        if (!loaded_ || !h_copy_mask_ || copy_mask_words_ == 0) return;
        std::memset(h_copy_mask_, 0, copy_mask_words_ * sizeof(uint32_t));
        bool any_set = false;
        if (target_toks != nullptr && n_toks > 0) {
            const bool has_map = (d_draft_vocab_ids_ != nullptr);
            for (int i = 0; i < n_toks; ++i) {
                const int32_t tid = target_toks[i];
                if (tid < 0 || tid >= cfg_.target_vocab_size) continue;
                int32_t draft_row = -1;
                if (has_map) {
                    const auto it = target_to_draft_.find(tid);
                    if (it != target_to_draft_.end()) draft_row = it->second;
                } else if (tid < cfg_.draft_vocab_size) {
                    draft_row = tid;
                }
                if (draft_row >= 0 && draft_row < cfg_.draft_vocab_size) {
                    h_copy_mask_[static_cast<size_t>(draft_row) >> 5] |= (1u << (draft_row & 31));
                    any_set = true;
                }
            }
        }
        copy_mask_active_ = any_set;
        if (any_set) {
            check_cuda(
                cudaMemcpyAsync(d_copy_mask_, h_copy_mask_, copy_mask_words_ * sizeof(uint32_t), cudaMemcpyHostToDevice, st),
                "H2D copy_mask");
        }
    }

    void clear_copy_context() noexcept {
        copy_mask_active_ = false;
    }

    // Run K sequential token-conditioned Hydra heads on GPU (captured into 1 CUDA Graph when possible!)
    // using pre-RMSNormed BF16 / H64-INT6 / NVFP4 LM-head, returning K target-vocab candidate token IDs.
    void draft_chain_to_host(
        int32_t anchor_tok,
        int32_t* out_cands,
        int& out_k,
        const __nv_bfloat16* d_embed_table,
        const Embed1TokFn& decode_embed_1tok,
        cudaStream_t st
    ) {
        out_k = 0;
        if (!loaded_ || !h0_valid_ || !out_cands) return;
        if (anchor_tok < 0 || anchor_tok >= cfg_.target_vocab_size) return;
        const bool used_cb = (d_embed_table == nullptr);
        if (used_cb && !decode_embed_1tok) {
            throw std::runtime_error("HydraEagleArchCRuntime: neither dense embed_table nor decode_embed_1tok provided");
        }

        const int K = cfg_.active_k;
        const float eff_cb = copy_mask_active_ ? cfg_.default_copy_bias : 0.0f;
        const bool has_mask = (eff_cb > 0.0f && copy_mask_active_);

        *h_anchor_tok_ = anchor_tok;
        check_cuda(
            cudaMemcpyAsync(d_anchor_tok_, h_anchor_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "H2D anchor_tok");

        // Invalidate cached CUDA Graph if caller changes embedding source, stream, or copy-bias mode
        if (draft_graph_exec_ &&
            (captured_embed_ptr_ != d_embed_table || captured_used_cb_ != used_cb ||
             captured_stream_ != st || captured_copy_bias_ != eff_cb || captured_has_mask_ != has_mask)) {
            destroy_graph();
            graph_capture_failed_ = false;
        }

        if (use_graph_ && !draft_graph_exec_ && !graph_capture_failed_) {
            const cudaError_t beg_err = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
            if (beg_err == cudaSuccess) {
                bool capture_active = true;
                cudaGraph_t graph = nullptr;
                try {
                    enqueue_chain_kernels(d_embed_table, decode_embed_1tok, eff_cb, has_mask, st);
                    const cudaError_t end_err = cudaStreamEndCapture(st, &graph);
                    capture_active = false;
                    if (end_err == cudaSuccess && graph != nullptr) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                        const cudaError_t inst_err = cudaGraphInstantiate(&draft_graph_exec_, graph, 0);
#else
                        const cudaError_t inst_err = cudaGraphInstantiate(&draft_graph_exec_, graph, nullptr, nullptr, 0);
#endif
                        (void)cudaGraphDestroy(graph);
                        if (inst_err == cudaSuccess) {
                            captured_embed_ptr_ = d_embed_table;
                            captured_used_cb_   = used_cb;
                            captured_stream_    = st;
                            captured_copy_bias_ = eff_cb;
                            captured_has_mask_  = has_mask;
                        } else {
                            draft_graph_exec_ = nullptr;
                            graph_capture_failed_ = true;
                        }
                    } else {
                        if (graph) (void)cudaGraphDestroy(graph);
                        graph_capture_failed_ = true;
                    }
                } catch (...) {
                    if (capture_active) {
                        cudaGraph_t discard_g = nullptr;
                        (void)cudaStreamEndCapture(st, &discard_g);
                        if (discard_g) (void)cudaGraphDestroy(discard_g);
                    }
                    throw;
                }
            } else {
                graph_capture_failed_ = true;
            }
        }

        if (draft_graph_exec_) {
            check_cuda(cudaGraphLaunch(draft_graph_exec_, st), "cudaGraphLaunch");
        } else {
            enqueue_chain_kernels(d_embed_table, decode_embed_1tok, eff_cb, has_mask, st);
        }

        check_cuda(
            cudaMemcpyAsync(h_out_toks_, d_out_toks_, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
            "D2H out_toks");
        check_cuda(cudaEventRecord(ev_draft_done_, st), "cudaEventRecord");
        wddm_safe_wait(ev_draft_done_);

        int valid_k = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t tid = h_out_toks_[k];
            if (tid < 0 || tid >= cfg_.target_vocab_size) break;
            out_cands[valid_k++] = tid;
        }
        out_k = valid_k;
    }

    // ========================================================================
    // Experiment #2 & #4: Batched Tree-Hydra + Context-Copy Bias + Entropy-Adaptive Shape
    //   Step 0: run `head 0` -> extract Top-4 `(tok, logp)` (1 LM-head read).
    //   Adaptive branching based on `p0 = exp(logp[0])`:
    //     - `p0 >= 0.85` (`DEEP_SPINE`): deep narrow spine (depth 5..6).
    //     - `p0 <  0.55` (`WIDE_BUSH`):  Top-4 depth 1 x Top-2 depth 2 via ONE
    //       batched `B=4` LM-head read (+ optional batched B=4 depth-3 leaves -> 8..16 nodes).
    //     - `0.55 <= p0 < 0.85` (`BALANCED`): Top-2/3 depth 1 -> batched depth 2..3 + spine depth 4.
    //   Outputs compact `HydraDraftTree` ready for `TreeVerifyPlan` OR top-1 linear fallback!
    // ========================================================================
    HydraDraftTree draft_tree_to_host(
        int32_t anchor_tok,
        const __nv_bfloat16* d_embed_table,
        const Embed1TokFn& decode_embed_1tok,
        cudaStream_t st,
        const HydraTreeConfig& tree_cfg = HydraTreeConfig{},
        const int32_t* recent_ctx_toks = nullptr,
        int n_recent_ctx = 0
    ) {
        HydraDraftTree out{};
        if (!loaded_ || !h0_valid_) return out;
        if (anchor_tok < 0 || anchor_tok >= cfg_.target_vocab_size) return out;
        if (d_embed_table == nullptr && !decode_embed_1tok) {
            throw std::runtime_error("HydraEagleArchCRuntime::draft_tree_to_host: missing embedding source");
        }

        const int max_nodes = (std::max)(2, (std::min)(tree_cfg.max_nodes, kTreeVerifyMaxNodes));
        const float req_bias = (tree_cfg.copy_bias >= 0.0f) ? tree_cfg.copy_bias : cfg_.default_copy_bias;
        if (recent_ctx_toks != nullptr && n_recent_ctx > 0 && req_bias > 0.0f) {
            set_copy_context(recent_ctx_toks, n_recent_ctx, st);
        } else if (recent_ctx_toks == nullptr || n_recent_ctx <= 0) {
            clear_copy_context();
        }
        const float eff_cb = (req_bias > 0.0f && copy_mask_active_) ? req_bias : 0.0f;
        const uint32_t* mask_ptr = (eff_cb > 0.0f) ? d_copy_mask_ : nullptr;

        auto run_head_batched = [&](
            int head_k,
            const __nv_bfloat16* h_in,
            const int32_t* h_prev_h_idx_host, // nullable (all 0 if null)
            const int32_t* h_prev_toks_host,
            int B,
            int top_k,
            __nv_bfloat16* h_out,
            int32_t* out_toks_host,
            float* out_logps_host
        ) {
            const auto& hw = heads_[static_cast<size_t>(head_k)];
            const int H = cfg_.hidden_size;
            const int R = cfg_.rank;
            const int V = cfg_.draft_vocab_size;
            const float eps = cfg_.rms_norm_eps;

            for (int b = 0; b < B; ++b) {
                h_prev_toks_[b] = h_prev_toks_host[b];
                if (h_prev_h_idx_host) h_prev_h_idx_[b] = h_prev_h_idx_host[b];
            }
            check_cuda(
                cudaMemcpyAsync(d_prev_toks_, h_prev_toks_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
                "tree H2D prev_toks");
            const int32_t* d_hidx = nullptr;
            if (h_prev_h_idx_host) {
                check_cuda(
                    cudaMemcpyAsync(d_prev_h_idx_, h_prev_h_idx_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
                    "tree H2D prev_h_idx");
                d_hidx = d_prev_h_idx_;
            }

            const __nv_bfloat16* emb_ptr = d_embed_table;
            bool embed_per_batch = false;
            int step_v_tgt = cfg_.target_vocab_size;
            if (!emb_ptr) {
                for (int b = 0; b < B; ++b) {
                    decode_embed_1tok(d_prev_toks_ + b, d_emb_rows_bf16_ + static_cast<size_t>(b) * H, st);
                }
                emb_ptr = d_emb_rows_bf16_;
                embed_per_batch = true;
                step_v_tgt = B;
            }

            check_cuda(
                hydra_launch::step_hidden_batched(
                    h_in, d_hidx, emb_ptr, d_prev_toks_,
                    hw.norm_w, hw.w_gate, hw.w_up, hw.w_down,
                    d_mid_, h_out, B, H, R, step_v_tgt, embed_per_batch, st, eps),
                "tree step_hidden_batched");

            dispatch_lm_head_topk(h_out, mask_ptr, eff_cb, d_out_toks_, d_out_logps_, nullptr, B, top_k, st);
            out.lm_head_reads += 1;

            const size_t n_out = static_cast<size_t>(B) * static_cast<size_t>(top_k);
            check_cuda(cudaMemcpyAsync(h_out_toks_, d_out_toks_, n_out * sizeof(int32_t), cudaMemcpyDeviceToHost, st), "tree D2H toks");
            check_cuda(cudaMemcpyAsync(h_out_logps_, d_out_logps_, n_out * sizeof(float), cudaMemcpyDeviceToHost, st), "tree D2H logps");
            check_cuda(cudaEventRecord(ev_draft_done_, st), "tree cudaEventRecord");
            wddm_safe_wait(ev_draft_done_);

            std::memcpy(out_toks_host, h_out_toks_, n_out * sizeof(int32_t));
            std::memcpy(out_logps_host, h_out_logps_, n_out * sizeof(float));
        };

        // ---- Step 0: Head 0 -> Top-4 (tok, logp) ----
        int32_t step0_in[1] = {anchor_tok};
        int32_t top4_tok[4] = {0, 0, 0, 0};
        float   top4_lp[4]  = {-1e9f, -1e9f, -1e9f, -1e9f};
        run_head_batched(/*head_k=*/0, d_h0_bf16_, nullptr, step0_in, /*B=*/1, /*top_k=*/4, d_h_a_, top4_tok, top4_lp);

        // Deduplicate valid depth-1 candidates
        std::vector<std::pair<int32_t, float>> d1_cands;
        d1_cands.reserve(4);
        for (int j = 0; j < 4; ++j) {
            const int32_t tid = top4_tok[j];
            if (tid < 0 || tid >= cfg_.target_vocab_size) continue;
            bool dup = false;
            for (const auto& kv : d1_cands) {
                if (kv.first == tid) { dup = true; break; }
            }
            if (!dup) d1_cands.emplace_back(tid, std::min(0.0f, top4_lp[j]));
        }

        std::vector<DraftTreeCandidate> pool;
        pool.reserve(32);
        pool.push_back(DraftTreeCandidate{anchor_tok, -1, 0, 0.0f, true});
        if (d1_cands.empty()) {
            return finalize_tree_from_pool(pool, max_nodes, tree_cfg.preserve_greedy_spine, HydraTreeShape::DEEP_SPINE, 0.0f, out.lm_head_reads);
        }

        const float p0 = std::max(0.0f, std::min(1.0f, std::exp(d1_cands[0].second)));
        const HydraTreeShape shape = classify_hydra_tree_shape(p0, tree_cfg);

        if (shape == HydraTreeShape::DEEP_SPINE) {
            // Deep narrow spine (depth 5..6)
            const int target_depth = (std::min)(cfg_.n_heads, (std::min)((std::max)(1, tree_cfg.spine_depth), max_nodes - 1));
            int32_t parent_pool_idx = 0;
            int32_t cur_tok = d1_cands[0].first;
            float   cur_cum_lp = d1_cands[0].second;
            pool.push_back(DraftTreeCandidate{cur_tok, parent_pool_idx, 1, cur_cum_lp, true});
            parent_pool_idx = static_cast<int32_t>(pool.size()) - 1;

            // Optional 1 backup depth-1 sibling if high enough mass and room remains
            if (d1_cands.size() >= 2 && max_nodes >= target_depth + 2 && std::exp(d1_cands[1].second) >= 0.05f) {
                pool.push_back(DraftTreeCandidate{d1_cands[1].first, 0, 1, d1_cands[1].second, false});
            }

            for (int k = 1; k < target_depth; ++k) {
                const __nv_bfloat16* h_in = (k & 1) ? d_h_a_ : d_h_b_;
                __nv_bfloat16*       h_out = (k & 1) ? d_h_b_ : d_h_a_;
                int32_t in_t[1] = {cur_tok};
                int32_t next_t[1] = {0};
                float   next_lp[1] = {-1e9f};
                run_head_batched(k, h_in, nullptr, in_t, /*B=*/1, /*top_k=*/1, h_out, next_t, next_lp);
                if (next_t[0] < 0 || next_t[0] >= cfg_.target_vocab_size) break;
                cur_tok = next_t[0];
                cur_cum_lp += std::min(0.0f, next_lp[0]);
                pool.push_back(DraftTreeCandidate{cur_tok, parent_pool_idx, k + 1, cur_cum_lp, true});
                parent_pool_idx = static_cast<int32_t>(pool.size()) - 1;
            }
        } else if (shape == HydraTreeShape::WIDE_BUSH) {
            // Wide bush: Top-4 at depth 1 x Top-2 at depth 2 via ONE batched B=4 LM-head read -> 8..16 nodes!
            const int B1 = static_cast<int>((std::min)(d1_cands.size(), static_cast<size_t>(4)));
            std::array<int32_t, 4> d1_pool_idx{};
            std::array<int32_t, 4> d1_toks{};
            std::array<float, 4>   d1_lps{};
            for (int b = 0; b < B1; ++b) {
                d1_toks[static_cast<size_t>(b)] = d1_cands[static_cast<size_t>(b)].first;
                d1_lps[static_cast<size_t>(b)]  = d1_cands[static_cast<size_t>(b)].second;
                pool.push_back(DraftTreeCandidate{d1_toks[static_cast<size_t>(b)], 0, 1, d1_lps[static_cast<size_t>(b)], (b == 0)});
                d1_pool_idx[static_cast<size_t>(b)] = static_cast<int32_t>(pool.size()) - 1;
            }

            struct Depth2Node {
                int32_t pool_idx;
                int32_t branch_b; // index in d_h_b_[0..B1-1]
                int32_t tok;
                float   cum_lp;
                bool    is_spine;
            };
            std::vector<Depth2Node> d2_nodes;
            if (cfg_.n_heads >= 2 && B1 > 0) {
                std::array<int32_t, 4 * 2> d2_toks{};
                std::array<float,   4 * 2> d2_lps{};
                // All B1 branches share h_1 = d_h_a_[0] (h_prev_h_idx = nullptr -> 0) -> produce d_h_b_[0..B1-1]
                run_head_batched(/*head_k=*/1, d_h_a_, nullptr, d1_toks.data(), B1, /*top_k=*/2, d_h_b_, d2_toks.data(), d2_lps.data());
                for (int b = 0; b < B1; ++b) {
                    int32_t prev_child_tok = -1;
                    for (int j = 0; j < 2; ++j) {
                        const int32_t tid = d2_toks[static_cast<size_t>(b * 2 + j)];
                        if (tid < 0 || tid >= cfg_.target_vocab_size || tid == prev_child_tok) continue;
                        prev_child_tok = tid;
                        const float clp = d1_lps[static_cast<size_t>(b)] + std::min(0.0f, d2_lps[static_cast<size_t>(b * 2 + j)]);
                        const bool is_sp = (b == 0 && j == 0);
                        pool.push_back(DraftTreeCandidate{tid, d1_pool_idx[static_cast<size_t>(b)], 2, clp, is_sp});
                        d2_nodes.push_back(Depth2Node{static_cast<int32_t>(pool.size()) - 1, b, tid, clp, is_sp});
                    }
                }
            }

            // Optional batched B=4 depth-3 leaves (1 additional batched LM-head read -> up to 16 nodes!)
            if (tree_cfg.expand_bush_depth3 && cfg_.n_heads >= 3 && max_nodes > static_cast<int>(pool.size()) && !d2_nodes.empty()) {
                std::sort(d2_nodes.begin(), d2_nodes.end(), [](const Depth2Node& a, const Depth2Node& b) {
                    if (a.is_spine != b.is_spine) return a.is_spine > b.is_spine;
                    return a.cum_lp > b.cum_lp;
                });
                const int B2 = static_cast<int>((std::min)(d2_nodes.size(), static_cast<size_t>(4)));
                std::array<int32_t, 4> hidx{};
                std::array<int32_t, 4> toks{};
                for (int b = 0; b < B2; ++b) {
                    hidx[static_cast<size_t>(b)] = d2_nodes[static_cast<size_t>(b)].branch_b;
                    toks[static_cast<size_t>(b)] = d2_nodes[static_cast<size_t>(b)].tok;
                }
                std::array<int32_t, 4> d3_toks{};
                std::array<float,   4> d3_lps{};
                run_head_batched(/*head_k=*/2, d_h_b_, hidx.data(), toks.data(), B2, /*top_k=*/1, d_h_a_, d3_toks.data(), d3_lps.data());
                for (int b = 0; b < B2; ++b) {
                    const int32_t tid = d3_toks[static_cast<size_t>(b)];
                    if (tid < 0 || tid >= cfg_.target_vocab_size) continue;
                    const float clp = d2_nodes[static_cast<size_t>(b)].cum_lp + std::min(0.0f, d3_lps[static_cast<size_t>(b)]);
                    pool.push_back(DraftTreeCandidate{tid, d2_nodes[static_cast<size_t>(b)].pool_idx, 3, clp, d2_nodes[static_cast<size_t>(b)].is_spine});
                }
            }
        } else {
            // BALANCED (0.55 <= p0 < 0.85): Top-2/3 at depth 1 -> batched depth 2 & depth 3 + optional depth 4 spine
            int B1 = static_cast<int>((std::min)(d1_cands.size(), static_cast<size_t>(2)));
            if (d1_cands.size() >= 3 && std::exp(d1_cands[2].second) >= 0.08f) B1 = 3;
            std::array<int32_t, 4> d1_pool_idx{};
            std::array<int32_t, 4> d1_toks{};
            std::array<float, 4>   d1_lps{};
            for (int b = 0; b < B1; ++b) {
                d1_toks[static_cast<size_t>(b)] = d1_cands[static_cast<size_t>(b)].first;
                d1_lps[static_cast<size_t>(b)]  = d1_cands[static_cast<size_t>(b)].second;
                pool.push_back(DraftTreeCandidate{d1_toks[static_cast<size_t>(b)], 0, 1, d1_lps[static_cast<size_t>(b)], (b == 0)});
                d1_pool_idx[static_cast<size_t>(b)] = static_cast<int32_t>(pool.size()) - 1;
            }

            struct Depth2Node {
                int32_t pool_idx;
                int32_t branch_b;
                int32_t tok;
                float   cum_lp;
                bool    is_spine;
            };
            std::vector<Depth2Node> d2_nodes;
            if (cfg_.n_heads >= 2 && B1 > 0) {
                std::array<int32_t, 4 * 2> d2_toks{};
                std::array<float,   4 * 2> d2_lps{};
                run_head_batched(/*head_k=*/1, d_h_a_, nullptr, d1_toks.data(), B1, /*top_k=*/2, d_h_b_, d2_toks.data(), d2_lps.data());
                for (int b = 0; b < B1; ++b) {
                    int32_t prev_child_tok = -1;
                    for (int j = 0; j < 2; ++j) {
                        const int32_t tid = d2_toks[static_cast<size_t>(b * 2 + j)];
                        if (tid < 0 || tid >= cfg_.target_vocab_size || tid == prev_child_tok) continue;
                        prev_child_tok = tid;
                        const float clp = d1_lps[static_cast<size_t>(b)] + std::min(0.0f, d2_lps[static_cast<size_t>(b * 2 + j)]);
                        const bool is_sp = (b == 0 && j == 0);
                        pool.push_back(DraftTreeCandidate{tid, d1_pool_idx[static_cast<size_t>(b)], 2, clp, is_sp});
                        d2_nodes.push_back(Depth2Node{static_cast<int32_t>(pool.size()) - 1, b, tid, clp, is_sp});
                    }
                }
            }

            int32_t spine_d3_pool_idx = -1;
            int32_t spine_d3_tok = -1;
            float   spine_d3_lp = -1e9f;
            if (cfg_.n_heads >= 3 && !d2_nodes.empty()) {
                std::sort(d2_nodes.begin(), d2_nodes.end(), [](const Depth2Node& a, const Depth2Node& b) {
                    if (a.is_spine != b.is_spine) return a.is_spine > b.is_spine;
                    return a.cum_lp > b.cum_lp;
                });
                const int B2 = static_cast<int>((std::min)(d2_nodes.size(), static_cast<size_t>(4)));
                std::array<int32_t, 4> hidx{};
                std::array<int32_t, 4> toks{};
                for (int b = 0; b < B2; ++b) {
                    hidx[static_cast<size_t>(b)] = d2_nodes[static_cast<size_t>(b)].branch_b;
                    toks[static_cast<size_t>(b)] = d2_nodes[static_cast<size_t>(b)].tok;
                }
                std::array<int32_t, 4> d3_toks{};
                std::array<float,   4> d3_lps{};
                run_head_batched(/*head_k=*/2, d_h_b_, hidx.data(), toks.data(), B2, /*top_k=*/1, d_h_a_, d3_toks.data(), d3_lps.data());
                for (int b = 0; b < B2; ++b) {
                    const int32_t tid = d3_toks[static_cast<size_t>(b)];
                    if (tid < 0 || tid >= cfg_.target_vocab_size) continue;
                    const float clp = d2_nodes[static_cast<size_t>(b)].cum_lp + std::min(0.0f, d3_lps[static_cast<size_t>(b)]);
                    const bool is_sp = d2_nodes[static_cast<size_t>(b)].is_spine;
                    pool.push_back(DraftTreeCandidate{tid, d2_nodes[static_cast<size_t>(b)].pool_idx, 3, clp, is_sp});
                    if (is_sp) {
                        spine_d3_pool_idx = static_cast<int32_t>(pool.size()) - 1;
                        spine_d3_tok = tid;
                        spine_d3_lp = clp;
                    }
                }
            }

            if (cfg_.n_heads >= 4 && spine_d3_pool_idx >= 0 && max_nodes > static_cast<int>(pool.size())) {
                int32_t in_t[1] = {spine_d3_tok};
                int32_t d4_t[1] = {0};
                float   d4_lp[1] = {-1e9f};
                // Spine depth-3 hidden state is at d_h_a_[0] because d2_nodes[0] is always the spine!
                run_head_batched(/*head_k=*/3, d_h_a_, nullptr, in_t, /*B=*/1, /*top_k=*/1, d_h_b_, d4_t, d4_lp);
                if (d4_t[0] >= 0 && d4_t[0] < cfg_.target_vocab_size) {
                    pool.push_back(DraftTreeCandidate{d4_t[0], spine_d3_pool_idx, 4, spine_d3_lp + std::min(0.0f, d4_lp[0]), true});
                }
            }
        }

        return finalize_tree_from_pool(pool, max_nodes, tree_cfg.preserve_greedy_spine, shape, p0, out.lm_head_reads);
    }

    // Convenience helper returning `TreeVerifyPlan` directly for runners that support tree verification.
    TreeVerifyPlan draft_tree_plan(
        int32_t anchor_tok,
        const __nv_bfloat16* d_embed_table,
        const Embed1TokFn& decode_embed_1tok,
        cudaStream_t st,
        const HydraTreeConfig& tree_cfg = HydraTreeConfig{},
        const int32_t* recent_ctx_toks = nullptr,
        int n_recent_ctx = 0
    ) {
        return draft_tree_to_host(anchor_tok, d_embed_table, decode_embed_1tok, st, tree_cfg, recent_ctx_toks, n_recent_ctx)
            .to_tree_verify_plan();
    }

    bool is_loaded() const noexcept { return loaded_; }
    bool h0_valid() const noexcept { return h0_valid_; }
    void set_h0_valid(bool v) noexcept { h0_valid_ = v; }
    void invalidate_h0() noexcept { h0_valid_ = false; }

    __nv_bfloat16* d_h0_bf16() noexcept { return d_h0_bf16_; }
    const HydraEagleArchCConfig& config() const noexcept { return cfg_; }
    HydraLmHeadFormat lm_head_format() const noexcept { return cfg_.lm_head_format; }
    int active_k() const noexcept { return cfg_.active_k; }
    int block_size() const noexcept { return cfg_.active_k + 1; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }
    std::string label() const {
        return "Hydra-ArchC-K" + std::to_string(cfg_.active_k) + "(R=" + std::to_string(cfg_.rank) +
               ",V=" + std::to_string(cfg_.draft_vocab_size) + "," +
               hydra_lm_head_format_name(cfg_.lm_head_format) + ")";
    }

private:
    static void check_cuda(cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("HydraEagleArchCRuntime: ") + what + " failed: " + cudaGetErrorString(err));
        }
    }

    static void wddm_safe_wait(cudaEvent_t ev) {
        for (int spin = 0; spin < 2000; ++spin) {
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) check_cuda(q, "cudaEventQuery");
        }
        while (true) {
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) check_cuda(q, "cudaEventQuery");
            std::this_thread::yield();
        }
    }

    static HydraDraftTree finalize_tree_from_pool(
        const std::vector<DraftTreeCandidate>& pool,
        int max_nodes,
        bool preserve_greedy_spine,
        HydraTreeShape shape,
        float p0,
        int32_t lm_head_reads
    ) {
        TreeVerifyPlan plan = TreeVerifyPlan::build_from_pool(pool, max_nodes, preserve_greedy_spine);
        HydraDraftTree out{};
        out.size          = plan.size;
        out.nodes         = plan.token_ids;
        out.parent        = plan.parent_idx;
        out.depth         = plan.depth;
        out.cum_logp      = plan.cum_logp;
        out.shape         = shape;
        out.p0            = p0;
        out.lm_head_reads = lm_head_reads;
        return out;
    }

    void dispatch_lm_head_topk(
        const __nv_bfloat16* d_h_all,
        const uint32_t* d_copy_mask,
        float copy_bias,
        int32_t* d_out_tok,
        float* d_out_logp,
        float* d_out_logit,
        int B,
        int top_k,
        cudaStream_t st
    ) {
        const int H = cfg_.hidden_size;
        const int V = cfg_.draft_vocab_size;
        const float eps = cfg_.rms_norm_eps;
        if (cfg_.lm_head_format == HydraLmHeadFormat::H64_INT6) {
            check_cuda(
                hydra_launch::lm_head_h64_batched_topk(
                    d_h_all, d_final_norm_w_, d_lm_head_qlo_, d_lm_head_qhi_, d_lm_head_sc_,
                    d_draft_vocab_ids_, d_copy_mask, copy_bias,
                    reinterpret_cast<__half*>(d_h_norm_raw_),
                    d_blk_top_val_, d_blk_top_idx_, d_blk_lse_max_, d_blk_lse_sum_,
                    d_out_tok, d_out_logp, d_out_logit, B, H, V, top_k, st, eps),
                "lm_head_h64_batched_topk");
        } else if (cfg_.lm_head_format == HydraLmHeadFormat::NVFP4) {
            check_cuda(
                hydra_launch::lm_head_nvfp4_batched_topk(
                    d_h_all, d_final_norm_w_, d_lm_head_q4_, d_lm_head_s1_, d_lm_head_s2_,
                    d_draft_vocab_ids_, d_copy_mask, copy_bias,
                    reinterpret_cast<__half*>(d_h_norm_raw_),
                    d_blk_top_val_, d_blk_top_idx_, d_blk_lse_max_, d_blk_lse_sum_,
                    d_out_tok, d_out_logp, d_out_logit, B, H, V, top_k, st, eps),
                "lm_head_nvfp4_batched_topk");
        } else {
            check_cuda(
                hydra_launch::lm_head_bf16_batched_topk(
                    d_h_all, d_final_norm_w_, d_lm_head_bf16_,
                    d_draft_vocab_ids_, d_copy_mask, copy_bias,
                    reinterpret_cast<__nv_bfloat16*>(d_h_norm_raw_),
                    d_blk_top_val_, d_blk_top_idx_, d_blk_lse_max_, d_blk_lse_sum_,
                    d_out_tok, d_out_logp, d_out_logit, B, H, V, top_k, st, eps),
                "lm_head_bf16_batched_topk");
        }
    }

    void enqueue_chain_kernels(
        const __nv_bfloat16* d_embed_table,
        const Embed1TokFn& decode_embed_1tok,
        float copy_bias,
        bool has_mask,
        cudaStream_t st
    ) {
        const int K = cfg_.active_k;
        const int H = cfg_.hidden_size;
        const int R = cfg_.rank;
        const int V_tgt = cfg_.target_vocab_size;
        const float eps = cfg_.rms_norm_eps;
        const uint32_t* mask_ptr = (has_mask && copy_bias > 0.0f) ? d_copy_mask_ : nullptr;

        for (int k = 0; k < K; ++k) {
            const auto& hw = heads_[static_cast<size_t>(k)];
            const __nv_bfloat16* h_in  = (k == 0) ? d_h0_bf16_ : ((k & 1) ? d_h_a_ : d_h_b_);
            __nv_bfloat16*       h_out = (k & 1) ? d_h_b_ : d_h_a_;
            const int32_t*       prev_tok = (k == 0) ? d_anchor_tok_ : (d_out_toks_ + (k - 1));

            const __nv_bfloat16* emb_ptr = d_embed_table;
            const int32_t*       idx_ptr = prev_tok;
            int step_v_tgt = V_tgt;
            if (!emb_ptr) {
                decode_embed_1tok(prev_tok, d_emb_rows_bf16_, st);
                emb_ptr = d_emb_rows_bf16_;
                idx_ptr = d_zero_idx_;
                step_v_tgt = 1;
            }

            check_cuda(
                hydra_launch::step_hidden_batched(
                    h_in, nullptr, emb_ptr, idx_ptr,
                    hw.norm_w, hw.w_gate, hw.w_up, hw.w_down,
                    d_mid_, h_out, /*B=*/1, H, R, step_v_tgt, /*embed_per_batch=*/false, st, eps),
                "hydra_launch::step_hidden_batched");

            dispatch_lm_head_topk(
                h_out, mask_ptr, copy_bias, d_out_toks_ + k, nullptr, nullptr, /*B=*/1, /*top_k=*/1, st);
        }
    }

    HydraEagleArchCConfig cfg_{};
    std::array<HydraHeadWeights, hydra_launch::kMaxHydraHeads> heads_{};
    const float*         d_final_norm_w_    = nullptr;
    const __nv_bfloat16* d_lm_head_bf16_    = nullptr;
    const uint32_t*      d_lm_head_qlo_     = nullptr;
    const uint16_t*      d_lm_head_qhi_     = nullptr;
    const __half*        d_lm_head_sc_      = nullptr;
    const uint64_t*      d_lm_head_q4_      = nullptr;
    const uint8_t*       d_lm_head_s1_      = nullptr;
    const float*         d_lm_head_s2_      = nullptr;
    const int32_t*       d_draft_vocab_ids_ = nullptr;

    std::unordered_map<int32_t, int32_t> target_to_draft_;

    std::unique_ptr<StaticVramArena> weight_arena_;
    std::unique_ptr<StaticVramArena> scratch_arena_;
    __nv_bfloat16* d_h0_bf16_       = nullptr;
    __nv_bfloat16* d_h_a_           = nullptr;
    __nv_bfloat16* d_h_b_           = nullptr;
    uint16_t*      d_h_norm_raw_    = nullptr;
    __nv_bfloat16* d_emb_rows_bf16_ = nullptr;
    __nv_bfloat16* d_mid_           = nullptr;
    float*         d_blk_top_val_   = nullptr;
    int32_t*       d_blk_top_idx_   = nullptr;
    float*         d_blk_lse_max_   = nullptr;
    float*         d_blk_lse_sum_   = nullptr;
    uint32_t*      d_copy_mask_     = nullptr;
    int32_t*       d_prev_h_idx_    = nullptr;
    int32_t*       d_prev_toks_     = nullptr;
    int32_t*       d_zero_idx_      = nullptr;
    int32_t*       d_anchor_tok_    = nullptr;
    int32_t*       d_out_toks_      = nullptr;
    float*         d_out_logps_     = nullptr;
    float*         d_out_logits_    = nullptr;

    uint32_t*      h_pinned_raw_    = nullptr;
    int32_t*       h_anchor_tok_    = nullptr;
    int32_t*       h_prev_h_idx_    = nullptr;
    int32_t*       h_prev_toks_     = nullptr;
    int32_t*       h_out_toks_      = nullptr;
    float*         h_out_logps_     = nullptr;
    uint32_t*      h_copy_mask_     = nullptr;

    size_t         copy_mask_words_  = 0;
    bool           copy_mask_active_ = false;

    cudaEvent_t          ev_draft_done_        = nullptr;
    cudaGraphExec_t      draft_graph_exec_     = nullptr;
    const __nv_bfloat16* captured_embed_ptr_   = nullptr;
    bool                 captured_used_cb_     = false;
    cudaStream_t         captured_stream_      = nullptr;
    float                captured_copy_bias_   = -1.0f;
    bool                 captured_has_mask_    = false;
    bool                 use_graph_            = true;
    bool                 graph_capture_failed_ = false;
    bool                 loaded_               = false;
    bool                 h0_valid_             = false;
    size_t               vram_bytes_           = 0;
};

} // namespace optc
