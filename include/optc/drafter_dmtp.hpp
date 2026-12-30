#pragma once
// Option C Milestone 3 — Self-Contained, 100% CUDA-Graphable DMTP + Native MTP-T1 Drafter (`drafter_dmtp.hpp`)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, CUDA 13.2) — Header-Only, 0B Register Spills!
//
// Exact mathematical reference implementation for 5L Block-Diffusion DMTP + MTP-T1 drafting,
// `src/model/{dmtp_weights,forward}.cpp`) and seamless integration with `optc-engine` (`arch == "optc_dmtp_v1"`):
//   1) Native MTP-T1 Runner:
//        - Front-end: `pre_fc_norm_embedding` (1+w, [2048]), FLAT `pre_fc_norm_hidden` (1+w, [8192]),
//          `fc_embedding` [2048, 2048], 4-stream `fc_hidden` [2048, 2048], broadcast merge
//          `X_mtp[t, s, d] = bf16(h[t, s, d] + e[t, d])`.
//        - Dedicated 1-layer QSA K8V8 + 4-head INT8 indexer KV cache (with `reset_state()`, `save_snapshot()`,
//          `restore_snapshot()`), reusing `hc_fused_bf16.cuh`, `mxf4_dense_gemm.cuh`, `qsa_*`, `moe_nvfp4_grouped.cuh`.
//   2) DMTP 5-Layer B=8 Hyper-Connection Block Diffusion Runner:
//        - `fc[2048, 10240]` + `hidden_norm (1+w)` -> per-layer context K/V write (`L0..3` SWA-2048 BF16 ring,
//          `L4` full-context FP8-E4M3 + per-(token,head) scale `amax/448` or BF16).
//        - `mtp_prefix_conditioner`: PLAIN `norm.weight` (NOT 1+w!) -> `down_proj[256, 2048]` -> `proj[2048, 256]`.
//        - `dmtp_embed_block`: `[anchor, bf16(embed[T1] + delta), 248281..248286]` broadcast across 4 HC streams.
//        - 5 layers: `attn_hc` -> `dflash_conv_prepare` (`k=2, g=16`) -> fused `qkvg[9216, 2048]` ->
//          `dmtp_qk_norm_rope` (`D=256`, `rotary_dim=64`, `theta=1e7`, `1+w`) -> non-causal `B=8` GQA attention
//          with `* sigmoid(gate)` -> `o_proj` -> `dmtp_conv_finish_combine` (`clip=0`) -> `mlp_hc` ->
//          `dflash_conv_prepare` -> `gate_up` + SwiGLU -> `down_proj` -> `dmtp_conv_finish_combine` (`clip=1000`).
//        - Final `hc_mixer` -> `32K` `H64-INT6` `draft_head` + `512`-token session OOV supplement (`INT6-g32`) +
//          `dflash_topk16` + `dflash_select_candidates` (1 CTA, 256T, rank-256 codebook walk) -> `drafts[0..6]` (7 drafts!).

#include "optc/arena.hpp"
#include "optc/container.hpp"
#include "optc/model_shape.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/runtime.hpp"
#include "ple_tc_bf16.cuh"
#include "qsa_flash_decode.cuh"
#include "qsa_prefill_k8v8.cuh"
#include "qwen4_exact_ops.cuh"
#include "vocab_block_v1.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace optc {

namespace dmtp {

// ============================================================================
// Constants & Configuration Types
// ============================================================================
static constexpr int kHidden           = 2048;
static constexpr int kStreams          = 4;
static constexpr int kStreamHidden     = kStreams * kHidden; // 8192
static constexpr int kDmtpLayers       = 5;
static constexpr int kDmtpTaps         = 5;
static constexpr int kDmtpQHeads       = 16;
static constexpr int kDmtpKvHeads      = 2;
static constexpr int kDmtpHeadDim      = 256;
static constexpr int kDmtpRotaryDim    = 64;
static constexpr int kDmtpQDim         = kDmtpQHeads * kDmtpHeadDim;        // 4096
static constexpr int kDmtpKvDim        = kDmtpKvHeads * kDmtpHeadDim;       // 512
static constexpr int kDmtpQkvgRows     = 2 * kDmtpQDim + 2 * kDmtpKvDim;    // 9216
static constexpr int kDmtpInter        = 512;
static constexpr int kDmtpBlock        = 8;
static constexpr int kDmtpMaxBlock     = 16;                                // Wave O1: B=16 native DMTP block
static constexpr int kDmtpMaxBranches  = 2;                                 // Wave I3: Dual-Root 2xB=8 parallel DMTP
static constexpr int kDmtpDualBlock    = kDmtpMaxBranches * kDmtpBlock;     // 16
static constexpr int kDmtpKnownPrefix  = 2;                                 // [anchor, T1]
static constexpr int kDmtpScoredSlots  = 6;                                 // rows 1..6 -> drafts[1..6]
static constexpr int kDmtpMaxScoredSlots = kDmtpMaxBlock - kDmtpKnownPrefix; // 14 (rows 1..14 -> drafts[1..14])
static constexpr int kDmtpDualScored   = kDmtpMaxBranches * kDmtpScoredSlots; // 12 (rows 1..6 + rows 9..14)
static constexpr int kDmtpTotalDrafts  = 7;                                 // T1 + 6 DMTP slots
static constexpr int kDmtpMaxTotalDrafts = kDmtpMaxBlock - 1;               // 15 (T1 + 14 DMTP slots)
static constexpr int kDmtpDualTotal    = 1 + kDmtpDualScored;               // 13 (T1 + 2x6 DMTP slots)
static constexpr int kDmtpMaskBase     = 248280;                            // slot s>=2 -> 248280 + s - 1
static constexpr int kDmtpRing         = 2048;                              // L0..3 SWA ring (power of 2)
static constexpr int kDmtpConvGroupSz  = 16;
static constexpr int kDmtpSelectorRank = 256;
static constexpr int kDmtpSelectorTopK = 16;
static constexpr int kDmtpTopkTiles    = 64;
static constexpr int kDmtpMaxTopkTiles = 512; // Wave W2: supports up to 512 fused head tiles!
static constexpr int kDmtpMaxSupp      = 512;
static constexpr int kDmtpSwaSplits    = 32;
static constexpr int kDmtpFullSplits   = 64;
static constexpr int kDmtpSplitStride  = kDmtpHeadDim + 4;                  // 260 floats (16B aligned)
static constexpr float kDmtpMlpClip    = 1000.0f;
static constexpr float kDmtpEps        = 1e-6f;
static constexpr int kSamplePurposeDraft = 1;

struct DmtpSamplingConfig {
    float    temperature = 0.0f; // <= 0.0f -> exact greedy
    uint64_t seed        = 0ull;
    float    draft_temp_scale[kDmtpMaxBlock] = {
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f
    };
    float    draft_cut[kDmtpMaxBlock] = {
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f
    };
};

struct DmtpDraftDist {
    int32_t n = 0; // 0 when greedy (probs[] still hold T=1.0 softmax for greedy spec_conf!), 16 when sampled
    int32_t ids[kDmtpSelectorTopK]{};
    float   probs[kDmtpSelectorTopK]{};
};

// Wave Q3: L1-resident flat bitset OOV filter (~31 KB for V=248,320) replacing std::unordered_set<int32_t>.
// Produces 100% bit-identical oov_ids insertion order while cutting 28.8K-200K prefill scans by >100x!
struct DmtpOovBitsetFilter {
    int vocab_size = 0;
    std::vector<uint64_t> draft_bits;
    std::vector<uint64_t> seen_bits;
    std::vector<int32_t>  oov_ids;

    void init(int v_size, const int32_t* draft_vocab_ids, int draft_v_size) {
        vocab_size = std::max(0, v_size);
        const size_t n_words = (static_cast<size_t>(vocab_size) + 63ULL) >> 6;
        draft_bits.assign(n_words, 0ull);
        if (draft_vocab_ids != nullptr) {
            for (int i = 0; i < draft_v_size; ++i) {
                const int32_t t = draft_vocab_ids[i];
                if (t >= 0 && t < vocab_size) {
                    draft_bits[static_cast<size_t>(t) >> 6] |= (1ull << (t & 63));
                }
            }
        }
        oov_ids.reserve(kDmtpMaxSupp);
        reset();
    }

    void reset() {
        oov_ids.clear();
        seen_bits = draft_bits;
    }

    void restore(const std::vector<int32_t>& saved_oov) {
        seen_bits = draft_bits;
        oov_ids = saved_oov;
        for (int32_t t : oov_ids) {
            if (t >= 0 && t < vocab_size) {
                seen_bits[static_cast<size_t>(t) >> 6] |= (1ull << (t & 63));
            }
        }
    }

    // Scans `tokens[0..count-1]` and appends unseen out-of-draft-vocab IDs (capped at kDmtpMaxSupp).
    // Returns the number of newly added OOV IDs.
    int observe(const int32_t* tokens, int count) {
        if (tokens == nullptr || count <= 0 || vocab_size <= 0 || seen_bits.empty()) return 0;
        const int prev_sz = static_cast<int>(oov_ids.size());
        if (prev_sz >= kDmtpMaxSupp) return 0;
        uint64_t* bits = seen_bits.data();
        const uint32_t v_lim = static_cast<uint32_t>(vocab_size);
        int cur_sz = prev_sz;
        for (int i = 0; i < count; ++i) {
            const uint32_t ut = static_cast<uint32_t>(tokens[i]);
            if (ut < v_lim) {
                uint64_t& word = bits[ut >> 6];
                const uint64_t mask = 1ull << (ut & 63u);
                if ((word & mask) == 0ull) {
                    word |= mask;
                    oov_ids.push_back(static_cast<int32_t>(ut));
                    if (++cur_sz >= kDmtpMaxSupp) break;
                }
            }
        }
        return cur_sz - prev_sz;
    }
};

// Wave S2: Adaptive B=8 / B=16 Hysteresis Controller (zero extra VRAM dual-graph dispatch!).
// Starts in native B_hi (16) so initial high-confidence bursts never pay a warmup penalty, drops to
// B_lo (8) when rolling EMA emit/round <= lo_thr, and returns to B_hi when EMA >= hi_thr.
struct DmtpAdaptiveBState {
    int   cur_b    = kDmtpMaxBlock;
    float ema_emit = 4.0f;
    float alpha    = 0.25f;
    float hi_thr   = 3.8f;
    float lo_thr   = 3.3f;
    int   b_hi     = kDmtpMaxBlock;
    int   b_lo     = kDmtpBlock;
    int   switches = 0;

    void reset(int native_b, float hi = 3.8f, float lo = 3.3f, float a = 0.25f) noexcept {
        b_hi     = native_b;
        b_lo     = (native_b > kDmtpBlock) ? kDmtpBlock : native_b;
        cur_b    = b_hi;
        hi_thr   = hi;
        lo_thr   = (lo <= hi) ? lo : hi;
        alpha    = (a > 0.0f && a <= 1.0f) ? a : 0.25f;
        ema_emit = hi_thr + 0.2f;
        switches = 0;
    }

    int update(int round_emit) noexcept {
        if (b_hi <= b_lo) return b_hi;
        ema_emit = (1.0f - alpha) * ema_emit + alpha * static_cast<float>(round_emit);
        if (cur_b == b_hi && ema_emit <= lo_thr) {
            cur_b = b_lo;
            ++switches;
        } else if (cur_b == b_lo && ema_emit >= hi_thr) {
            cur_b = b_hi;
            ++switches;
        }
        return cur_b;
    }
};

// Wave Q3: Exact causal confidence spec width (TVD=0 for sampled, exact greedy-equivalent for t=0.0!).
// `greedy_mode`: -1 = auto (ON when max_k > 7 i.e. B=16, OFF when max_k <= 7 i.e. B=8), 0 = OFF, 1 = ON.
inline int choose_dmtp_spec_width(
    const int32_t* drafts,
    const DmtpDraftDist* dists,
    int eff_rem,
    bool is_sampled,
    float tau,
    int kmin,
    float gamma = 2.0f,
    int total_drafts = kDmtpTotalDrafts,
    int greedy_mode = -1
) noexcept {
    const int max_k = std::max(1, std::min(total_drafts, kDmtpMaxTotalDrafts));
    if (!(tau > 0.0f) || dists == nullptr || drafts == nullptr) {
        return max_k;
    }
    if (!is_sampled) {
        const bool use_greedy_conf = (greedy_mode < 0) ? (max_k > 7) : (greedy_mode != 0);
        if (!use_greedy_conf) return max_k;
        double run = 1.0;
        int k = 0;
        for (int j = 0; j < max_k; ++j) {
            const DmtpDraftDist& d = dists[j];
            const int32_t tok = drafts[j];
            const int lim = (d.n > 0) ? std::min<int>(d.n, kDmtpSelectorTopK) : kDmtpSelectorTopK;
            double conf_j = 0.0;
            bool any_prob = false;
            for (int i = 0; i < lim; ++i) {
                const double p = static_cast<double>(d.probs[i]);
                if (p > 0.0) any_prob = true;
                if (d.ids[i] == tok) conf_j += p;
            }
            if (!any_prob) conf_j = 1.0;
            if (run * conf_j >= static_cast<double>(tau)) {
                run *= conf_j;
                ++k;
            } else {
                break;
            }
        }
        if (eff_rem <= 1) return 1; // T_verify = 2 (captured graph!)
        return std::min({max_k, std::max(k, std::min(kmin, max_k)), eff_rem - 1});
    }
    const bool is_sq = (std::fabs(gamma - 2.0f) < 1e-5f);
    const double gamma_d = static_cast<double>(gamma);
    double run = 1.0;
    int k = 0;
    for (int j = 0; j < max_k; ++j) {
        const DmtpDraftDist& d = dists[j];
        const int32_t tok = drafts[j];
        double conf_j = (d.n > 0) ? 0.0 : 1.0;
        double exp_j  = (d.n > 0) ? 0.0 : 1.0;
        const int lim = std::min<int>(d.n, kDmtpSelectorTopK);
        for (int i = 0; i < lim; ++i) {
            const double p = static_cast<double>(d.probs[i]);
            if (d.ids[i] == tok) conf_j += p;
            if (is_sq) {
                exp_j += p * p;
            } else if (p > 0.0) {
                exp_j += std::pow(p, gamma_d);
            }
        }
        if (run * exp_j >= static_cast<double>(tau)) {
            run *= conf_j;
            ++k;
        } else {
            break;
        }
    }
    if (eff_rem <= 1) return 1; // T_verify = 2 (captured graph!)
    return std::min({max_k, std::max(k, std::min(kmin, max_k)), eff_rem - 1});
}

// Wave G4: Zero-extra-NN-pass conditioned branch continuations & full unshaped slot distributions
// computed in-place by 1-CTA `dflash_select_candidates_kernel<true>` (~10 us, ~1.05 KB D2H).
struct DmtpBranchContinuations {
    int32_t parent_tok = -1; // Alternate token ID these conditioned children follow
    int32_t count = 0;       // Up to 4 top distinct conditioned children
    int32_t ids[4]{};
    float   probs[4]{};
};

struct DmtpTreeExtras {
    int32_t slot_ids[kDmtpMaxTotalDrafts][kDmtpSelectorTopK]{};   // [15][16] T1 + up to 14 spine slots
    float   slot_probs[kDmtpMaxTotalDrafts][kDmtpSelectorTopK]{}; // [15][16] unshaped softmax at eff_t (temp or 1.0)
    DmtpBranchContinuations t1_alt_d2[2]{};  // Conditioned depth-2 children under T1_alt1, T1_alt2 (slot 0)
    DmtpBranchContinuations t1_alt1_d3{};    // Conditioned depth-3 children under T1_alt1's top d2 child (slot 1)
    DmtpBranchContinuations t2_alt1_d3{};    // Conditioned depth-3 children under T2_alt1 (slot 1)
    // Wave I3: Dual-Root 2xB=8 Batched B=16 Branch-1 full depth-7 chain + optional 3rd T1 root
    int32_t       dual_root_active = 0;                          // 1 iff Dual-Root 2xB=8 ran & branch1_t1 is distinct
    int32_t       branch1_t1 = -1;                               // Branch 1 root token (distinct from Branch 0 T1)
    float         t1_top0_prob = 1.0f;                           // Unshaped top-1 probability of MTP-T1 (causal gate)
    float         branch1_t1_prob = 0.0f;                        // Unshaped probability of branch1_t1 in MTP-T1
    int32_t       branch2_t1 = -1;                               // Optional 3rd distinct T1 root sibling (slot 15)
    float         branch2_t1_prob = 0.0f;                        // Unshaped probability of branch2_t1 in MTP-T1
    int32_t       branch1_drafts[kDmtpMaxScoredSlots]{};         // Branch 1 depth-2..B-1 tokens [T2_b ..]
    float         branch1_probs[kDmtpMaxScoredSlots]{};          // Unshaped conditional prob of branch1_drafts[i]
    DmtpDraftDist branch1_dists[kDmtpMaxScoredSlots]{};          // Exact shaped Q_1 dists along Branch 1 (TVD = 0!)
};

// Pass-by-value winning tree node indices (<= 16 nodes, 64B kernel arg -> zero extra H2D memcpy!)
struct DmtpWinNodes16 {
    int32_t nodes[kDmtpMaxBlock]{};
};
using DmtpWinNodes8 = DmtpWinNodes16;

// Lever C3 env switch: internal `st_aux_` / `st_taps_` stream overlap inside `OptcDmtpDrafter` (default ON = 1)
inline bool dmtp_aux_overlap_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_AUX_OVERLAP");
        if (e == nullptr || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave G2a env switches: windowed DMTP+MTP prefill, KV arena cap, and KV-only prefill fast path
inline int dmtp_prefill_tail_window() noexcept {
    static const int val = [] {
        const char* e = std::getenv("OPTC_DMTP_PREFILL_TAIL_WINDOW");
        if (e == nullptr || e[0] == '\0') return 2048;
        return std::max(0, std::atoi(e));
    }();
    return val;
}

inline int dmtp_max_kv_env() noexcept {
    static const int val = [] {
        const char* e = std::getenv("OPTC_DMTP_MAX_KV");
        if (e == nullptr || e[0] == '\0') return 0;
        return std::max(0, std::atoi(e));
    }();
    return val;
}

inline bool dmtp_kv_only_prefill_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_KV_ONLY_PREFILL");
        if (e == nullptr || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave G2b env switch: in-graph batched MTP-KV ingest inside `draft_step` (default ON = 1)
inline bool dmtp_ingraph_mtp_ingest_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_INGRAPH_MTP_INGEST");
        if (e == nullptr || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave H2B env switch: Blackwell TC (`m16n8k16`) 32K H64-INT6 Draft Head for `rows > 1` (default OFF; falsified 0.72x vs SIMT<6> @ 977.5 GB/s)
inline bool dmtp_head_tc_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_HEAD_TC");
        if (e == nullptr || e[0] == '\0') return false;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// Wave I3 env switch: Zero-Training Exact TVD=0 Dual-Root 2xB=8 Batched B=16 DMTP Tree-16 (default OFF until live RTX 5090 A/B)
inline bool dmtp_tree_dual_root_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_TREE_DUAL_ROOT");
        if (e == nullptr || e[0] == '\0') return false;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// Architecture A (Zero-Training Probe): Opt-in 2-Step Chained DMTP hook (`OPTC_DMTP_CHAIN2=0` default OFF -> zero production impact!)
inline bool dmtp_chain2_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_CHAIN2");
        if (e == nullptr || e[0] == '\0') return false;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// Wave W2 env switch: 5L DMTP B=8/B=16 Draft Graph optimizations (`OPTC_DMTP_DRAFT_W2`, default ON = 1)
inline bool& dmtp_draft_w2_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_DRAFT_W2");
        if (e == nullptr || e[0] == '\0') return true;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool dmtp_draft_w2_enabled() noexcept { return dmtp_draft_w2_state(); }
inline void set_dmtp_draft_w2(bool en) noexcept { dmtp_draft_w2_state() = en; }

// Track B Rank 5 (B3) env switch: Target/MTP QSA-Guided O(1) Long-Context Drafter Attention
// (`SWA-2048 U QSA Top-512` <= 4,096 keys flat at 32K-1M on DMTP Layer 4; `OPTC_DMTP_QSA_SPARSE_L4`, default ON = 1)
inline bool& dmtp_qsa_sparse_l4_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_QSA_SPARSE_L4");
        if (e == nullptr || e[0] == '\0') return true;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool dmtp_qsa_sparse_l4_enabled() noexcept { return dmtp_qsa_sparse_l4_state(); }
inline void set_dmtp_qsa_sparse_l4(bool en) noexcept { dmtp_qsa_sparse_l4_state() = en; }

// Wave Y1a (SG-4) env switch: MTP-T1 fast dispatch (`regdir_q2` indexer QK proj + single-launch 2D-grid Wave V3
// `BM_W=32 BK=256 T_TILE=16` MXF4 batched kernel with optional dynamic `d_valid_mtp` early-exit; default ON = 1)
inline bool& mtp_fast_dispatch_y1_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_MTP_FAST_DISPATCH_Y1");
        if (e == nullptr || e[0] == '\0') return true;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool mtp_fast_dispatch_y1_enabled() noexcept { return mtp_fast_dispatch_y1_state(); }
inline void set_mtp_fast_dispatch_y1(bool en) noexcept { mtp_fast_dispatch_y1_state() = en; }

// Wave Y2a env switches: DMTP Draft Tail Kernels (HC PDL+LDG.256, Warp-16 Bit-Exact Selector, Multi-M LDG.256 BF16 GEMV)
inline bool& dmtp_hc_y2_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_HC_Y2");
        if (e == nullptr || e[0] == '\0') return true;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool dmtp_hc_y2_enabled() noexcept { return dmtp_hc_y2_state(); }
inline void set_dmtp_hc_y2(bool en) noexcept { dmtp_hc_y2_state() = en; }

inline bool& dmtp_select_y2_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_SELECT_Y2");
        if (e == nullptr || e[0] == '\0') return true;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool dmtp_select_y2_enabled() noexcept { return dmtp_select_y2_state(); }
inline void set_dmtp_select_y2(bool en) noexcept { dmtp_select_y2_state() = en; }

inline bool& dmtp_gemv_y2_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_GEMV_Y2");
        if (e == nullptr || e[0] == '\0') return true;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool dmtp_gemv_y2_enabled() noexcept { return dmtp_gemv_y2_state(); }
inline void set_dmtp_gemv_y2(bool en) noexcept { dmtp_gemv_y2_state() = en; }

// Wave Y3 (Goal 1a) env switch: Target-Tail `aux_stream` Speculative Draft Overlap (`OPTC_TAIL_DRAFT_OVERLAP_Y2`, default OFF = 0)
// Opt-in `=1` overlaps read-only DMTP/MTP front-end precompute on target `st_aux` behind `LM_HEAD + SAMPLE`.
// Default OFF because live RTX 5090 `nsys` verified HBM contention slows `lm_head_int6_g32_v3_tc_bk256` (+40.3 us) more than draft front-end savings (~29 us standalone / ~6 us in-graph).
inline bool& tail_draft_overlap_y2_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_TAIL_DRAFT_OVERLAP_Y2");
        if (e == nullptr || e[0] == '\0') return false;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool tail_draft_overlap_y2_enabled() noexcept { return tail_draft_overlap_y2_state(); }
inline void set_tail_draft_overlap_y2(bool en) noexcept { tail_draft_overlap_y2_state() = en; }

// Wave Z8-S1 env switch: Async `st_ckpt_` DMTP in-place prefix snapshot save/restore (`OPTC_QWEN4_Z8_ASYNC_SNAP`, default OFF = 0)
inline bool& z8_async_snap_state() noexcept {
    static bool enabled = [] {
        const char* e = std::getenv("OPTC_QWEN4_Z8_ASYNC_SNAP");
        if (e == nullptr || e[0] == '\0') return false;
        if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool z8_async_snap_enabled() noexcept { return z8_async_snap_state(); }
inline void set_z8_async_snap(bool en) noexcept { z8_async_snap_state() = en; }

inline bool dmtp_pdl_supported() noexcept {
    static const bool ok = []() -> bool {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 9;
#else
        return false;
#endif
    }();
    return ok;
}

__device__ __forceinline__ void dmtp_ldg256_evict(const void* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    a = make_uint4(static_cast<uint32_t>(q0), static_cast<uint32_t>(q0 >> 32),
                   static_cast<uint32_t>(q1), static_cast<uint32_t>(q1 >> 32));
    b = make_uint4(static_cast<uint32_t>(q2), static_cast<uint32_t>(q2 >> 32),
                   static_cast<uint32_t>(q3), static_cast<uint32_t>(q3 >> 32));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    a = __ldg(p);
    b = __ldg(p + 1);
#endif
}

__device__ __forceinline__ void dmtp_ldg256_cached(const void* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    a = make_uint4(static_cast<uint32_t>(q0), static_cast<uint32_t>(q0 >> 32),
                   static_cast<uint32_t>(q1), static_cast<uint32_t>(q1 >> 32));
    b = make_uint4(static_cast<uint32_t>(q2), static_cast<uint32_t>(q2 >> 32),
                   static_cast<uint32_t>(q3), static_cast<uint32_t>(q3 >> 32));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    a = __ldg(p);
    b = __ldg(p + 1);
#endif
}

__device__ __forceinline__ void dmtp_ld256_cached(const void* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    a = make_uint4(static_cast<uint32_t>(q0), static_cast<uint32_t>(q0 >> 32),
                   static_cast<uint32_t>(q1), static_cast<uint32_t>(q1 >> 32));
    b = make_uint4(static_cast<uint32_t>(q2), static_cast<uint32_t>(q2 >> 32),
                   static_cast<uint32_t>(q3), static_cast<uint32_t>(q3 >> 32));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    a = p[0];
    b = p[1];
#endif
}

struct DmtpStageVsm {
    // 0) Verify taps -> DMTP KV
    double taps_repack_fc_norm_us = 0.0;
    double taps_5l_kv_write_us    = 0.0;
    // 1) MTP-T1
    double mtp_frontend_us        = 0.0; // embed + norm + fc_emb/fc_hid + merge + attn_hc
    double mtp_qsa_proj_idx_us    = 0.0; // qsa_q_gate + qsa_kv + scatter + idx_qk/norm/pack
    double mtp_qsa_attn_o_us      = 0.0; // idx_rows/topk + flash_decode_k8v8 + o_proj
    double mtp_mlp_hc_us          = 0.0; // attn wb + mlp hc readout
    double mtp_moe_shared_us      = 0.0; // shared expert + router + 8-expert NVFP4 MoE + wb
    double mtp_final_hc_us        = 0.0; // final hc_mixer -> d_h_mtp_
    double mtp_t1_head_rot_us     = 0.0; // T1 h64_rotate
    double mtp_t1_head_logits_us  = 0.0; // T1 32K H64-INT6 head
    double mtp_t1_head_supp_us    = 0.0; // T1 512 OOV supplement
    double mtp_t1_head_topk_us    = 0.0; // T1 topk16
    double mtp_t1_sel_cond_emb_us = 0.0; // t1_select + prefix conditioner + embed_block
    // 2) 5L DMTP (summed across all 5 layers)
    double dmtp_attn_hc_us        = 0.0; // 5x attn_hc
    double dmtp_attn_conv_prep_us = 0.0; // 5x (conv.kernel_proj + conv_prepare)
    double dmtp_qkvg_us           = 0.0; // 5x qkvg [9216, 2048]
    double dmtp_qk_norm_rope_us   = 0.0; // 5x qk_norm_rope
    double dmtp_attn_swa_us       = 0.0; // 4x L0..L3 SWA-2048 BF16 attn (split+merge)
    double dmtp_attn_full_us      = 0.0; // 1x L4 Full FP8 attn (split+merge)
    double dmtp_o_proj_us         = 0.0; // 5x o_proj [2048, 4096]
    double dmtp_attn_conv_fin_us  = 0.0; // 5x conv_finish_combine
    double dmtp_mlp_hc_us         = 0.0; // 5x mlp_hc
    double dmtp_mlp_conv_prep_us  = 0.0; // 5x (conv.kernel_proj + conv_prepare)
    double dmtp_mlp_gu_sw_dn_us   = 0.0; // 5x (gate_up + swiglu + down_proj)
    double dmtp_mlp_conv_fin_us   = 0.0; // 5x conv_finish_combine
    double dmtp_final_hc_mixer_us = 0.0; // 1x final hc_mixer
    // 3) DMTP LM-Head + Selector
    double dmtp_head_rot_us       = 0.0; // R-row h64_rotate
    double dmtp_head_logits_us    = 0.0; // R-row 32K H64-INT6 head
    double dmtp_head_supp_us      = 0.0; // R-row 512 OOV supplement
    double dmtp_head_topk_us      = 0.0; // R-row topk16
    double dmtp_sel_gproj_us      = 0.0; // R-row bf16_gemv(hidden_projection)
    double dmtp_select_cand_us    = 0.0; // dflash_select_candidates (Multi-CTA)
    double total_seq_us           = 0.0;
};

// ============================================================================
// Lightweight JSON Metadata Helpers
// ============================================================================
inline bool json_get_int(const std::string& json, const std::string& key, int& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size()) return false;
    if (json.compare(pos, 4, "true") == 0)  { out = 1; return true; }
    if (json.compare(pos, 5, "false") == 0) { out = 0; return true; }
    char* endp = nullptr;
    double v = std::strtod(json.c_str() + pos, &endp);
    if (endp == json.c_str() + pos) return false;
    out = static_cast<int>(std::llround(v));
    return true;
}

inline bool json_get_float(const std::string& json, const std::string& key, float& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size()) return false;
    char* endp = nullptr;
    double v = std::strtod(json.c_str() + pos, &endp);
    if (endp == json.c_str() + pos) return false;
    out = static_cast<float>(v);
    return true;
}

template <size_t N>
inline bool json_get_int_array(const std::string& json, const std::string& key, std::array<int, N>& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + 1);
    if (pos == std::string::npos) return false;
    ++pos;
    std::array<int, N> tmp{};
    size_t idx = 0;
    while (pos < json.size() && idx < N) {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == ',')) ++pos;
        if (pos >= json.size() || json[pos] == ']') break;
        char* endp = nullptr;
        double v = std::strtod(json.c_str() + pos, &endp);
        if (endp == json.c_str() + pos) return false;
        tmp[idx++] = static_cast<int>(std::llround(v));
        pos = static_cast<size_t>(endp - json.c_str());
    }
    if (idx != N) return false;
    out = tmp;
    return true;
}

inline bool json_get_string(const std::string& json, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    out = json.substr(pos + 1, end - pos - 1);
    return true;
}

// ============================================================================
// Device Math, Ordering, & Counter RNG Primitives
// ============================================================================
__device__ __forceinline__ float dmtp_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float dmtp_neg_inf() {
    return __int_as_float(0xff800000u);
}

__device__ __forceinline__ float dmtp_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float dmtp_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float dmtp_block_sum_256(float v, float* warp_smem) {
    v = dmtp_warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? warp_smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ void dmtp_load8_bf16(const __nv_bfloat16* p, float (&out)[8]) {
    const uint4 packed = *reinterpret_cast<const uint4*>(p);
    const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void dmtp_load8_f32(const float* p, float (&out)[8]) {
    const float4 a = reinterpret_cast<const float4*>(p)[0];
    const float4 b = reinterpret_cast<const float4*>(p)[1];
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

// Total-order key: larger key = higher score; ties broken by lower non-negative id.
__device__ __forceinline__ uint32_t dmtp_ordered_score_bits(float value) {
    if (value == 0.0f) value = 0.0f;
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ uint64_t dmtp_score_id_order_key(float value, int32_t id) {
    if (id == INT_MAX) return 0ull;
    return (static_cast<uint64_t>(dmtp_ordered_score_bits(value)) << 32) |
           static_cast<uint32_t>(0xffffffffu - static_cast<uint32_t>(id));
}

__device__ __forceinline__ float dmtp_score_from_order_key(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits    = (ordered & 0x80000000u) != 0 ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t dmtp_id_from_order_key(uint64_t key) {
    if (key == 0ull) return INT_MAX;
    return static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(key));
}

// Deterministic counter RNG (`sampling_uniform`)
__host__ __device__ __forceinline__ uint64_t dmtp_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ float dmtp_sampling_uniform(
    uint64_t seed, int position, int purpose, uint32_t sub
) {
    uint64_t key = seed;
    key = dmtp_splitmix64(
        key ^ (static_cast<uint64_t>(static_cast<uint32_t>(position)) * 0xD1B54A32D192ED03ull));
    key = dmtp_splitmix64(
        key ^ (static_cast<uint64_t>(static_cast<uint32_t>(purpose)) << 21) ^
        (static_cast<uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    const uint32_t bits = static_cast<uint32_t>(key >> 40); // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Single-thread shaped draft sampler (`draft_shaped_sample<N>`)
template <int N>
__host__ __device__ inline int dmtp_draft_shaped_sample(
    const float* scores, float temperature, float scale, float cut, float u, float* probs
) {
    float max_s = scores[0];
    for (int c = 1; c < N; ++c) max_s = fmaxf(max_s, scores[c]);
    const float inv_t = 1.0f / (temperature * scale);
    float z = 0.0f;
    for (int c = 0; c < N; ++c) {
        probs[c] = expf((scores[c] - max_s) * inv_t);
        z += probs[c];
    }
    const float inv_z = 1.0f / z;
    for (int c = 0; c < N; ++c) probs[c] *= inv_z;
    if (cut < 1.0f) {
        uint32_t keep_mask = 0u;
        float mass = 0.0f;
        for (int k = 0; k < N && mass < cut; ++k) {
            int best = -1;
            for (int c = 0; c < N; ++c) {
                if (((keep_mask >> c) & 1u) == 0u && (best < 0 || probs[c] > probs[best])) best = c;
            }
            if (best < 0) break;
            keep_mask |= (1u << best);
            mass += probs[best];
        }
        const float inv_m = 1.0f / mass;
        for (int c = 0; c < N; ++c) probs[c] = ((keep_mask >> c) & 1u) ? (probs[c] * inv_m) : 0.0f;
    }
    int picked = -1;
    float cdf = 0.0f;
    for (int c = 0; c < N; ++c) {
        if (!(probs[c] > 0.0f)) continue;
        picked = c;
        cdf += probs[c];
        if (u < cdf) break;
    }
    return picked < 0 ? 0 : picked;
}

// Partial NeoX RoPE over first `rotary_dim` (64) dims with `theta = 1e7` (double precision angle reduction!)
__device__ __forceinline__ void dmtp_rope_sincos(int32_t pos, int i, int rotary_dim, float& sine, float& cosine) {
    constexpr double kLnTheta  = 16.11809565095831977;  // ln(1e7)
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double inv     = exp(-static_cast<double>(i) * (2.0 / static_cast<double>(rotary_dim)) * kLnTheta);
    const double angle   = static_cast<double>(pos) * inv;
    const float  reduced = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, &sine, &cosine);
}

// ============================================================================
// 1) Whole-Row RMSNorm -> BF16 (Supports BOTH [H] and FLAT [4*H], 1+w OR plain w!)
// ============================================================================
template <typename InType>
__global__ __launch_bounds__(256, 4)
void dmtp_rmsnorm_bf16_kernel(
    const InType*        __restrict__ x,
    const float*         __restrict__ mult, // Effective FP32 multiplier (1+w for zero-centered, w for conditioner!)
    __nv_bfloat16*       __restrict__ out,
    int32_t n_cols,
    float eps
) {
    __shared__ float red[8];
    const int tid = static_cast<int>(threadIdx.x);
    const InType* row  = x   + static_cast<int64_t>(blockIdx.x) * n_cols;
    __nv_bfloat16* orw = out + static_cast<int64_t>(blockIdx.x) * n_cols;
    const int chunks = n_cols >> 3;

    float sum = 0.0f;
    for (int c = tid; c < chunks; c += 256) {
        float v[8];
        if constexpr (std::is_same_v<InType, __nv_bfloat16>) {
            dmtp_load8_bf16(row + c * 8, v);
        } else {
            dmtp_load8_f32(row + c * 8, v);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) sum = fmaf(v[e], v[e], sum);
    }
    sum = dmtp_warp_sum(sum);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    const float r = rsqrtf(total / static_cast<float>(n_cols) + eps);

    for (int c = tid; c < chunks; c += 256) {
        float v[8];
        if constexpr (std::is_same_v<InType, __nv_bfloat16>) {
            dmtp_load8_bf16(row + c * 8, v);
        } else {
            dmtp_load8_f32(row + c * 8, v);
        }
        const float4 m0 = reinterpret_cast<const float4*>(mult + c * 8)[0];
        const float4 m1 = reinterpret_cast<const float4*>(mult + c * 8)[1];
        uint4 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        ob[0] = __float2bfloat16_rn(v[0] * r * m0.x);
        ob[1] = __float2bfloat16_rn(v[1] * r * m0.y);
        ob[2] = __float2bfloat16_rn(v[2] * r * m0.z);
        ob[3] = __float2bfloat16_rn(v[3] * r * m0.w);
        ob[4] = __float2bfloat16_rn(v[4] * r * m1.x);
        ob[5] = __float2bfloat16_rn(v[5] * r * m1.y);
        ob[6] = __float2bfloat16_rn(v[6] * r * m1.z);
        ob[7] = __float2bfloat16_rn(v[7] * r * m1.w);
        *reinterpret_cast<uint4*>(orw + c * 8) = ov;
    }
}

template <typename InType>
inline void launch_dmtp_rmsnorm_bf16(
    const InType* x, const float* mult, __nv_bfloat16* out,
    int32_t T, int32_t n_cols, float eps, cudaStream_t stream
) {
    if (T <= 0) return;
    dmtp_rmsnorm_bf16_kernel<InType><<<static_cast<unsigned>(T), 256, 0, stream>>>(x, mult, out, n_cols, eps);
}

// Wave Z8-D1 (Rank 4a): Fused partial-sum + RMSNorm (`out = rmsnorm(a + b, mult, eps)`)
// Combines precomputed taps 0..3 projection `a` with post-L39 tap 4 projection `b` in ONE pass!
__global__ __launch_bounds__(256, 4)
void dmtp_add_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float*         __restrict__ mult,
    __nv_bfloat16*       __restrict__ out,
    int32_t n_cols,
    float eps
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* ra  = a   + static_cast<int64_t>(t) * n_cols;
    const __nv_bfloat16* rb  = b   + static_cast<int64_t>(t) * n_cols;
    __nv_bfloat16*       orw = out + static_cast<int64_t>(t) * n_cols;
    __shared__ float red[8];

    const int chunks = n_cols >> 3;
    float sum = 0.0f;
    for (int c = tid; c < chunks; c += 256) {
        float va[8], vb[8];
        dmtp_load8_bf16(ra + c * 8, va);
        dmtp_load8_bf16(rb + c * 8, vb);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = va[e] + vb[e];
            sum = fmaf(v, v, sum);
        }
    }
    sum = dmtp_warp_sum(sum);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    const float r = rsqrtf(total / static_cast<float>(n_cols) + eps);

    for (int c = tid; c < chunks; c += 256) {
        float va[8], vb[8];
        dmtp_load8_bf16(ra + c * 8, va);
        dmtp_load8_bf16(rb + c * 8, vb);
        const float4 m0 = reinterpret_cast<const float4*>(mult + c * 8)[0];
        const float4 m1 = reinterpret_cast<const float4*>(mult + c * 8)[1];
        uint4 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        ob[0] = __float2bfloat16_rn((va[0] + vb[0]) * r * m0.x);
        ob[1] = __float2bfloat16_rn((va[1] + vb[1]) * r * m0.y);
        ob[2] = __float2bfloat16_rn((va[2] + vb[2]) * r * m0.z);
        ob[3] = __float2bfloat16_rn((va[3] + vb[3]) * r * m0.w);
        ob[4] = __float2bfloat16_rn((va[4] + vb[4]) * r * m1.x);
        ob[5] = __float2bfloat16_rn((va[5] + vb[5]) * r * m1.y);
        ob[6] = __float2bfloat16_rn((va[6] + vb[6]) * r * m1.z);
        ob[7] = __float2bfloat16_rn((va[7] + vb[7]) * r * m1.w);
        *reinterpret_cast<uint4*>(orw + c * 8) = ov;
    }
}

inline void launch_dmtp_add_rmsnorm_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* mult, __nv_bfloat16* out,
    int32_t T, int32_t n_cols, float eps, cudaStream_t stream
) {
    if (T <= 0) return;
    dmtp_add_rmsnorm_bf16_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(a, b, mult, out, n_cols, eps);
}

// ============================================================================
// 2) MTP-T1 Broadcast Stream Merge: X_mtp[t, s, d] = bf16(h[t, s, d] + e[t, d])
// ============================================================================
template <typename OutType>
__global__ __launch_bounds__(256, 4)
void mtp_merge_streams_kernel(
    const __nv_bfloat16* __restrict__ h, // [T, 4, H]
    const __nv_bfloat16* __restrict__ e, // [T, H]
    OutType*             __restrict__ X_mtp, // [T, 4, H] (__nv_bfloat16 or float)
    int32_t T,
    int32_t H
) {
    const int32_t stream_h = 4 * H;
    const int32_t chunks_per_tok = stream_h >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * chunks_per_tok) return;

    const int64_t t   = idx / chunks_per_tok;
    const int32_t ch0 = static_cast<int32_t>(idx - t * chunks_per_tok) * 8;
    const int32_t d0  = ch0 % H;

    float hv[8], ev[8];
    dmtp_load8_bf16(h + t * stream_h + ch0, hv);
    dmtp_load8_bf16(e + t * H + d0, ev);

    if constexpr (std::is_same_v<OutType, __nv_bfloat16>) {
        uint4 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(hv[i] + ev[i]);
        *reinterpret_cast<uint4*>(X_mtp + t * stream_h + ch0) = ov;
    } else {
        float o[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = dmtp_bf16_round(hv[i] + ev[i]);
        float4* dst = reinterpret_cast<float4*>(X_mtp + t * stream_h + ch0);
        dst[0] = make_float4(o[0], o[1], o[2], o[3]);
        dst[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
}

template <typename OutType>
inline void launch_mtp_merge_streams(
    const __nv_bfloat16* h, const __nv_bfloat16* e, OutType* X_mtp,
    int32_t T, int32_t H, cudaStream_t stream
) {
    if (T <= 0) return;
    const int64_t items = static_cast<int64_t>(T) * ((4 * H) >> 3);
    const unsigned grid = static_cast<unsigned>((items + 255) / 256);
    mtp_merge_streams_kernel<OutType><<<grid, 256, 0, stream>>>(h, e, X_mtp, T, H);
}

// ============================================================================
// 3) BF16 GEMV (`OUT_FP32`: false -> BF16 for conditioner; true -> FP32 for selector g_proj)
// ============================================================================
template <bool OUT_FP32>
__global__ __launch_bounds__(128, 4)
void dmtp_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K] (K % 8 == 0)
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void*                __restrict__ Y, // [M, N]
    int32_t M, int32_t N, int32_t K
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m    = static_cast<int>(blockIdx.y);
    if (row >= N || m >= M) return;

    const __nv_bfloat16* xr = X + static_cast<int64_t>(m) * K;
    const __nv_bfloat16* wr = W + static_cast<int64_t>(row) * K;
    const int k_vec = K >> 3;
    float acc = 0.0f;
    for (int kv = lane; kv < k_vec; kv += 32) {
        const int off = kv << 3;
        float xv[8], wv[8];
        dmtp_load8_bf16(xr + off, xv);
        dmtp_load8_bf16(wr + off, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(xv[i], wv[i], acc);
    }
    acc = dmtp_warp_sum(acc);
    if (lane == 0) {
        const int64_t out_idx = static_cast<int64_t>(m) * N + row;
        if constexpr (OUT_FP32) {
            static_cast<float*>(Y)[out_idx] = acc;
        } else {
            static_cast<__nv_bfloat16*>(Y)[out_idx] = __float2bfloat16_rn(acc);
        }
    }
}

// Wave Y2a: Fast Blackwell `LDG.256` BF16 GEMV for `K == 256` (`8` rows/CTA, 16T/row, 0 SMEM, 0 barriers, weight reuse across M<=16!)
template <bool OUT_FP32>
__global__ __launch_bounds__(128, 6)
void dmtp_bf16_gemv_k256_y2_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, 256] (32B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, 256] (32B aligned)
    void*                __restrict__ Y, // [M, N]
    int32_t M, int32_t N
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r_loc = tid >> 4; // 0..7
    const int t16   = tid & 15; // 0..15 -> 16 BF16 = 32B -> 16*16 = 256!
    const int row   = static_cast<int>(blockIdx.x) * 8 + r_loc;
    if (row >= N) return;

    const int col = t16 << 4;
    uint4 wa, wb;
    dmtp_ldg256_evict(W + static_cast<int64_t>(row) * 256 + col, wa, wb);
    const auto* w0 = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const auto* w1 = reinterpret_cast<const __nv_bfloat162*>(&wb);

    for (int m = 0; m < M; ++m) {
        uint4 xa, xb;
        dmtp_ldg256_cached(X + static_cast<int64_t>(m) * 256 + col, xa, xb);
        const auto* x0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const auto* x1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w0[i]);
            const float2 xf = __bfloat1622float2(x0[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w1[i]);
            const float2 xf = __bfloat1622float2(x1[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off, 16);
        if (t16 == 0) {
            const int64_t out_idx = static_cast<int64_t>(m) * N + row;
            if constexpr (OUT_FP32) {
                static_cast<float*>(Y)[out_idx] = acc;
            } else {
                static_cast<__nv_bfloat16*>(Y)[out_idx] = __float2bfloat16_rn(acc);
            }
        }
    }
}

// Wave Y2a: Multi-M Weight-Reusing Blackwell `LDG.256` BF16 GEMV (`1` row/CTA -> `N` CTAs, `128T` = `2048` elems/pass!)
// Reads cold `W[N, K]` ONCE across up to `M_MAX` tokens (eliminating 14x redundant HBM reads for selector `g_proj`!), 0B spills!
template <bool OUT_FP32, int M_MAX>
__global__ __launch_bounds__(128, 6)
void dmtp_bf16_gemv_multi_m_y2_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K] (K % 16 == 0, 32B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (32B aligned)
    void*                __restrict__ Y, // [M, N]
    int32_t M, int32_t N, int32_t K
) {
    const int row    = static_cast<int>(blockIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * M_MAX;
    if (row >= N || m_base >= M) return;
    const int m_cnt  = min(M_MAX, M - m_base);
    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    const __nv_bfloat16* wr = W + static_cast<int64_t>(row) * K;
    for (int k0 = 0; k0 < K; k0 += 2048) {
        const int col = k0 + (tid << 4);
        if (col < K) {
            uint4 wa, wb;
            dmtp_ldg256_cached(wr + col, wa, wb);
            const auto* w0 = reinterpret_cast<const __nv_bfloat162*>(&wa);
            const auto* w1 = reinterpret_cast<const __nv_bfloat162*>(&wb);
            float2 wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wf[i]     = __bfloat1622float2(w0[i]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) wf[i + 4] = __bfloat1622float2(w1[i]);
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (mi < m_cnt) {
                    uint4 xa, xb;
                    dmtp_ldg256_cached(X + static_cast<int64_t>(m_base + mi) * K + col, xa, xb);
                    const auto* x0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const auto* x1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    float a = acc[mi];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf = __bfloat1622float2(x0[i]);
                        a = fmaf(wf[i].x, xf.x, fmaf(wf[i].y, xf.y, a));
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf = __bfloat1622float2(x1[i]);
                        a = fmaf(wf[i + 4].x, xf.x, fmaf(wf[i + 4].y, xf.y, a));
                    }
                    acc[mi] = a;
                }
            }
        }
    }

    __shared__ float sh_red[4][M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < m_cnt) {
            const float ws = dmtp_warp_sum(acc[mi]);
            if (lane == 0) sh_red[warp][mi] = ws;
        }
    }
    __syncthreads();
    if (tid < m_cnt) {
        const float tot = (sh_red[0][tid] + sh_red[1][tid]) + (sh_red[2][tid] + sh_red[3][tid]);
        const int64_t out_idx = static_cast<int64_t>(m_base + tid) * N + row;
        if constexpr (OUT_FP32) {
            static_cast<float*>(Y)[out_idx] = tot;
        } else {
            static_cast<__nv_bfloat16*>(Y)[out_idx] = __float2bfloat16_rn(tot);
        }
    }
}

// Wave Y2a: 0-SMEM, 0-Barrier 2-Token-Per-Warp Blackwell `LDG.256` BF16 GEMV for `M >= 2, K >= 512`
//   - 4 warps/CTA (4 output rows/CTA), each warp processes 2 rows of X (`m0, m1`) reusing cold `W` in registers!
//   - Cuts HBM/L2 `W` traffic & CTA count in HALF vs baseline while eliminating all SMEM & CTA barriers (0B spills!).
template <bool OUT_FP32>
__global__ __launch_bounds__(128, 6)
void dmtp_bf16_gemv_warp2m_y2_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K] (K % 16 == 0, 32B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (32B aligned)
    void*                __restrict__ Y, // [M, N]
    int32_t M, int32_t N, int32_t K
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m0   = static_cast<int>(blockIdx.y) * 2;
    if (row >= N || m0 >= M) return;
    const bool has_m1 = (m0 + 1 < M);

    const __nv_bfloat16* wr  = W + static_cast<int64_t>(row) * K;
    const __nv_bfloat16* xr0 = X + static_cast<int64_t>(m0) * K;
    const __nv_bfloat16* xr1 = has_m1 ? (xr0 + K) : xr0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int col = lane << 4; col < K; col += 512) {
        uint4 wa, wb, x0a, x0b;
        dmtp_ldg256_cached(wr + col, wa, wb);
        dmtp_ldg256_cached(xr0 + col, x0a, x0b);
        const auto* w0 = reinterpret_cast<const __nv_bfloat162*>(&wa);
        const auto* w1 = reinterpret_cast<const __nv_bfloat162*>(&wb);
        const auto* a0 = reinterpret_cast<const __nv_bfloat162*>(&x0a);
        const auto* a1 = reinterpret_cast<const __nv_bfloat162*>(&x0b);
        if (has_m1) {
            uint4 x1a, x1b;
            dmtp_ldg256_cached(xr1 + col, x1a, x1b);
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&x1a);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1b);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf  = __bfloat1622float2(w0[i]);
                const float2 xf0 = __bfloat1622float2(a0[i]);
                const float2 xf1 = __bfloat1622float2(b0[i]);
                acc0 = fmaf(wf.x, xf0.x, fmaf(wf.y, xf0.y, acc0));
                acc1 = fmaf(wf.x, xf1.x, fmaf(wf.y, xf1.y, acc1));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf  = __bfloat1622float2(w1[i]);
                const float2 xf0 = __bfloat1622float2(a1[i]);
                const float2 xf1 = __bfloat1622float2(b1[i]);
                acc0 = fmaf(wf.x, xf0.x, fmaf(wf.y, xf0.y, acc0));
                acc1 = fmaf(wf.x, xf1.x, fmaf(wf.y, xf1.y, acc1));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf  = __bfloat1622float2(w0[i]);
                const float2 xf0 = __bfloat1622float2(a0[i]);
                acc0 = fmaf(wf.x, xf0.x, fmaf(wf.y, xf0.y, acc0));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf  = __bfloat1622float2(w1[i]);
                const float2 xf0 = __bfloat1622float2(a1[i]);
                acc0 = fmaf(wf.x, xf0.x, fmaf(wf.y, xf0.y, acc0));
            }
        }
    }
    acc0 = dmtp_warp_sum(acc0);
    if (has_m1) acc1 = dmtp_warp_sum(acc1);
    if (lane == 0) {
        const int64_t idx0 = static_cast<int64_t>(m0) * N + row;
        if constexpr (OUT_FP32) {
            static_cast<float*>(Y)[idx0] = acc0;
            if (has_m1) static_cast<float*>(Y)[idx0 + N] = acc1;
        } else {
            static_cast<__nv_bfloat16*>(Y)[idx0] = __float2bfloat16_rn(acc0);
            if (has_m1) static_cast<__nv_bfloat16*>(Y)[idx0 + N] = __float2bfloat16_rn(acc1);
        }
    }
}

template <bool OUT_FP32>
inline void launch_dmtp_bf16_gemv(
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool aligned32 = (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 31ULL) == 0ULL);
    if (dmtp_gemv_y2_enabled() && aligned32 && ((K & 15) == 0)) {
        if (K == 256 && M <= 16) {
            dmtp_bf16_gemv_k256_y2_kernel<OUT_FP32><<<static_cast<unsigned>((N + 7) / 8), 128, 0, stream>>>(
                X, W, Y, M, N);
            return;
        }
        if (K >= 512) {
            if (M == 1) {
                dmtp_bf16_gemv_multi_m_y2_kernel<OUT_FP32, 1><<<dim3(static_cast<unsigned>(N), 1u), 128, 0, stream>>>(
                    X, W, Y, M, N, K);
            } else {
                dmtp_bf16_gemv_warp2m_y2_kernel<OUT_FP32><<<dim3(static_cast<unsigned>((N + 3) / 4), static_cast<unsigned>((M + 1) / 2)), 128, 0, stream>>>(
                    X, W, Y, M, N, K);
            }
            return;
        }
    }
    dmtp_bf16_gemv_kernel<OUT_FP32><<<dim3(static_cast<unsigned>((N + 3) / 4), static_cast<unsigned>(M)), 128, 0, stream>>>(
        X, W, Y, M, N, K);
}

// MTP prefix conditioner: `delta = bf16(proj(bf16(down(bf16(rmsnorm(h_mtp, PLAIN w))))))` (NO activation!)
inline void launch_mtp_prefix_conditioner(
    const __nv_bfloat16* h_mtp,      // [1, H]
    const float*         norm_w,     // [H] PLAIN w (NOT 1+w!)
    const __nv_bfloat16* w_down,     // [R_cond, H]
    const __nv_bfloat16* w_proj,     // [H, R_cond]
    __nv_bfloat16*       tmp_norm,   // [1, H]
    __nv_bfloat16*       tmp_r,      // [1, R_cond]
    __nv_bfloat16*       delta_out,  // [1, H]
    int32_t H, int32_t R_cond, float eps, cudaStream_t stream
) {
    launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(h_mtp, norm_w, tmp_norm, 1, H, eps, stream);
    launch_dmtp_bf16_gemv<false>(tmp_norm, w_down, tmp_r, 1, R_cond, H, stream);
    launch_dmtp_bf16_gemv<false>(tmp_r, w_proj, delta_out, 1, H, R_cond, stream);
}

// ============================================================================
// 4) DMTP Block Embedding: `[anchor, bf16(embed[T1] + delta), 248281..248286]` -> 4 Streams
//    Supports `n_branches = 1` (`B=8`) or `n_branches = 2` (`2xB=8 = 16`, branch 1 uses `t1_alt_dev`!)
// ============================================================================
template <typename SType>
__global__ __launch_bounds__(256, 4)
void dmtp_embed_block_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [V, H]
    const int32_t*       __restrict__ anchor_dev,  // [1]
    const int32_t*       __restrict__ t1_dev,      // [1]
    const __nv_bfloat16* __restrict__ delta,       // [H]
    SType*               __restrict__ S,           // [n_branches * B_branch, 4, H]
    int32_t H,
    int32_t mask_base,
    int32_t B_branch,
    const int32_t*       __restrict__ t1_alt_dev   // nullable [1] for branch 1
) {
    const int row_idx = static_cast<int>(blockIdx.x); // 0..B_total-1
    const int br      = (B_branch > 0) ? (row_idx / B_branch) : 0;
    const int s       = row_idx - br * B_branch;      // 0..B_branch-1 within branch
    const int tid     = static_cast<int>(threadIdx.x);
    const int32_t t1_tok = (br >= 1 && t1_alt_dev != nullptr) ? *t1_alt_dev : *t1_dev;
    const int32_t tok = (s == 0) ? *anchor_dev : ((s == 1) ? t1_tok : (mask_base + s - 1));
    const int chunks = H >> 3;

    for (int c = tid; c < chunks; c += 256) {
        const int off = c << 3;
        float ev[8];
        dmtp_load8_bf16(embed_table + static_cast<int64_t>(tok) * H + off, ev);
        if (s == 1 && delta != nullptr) {
            float dv[8];
            dmtp_load8_bf16(delta + off, dv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ev[i] = dmtp_bf16_round(ev[i] + dv[i]);
        }
        SType* row = S + static_cast<int64_t>(row_idx) * 4 * H + off;
        if constexpr (std::is_same_v<SType, __nv_bfloat16>) {
            uint4 ov;
            auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(ev[i]);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                *reinterpret_cast<uint4*>(row + static_cast<int64_t>(st) * H) = ov;
            }
        } else {
            const float4 f0 = make_float4(ev[0], ev[1], ev[2], ev[3]);
            const float4 f1 = make_float4(ev[4], ev[5], ev[6], ev[7]);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                float4* dst = reinterpret_cast<float4*>(row + static_cast<int64_t>(st) * H);
                dst[0] = f0;
                dst[1] = f1;
            }
        }
    }
}

// Wave W2: 64-CTA (`dim3(B_total, 4), 256`) Embed Block + Fused Bit-Exact Per-Stream RMSNorm + Per-256 `X_h16/X_sc/inv_rms`
__global__ __launch_bounds__(256, 4)
void dmtp_embed_block_hcnorm_w2_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [V, 2048]
    const int32_t*       __restrict__ anchor_dev,  // [1]
    const int32_t*       __restrict__ t1_dev,      // [1]
    const __nv_bfloat16* __restrict__ delta,       // [2048]
    __nv_bfloat16*       __restrict__ S,           // [B_total, 4, 2048]
    const float*         __restrict__ next_gamma,  // [4, 2048] FP32
    __half*              __restrict__ X_h16,       // [B_total, 8192] FP16
    float*               __restrict__ X_sc,        // [B_total, 32] FP32
    float*               __restrict__ inv_rms_out, // [B_total, 4] FP32
    int32_t mask_base,
    int32_t B_branch,
    const int32_t*       __restrict__ t1_alt_dev,
    float eps
) {
    constexpr int H  = kHidden; // 2048
    constexpr int H4 = kStreamHidden; // 8192
    const int row_idx = static_cast<int>(blockIdx.x);
    const int st      = static_cast<int>(blockIdx.y); // 0..3
    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp    = tid >> 5;                      // 0..7 (exact 256-elem chunk!)
    const int lane    = tid & 31;
    const int off     = tid << 3;                      // 0..2040

    const int br = (B_branch > 0) ? (row_idx / B_branch) : 0;
    const int s  = row_idx - br * B_branch;
    const int32_t t1_tok = (br >= 1 && t1_alt_dev != nullptr) ? *t1_alt_dev : *t1_dev;
    const int32_t tok = (s == 0) ? *anchor_dev : ((s == 1) ? t1_tok : (mask_base + s - 1));

    float ev[8];
    dmtp_load8_bf16(embed_table + static_cast<int64_t>(tok) * H + off, ev);
    if (s == 1 && delta != nullptr) {
        float dv[8];
        dmtp_load8_bf16(delta + off, dv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ev[i] = dmtp_bf16_round(ev[i] + dv[i]);
    }

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(ev[0], ev[1]);
    ob[1] = __floats2bfloat162_rn(ev[2], ev[3]);
    ob[2] = __floats2bfloat162_rn(ev[4], ev[5]);
    ob[3] = __floats2bfloat162_rn(ev[6], ev[7]);
    *reinterpret_cast<uint4*>(S + static_cast<int64_t>(row_idx) * H4 + static_cast<int64_t>(st) * H + off) = ov;

    // 0-ULP bit-exact RMSNorm matching `dmtp_hc_s1_fast2_kernel` (32-FMA ss_tok -> shfl_down -> s0+s1)!
    __shared__ alignas(16) uint4 s_u4[8][32];
    __shared__ float s_half[2];
    s_u4[warp][lane] = ov;
    __syncthreads();
    if (warp == 0 || warp == 4) {
        const int b = warp;
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4 r = s_u4[b + p][lane];
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&r);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 xf = __bfloat1622float2(xv[q]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) s_half[b >> 2] = ss;
    }
    __syncthreads();
    if (tid == 0) inv_rms_out[static_cast<int64_t>(row_idx) * 4 + st] = rsqrtf((s_half[0] + s_half[1]) * (1.0f / static_cast<float>(H)) + eps);

    const float* gptr = next_gamma + static_cast<int64_t>(st) * H + off;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gptr));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gptr + 4));
    float xn[8];
    xn[0] = ev[0] * g0.x; xn[1] = ev[1] * g0.y;
    xn[2] = ev[2] * g0.z; xn[3] = ev[3] * g0.w;
    xn[4] = ev[4] * g1.x; xn[5] = ev[5] * g1.y;
    xn[6] = ev[6] * g1.z; xn[7] = ev[7] * g1.w;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(xn[0]), fabsf(xn[1])), fmaxf(fabsf(xn[2]), fabsf(xn[3]))),
                       fmaxf(fmaxf(fabsf(xn[4]), fabsf(xn[5])), fmaxf(fabsf(xn[6]), fabsf(xn[7]))));
    amax = dmtp_warp_max(amax);
    const float xsc     = (amax > 1e-12f) ? (amax * 0.0625f) : 0.0f;
    const float inv_xsc = (amax > 1e-12f) ? (16.0f * __frcp_rn(amax)) : 0.0f;
    if (lane == 0) X_sc[static_cast<int64_t>(row_idx) * 32 + st * 8 + warp] = xsc;

    uint4 hv;
    auto* hb = reinterpret_cast<__half2*>(&hv);
    hb[0] = __floats2half2_rn(xn[0] * inv_xsc, xn[1] * inv_xsc);
    hb[1] = __floats2half2_rn(xn[2] * inv_xsc, xn[3] * inv_xsc);
    hb[2] = __floats2half2_rn(xn[4] * inv_xsc, xn[5] * inv_xsc);
    hb[3] = __floats2half2_rn(xn[6] * inv_xsc, xn[7] * inv_xsc);
    *reinterpret_cast<uint4*>(X_h16 + static_cast<int64_t>(row_idx) * H4 + static_cast<int64_t>(st) * H + off) = hv;
}

template <typename SType>
inline void launch_dmtp_embed_block(
    const __nv_bfloat16* embed_table, const int32_t* anchor_dev, const int32_t* t1_dev,
    const __nv_bfloat16* delta, SType* S, int32_t B_total, int32_t H, int32_t mask_base, cudaStream_t stream,
    int32_t B_branch = 0, const int32_t* t1_alt_dev = nullptr,
    const float* next_gamma = nullptr, __half* X_h16 = nullptr, float* X_sc = nullptr, float* inv_rms_out = nullptr,
    float eps = kDmtpEps
) {
    if (B_total <= 0) return;
    const int32_t eff_b = (B_branch > 0) ? B_branch : B_total;
    if constexpr (std::is_same_v<SType, __nv_bfloat16>) {
        if (next_gamma != nullptr && X_h16 != nullptr && X_sc != nullptr && inv_rms_out != nullptr && H == kHidden) {
            dmtp_embed_block_hcnorm_w2_kernel<<<dim3(static_cast<unsigned>(B_total), 4u), 256, 0, stream>>>(
                embed_table, anchor_dev, t1_dev, delta, S, next_gamma, X_h16, X_sc, inv_rms_out, mask_base, eff_b, t1_alt_dev, eps);
            return;
        }
    }
    dmtp_embed_block_kernel<SType><<<static_cast<unsigned>(B_total), 256, 0, stream>>>(
        embed_table, anchor_dev, t1_dev, delta, S, H, mask_base, eff_b, t1_alt_dev);
}

// ============================================================================
// 5) DFlash2 Dynamic Grouped 2-Tap Convolution (`k=2, g=16`) — Prepare & Finish+Combine
//    Supports `n_branches` independent blocks (`B_branch` rows/branch, ZERO cross-branch bleed!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dflash_conv_prepare_kernel(
    const __nv_bfloat16* __restrict__ x,           // [B_total, H]
    const __nv_bfloat16* __restrict__ proj_out,    // [B_total, 4*G] ([side=2][tap=2][G=H/16])
    const __nv_bfloat16* __restrict__ base_kernel, // [4, H] ([side=2][tap=2][H])
    __nv_bfloat16*       __restrict__ y_out,       // [B_total, H]
    int32_t H,
    int32_t B_branch
) {
    const int t = static_cast<int>(blockIdx.x);
    const int s = (B_branch > 0) ? (t % B_branch) : t;
    const int tid = static_cast<int>(threadIdx.x);
    const int G = H >> 4; // group_size = 16
    const int chunks = H >> 3;
    const __nv_bfloat16* proj_row = proj_out + static_cast<int64_t>(t) * (4 * G);

    for (int c = tid; c < chunks; c += 256) {
        const int g = c >> 1; // 8 elems/chunk -> 2 chunks per 16-elem group
        const int off = c << 3;
        const float d0 = __bfloat162float(proj_row[0 * G + g]);
        const float d1 = __bfloat162float(proj_row[1 * G + g]);

        float b0[8], b1[8], x0[8], x1[8];
        dmtp_load8_bf16(base_kernel + 0 * H + off, b0);
        dmtp_load8_bf16(base_kernel + 1 * H + off, b1);
        dmtp_load8_bf16(x + static_cast<int64_t>(t) * H + off, x0);
        if (s >= 1) dmtp_load8_bf16(x + static_cast<int64_t>(t - 1) * H + off, x1);

        uint4 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = (b0[i] + d0) * x0[i];
            if (s >= 1) acc = fmaf(b1[i] + d1, x1[i], acc);
            ob[i] = __float2bfloat16_rn(acc);
        }
        *reinterpret_cast<uint4*>(y_out + static_cast<int64_t>(t) * H + off) = ov;
    }
}

inline void launch_dflash_conv_prepare(
    const __nv_bfloat16* x, const __nv_bfloat16* proj_out, const __nv_bfloat16* base_kernel,
    __nv_bfloat16* y_out, int32_t B_total, int32_t H, cudaStream_t stream, int32_t B_branch = 0
) {
    if (B_total <= 0) return;
    const int32_t eff_b = (B_branch > 0) ? B_branch : B_total;
    dflash_conv_prepare_kernel<<<static_cast<unsigned>(B_total), 256, 0, stream>>>(
        x, proj_out, base_kernel, y_out, H, eff_b);
}

// Side-1 conv + BF16 round + optional clip (`0` attn, `1000` mlp) + HC stream combine:
//   INJ_PRESIGMOID == false -> direct injection (`gs[s] = inj[t, s]`)
//   INJ_PRESIGMOID == true  -> `optc` `hc_fused_bf16.cuh` convention (`gs[s] = 2 * sigmoid(inj[t, s])`)
template <typename SType, bool INJ_PRESIGMOID = false>
__global__ __launch_bounds__(256, 4)
void dmtp_conv_finish_combine_kernel(
    const __nv_bfloat16* __restrict__ sub_out,     // [B_total, H]
    const __nv_bfloat16* __restrict__ proj_out,    // [B_total, 4*G]
    const __nv_bfloat16* __restrict__ base_kernel, // [4, H]
    const float*         __restrict__ inj,         // [B_total, 4]
    float clip,
    SType*               __restrict__ S,           // [B_total, 4, H]
    int32_t H,
    int32_t B_branch
) {
    const int t = static_cast<int>(blockIdx.x);
    const int s = (B_branch > 0) ? (t % B_branch) : t;
    const int tid = static_cast<int>(threadIdx.x);
    const int G = H >> 4;
    const int chunks = H >> 3;
    const __nv_bfloat16* proj_row = proj_out + static_cast<int64_t>(t) * (4 * G);

    const float4 gates = reinterpret_cast<const float4*>(inj)[t];
    float gs[4];
    if constexpr (INJ_PRESIGMOID) {
        gs[0] = 2.0f / (1.0f + __expf(-gates.x));
        gs[1] = 2.0f / (1.0f + __expf(-gates.y));
        gs[2] = 2.0f / (1.0f + __expf(-gates.z));
        gs[3] = 2.0f / (1.0f + __expf(-gates.w));
    } else {
        gs[0] = gates.x; gs[1] = gates.y; gs[2] = gates.z; gs[3] = gates.w;
    }

    for (int c = tid; c < chunks; c += 256) {
        const int g = c >> 1;
        const int off = c << 3;
        const float d0 = __bfloat162float(proj_row[2 * G + g]);
        const float d1 = __bfloat162float(proj_row[3 * G + g]);

        float b0[8], b1[8], x0[8], x1[8];
        dmtp_load8_bf16(base_kernel + 2 * H + off, b0);
        dmtp_load8_bf16(base_kernel + 3 * H + off, b1);
        dmtp_load8_bf16(sub_out + static_cast<int64_t>(t) * H + off, x0);
        if (s >= 1) dmtp_load8_bf16(sub_out + static_cast<int64_t>(t - 1) * H + off, x1);

        float a[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = (b0[i] + d0) * x0[i];
            if (s >= 1) acc = fmaf(b1[i] + d1, x1[i], acc);
            a[i] = dmtp_bf16_round(acc);
            if (clip > 0.0f) a[i] = fminf(fmaxf(a[i], -clip), clip);
        }

        SType* row = S + static_cast<int64_t>(t) * 4 * H + off;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            if constexpr (std::is_same_v<SType, __nv_bfloat16>) {
                float sv[8];
                dmtp_load8_bf16(row + static_cast<int64_t>(st) * H, sv);
                uint4 ov;
                auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
                #pragma unroll
                for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(fmaf(a[i], gs[st], sv[i]));
                *reinterpret_cast<uint4*>(row + static_cast<int64_t>(st) * H) = ov;
            } else {
                float4* p = reinterpret_cast<float4*>(row + static_cast<int64_t>(st) * H);
                float4 u = p[0], v = p[1];
                u.x = fmaf(a[0], gs[st], u.x); u.y = fmaf(a[1], gs[st], u.y);
                u.z = fmaf(a[2], gs[st], u.z); u.w = fmaf(a[3], gs[st], u.w);
                v.x = fmaf(a[4], gs[st], v.x); v.y = fmaf(a[5], gs[st], v.y);
                v.z = fmaf(a[6], gs[st], v.z); v.w = fmaf(a[7], gs[st], v.w);
                p[0] = u; p[1] = v;
            }
        }
    }
}

// Wave W2: 64-CTA (`dim3(B_total, 4), 256`, 4x higher SM parallelism!) Conv Finish+Combine + Fused Bit-Exact Next-HC RMSNorm!
template <bool INJ_PRESIGMOID = true>
__global__ __launch_bounds__(256, 4)
void dmtp_conv_finish_combine_hcnorm_w2_kernel(
    const __nv_bfloat16* __restrict__ sub_out,     // [B_total, 2048]
    const __nv_bfloat16* __restrict__ proj_out,    // [B_total, 512]
    const __nv_bfloat16* __restrict__ base_kernel, // [4, 2048]
    const float*         __restrict__ inj,         // [B_total, 4]
    float clip,
    __nv_bfloat16*       __restrict__ S,           // [B_total, 4, 2048]
    const float*         __restrict__ next_gamma,  // nullable [4, 2048] FP32
    __half*              __restrict__ X_h16,       // nullable [B_total, 8192] FP16
    float*               __restrict__ X_sc,        // nullable [B_total, 32] FP32
    float*               __restrict__ inv_rms_out, // nullable [B_total, 4] FP32
    int32_t B_branch,
    float eps
) {
    constexpr int H  = kHidden;       // 2048
    constexpr int H4 = kStreamHidden; // 8192
    constexpr int G  = H >> 4;        // 128

    const int t    = static_cast<int>(blockIdx.x);
    const int st   = static_cast<int>(blockIdx.y); // 0..3
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7 (exact 256-elem chunk!)
    const int lane = tid & 31;
    const int s    = (B_branch > 0) ? (t % B_branch) : t;
    const int g    = tid >> 1;
    const int off  = tid << 3;

    const float gate = __ldg(inj + static_cast<int64_t>(t) * 4 + st);
    const float gs   = INJ_PRESIGMOID ? (2.0f / (1.0f + __expf(-gate))) : gate;

    const __nv_bfloat16* proj_row = proj_out + static_cast<int64_t>(t) * (4 * G);
    const float d0 = __bfloat162float(__ldg(proj_row + 2 * G + g));
    const float d1 = __bfloat162float(__ldg(proj_row + 3 * G + g));

    float b0[8], b1[8], x0[8], x1[8];
    dmtp_load8_bf16(base_kernel + 2 * H + off, b0);
    dmtp_load8_bf16(base_kernel + 3 * H + off, b1);
    dmtp_load8_bf16(sub_out + static_cast<int64_t>(t) * H + off, x0);
    if (s >= 1) dmtp_load8_bf16(sub_out + static_cast<int64_t>(t - 1) * H + off, x1);

    float a[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (b0[i] + d0) * x0[i];
        if (s >= 1) acc = fmaf(b1[i] + d1, x1[i], acc);
        a[i] = dmtp_bf16_round(acc);
        if (clip > 0.0f) a[i] = fminf(fmaxf(a[i], -clip), clip);
    }

    __nv_bfloat16* s_ptr = S + static_cast<int64_t>(t) * H4 + static_cast<int64_t>(st) * H + off;
    float sv[8];
    dmtp_load8_bf16(s_ptr, sv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) sv[i] = dmtp_bf16_round(fmaf(a[i], gs, sv[i]));

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(sv[0], sv[1]);
    ob[1] = __floats2bfloat162_rn(sv[2], sv[3]);
    ob[2] = __floats2bfloat162_rn(sv[4], sv[5]);
    ob[3] = __floats2bfloat162_rn(sv[6], sv[7]);
    *reinterpret_cast<uint4*>(s_ptr) = ov;

    if (next_gamma == nullptr) return;

    // 0-ULP bit-exact RMSNorm matching `dmtp_hc_s1_fast2_kernel` (32-FMA ss_tok -> shfl_down -> s0+s1)!
    __shared__ alignas(16) uint4 s_u4[8][32];
    __shared__ float s_half[2];
    s_u4[warp][lane] = ov;
    __syncthreads();
    if (warp == 0 || warp == 4) {
        const int b = warp;
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4 r = s_u4[b + p][lane];
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&r);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 xf = __bfloat1622float2(xv[q]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) s_half[b >> 2] = ss;
    }
    __syncthreads();
    if (tid == 0) inv_rms_out[static_cast<int64_t>(t) * 4 + st] = rsqrtf((s_half[0] + s_half[1]) * (1.0f / static_cast<float>(H)) + eps);

    const float* gptr = next_gamma + static_cast<int64_t>(st) * H + off;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gptr));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gptr + 4));
    float xn[8];
    xn[0] = sv[0] * g0.x; xn[1] = sv[1] * g0.y;
    xn[2] = sv[2] * g0.z; xn[3] = sv[3] * g0.w;
    xn[4] = sv[4] * g1.x; xn[5] = sv[5] * g1.y;
    xn[6] = sv[6] * g1.z; xn[7] = sv[7] * g1.w;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(xn[0]), fabsf(xn[1])), fmaxf(fabsf(xn[2]), fabsf(xn[3]))),
                       fmaxf(fmaxf(fabsf(xn[4]), fabsf(xn[5])), fmaxf(fabsf(xn[6]), fabsf(xn[7]))));
    amax = dmtp_warp_max(amax);
    const float xsc     = (amax > 1e-12f) ? (amax * 0.0625f) : 0.0f;
    const float inv_xsc = (amax > 1e-12f) ? (16.0f * __frcp_rn(amax)) : 0.0f;
    if (lane == 0) X_sc[static_cast<int64_t>(t) * 32 + st * 8 + warp] = xsc;

    uint4 hv;
    auto* hb = reinterpret_cast<__half2*>(&hv);
    hb[0] = __floats2half2_rn(xn[0] * inv_xsc, xn[1] * inv_xsc);
    hb[1] = __floats2half2_rn(xn[2] * inv_xsc, xn[3] * inv_xsc);
    hb[2] = __floats2half2_rn(xn[4] * inv_xsc, xn[5] * inv_xsc);
    hb[3] = __floats2half2_rn(xn[6] * inv_xsc, xn[7] * inv_xsc);
    *reinterpret_cast<uint4*>(X_h16 + static_cast<int64_t>(t) * H4 + static_cast<int64_t>(st) * H + off) = hv;
}

template <typename SType, bool INJ_PRESIGMOID = false>
inline void launch_dmtp_conv_finish_combine(
    const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out, const __nv_bfloat16* base_kernel,
    const float* inj, float clip, SType* S, int32_t B_total, int32_t H, cudaStream_t stream, int32_t B_branch = 0,
    const float* next_gamma = nullptr, __half* X_h16 = nullptr, float* X_sc = nullptr, float* inv_rms_out = nullptr,
    float eps = kDmtpEps
) {
    if (B_total <= 0) return;
    const int32_t eff_b = (B_branch > 0) ? B_branch : B_total;
    if constexpr (std::is_same_v<SType, __nv_bfloat16>) {
        if ((next_gamma != nullptr || dmtp_draft_w2_enabled()) && H == kHidden) {
            dmtp_conv_finish_combine_hcnorm_w2_kernel<INJ_PRESIGMOID><<<dim3(static_cast<unsigned>(B_total), 4u), 256, 0, stream>>>(
                sub_out, proj_out, base_kernel, inj, clip, S, next_gamma, X_h16, X_sc, inv_rms_out, eff_b, eps);
            return;
        }
    }
    dmtp_conv_finish_combine_kernel<SType, INJ_PRESIGMOID><<<static_cast<unsigned>(B_total), 256, 0, stream>>>(
        sub_out, proj_out, base_kernel, inj, clip, S, H, eff_b);
}

// ============================================================================
// 6) DMTP Context K/V Write & Block Q/K Norm + Partial RoPE (`D=256`, `rotary_dim=64`)
// ============================================================================
__device__ __forceinline__ void dmtp_norm_rope_256(
    const __nv_bfloat16* __restrict__ src,
    const float*         __restrict__ w, // FP32 1+w [256]
    int32_t pos,
    float* red,
    float* xs,
    float& y0,
    float& y1
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 128]);
    const float ss = dmtp_warp_sum(x0 * x0 + x1 * x1);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 256.0f) + kDmtpEps);
    xs[tid]       = dmtp_bf16_round(x0 * rstd * w[tid]);
    xs[tid + 128] = dmtp_bf16_round(x1 * rstd * w[tid + 128]);
    __syncthreads();
    float y = xs[tid];
    if (tid < kDmtpRotaryDim) {
        constexpr int half = kDmtpRotaryDim >> 1;
        float s, c;
        dmtp_rope_sincos(pos, tid & (half - 1), kDmtpRotaryDim, s, c);
        y = (tid < half) ? (xs[tid] * c - xs[tid + half] * s) : (xs[tid] * c + xs[tid - half] * s);
    }
    y0 = y;
    y1 = xs[tid + 128];
}

__device__ __forceinline__ void dmtp_store_fp8_head_256(
    float y0, float y1, uint8_t* __restrict__ dst, float* __restrict__ scale_out, float* red
) {
    const int tid = static_cast<int>(threadIdx.x);
    const float m = dmtp_warp_max(fmaxf(fabsf(y0), fabsf(y1)));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    const float amax  = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = 1.0f / scale;
    dst[tid]       = __nv_fp8_e4m3(y0 * inv_s).__x;
    dst[tid + 128] = __nv_fp8_e4m3(y1 * inv_s).__x;
    if (tid == 0) *scale_out = scale;
}

__global__ __launch_bounds__(128, 4)
void dmtp_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_raw,          // [rows, 2*512]
    const float*         __restrict__ k_norm,          // [256] (1+w)
    const int32_t*       __restrict__ pos0_dev,        // nullable -> use pos0_host
    const int32_t*       __restrict__ valid_count_dev, // nullable -> all rows valid
    int32_t min_row,
    int32_t pos0_host,
    int32_t cache_mask,
    __nv_bfloat16*       __restrict__ k_cache,
    __nv_bfloat16*       __restrict__ v_cache,
    float*               __restrict__ fp8_scales       // nullable -> BF16 cache; non-null -> E4M3 [slots][4]
) {
    const int t = static_cast<int>(blockIdx.x) + min_row;
    if (valid_count_dev != nullptr && t >= *valid_count_dev) return;
    const int32_t pos  = (pos0_dev ? *pos0_dev : pos0_host) + t;
    const int32_t slot = pos & cache_mask;
    const int head = static_cast<int>(blockIdx.y); // 0,1 K; 2,3 V
    const int tid  = static_cast<int>(threadIdx.x);

    const __nv_bfloat16* row = kv_raw + static_cast<int64_t>(t - min_row) * (2 * kDmtpKvDim);
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];

    if (head >= kDmtpKvHeads) {
        const int vh = head - kDmtpKvHeads;
        const __nv_bfloat16* src = row + kDmtpKvDim + vh * kDmtpHeadDim;
        const int64_t off = static_cast<int64_t>(slot) * kDmtpKvDim + vh * kDmtpHeadDim;
        if (fp8_scales != nullptr) {
            dmtp_store_fp8_head_256(
                __bfloat162float(src[tid]), __bfloat162float(src[tid + 128]),
                reinterpret_cast<uint8_t*>(v_cache) + off,
                fp8_scales + static_cast<int64_t>(slot) * 4 + 2 + vh, red);
            return;
        }
        v_cache[off + tid]       = src[tid];
        v_cache[off + tid + 128] = src[tid + 128];
        return;
    }

    const int64_t off = static_cast<int64_t>(slot) * kDmtpKvDim + head * kDmtpHeadDim;
    float y0, y1;
    dmtp_norm_rope_256(row + head * kDmtpHeadDim, k_norm, pos, red, xs, y0, y1);
    if (fp8_scales != nullptr) {
        dmtp_store_fp8_head_256(
            dmtp_bf16_round(y0), dmtp_bf16_round(y1),
            reinterpret_cast<uint8_t*>(k_cache) + off,
            fp8_scales + static_cast<int64_t>(slot) * 4 + head, red);
        return;
    }
    k_cache[off + tid]       = __float2bfloat16_rn(y0);
    k_cache[off + tid + 128] = __float2bfloat16_rn(y1);
}

inline void launch_dmtp_ctx_kv_write(
    const __nv_bfloat16* kv_raw, const float* k_norm,
    const int32_t* pos0_dev, const int32_t* valid_count_dev,
    int32_t T, int32_t min_row, int32_t pos0_host, int32_t cache_mask,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, cudaStream_t stream,
    float* fp8_scales = nullptr
) {
    const int32_t rows = T - min_row;
    if (rows <= 0) return;
    dmtp_ctx_kv_write_kernel<<<dim3(static_cast<unsigned>(rows), 2 * kDmtpKvHeads), 128, 0, stream>>>(
        kv_raw, k_norm, pos0_dev, valid_count_dev, min_row, pos0_host, cache_mask, k_cache, v_cache, fp8_scales);
}

__global__ __launch_bounds__(128, 4)
void dmtp_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkvg,         // [B_total, 9216]
    const float*         __restrict__ q_norm,       // [256] (1+w)
    const float*         __restrict__ k_norm,       // [256] (1+w)
    const int32_t*       __restrict__ frontier_dev, // [1]
    __nv_bfloat16*       __restrict__ q_out,        // [B_total, 16, 256]
    __nv_bfloat16*       __restrict__ k_out,        // [B_total, 2, 256]
    __nv_bfloat16*       __restrict__ v_out,        // [B_total, 2, 256]
    int32_t B_branch
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int s    = (B_branch > 0) ? (t % B_branch) : t;
    const int head = static_cast<int>(blockIdx.y); // 0..15 Q, 16..17 K, 18..19 V
    const int tid  = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = qkvg + static_cast<int64_t>(t) * kDmtpQkvgRows;
    const __nv_bfloat16* kv  = row + 2 * kDmtpQDim;

    if (head >= kDmtpQHeads + kDmtpKvHeads) {
        const int vh = head - kDmtpQHeads - kDmtpKvHeads;
        const __nv_bfloat16* src = kv + kDmtpKvDim + vh * kDmtpHeadDim;
        __nv_bfloat16* dst       = v_out + static_cast<int64_t>(t) * kDmtpKvDim + vh * kDmtpHeadDim;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }

    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    const int32_t pos = *frontier_dev + s;
    float y0, y1;
    if (head < kDmtpQHeads) {
        dmtp_norm_rope_256(row + head * kDmtpHeadDim, q_norm, pos, red, xs, y0, y1);
        __nv_bfloat16* dst = q_out + static_cast<int64_t>(t) * kDmtpQDim + head * kDmtpHeadDim;
        dst[tid]       = __float2bfloat16_rn(y0);
        dst[tid + 128] = __float2bfloat16_rn(y1);
    } else {
        const int kh = head - kDmtpQHeads;
        dmtp_norm_rope_256(kv + kh * kDmtpHeadDim, k_norm, pos, red, xs, y0, y1);
        __nv_bfloat16* dst = k_out + static_cast<int64_t>(t) * kDmtpKvDim + kh * kDmtpHeadDim;
        dst[tid]       = __float2bfloat16_rn(y0);
        dst[tid + 128] = __float2bfloat16_rn(y1);
    }
}

inline void launch_dmtp_qk_norm_rope(
    const __nv_bfloat16* qkvg, const float* q_norm, const float* k_norm,
    const int32_t* frontier_dev, int32_t B_total,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream,
    int32_t B_branch = 0
) {
    if (B_total <= 0) return;
    const int32_t eff_b = (B_branch > 0) ? B_branch : B_total;
    dmtp_qk_norm_rope_kernel<<<dim3(static_cast<unsigned>(B_total), kDmtpQHeads + 2 * kDmtpKvHeads), 128, 0, stream>>>(
        qkvg, q_norm, k_norm, frontier_dev, q_out, k_out, v_out, eff_b);
}

// ============================================================================
// 7) Non-Causal B=8 (or Dual-Root 2xB=8) GQA Attention (`Hq=16, Hkv=2, D=256`) + Sigmoid Output Gate
//    - 1 warp per Q-head (8 warps = 256 threads/CTA, ~42 regs/thread -> 0B SPILLS!)
//    - All 8 Q-heads in a KV group share SMEM-staged 16-key K/V tiles!
//    - Supports BF16 SWA-2048 ring (`kFp8=false`) AND FP8-E4M3 full cache (`kFp8=true`)!
//    - Wave I3: When `B_total = 2 * B_branch` (16), branch `b = j / B_branch` attends strictly to
//      shared prefix KV `[my_lo..frontier-1]` + its own block `[b*B_branch .. b*B_branch+B_branch-1]`!
// ============================================================================
template <bool kFp8>
__global__ __launch_bounds__(256, 2)
void dmtp_attn_split_kernel(
    const __nv_bfloat16* __restrict__ q,            // [B_total, 16, 256]
    const __nv_bfloat16* __restrict__ k_block,      // [B_total, 2, 256]
    const __nv_bfloat16* __restrict__ v_block,      // [B_total, 2, 256]
    const __nv_bfloat16* __restrict__ k_cache,      // BF16 or E4M3 bytes [slots, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,      // BF16 or E4M3 bytes [slots, 2, 256]
    const float*         __restrict__ cache_scales, // [slots, 4] when kFp8
    const int32_t*       __restrict__ frontier_dev, // [1]
    int32_t B_total,
    int32_t B_branch,
    int32_t lookback,   // 2048 for SWA, -1 for full
    int32_t cache_mask, // 2047 for SWA, 0x7fffffff for full
    int32_t splits,
    float*               __restrict__ split_ws      // [B_total, 16, splits, 260]
) {
    constexpr int kGroupHeads = kDmtpQHeads / kDmtpKvHeads; // 8
    constexpr int kTileKeys   = 16;
    constexpr float kScale    = 0.0625f; // 1 / sqrt(256)

    const int split = static_cast<int>(blockIdx.x);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int j     = static_cast<int>(blockIdx.z); // 0..B_total-1
    const int h     = static_cast<int>(threadIdx.x) >> 5; // 0..7 (1 warp per Q-head!)
    const int lane  = static_cast<int>(threadIdx.x) & 31;

    if (j >= B_total) return;

    const int32_t eff_b    = (B_branch > 0) ? B_branch : B_total;
    const int32_t br       = j / eff_b;
    const int32_t j_loc    = j - br * eff_b;
    const int32_t br_off   = br * eff_b;

    const int32_t frontier = *frontier_dev;
    const int32_t my_lo    = (lookback < 0) ? 0 : max(0, frontier + j_loc - lookback);
    const int32_t hi_all   = frontier + eff_b - 1;
    const int32_t total_k  = hi_all - my_lo + 1;
    const int32_t per      = (total_k + splits - 1) / splits;
    const int32_t k_begin  = my_lo + split * per;
    const int32_t k_end    = min(hi_all + 1, k_begin + per);

    float* out = split_ws +
        ((static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * splits + split) * kDmtpSplitStride;

    if (k_begin >= k_end) {
        if (lane == 0) {
            out[kDmtpHeadDim]     = dmtp_neg_inf();
            out[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    float qr[8];
    dmtp_load8_bf16(
        q + (static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * kDmtpHeadDim + lane * 8,
        qr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] *= kScale;

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = dmtp_neg_inf();
    float l = 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_k[kTileKeys][kDmtpHeadDim];
    __shared__ alignas(16) __nv_bfloat16 s_v[kTileKeys][kDmtpHeadDim];
    __shared__ float s_ksc[kTileKeys];
    __shared__ float s_vsc[kTileKeys];

    const auto* k8 = reinterpret_cast<const uint8_t*>(k_cache);
    const auto* v8 = reinterpret_cast<const uint8_t*>(v_cache);

    for (int32_t p0 = k_begin; p0 < k_end; p0 += kTileKeys) {
        const int count = min(kTileKeys, k_end - p0);

        if constexpr (kFp8) {
            if (static_cast<int>(threadIdx.x) < count) {
                const int tk = static_cast<int>(threadIdx.x);
                const int32_t p = p0 + tk;
                if (p < frontier) {
                    const int64_t sidx = static_cast<int64_t>(p & cache_mask) * 4;
                    s_ksc[tk] = cache_scales[sidx + kvh];
                    s_vsc[tk] = cache_scales[sidx + 2 + kvh];
                } else {
                    s_ksc[tk] = 1.0f;
                    s_vsc[tk] = 1.0f;
                }
            }
        }

        // 256 threads x 2 chunks of 8 = 512 chunks = 16 keys x 32 chunks (full 256 dims!)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = static_cast<int>(threadIdx.x) * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            if (key < count) {
                const int32_t p = p0 + key;
                if (p < frontier) {
                    const int64_t off = static_cast<int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    if constexpr (kFp8) {
                        uint4 kv_bf, vv_bf;
                        auto* kb = reinterpret_cast<__nv_bfloat16*>(&kv_bf);
                        auto* vb = reinterpret_cast<__nv_bfloat16*>(&vv_bf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            __nv_fp8_e4m3 fk, fv;
                            fk.__x = k8[off + i];
                            fv.__x = v8[off + i];
                            kb[i] = __float2bfloat16_rn(static_cast<float>(fk));
                            vb[i] = __float2bfloat16_rn(static_cast<float>(fv));
                        }
                        *reinterpret_cast<uint4*>(&s_k[key][col]) = kv_bf;
                        *reinterpret_cast<uint4*>(&s_v[key][col]) = vv_bf;
                    } else {
                        *reinterpret_cast<uint4*>(&s_k[key][col]) = *reinterpret_cast<const uint4*>(k_cache + off);
                        *reinterpret_cast<uint4*>(&s_v[key][col]) = *reinterpret_cast<const uint4*>(v_cache + off);
                    }
                } else {
                    const int64_t off = static_cast<int64_t>(br_off + (p - frontier)) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    *reinterpret_cast<uint4*>(&s_k[key][col]) = *reinterpret_cast<const uint4*>(k_block + off);
                    *reinterpret_cast<uint4*>(&s_v[key][col]) = *reinterpret_cast<const uint4*>(v_block + off);
                }
            }
        }
        __syncthreads();

        for (int tk = 0; tk < count; ++tk) {
            float kf[8];
            dmtp_load8_bf16(&s_k[tk][lane * 8], kf);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(qr[i], kf[i], acc);
            float dot = dmtp_warp_sum(acc);
            if constexpr (kFp8) dot *= s_ksc[tk];

            const float m_new = fmaxf(m, dot);
            const float alpha = (m == dmtp_neg_inf()) ? 0.0f : __expf(m - m_new);
            const float w     = __expf(dot - m_new);
            l = fmaf(l, alpha, w);
            m = m_new;

            float vf[8];
            dmtp_load8_bf16(&s_v[tk][lane * 8], vf);
            const float wv = kFp8 ? (w * s_vsc[tk]) : w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = fmaf(o[i], alpha, wv * vf[i]);
        }
        __syncthreads();
    }

    reinterpret_cast<float4*>(out + lane * 8)[0] = make_float4(o[0], o[1], o[2], o[3]);
    reinterpret_cast<float4*>(out + lane * 8)[1] = make_float4(o[4], o[5], o[6], o[7]);
    if (lane == 0) {
        out[kDmtpHeadDim]     = m;
        out[kDmtpHeadDim + 1] = l;
    }
}

__global__ __launch_bounds__(256, 4)
void dmtp_attn_merge_kernel(
    const float*         __restrict__ split_ws, // [B, 16, splits, 260]
    int32_t splits,
    const __nv_bfloat16* __restrict__ qkvg,     // [B, 9216] (output_gate at +4096)
    __nv_bfloat16*       __restrict__ attn_out  // [B, 16, 256]
) {
    __shared__ float s_w[kDmtpFullSplits];
    __shared__ float s_inv_l;

    const int h = static_cast<int>(blockIdx.x); // 0..15
    const int j = static_cast<int>(blockIdx.y); // 0..B-1
    const int d = static_cast<int>(threadIdx.x); // 0..255
    const float* base = split_ws + (static_cast<int64_t>(j) * kDmtpQHeads + h) * splits * kDmtpSplitStride;

    if (d < 32) {
        float m_max = dmtp_neg_inf();
        for (int s = d; s < splits; s += 32) {
            const float* p = base + static_cast<int64_t>(s) * kDmtpSplitStride;
            if (p[kDmtpHeadDim + 1] > 0.0f) m_max = fmaxf(m_max, p[kDmtpHeadDim]);
        }
        m_max = dmtp_warp_max(m_max);

        float l_tot = 0.0f;
        for (int s = d; s < splits; s += 32) {
            const float* p = base + static_cast<int64_t>(s) * kDmtpSplitStride;
            const float ls = p[kDmtpHeadDim + 1];
            float w = 0.0f;
            if (ls > 0.0f) {
                w = __expf(p[kDmtpHeadDim] - m_max);
                l_tot = fmaf(ls, w, l_tot);
            }
            s_w[s] = w;
        }
        l_tot = dmtp_warp_sum(l_tot);
        if (d == 0) s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) acc = fmaf(base[static_cast<int64_t>(s) * kDmtpSplitStride + d], w, acc);
    }
    const float a = dmtp_bf16_round(acc * s_inv_l);
    const float gate = __bfloat162float(
        qkvg[static_cast<int64_t>(j) * kDmtpQkvgRows + kDmtpQDim + h * kDmtpHeadDim + d]);
    attn_out[(static_cast<int64_t>(j) * kDmtpQHeads + h) * kDmtpHeadDim + d] =
        __float2bfloat16_rn(a * (1.0f / (1.0f + __expf(-gate))));
}

// Wave S2: Multi-Query BF16 Tensor Core (`m16n8k16`) + Hardware Vectorized FP8 (`uint2` + `cvt.rn.f16x2.e4m3x2`)
// DMTP Attention Split Kernel!
//   - Shares each 16-key K/V tile across up to `8` query tokens x `8` Q-heads (`64` Q-vectors per CTA!),
//     cutting KV HBM/L2 traffic by 8x on B=8 (1x read!) and 8x on B=16 (2x L2-shared reads vs 16x)!
//   - Warp `w` (0..7) owns 1 query token `j = j_tile*8 + w` x all 8 Q-heads (`h = 0..7`); each lane owns
//     only 2 Q-heads (`h0 = tl*2`, `h1 = tl*2+1`) in exact `m16n8k16` D-fragment alignment for BOTH
//     `S = K @ Q^T` AND `O += V^T @ P` -> zero-SMEM warp-shuffle online softmax & 0B register spills!
template <bool kFp8>
__global__ __launch_bounds__(256, 1)
void dmtp_attn_split_tc_kernel(
    const __nv_bfloat16* __restrict__ q,            // [B_total, 16, 256]
    const __nv_bfloat16* __restrict__ k_block,      // [B_total, 2, 256]
    const __nv_bfloat16* __restrict__ v_block,      // [B_total, 2, 256]
    const __nv_bfloat16* __restrict__ k_cache,      // BF16 or E4M3 bytes [slots, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,      // BF16 or E4M3 bytes [slots, 2, 256]
    const float*         __restrict__ cache_scales, // [slots, 4] when kFp8
    const int32_t*       __restrict__ frontier_dev, // [1]
    int32_t B_total,
    int32_t B_branch,
    int32_t lookback,   // 2048 for SWA, -1 for full
    int32_t cache_mask, // 2047 for SWA, 0x7fffffff for full
    int32_t splits,
    float*               __restrict__ split_ws      // [B_total, 16, splits, 260]
) {
    constexpr int kGroupHeads = kDmtpQHeads / kDmtpKvHeads; // 8
    constexpr int kTileKeys   = 16;
    constexpr float kScale    = 0.0625f; // 1 / sqrt(256) (exact power of 2 -> 0 mantissa loss in BF16!)

    const int split  = static_cast<int>(blockIdx.x);
    const int kvh    = static_cast<int>(blockIdx.y);
    const int z_idx  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;  // 0..7 (token offset within 8-token tile)
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int tl     = lane & 3;  // 0..3 -> h0 = tl*2, h1 = tl*2 + 1

    const int32_t eff_b   = (B_branch > 0) ? B_branch : B_total;
    const int32_t q_tiles = (eff_b + 7) >> 3;
    const int32_t br      = z_idx / q_tiles;
    const int32_t qt      = z_idx - br * q_tiles;
    const int32_t br_off  = br * eff_b;
    const int32_t j_base  = qt * 8;
    const int32_t j_loc   = j_base + warp;
    const int32_t j       = br_off + j_loc;
    const bool    j_valid = (j_loc < eff_b) && (j < B_total);

    const int32_t frontier = *frontier_dev;
    const int32_t lo_min   = (lookback < 0) ? 0 : max(0, frontier + j_base - lookback);
    const int32_t my_lo_j  = (lookback < 0) ? 0 : max(0, frontier + j_loc - lookback);
    const int32_t hi_all   = frontier + eff_b - 1;
    const int32_t total_k  = hi_all - lo_min + 1;
    const int32_t per      = (total_k + splits - 1) / splits;
    const int32_t k_begin  = lo_min + split * per;
    const int32_t k_end    = min(hi_all + 1, k_begin + per);

    const int h0 = kvh * kGroupHeads + tl * 2;
    const int h1 = h0 + 1;
    float* out_h0 = split_ws + ((static_cast<int64_t>(j) * kDmtpQHeads + h0) * splits + split) * kDmtpSplitStride;
    float* out_h1 = split_ws + ((static_cast<int64_t>(j) * kDmtpQHeads + h1) * splits + split) * kDmtpSplitStride;

    if (k_begin >= k_end) {
        if (j_valid && g == 0) {
            out_h0[kDmtpHeadDim]     = dmtp_neg_inf();
            out_h0[kDmtpHeadDim + 1] = 0.0f;
            out_h1[kDmtpHeadDim]     = dmtp_neg_inf();
            out_h1[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    // Preload scaled Q[head = g, k = 0..255] for this warp's token `j` directly into MMA B-fragments!
    // For kFp8=true, store as FP16 (`m16n8k16.f16`) to consume hardware `cvt.rn.f16x2.e4m3x2` directly (0 BF16 conversion!).
    // For kFp8=false (BF16 SWA cache), store as BF16 (`m16n8k16.bf16`) for 0-loss BF16 QK^T!
    uint32_t q_reg[16][2];
    if (j_valid) {
        const __nv_bfloat16* q_row = q + (static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + g) * kDmtpHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int k0 = ks * 16;
            const __nv_bfloat162 q0 = *reinterpret_cast<const __nv_bfloat162*>(q_row + k0 + tl * 2);
            const __nv_bfloat162 q1 = *reinterpret_cast<const __nv_bfloat162*>(q_row + k0 + 8 + tl * 2);
            const float2 f0 = __bfloat1622float2(q0);
            const float2 f1 = __bfloat1622float2(q1);
            if constexpr (kFp8) {
                const __half2 s0 = __floats2half2_rn(f0.x * kScale, f0.y * kScale);
                const __half2 s1 = __floats2half2_rn(f1.x * kScale, f1.y * kScale);
                q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s0);
                q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s1);
            } else {
                const __nv_bfloat162 s0 = __floats2bfloat162_rn(f0.x * kScale, f0.y * kScale);
                const __nv_bfloat162 s1 = __floats2bfloat162_rn(f1.x * kScale, f1.y * kScale);
                q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s0);
                q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s1);
            }
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) { q_reg[ks][0] = 0u; q_reg[ks][1] = 0u; }
    }

    float o[16][4];
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        o[mt][0] = 0.0f; o[mt][1] = 0.0f; o[mt][2] = 0.0f; o[mt][3] = 0.0f;
    }
    float m0 = dmtp_neg_inf(), m1 = dmtp_neg_inf();
    float l0 = 0.0f, l1 = 0.0f;

    using KElemT = std::conditional_t<kFp8, __half, __nv_bfloat16>;
    __shared__ alignas(16) KElemT s_k[kTileKeys][kDmtpHeadDim + 8];      // 8.4 KB (FP16 for FP8, BF16 for SWA)
    __shared__ alignas(16) __half s_v[kDmtpHeadDim][kTileKeys + 2];      // 9.2 KB (FP16 transposed V^T -> 10-bit PV precision!)
    __shared__ alignas(16) __half s_p[8][kGroupHeads][kTileKeys + 2];    // 2.3 KB (FP16 softmax P -> cos >= 0.9999998!)
    __shared__ float s_ksc[kTileKeys];
    __shared__ float s_vsc[kTileKeys];

    const auto* k8 = reinterpret_cast<const uint8_t*>(k_cache);
    const auto* v8 = reinterpret_cast<const uint8_t*>(v_cache);

    // Software-pipelined tile loader helper (hides ~400-cycle HBM latency behind 32 Tensor Core MMAs!)
    auto prefetch_tile = [&](int32_t p_tile, uint4 (&k_buf)[2], uint4 (&v_buf)[2]) {
        const int cnt = min(kTileKeys, k_end - p_tile);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = tid * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            if (key < cnt) {
                const int32_t p = p_tile + key;
                if (p < frontier) {
                    const int64_t off = static_cast<int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    if constexpr (kFp8) {
                        const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k8 + off));
                        const uint2 vr = __ldg(reinterpret_cast<const uint2*>(v8 + off));
                        k_buf[r] = make_uint4(kr.x, kr.y, 0u, 0u);
                        v_buf[r] = make_uint4(vr.x, vr.y, 0u, 0u);
                    } else {
                        k_buf[r] = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                        v_buf[r] = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                    }
                } else {
                    const int64_t off = static_cast<int64_t>(br_off + (p - frontier)) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    k_buf[r] = __ldg(reinterpret_cast<const uint4*>(k_block + off));
                    v_buf[r] = __ldg(reinterpret_cast<const uint4*>(v_block + off));
                }
            } else {
                k_buf[r] = make_uint4(0u, 0u, 0u, 0u);
                v_buf[r] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 k_cur[2], v_cur[2], k_nxt[2], v_nxt[2];
    prefetch_tile(k_begin, k_cur, v_cur);

    for (int32_t p0 = k_begin; p0 < k_end; p0 += kTileKeys) {
        const int count = min(kTileKeys, k_end - p0);

        if constexpr (kFp8) {
            if (tid < kTileKeys) {
                if (tid < count) {
                    const int32_t p = p0 + tid;
                    if (p < frontier) {
                        const int64_t sidx = static_cast<int64_t>(p & cache_mask) * 4;
                        s_ksc[tid] = __ldg(cache_scales + sidx + kvh);
                        s_vsc[tid] = __ldg(cache_scales + sidx + 2 + kvh);
                    } else {
                        s_ksc[tid] = 1.0f;
                        s_vsc[tid] = 1.0f;
                    }
                } else {
                    s_ksc[tid] = 0.0f;
                    s_vsc[tid] = 0.0f;
                }
            }
        }

        // Unpack prefetched tile into SMEM (`s_k`, transposed `s_v`)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = tid * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            uint4 kv_st, vv_h16;
            if (key < count) {
                const int32_t p = p0 + key;
                if (p < frontier) {
                    if constexpr (kFp8) {
                        auto* kh2 = reinterpret_cast<__half2*>(&kv_st);
                        auto* vh2 = reinterpret_cast<__half2*>(&vv_h16);
                        kh2[0] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].x), __NV_E4M3));
                        kh2[1] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].x >> 16), __NV_E4M3));
                        kh2[2] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].y), __NV_E4M3));
                        kh2[3] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].y >> 16), __NV_E4M3));
                        vh2[0] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].x), __NV_E4M3));
                        vh2[1] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].x >> 16), __NV_E4M3));
                        vh2[2] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].y), __NV_E4M3));
                        vh2[3] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].y >> 16), __NV_E4M3));
                    } else {
                        kv_st = k_cur[r];
                        const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_cur[r]);
                        auto* vh2 = reinterpret_cast<__half2*>(&vv_h16);
                        vh2[0] = __float22half2_rn(__bfloat1622float2(vb2[0]));
                        vh2[1] = __float22half2_rn(__bfloat1622float2(vb2[1]));
                        vh2[2] = __float22half2_rn(__bfloat1622float2(vb2[2]));
                        vh2[3] = __float22half2_rn(__bfloat1622float2(vb2[3]));
                    }
                } else {
                    if constexpr (kFp8) {
                        const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_cur[r]);
                        auto* kh2 = reinterpret_cast<__half2*>(&kv_st);
                        kh2[0] = __float22half2_rn(__bfloat1622float2(kb2[0]));
                        kh2[1] = __float22half2_rn(__bfloat1622float2(kb2[1]));
                        kh2[2] = __float22half2_rn(__bfloat1622float2(kb2[2]));
                        kh2[3] = __float22half2_rn(__bfloat1622float2(kb2[3]));
                    } else {
                        kv_st = k_cur[r];
                    }
                    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_cur[r]);
                    auto* vh2 = reinterpret_cast<__half2*>(&vv_h16);
                    vh2[0] = __float22half2_rn(__bfloat1622float2(vb2[0]));
                    vh2[1] = __float22half2_rn(__bfloat1622float2(vb2[1]));
                    vh2[2] = __float22half2_rn(__bfloat1622float2(vb2[2]));
                    vh2[3] = __float22half2_rn(__bfloat1622float2(vb2[3]));
                }
            } else {
                kv_st  = make_uint4(0u, 0u, 0u, 0u);
                vv_h16 = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&s_k[key][col]) = kv_st;
            const auto* vh = reinterpret_cast<const __half*>(&vv_h16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_v[col + i][key] = vh[i];
        }
        __syncthreads();

        // Issue next tile's HBM loads BEFORE 32 Tensor Core MMAs so HBM latency overlaps with compute!
        const int32_t p_next = p0 + kTileKeys;
        if (p_next < k_end) {
            prefetch_tile(p_next, k_nxt, v_nxt);
        }

        if (j_valid) {
            // 1) Tensor Core QK^T: S[16 keys, 8 heads] = K[16, 256] @ Q[8, 256]^T
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int k0 = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[g][k0 + tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k0 + tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[g][k0 + 8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k0 + 8 + tl * 2]);
                if constexpr (kFp8) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_reg[ks][0]), "r"(q_reg[ks][1]));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_reg[ks][0]), "r"(q_reg[ks][1]));
                }
            }
            if constexpr (kFp8) {
                const float ksc_a = s_ksc[g];
                const float ksc_b = s_ksc[g + 8];
                s0 *= ksc_a; s1 *= ksc_a;
                s2 *= ksc_b; s3 *= ksc_b;
            }
            const int32_t pa = p0 + g;
            const int32_t pb = p0 + g + 8;
            if (g >= count || pa < my_lo_j)     { s0 = dmtp_neg_inf(); s1 = dmtp_neg_inf(); }
            if (g + 8 >= count || pb < my_lo_j) { s2 = dmtp_neg_inf(); s3 = dmtp_neg_inf(); }

            // 2) Zero-SMEM warp-shuffle online softmax across 8 groups (g = 0..7) sharing tl
            float mx0 = fmaxf(s0, s2);
            float mx1 = fmaxf(s1, s3);
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
            }

            float alpha0 = 1.0f, alpha1 = 1.0f;
            float w0 = 0.0f, w2 = 0.0f, w1 = 0.0f, w3 = 0.0f;
            if (mx0 > dmtp_neg_inf()) {
                const float m0_new = fmaxf(m0, mx0);
                alpha0 = (m0 == dmtp_neg_inf()) ? 0.0f : __expf(m0 - m0_new);
                w0 = (s0 == dmtp_neg_inf()) ? 0.0f : __expf(s0 - m0_new);
                w2 = (s2 == dmtp_neg_inf()) ? 0.0f : __expf(s2 - m0_new);
                float sw0 = w0 + w2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) sw0 += __shfl_xor_sync(0xffffffffu, sw0, off);
                l0 = fmaf(l0, alpha0, sw0);
                m0 = m0_new;
            }
            if (mx1 > dmtp_neg_inf()) {
                const float m1_new = fmaxf(m1, mx1);
                alpha1 = (m1 == dmtp_neg_inf()) ? 0.0f : __expf(m1 - m1_new);
                w1 = (s1 == dmtp_neg_inf()) ? 0.0f : __expf(s1 - m1_new);
                w3 = (s3 == dmtp_neg_inf()) ? 0.0f : __expf(s3 - m1_new);
                float sw1 = w1 + w3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) sw1 += __shfl_xor_sync(0xffffffffu, sw1, off);
                l1 = fmaf(l1, alpha1, sw1);
                m1 = m1_new;
            }

            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int mt = 0; mt < 16; ++mt) {
                    o[mt][0] *= alpha0; o[mt][2] *= alpha0;
                    o[mt][1] *= alpha1; o[mt][3] *= alpha1;
                }
            }

            const float vsc_a = kFp8 ? s_vsc[g]     : 1.0f;
            const float vsc_b = kFp8 ? s_vsc[g + 8] : 1.0f;
            s_p[warp][tl * 2    ][g]     = __float2half_rn(w0 * vsc_a);
            s_p[warp][tl * 2    ][g + 8] = __float2half_rn(w2 * vsc_b);
            s_p[warp][tl * 2 + 1][g]     = __float2half_rn(w1 * vsc_a);
            s_p[warp][tl * 2 + 1][g + 8] = __float2half_rn(w3 * vsc_b);
            __syncwarp();

            // 3) Tensor Core PV (FP16 10-bit mantissa -> cos >= 0.9999998!): O[256, 8] += V^T[256, 16] @ P[16, 8]
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][tl * 2]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][8 + tl * 2]);
            #pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                const int d0 = mt * 16 + g;
                const int d1 = d0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_v[d0][tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_v[d1][tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_v[d0][8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_v[d1][8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(o[mt][0]), "+f"(o[mt][1]), "+f"(o[mt][2]), "+f"(o[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1));
            }
        }
        k_cur[0] = k_nxt[0]; k_cur[1] = k_nxt[1];
        v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
        __syncthreads();
    }

    if (j_valid) {
        #pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            const int d0 = mt * 16 + g;
            const int d1 = d0 + 8;
            out_h0[d0] = o[mt][0];
            out_h1[d0] = o[mt][1];
            out_h0[d1] = o[mt][2];
            out_h1[d1] = o[mt][3];
        }
        if (g == 0) {
            out_h0[kDmtpHeadDim]     = m0;
            out_h0[kDmtpHeadDim + 1] = l0;
            out_h1[kDmtpHeadDim]     = m1;
            out_h1[kDmtpHeadDim + 1] = l1;
        }
    }
}

inline void launch_dmtp_attention_legacy(
    const __nv_bfloat16* q, const __nv_bfloat16* k_block, const __nv_bfloat16* v_block,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* frontier_dev, int32_t B_total, int32_t lookback, int32_t cache_mask, int32_t splits,
    const __nv_bfloat16* qkvg, __nv_bfloat16* attn_out, float* split_ws,
    cudaStream_t stream, const float* cache_scales = nullptr, int32_t B_branch = 0
) {
    if (B_total <= 0) return;
    const int32_t eff_b = (B_branch > 0) ? B_branch : B_total;
    const dim3 grid(static_cast<unsigned>(splits), kDmtpKvHeads, static_cast<unsigned>(B_total));
    if (cache_scales != nullptr) {
        dmtp_attn_split_kernel<true><<<grid, 256, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, cache_scales, frontier_dev,
            B_total, eff_b, lookback, cache_mask, splits, split_ws);
    } else {
        dmtp_attn_split_kernel<false><<<grid, 256, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, nullptr, frontier_dev,
            B_total, eff_b, lookback, cache_mask, splits, split_ws);
    }
    dmtp_attn_merge_kernel<<<dim3(kDmtpQHeads, static_cast<unsigned>(B_total)), kDmtpHeadDim, 0, stream>>>(
        split_ws, splits, qkvg, attn_out);
}

// Track B Rank 5 (B3): QSA-Guided O(1) Long-Context Drafter Attention (`SWA-2048 U QSA Top-512`)
//   Dedicated sibling kernel for DMTP Layer 4 (`lookback == -1`) so hot SWA `dmtp_attn_split_tc_kernel`
//   keeps 0 register/SASS delta.
//   - When `frontier <= kDmtpRing + n_qsa_blocks * 4` (<= 4096): executes exact dense scan `[0 .. frontier + eff_b - 1]`.
//   - When `frontier >  kDmtpRing + n_qsa_blocks * 4` (> 4096): attends exact disjoint union
//     `{4*b + sub | b in qsa_sparse_blocks, 4*b + sub < swa_lo} U [swa_lo .. frontier + eff_b - 1]`
//     (<= 4,096 + eff_b keys flat O(1) at 32K-1M, strictly deduplicating any QSA block inside SWA-2048!).
template <bool kFp8>
__global__ __launch_bounds__(256, 1)
void dmtp_attn_split_tc_qsa_sparse_kernel(
    const __nv_bfloat16* __restrict__ q,                 // [B_total, 16, 256]
    const __nv_bfloat16* __restrict__ k_block,           // [B_total, 2, 256]
    const __nv_bfloat16* __restrict__ v_block,           // [B_total, 2, 256]
    const __nv_bfloat16* __restrict__ k_cache,           // BF16 or E4M3 bytes [slots, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,           // BF16 or E4M3 bytes [slots, 2, 256]
    const float*         __restrict__ cache_scales,      // [slots, 4] when kFp8
    const int32_t*       __restrict__ frontier_dev,      // [1]
    const int32_t*       __restrict__ qsa_sparse_blocks, // [n_qsa_blocks] 4-token block IDs (or -1)
    int32_t n_qsa_blocks,
    int32_t B_total,
    int32_t B_branch,
    int32_t cache_mask,
    int32_t splits,
    float*               __restrict__ split_ws           // [B_total, 16, splits, 260]
) {
    constexpr int kGroupHeads = kDmtpQHeads / kDmtpKvHeads; // 8
    constexpr int kTileKeys   = 16;
    constexpr float kScale    = 0.0625f;

    const int split  = static_cast<int>(blockIdx.x);
    const int kvh    = static_cast<int>(blockIdx.y);
    const int z_idx  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tl     = lane & 3;

    const int32_t eff_b   = (B_branch > 0) ? B_branch : B_total;
    const int32_t q_tiles = (eff_b + 7) >> 3;
    const int32_t br      = z_idx / q_tiles;
    const int32_t qt      = z_idx - br * q_tiles;
    const int32_t br_off  = br * eff_b;
    const int32_t j_base  = qt * 8;
    const int32_t j_loc   = j_base + warp;
    const int32_t j       = br_off + j_loc;
    const bool    j_valid = (j_loc < eff_b) && (j < B_total);

    const int32_t frontier      = *frontier_dev;
    const int32_t swa_lo        = max(0, frontier - kDmtpRing);
    const bool    valid_n_blks  = (qsa_sparse_blocks != nullptr) && (n_qsa_blocks > 0) && (n_qsa_blocks <= (1 << 28));
    const int32_t n_sparse_keys = valid_n_blks ? (n_qsa_blocks << 2) : 0;
    const bool    use_sparse    = valid_n_blks && (swa_lo > n_sparse_keys);
    const int32_t total_v       = use_sparse
        ? (n_sparse_keys + (frontier - swa_lo) + eff_b)
        : (frontier + eff_b);
    const int32_t per           = (total_v + splits - 1) / splits;
    const int32_t v_begin       = split * per;
    const int32_t v_end         = min(total_v, v_begin + per);

    const int h0 = kvh * kGroupHeads + tl * 2;
    const int h1 = h0 + 1;
    float* out_h0 = split_ws + ((static_cast<int64_t>(j) * kDmtpQHeads + h0) * splits + split) * kDmtpSplitStride;
    float* out_h1 = split_ws + ((static_cast<int64_t>(j) * kDmtpQHeads + h1) * splits + split) * kDmtpSplitStride;

    if (v_begin >= v_end) {
        if (j_valid && g == 0) {
            out_h0[kDmtpHeadDim]     = dmtp_neg_inf();
            out_h0[kDmtpHeadDim + 1] = 0.0f;
            out_h1[kDmtpHeadDim]     = dmtp_neg_inf();
            out_h1[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    uint32_t q_reg[16][2];
    if (j_valid) {
        const __nv_bfloat16* q_row = q + (static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + g) * kDmtpHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int k0 = ks * 16;
            const __nv_bfloat162 q0 = *reinterpret_cast<const __nv_bfloat162*>(q_row + k0 + tl * 2);
            const __nv_bfloat162 q1 = *reinterpret_cast<const __nv_bfloat162*>(q_row + k0 + 8 + tl * 2);
            const float2 f0 = __bfloat1622float2(q0);
            const float2 f1 = __bfloat1622float2(q1);
            if constexpr (kFp8) {
                const __half2 s0 = __floats2half2_rn(f0.x * kScale, f0.y * kScale);
                const __half2 s1 = __floats2half2_rn(f1.x * kScale, f1.y * kScale);
                q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s0);
                q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s1);
            } else {
                const __nv_bfloat162 s0 = __floats2bfloat162_rn(f0.x * kScale, f0.y * kScale);
                const __nv_bfloat162 s1 = __floats2bfloat162_rn(f1.x * kScale, f1.y * kScale);
                q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s0);
                q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s1);
            }
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) { q_reg[ks][0] = 0u; q_reg[ks][1] = 0u; }
    }

    float o[16][4];
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        o[mt][0] = 0.0f; o[mt][1] = 0.0f; o[mt][2] = 0.0f; o[mt][3] = 0.0f;
    }
    float m0 = dmtp_neg_inf(), m1 = dmtp_neg_inf();
    float l0 = 0.0f, l1 = 0.0f;

    using KElemT = std::conditional_t<kFp8, __half, __nv_bfloat16>;
    __shared__ alignas(16) KElemT s_k[kTileKeys][kDmtpHeadDim + 8];
    __shared__ alignas(16) __half s_v[kDmtpHeadDim][kTileKeys + 2];
    __shared__ alignas(16) __half s_p[8][kGroupHeads][kTileKeys + 2];
    __shared__ float s_ksc[kTileKeys];
    __shared__ float s_vsc[kTileKeys];
    __shared__ int32_t s_pos[kTileKeys];

    const auto* k8 = reinterpret_cast<const uint8_t*>(k_cache);
    const auto* v8 = reinterpret_cast<const uint8_t*>(v_cache);

    auto resolve_pos = [&](int32_t v) -> int32_t {
        if (!use_sparse) return v;
        if (v < n_sparse_keys) {
            const int32_t b = __ldg(qsa_sparse_blocks + (v >> 2));
            if (b < 0 || static_cast<uint32_t>(b) >= static_cast<uint32_t>((swa_lo + 3) >> 2)) return -1;
            const int32_t p = (b << 2) | (v & 3);
            return (p < swa_lo) ? p : -1;
        }
        return swa_lo + (v - n_sparse_keys);
    };

    auto prefetch_tile = [&](int32_t v_tile, uint4 (&k_buf)[2], uint4 (&v_buf)[2], int32_t (&p_buf)[2]) {
        const int cnt = min(kTileKeys, v_end - v_tile);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = tid * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            if (key < cnt) {
                const int32_t p = resolve_pos(v_tile + key);
                p_buf[r] = p;
                if (p < 0) {
                    k_buf[r] = make_uint4(0u, 0u, 0u, 0u);
                    v_buf[r] = make_uint4(0u, 0u, 0u, 0u);
                } else if (p < frontier) {
                    const int64_t off = static_cast<int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    if constexpr (kFp8) {
                        const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k8 + off));
                        const uint2 vr = __ldg(reinterpret_cast<const uint2*>(v8 + off));
                        k_buf[r] = make_uint4(kr.x, kr.y, 0u, 0u);
                        v_buf[r] = make_uint4(vr.x, vr.y, 0u, 0u);
                    } else {
                        k_buf[r] = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                        v_buf[r] = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                    }
                } else {
                    const int64_t off = static_cast<int64_t>(br_off + (p - frontier)) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    k_buf[r] = __ldg(reinterpret_cast<const uint4*>(k_block + off));
                    v_buf[r] = __ldg(reinterpret_cast<const uint4*>(v_block + off));
                }
            } else {
                p_buf[r] = -1;
                k_buf[r] = make_uint4(0u, 0u, 0u, 0u);
                v_buf[r] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 k_cur[2], v_cur[2], k_nxt[2], v_nxt[2];
    int32_t p_cur[2], p_nxt[2];
    prefetch_tile(v_begin, k_cur, v_cur, p_cur);

    for (int32_t v0 = v_begin; v0 < v_end; v0 += kTileKeys) {
        const int count = min(kTileKeys, v_end - v0);

        if (tid < kTileKeys) {
            const int32_t p = (tid < count) ? resolve_pos(v0 + tid) : -1;
            s_pos[tid] = p;
            if constexpr (kFp8) {
                if (p < 0) {
                    s_ksc[tid] = 0.0f;
                    s_vsc[tid] = 0.0f;
                } else if (p < frontier) {
                    const int64_t sidx = static_cast<int64_t>(p & cache_mask) * 4;
                    s_ksc[tid] = __ldg(cache_scales + sidx + kvh);
                    s_vsc[tid] = __ldg(cache_scales + sidx + 2 + kvh);
                } else {
                    s_ksc[tid] = 1.0f;
                    s_vsc[tid] = 1.0f;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = tid * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            uint4 kv_st, vv_h16;
            const int32_t p = p_cur[r];
            if (key < count && p >= 0) {
                if (p < frontier) {
                    if constexpr (kFp8) {
                        auto* kh2 = reinterpret_cast<__half2*>(&kv_st);
                        auto* vh2 = reinterpret_cast<__half2*>(&vv_h16);
                        kh2[0] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].x), __NV_E4M3));
                        kh2[1] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].x >> 16), __NV_E4M3));
                        kh2[2] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].y), __NV_E4M3));
                        kh2[3] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_cur[r].y >> 16), __NV_E4M3));
                        vh2[0] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].x), __NV_E4M3));
                        vh2[1] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].x >> 16), __NV_E4M3));
                        vh2[2] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].y), __NV_E4M3));
                        vh2[3] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_cur[r].y >> 16), __NV_E4M3));
                    } else {
                        kv_st = k_cur[r];
                        const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_cur[r]);
                        auto* vh2 = reinterpret_cast<__half2*>(&vv_h16);
                        vh2[0] = __float22half2_rn(__bfloat1622float2(vb2[0]));
                        vh2[1] = __float22half2_rn(__bfloat1622float2(vb2[1]));
                        vh2[2] = __float22half2_rn(__bfloat1622float2(vb2[2]));
                        vh2[3] = __float22half2_rn(__bfloat1622float2(vb2[3]));
                    }
                } else {
                    if constexpr (kFp8) {
                        const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_cur[r]);
                        auto* kh2 = reinterpret_cast<__half2*>(&kv_st);
                        kh2[0] = __float22half2_rn(__bfloat1622float2(kb2[0]));
                        kh2[1] = __float22half2_rn(__bfloat1622float2(kb2[1]));
                        kh2[2] = __float22half2_rn(__bfloat1622float2(kb2[2]));
                        kh2[3] = __float22half2_rn(__bfloat1622float2(kb2[3]));
                    } else {
                        kv_st = k_cur[r];
                    }
                    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_cur[r]);
                    auto* vh2 = reinterpret_cast<__half2*>(&vv_h16);
                    vh2[0] = __float22half2_rn(__bfloat1622float2(vb2[0]));
                    vh2[1] = __float22half2_rn(__bfloat1622float2(vb2[1]));
                    vh2[2] = __float22half2_rn(__bfloat1622float2(vb2[2]));
                    vh2[3] = __float22half2_rn(__bfloat1622float2(vb2[3]));
                }
            } else {
                kv_st  = make_uint4(0u, 0u, 0u, 0u);
                vv_h16 = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&s_k[key][col]) = kv_st;
            const auto* vh = reinterpret_cast<const __half*>(&vv_h16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_v[col + i][key] = vh[i];
        }
        __syncthreads();

        const int32_t v_next = v0 + kTileKeys;
        if (v_next < v_end) {
            prefetch_tile(v_next, k_nxt, v_nxt, p_nxt);
        }

        if (j_valid) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int k0 = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[g][k0 + tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k0 + tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[g][k0 + 8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k0 + 8 + tl * 2]);
                if constexpr (kFp8) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_reg[ks][0]), "r"(q_reg[ks][1]));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_reg[ks][0]), "r"(q_reg[ks][1]));
                }
            }
            if constexpr (kFp8) {
                const float ksc_a = s_ksc[g];
                const float ksc_b = s_ksc[g + 8];
                s0 *= ksc_a; s1 *= ksc_a;
                s2 *= ksc_b; s3 *= ksc_b;
            }
            const int32_t pa = s_pos[g];
            const int32_t pb = s_pos[g + 8];
            if (g >= count || pa < 0)     { s0 = dmtp_neg_inf(); s1 = dmtp_neg_inf(); }
            if (g + 8 >= count || pb < 0) { s2 = dmtp_neg_inf(); s3 = dmtp_neg_inf(); }

            float mx0 = fmaxf(s0, s2);
            float mx1 = fmaxf(s1, s3);
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
            }

            float alpha0 = 1.0f, alpha1 = 1.0f;
            float w0 = 0.0f, w2 = 0.0f, w1 = 0.0f, w3 = 0.0f;
            if (mx0 > dmtp_neg_inf()) {
                const float m0_new = fmaxf(m0, mx0);
                alpha0 = (m0 == dmtp_neg_inf()) ? 0.0f : __expf(m0 - m0_new);
                w0 = (s0 == dmtp_neg_inf()) ? 0.0f : __expf(s0 - m0_new);
                w2 = (s2 == dmtp_neg_inf()) ? 0.0f : __expf(s2 - m0_new);
                float sw0 = w0 + w2;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) sw0 += __shfl_xor_sync(0xffffffffu, sw0, off);
                l0 = fmaf(l0, alpha0, sw0);
                m0 = m0_new;
            }
            if (mx1 > dmtp_neg_inf()) {
                const float m1_new = fmaxf(m1, mx1);
                alpha1 = (m1 == dmtp_neg_inf()) ? 0.0f : __expf(m1 - m1_new);
                w1 = (s1 == dmtp_neg_inf()) ? 0.0f : __expf(s1 - m1_new);
                w3 = (s3 == dmtp_neg_inf()) ? 0.0f : __expf(s3 - m1_new);
                float sw1 = w1 + w3;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) sw1 += __shfl_xor_sync(0xffffffffu, sw1, off);
                l1 = fmaf(l1, alpha1, sw1);
                m1 = m1_new;
            }

            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int mt = 0; mt < 16; ++mt) {
                    o[mt][0] *= alpha0; o[mt][2] *= alpha0;
                    o[mt][1] *= alpha1; o[mt][3] *= alpha1;
                }
            }

            const float vsc_a = kFp8 ? s_vsc[g]     : 1.0f;
            const float vsc_b = kFp8 ? s_vsc[g + 8] : 1.0f;
            s_p[warp][tl * 2    ][g]     = __float2half_rn(w0 * vsc_a);
            s_p[warp][tl * 2    ][g + 8] = __float2half_rn(w2 * vsc_b);
            s_p[warp][tl * 2 + 1][g]     = __float2half_rn(w1 * vsc_a);
            s_p[warp][tl * 2 + 1][g + 8] = __float2half_rn(w3 * vsc_b);
            __syncwarp();

            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][tl * 2]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][8 + tl * 2]);
            #pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                const int d0 = mt * 16 + g;
                const int d1 = d0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_v[d0][tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_v[d1][tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_v[d0][8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_v[d1][8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(o[mt][0]), "+f"(o[mt][1]), "+f"(o[mt][2]), "+f"(o[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1));
            }
        }
        k_cur[0] = k_nxt[0]; k_cur[1] = k_nxt[1];
        v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
        p_cur[0] = p_nxt[0]; p_cur[1] = p_nxt[1];
        __syncthreads();
    }

    if (j_valid) {
        #pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            const int d0 = mt * 16 + g;
            const int d1 = d0 + 8;
            out_h0[d0] = o[mt][0];
            out_h1[d0] = o[mt][1];
            out_h0[d1] = o[mt][2];
            out_h1[d1] = o[mt][3];
        }
        if (g == 0) {
            out_h0[kDmtpHeadDim]     = m0;
            out_h0[kDmtpHeadDim + 1] = l0;
            out_h1[kDmtpHeadDim]     = m1;
            out_h1[kDmtpHeadDim + 1] = l1;
        }
    }
}

inline void launch_dmtp_attention(
    const __nv_bfloat16* q, const __nv_bfloat16* k_block, const __nv_bfloat16* v_block,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* frontier_dev, int32_t B_total, int32_t lookback, int32_t cache_mask, int32_t splits,
    const __nv_bfloat16* qkvg, __nv_bfloat16* attn_out, float* split_ws,
    cudaStream_t stream, const float* cache_scales = nullptr, int32_t B_branch = 0,
    const int32_t* qsa_sparse_blocks = nullptr, int32_t n_qsa_blocks = 0
) {
    if (B_total <= 0) return;
    const int32_t eff_b   = (B_branch > 0) ? B_branch : B_total;
    const int32_t n_br    = (B_total + eff_b - 1) / eff_b;
    const int32_t q_tiles = (eff_b + 7) >> 3;
    const dim3 grid(static_cast<unsigned>(splits), kDmtpKvHeads, static_cast<unsigned>(n_br * q_tiles));
    const bool use_qsa_sparse_l4 = (lookback < 0) && (qsa_sparse_blocks != nullptr) && (n_qsa_blocks > 0)
                                   && dmtp_qsa_sparse_l4_enabled();
    if (use_qsa_sparse_l4) {
        if (cache_scales != nullptr) {
            dmtp_attn_split_tc_qsa_sparse_kernel<true><<<grid, 256, 0, stream>>>(
                q, k_block, v_block, k_cache, v_cache, cache_scales, frontier_dev,
                qsa_sparse_blocks, n_qsa_blocks, B_total, eff_b, cache_mask, splits, split_ws);
        } else {
            dmtp_attn_split_tc_qsa_sparse_kernel<false><<<grid, 256, 0, stream>>>(
                q, k_block, v_block, k_cache, v_cache, nullptr, frontier_dev,
                qsa_sparse_blocks, n_qsa_blocks, B_total, eff_b, cache_mask, splits, split_ws);
        }
    } else if (cache_scales != nullptr) {
        dmtp_attn_split_tc_kernel<true><<<grid, 256, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, cache_scales, frontier_dev,
            B_total, eff_b, lookback, cache_mask, splits, split_ws);
    } else {
        dmtp_attn_split_tc_kernel<false><<<grid, 256, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, nullptr, frontier_dev,
            B_total, eff_b, lookback, cache_mask, splits, split_ws);
    }
    dmtp_attn_merge_kernel<<<dim3(kDmtpQHeads, static_cast<unsigned>(B_total)), kDmtpHeadDim, 0, stream>>>(
        split_ws, splits, qkvg, attn_out);
}

// ============================================================================
// 7b) Opt-In Architecture A (2-Step Chained DMTP) Zero-Training Probe Kernels
//     Strictly gated behind OPTC_DMTP_CHAIN2=1 (default OFF -> never called in prod!)
// ============================================================================
template <typename SType>
__global__ __launch_bounds__(256, 4)
void dmtp_embed_prefix_block_kernel(
    const __nv_bfloat16* __restrict__ embed_table,  // [V, H]
    const int32_t*       __restrict__ anchor_dev,   // [1]
    const int32_t*       __restrict__ drafts_dev,   // [>= k1] Pass 1 drafts [d_1, d_2, ...]
    const __nv_bfloat16* __restrict__ delta,        // nullable [H] (applied to s==1 iff apply_delta_s1)
    SType*               __restrict__ S,            // [B_pass2, 4, H]
    int32_t H,
    int32_t vocab_size,
    int32_t mask_base,
    int32_t B_pass2,
    int32_t n_known_drafts, // Variant 1: k1 (slots 0..k1 real); Variant 2: 1 (slots 0..1 real)
    int32_t shifted_start,  // Variant 1: -1; Variant 2: k1 - 2 (s=0 -> drafts[k1-2]=d_{k1-1}, s=1 -> d_{k1})
    int32_t apply_delta_s1,
    int32_t shift_masks     // 0: mask_base + (s - 1); 1: mask_base + (s - n_known_drafts)
) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= B_pass2) return;
    const int tid = static_cast<int>(threadIdx.x);

    int32_t tok = 0;
    if (shifted_start < 0) {
        if (s == 0) {
            tok = *anchor_dev;
        } else if (s <= n_known_drafts) {
            tok = drafts_dev[s - 1];
        } else {
            tok = mask_base + (shift_masks ? (s - n_known_drafts) : (s - 1));
        }
    } else {
        if (s == 0) {
            tok = (shifted_start >= 0) ? drafts_dev[shifted_start] : *anchor_dev;
        } else if (s <= n_known_drafts) {
            tok = drafts_dev[shifted_start + s];
        } else {
            tok = mask_base + (s - 1);
        }
    }
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int chunks = H >> 3;
    for (int c = tid; c < chunks; c += 256) {
        const int off = c << 3;
        float ev[8];
        dmtp_load8_bf16(embed_table + static_cast<int64_t>(tok) * H + off, ev);
        if (s == 1 && apply_delta_s1 != 0 && delta != nullptr) {
            float dv[8];
            dmtp_load8_bf16(delta + off, dv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ev[i] = dmtp_bf16_round(ev[i] + dv[i]);
        }
        SType* row = S + static_cast<int64_t>(s) * 4 * H + off;
        if constexpr (std::is_same_v<SType, __nv_bfloat16>) {
            uint4 ov;
            auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(ev[i]);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                *reinterpret_cast<uint4*>(row + static_cast<int64_t>(st) * H) = ov;
            }
        } else {
            const float4 f0 = make_float4(ev[0], ev[1], ev[2], ev[3]);
            const float4 f1 = make_float4(ev[4], ev[5], ev[6], ev[7]);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                float4* dst = reinterpret_cast<float4*>(row + static_cast<int64_t>(st) * H);
                dst[0] = f0;
                dst[1] = f1;
            }
        }
    }
}

__global__ __launch_bounds__(32, 1)
void dmtp_chain2_set_frontier_kernel(const int32_t* __restrict__ in_frontier, int32_t* __restrict__ out_frontier, int32_t delta_pos) {
    if (threadIdx.x == 0) *out_frontier = *in_frontier + delta_pos;
}

__global__ __launch_bounds__(256, 4)
void dmtp_chain2_copy_kv_rows_kernel(
    const __nv_bfloat16* __restrict__ src_k,
    const __nv_bfloat16* __restrict__ src_v,
    __nv_bfloat16*       __restrict__ dst_k,
    __nv_bfloat16*       __restrict__ dst_v,
    int32_t n_rows
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = kDmtpKvDim >> 3; // 64 uint4s
    if (tid < chunks) {
        const size_t off = static_cast<size_t>(r) * chunks + tid;
        reinterpret_cast<uint4*>(dst_k)[off] = reinterpret_cast<const uint4*>(src_k)[off];
        reinterpret_cast<uint4*>(dst_v)[off] = reinterpret_cast<const uint4*>(src_v)[off];
    }
}

__global__ __launch_bounds__(128, 4)
void dmtp_chain2_fill_bridge_from_kv_raw_kernel(
    const __nv_bfloat16* __restrict__ kv_raw,       // [n_rows, 2*512]
    const float*         __restrict__ k_norm,       // [256] (1+w)
    const int32_t*       __restrict__ pos0_dev,     // [1] (= frontier)
    int32_t n_rows,
    __nv_bfloat16*       __restrict__ bridge_k,     // [n_rows, 512]
    __nv_bfloat16*       __restrict__ bridge_v      // [n_rows, 512]
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_rows) return;
    const int head = static_cast<int>(blockIdx.y); // 0,1 K; 2,3 V
    const int tid  = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = kv_raw + static_cast<int64_t>(t) * (2 * kDmtpKvDim);

    if (head >= kDmtpKvHeads) {
        const int vh = head - kDmtpKvHeads;
        const __nv_bfloat16* src = row + kDmtpKvDim + vh * kDmtpHeadDim;
        __nv_bfloat16* dst = bridge_v + static_cast<int64_t>(t) * kDmtpKvDim + vh * kDmtpHeadDim;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    float y0, y1;
    dmtp_norm_rope_256(row + head * kDmtpHeadDim, k_norm, *pos0_dev + t, red, xs, y0, y1);
    __nv_bfloat16* dst = bridge_k + static_cast<int64_t>(t) * kDmtpKvDim + head * kDmtpHeadDim;
    dst[tid]       = __float2bfloat16_rn(y0);
    dst[tid + 128] = __float2bfloat16_rn(y1);
}

__global__ __launch_bounds__(128, 4)
void dmtp_chain2_scatter_bridge_to_ctx_kernel(
    const __nv_bfloat16* __restrict__ bridge_k,    // [n_rows, 512] (already normed+RoPE'd!)
    const __nv_bfloat16* __restrict__ bridge_v,    // [n_rows, 512]
    const int32_t*       __restrict__ pos0_dev,    // [1] (= frontier)
    int32_t n_rows,
    int32_t cache_mask,
    __nv_bfloat16*       __restrict__ k_cache,
    __nv_bfloat16*       __restrict__ v_cache,
    float*               __restrict__ fp8_scales   // nullable -> BF16; non-null -> E4M3
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_rows) return;
    const int head = static_cast<int>(blockIdx.y); // 0,1 K; 2,3 V
    const int tid  = static_cast<int>(threadIdx.x);
    const int32_t slot = (*pos0_dev + t) & cache_mask;

    __shared__ float red[4];
    if (head >= kDmtpKvHeads) {
        const int vh = head - kDmtpKvHeads;
        const __nv_bfloat16* src = bridge_v + static_cast<int64_t>(t) * kDmtpKvDim + vh * kDmtpHeadDim;
        const int64_t off = static_cast<int64_t>(slot) * kDmtpKvDim + vh * kDmtpHeadDim;
        if (fp8_scales != nullptr) {
            dmtp_store_fp8_head_256(
                __bfloat162float(src[tid]), __bfloat162float(src[tid + 128]),
                reinterpret_cast<uint8_t*>(v_cache) + off,
                fp8_scales + static_cast<int64_t>(slot) * 4 + 2 + vh, red);
            return;
        }
        v_cache[off + tid]       = src[tid];
        v_cache[off + tid + 128] = src[tid + 128];
        return;
    }
    const __nv_bfloat16* src = bridge_k + static_cast<int64_t>(t) * kDmtpKvDim + head * kDmtpHeadDim;
    const int64_t off = static_cast<int64_t>(slot) * kDmtpKvDim + head * kDmtpHeadDim;
    if (fp8_scales != nullptr) {
        dmtp_store_fp8_head_256(
            __bfloat162float(src[tid]), __bfloat162float(src[tid + 128]),
            reinterpret_cast<uint8_t*>(k_cache) + off,
            fp8_scales + static_cast<int64_t>(slot) * 4 + head, red);
        return;
    }
    k_cache[off + tid]       = src[tid];
    k_cache[off + tid + 128] = src[tid + 128];
}

__global__ __launch_bounds__(256, 4)
void dmtp_chain2_copy_last_ctx_row_kernel(
    const __nv_bfloat16* __restrict__ ctx_n,          // [T_max, H]
    const int32_t*       __restrict__ valid_count_dev, // nullable -> use fixed_row
    int32_t fixed_row,
    __nv_bfloat16*       __restrict__ dst_row,        // [1, H]
    int32_t H
) {
    const int row = (valid_count_dev != nullptr) ? (*valid_count_dev - 1) : fixed_row;
    if (row < 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const auto* src = reinterpret_cast<const uint4*>(ctx_n + static_cast<int64_t>(row) * H);
    auto*       dst = reinterpret_cast<uint4*>(dst_row);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

__global__ __launch_bounds__(256, 4)
void dmtp_chain2_repeat_row_kernel(
    const __nv_bfloat16* __restrict__ src_row, // [1, H]
    __nv_bfloat16*       __restrict__ dst,     // [n_rows, H]
    int32_t n_rows, int32_t H
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const auto* s = reinterpret_cast<const uint4*>(src_row);
    auto*       d = reinterpret_cast<uint4*>(dst + static_cast<int64_t>(r) * H);
    for (int c = tid; c < chunks; c += 256) d[c] = s[c];
}

// Bridge / Gap-skip attention split kernel for Variant 2 (NEVER mutates ctx_kv!)
template <bool kFp8>
__global__ __launch_bounds__(256, 2)
void dmtp_attn_split_bridge_kernel(
    const __nv_bfloat16* __restrict__ q,             // [B_br, 16, 256]
    const __nv_bfloat16* __restrict__ k_block,       // [B_br, 2, 256]
    const __nv_bfloat16* __restrict__ v_block,       // [B_br, 2, 256]
    const __nv_bfloat16* __restrict__ k_cache,       // [slots, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,       // [slots, 2, 256]
    const float*         __restrict__ cache_scales,  // [slots, 4] when kFp8
    const __nv_bfloat16* __restrict__ bridge_k,      // nullable [gap, 2, 256] BF16 (null => gap-skip!)
    const __nv_bfloat16* __restrict__ bridge_v,      // nullable [gap, 2, 256] BF16
    const int32_t*       __restrict__ ctx_end_dev,   // [1] (= frontier)
    const int32_t*       __restrict__ block_pos_dev, // [1] (= frontier + k1 - 1)
    int32_t B_br,
    int32_t lookback,
    int32_t cache_mask,
    int32_t splits,
    float*               __restrict__ split_ws       // [B_br, 16, splits, 260]
) {
    constexpr int kGroupHeads = kDmtpQHeads / kDmtpKvHeads; // 8
    constexpr int kTileKeys   = 16;
    constexpr float kScale    = 0.0625f;

    const int split = static_cast<int>(blockIdx.x);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int j     = static_cast<int>(blockIdx.z);
    const int h     = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    if (j >= B_br) return;

    const int32_t ctx_end   = *ctx_end_dev;
    const int32_t block_pos = *block_pos_dev;
    const int32_t my_lo     = (lookback < 0) ? 0 : max(0, block_pos + j - lookback);
    const bool    has_br    = (bridge_k != nullptr && bridge_v != nullptr);

    const int32_t ctx_cnt   = max(0, ctx_end - my_lo);
    const int32_t br_lo     = max(my_lo, ctx_end);
    const int32_t br_cnt    = has_br ? max(0, block_pos - br_lo) : 0;
    const int32_t total_k   = ctx_cnt + br_cnt + B_br;

    const int32_t per       = (total_k + splits - 1) / splits;
    const int32_t k_begin   = split * per;
    const int32_t k_end     = min(total_k, k_begin + per);

    float* out = split_ws +
        ((static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * splits + split) * kDmtpSplitStride;

    if (k_begin >= k_end) {
        if (lane == 0) {
            out[kDmtpHeadDim]     = dmtp_neg_inf();
            out[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    float qr[8];
    dmtp_load8_bf16(
        q + (static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * kDmtpHeadDim + lane * 8,
        qr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] *= kScale;

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = dmtp_neg_inf();
    float l = 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_k[kTileKeys][kDmtpHeadDim];
    __shared__ alignas(16) __nv_bfloat16 s_v[kTileKeys][kDmtpHeadDim];
    __shared__ float s_ksc[kTileKeys];
    __shared__ float s_vsc[kTileKeys];

    const auto* k8 = reinterpret_cast<const uint8_t*>(k_cache);
    const auto* v8 = reinterpret_cast<const uint8_t*>(v_cache);

    for (int32_t idx0 = k_begin; idx0 < k_end; idx0 += kTileKeys) {
        const int count = min(kTileKeys, k_end - idx0);

        if constexpr (kFp8) {
            if (static_cast<int>(threadIdx.x) < count) {
                const int tk = static_cast<int>(threadIdx.x);
                const int32_t li = idx0 + tk;
                if (li < ctx_cnt) {
                    const int32_t p = my_lo + li;
                    const int64_t sidx = static_cast<int64_t>(p & cache_mask) * 4;
                    s_ksc[tk] = cache_scales[sidx + kvh];
                    s_vsc[tk] = cache_scales[sidx + 2 + kvh];
                } else {
                    s_ksc[tk] = 1.0f;
                    s_vsc[tk] = 1.0f;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = static_cast<int>(threadIdx.x) * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            if (key < count) {
                const int32_t li = idx0 + key;
                if (li < ctx_cnt) {
                    const int32_t p = my_lo + li;
                    const int64_t off = static_cast<int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    if constexpr (kFp8) {
                        uint4 kv_bf, vv_bf;
                        auto* kb = reinterpret_cast<__nv_bfloat16*>(&kv_bf);
                        auto* vb = reinterpret_cast<__nv_bfloat16*>(&vv_bf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            __nv_fp8_e4m3 fk, fv;
                            fk.__x = k8[off + i];
                            fv.__x = v8[off + i];
                            kb[i] = __float2bfloat16_rn(static_cast<float>(fk));
                            vb[i] = __float2bfloat16_rn(static_cast<float>(fv));
                        }
                        *reinterpret_cast<uint4*>(&s_k[key][col]) = kv_bf;
                        *reinterpret_cast<uint4*>(&s_v[key][col]) = vv_bf;
                    } else {
                        *reinterpret_cast<uint4*>(&s_k[key][col]) = *reinterpret_cast<const uint4*>(k_cache + off);
                        *reinterpret_cast<uint4*>(&s_v[key][col]) = *reinterpret_cast<const uint4*>(v_cache + off);
                    }
                } else if (li < ctx_cnt + br_cnt) {
                    const int32_t b_row = (br_lo - ctx_end) + (li - ctx_cnt);
                    const int64_t off = static_cast<int64_t>(b_row) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    *reinterpret_cast<uint4*>(&s_k[key][col]) = *reinterpret_cast<const uint4*>(bridge_k + off);
                    *reinterpret_cast<uint4*>(&s_v[key][col]) = *reinterpret_cast<const uint4*>(bridge_v + off);
                } else {
                    const int32_t blk_i = li - (ctx_cnt + br_cnt);
                    const int64_t off = static_cast<int64_t>(blk_i) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    *reinterpret_cast<uint4*>(&s_k[key][col]) = *reinterpret_cast<const uint4*>(k_block + off);
                    *reinterpret_cast<uint4*>(&s_v[key][col]) = *reinterpret_cast<const uint4*>(v_block + off);
                }
            }
        }
        __syncthreads();

        for (int tk = 0; tk < count; ++tk) {
            float kf[8];
            dmtp_load8_bf16(&s_k[tk][lane * 8], kf);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(qr[i], kf[i], acc);
            float dot = dmtp_warp_sum(acc);
            if constexpr (kFp8) dot *= s_ksc[tk];

            const float m_new = fmaxf(m, dot);
            const float alpha = (m == dmtp_neg_inf()) ? 0.0f : __expf(m - m_new);
            const float w     = __expf(dot - m_new);
            l = fmaf(l, alpha, w);
            m = m_new;

            float vf[8];
            dmtp_load8_bf16(&s_v[tk][lane * 8], vf);
            const float wv = kFp8 ? (w * s_vsc[tk]) : w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = fmaf(o[i], alpha, wv * vf[i]);
        }
        __syncthreads();
    }

    reinterpret_cast<float4*>(out + lane * 8)[0] = make_float4(o[0], o[1], o[2], o[3]);
    reinterpret_cast<float4*>(out + lane * 8)[1] = make_float4(o[4], o[5], o[6], o[7]);
    if (lane == 0) {
        out[kDmtpHeadDim]     = m;
        out[kDmtpHeadDim + 1] = l;
    }
}

inline void launch_dmtp_attention_bridge(
    const __nv_bfloat16* q, const __nv_bfloat16* k_block, const __nv_bfloat16* v_block,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* bridge_k, const __nv_bfloat16* bridge_v,
    const int32_t* ctx_end_dev, const int32_t* block_pos_dev,
    int32_t B_br, int32_t lookback, int32_t cache_mask, int32_t splits,
    const __nv_bfloat16* qkvg, __nv_bfloat16* attn_out, float* split_ws,
    cudaStream_t stream, const float* cache_scales = nullptr
) {
    if (B_br <= 0) return;
    const dim3 grid(static_cast<unsigned>(splits), kDmtpKvHeads, static_cast<unsigned>(B_br));
    if (cache_scales != nullptr) {
        dmtp_attn_split_bridge_kernel<true><<<grid, 256, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, cache_scales,
            bridge_k, bridge_v, ctx_end_dev, block_pos_dev,
            B_br, lookback, cache_mask, splits, split_ws);
    } else {
        dmtp_attn_split_bridge_kernel<false><<<grid, 256, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, nullptr,
            bridge_k, bridge_v, ctx_end_dev, block_pos_dev,
            B_br, lookback, cache_mask, splits, split_ws);
    }
    dmtp_attn_merge_kernel<<<dim3(kDmtpQHeads, static_cast<unsigned>(B_br)), kDmtpHeadDim, 0, stream>>>(
        split_ws, splits, qkvg, attn_out);
}

// ============================================================================
// 8) 32K H64-INT6 Draft Head + 512-Token INT6-g32 OOV Supplement + Exact Top-16
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dmtp_h64_rotate_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    __half*              __restrict__ X_rot, // [T, H]
    int32_t T, int32_t H
) {
    const int t    = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n_kb = H >> 6;
    const __nv_bfloat16* xr = X + static_cast<int64_t>(t) * H;
    __half* dst = X_rot + static_cast<int64_t>(t) * H;
    for (int kb = warp; kb < n_kb; kb += 8) {
        const int i = kb * 64 + lane * 2;
        float a = __bfloat162float(xr[i]);
        float b = __bfloat162float(xr[i + 1]);
        kernels::wht64_warp(a, b);
        dst[i]     = __float2half(a);
        dst[i + 1] = __float2half(b);
    }
}

template <int MAX_ROWS>
__global__ __launch_bounds__(128, 4)
void dmtp_h64_int6_head_logits_kernel(
    const __half*   __restrict__ X_rot,  // [rows, H]
    const uint32_t* __restrict__ W_qlo,  // [V, H/8]
    const uint16_t* __restrict__ W_qhi,  // [V, H/8]
    const __half*   __restrict__ W_sc,   // [V, H/64]
    float*          __restrict__ Logits, // [rows, V]
    int32_t rows, int32_t V, int32_t H
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= V) return;

    const int n_kb64 = H >> 6;
    const int n_h256 = H >> 8;
    const int64_t stride_w = static_cast<int64_t>(H >> 3);
    const uint32_t* wlo = W_qlo + static_cast<int64_t>(row) * stride_w;
    const uint16_t* whi = W_qhi + static_cast<int64_t>(row) * stride_w;
    const __half*   wsc = W_sc  + static_cast<int64_t>(row) * n_kb64;
    const __half2 bias  = __float2half2_rn(-1055.0f);
    const int grp_in_256 = lane >> 3; // 4 groups of 64 weights per 256 weights = 8 lanes/group!

    float acc[MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const uint32_t lo = __ldg(wlo + h256 * 32 + lane);
        const uint16_t hi = __ldg(whi + h256 * 32 + lane);
        const float sc    = __half2float(__ldg(wsc + h256 * 4 + grp_in_256));

        __half2 qh[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i0 = p * 2, i1 = i0 + 1;
            const uint32_t a0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
            const uint32_t a1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
            const uint32_t b  = 0x64006400u | a0 | (a1 << 16);
            qh[p] = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        }

        const int k_base = h256 * 256 + lane * 8;
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X_rot + static_cast<int64_t>(r) * H + k_base);
                const auto* xv   = reinterpret_cast<const __half2*>(&xraw);
                __half2 ha = __hmul2(xv[0], qh[0]);
                ha = __hfma2(xv[1], qh[1], ha);
                ha = __hfma2(xv[2], qh[2], ha);
                ha = __hfma2(xv[3], qh[3], ha);
                const float2 hf = __half22float2(ha);
                acc[r] = fmaf(hf.x + hf.y, sc, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r < rows) {
            const float tot = dmtp_warp_sum(acc[r]);
            if (lane == 0) Logits[static_cast<int64_t>(r) * V + row] = tot;
        }
    }
}

// ============================================================================
// Wave H2B: Blackwell TC (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
//           32K H64-INT6 Draft Head for `2 <= rows <= 8` (`rows == 6` DMTP!)
//   - `M_CTA = 32` vocab rows (2 row-warps x 16 rows) x `2 kh-warps` = 128T ->
//     1,024 CTAs on V=32,768 = 6 CTAs/SM = 24 warps/SM across all 170 SMs!
//   - Vectorized 128-bit `L1::no_allocate + L2::evict_first` streaming loads for
//     BOTH `W_qlo` (`uint4`) AND `W_qhi` (`uint4`, 1 load per 2 H64 blocks = full 32B sector!)
//     plus `W_sc` (`uint32_t` = 2 FP16 scales/iter) — ZERO weight SMEM, ZERO L2 pollution!
//   - Double-buffered `sh.x[2][8][264]` (8.4 KB SMEM, 0-way bank conflict) + register-pipelined
//     weight prefetch overlapped with warp-shuffle INT6->FP16 unpack & FP32-acc Tensor Cores!
//   - Coalesced 128-byte `float4` stores to `Logits[rows, V]`!
// ============================================================================
__device__ __forceinline__ uint32_t dmtp_unpack_int6x2_fp16(
    uint32_t lo32, uint32_t hi16, int shift4, int shift2, __half2 bias
) {
    const uint32_t lo8 = lo32 >> shift4;
    const uint32_t hi4 = hi16 >> shift2;
    const uint32_t q0  = (lo8 & 0xFu) | ((hi4 & 0x3u) << 4);
    const uint32_t q1  = ((lo8 >> 4) & 0xFu) | (((hi4 >> 2) & 0x3u) << 4);
    const uint32_t b   = 0x64006400u | q0 | (q1 << 16);
    const __half2 v    = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ __launch_bounds__(128, 6)
void dmtp_h64_int6_head_logits_tc_kernel(
    const __half*   __restrict__ X_rot,  // [rows, H] FP16 (rows <= 8, H % 256 == 0)
    const uint32_t* __restrict__ W_qlo,  // [V, H/8]
    const uint16_t* __restrict__ W_qhi,  // [V, H/8]
    const __half*   __restrict__ W_sc,   // [V, H/64]
    float*          __restrict__ Logits, // [rows, V] FP32
    int32_t rows, int32_t V, int32_t H
) {
    const int cta_row = static_cast<int>(blockIdx.x) * 32;
    if (cta_row >= V) return;

    const int tid      = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp     = tid >> 5;                      // 0..3
    const int lane     = tid & 31;                      // 0..31
    const int row_warp = warp >> 1;                     // 0..1 -> 16 vocab rows each = 32 rows/CTA
    const int kh_warp  = warp & 1;                      // 0..1 -> k=0..127 or k=128..255 within k256
    const int g        = lane >> 2;                     // 0..7
    const int t        = lane & 3;                      // 0..3

    union ShUnion {
        alignas(16) __half x[2][8][264]; // 8,448 B (16B aligned, +8 half pad = 0-way bank conflict!)
        alignas(16) float  out[8][36];   // 1,152 B (16B aligned float4, +4 float pad = 0-way bank conflict!)
    };
    __shared__ ShUnion sh;

    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_h256       = H >> 8;
    const int n_kb64       = H >> 6;
    const int64_t stride_w = static_cast<int64_t>(H >> 3);
    const uint64_t l2_pol  = kernels::optc_l2_evict_first_policy();
    const __half2 bias     = __float2half2_rn(-1055.0f);

    // Per-warp streaming weight base pointers (16 rows/warp, 2 lanes/row -> exact 32B sectors!)
    const int row_warp_base = cta_row + row_warp * 16;
    const int w_r = lane >> 1; // 0..15
    const int w_h = lane & 1;  // 0..1
    const int w_row = row_warp_base + w_r;
    const bool w_ok = (w_row < V);

    const uint32_t* wlo_base = W_qlo + static_cast<int64_t>(w_ok ? w_row : 0) * stride_w + kh_warp * 16 + w_h * 4;
    const uint16_t* whi_base = W_qhi + static_cast<int64_t>(w_ok ? w_row : 0) * stride_w + kh_warp * 16 + w_h * 8;

    const int sc_row = row_warp_base + lane;
    const bool sc_ok = (lane < 16) && (sc_row < V);
    const __half* wsc_base = W_sc + static_cast<int64_t>(sc_ok ? sc_row : 0) * n_kb64 + kh_warp * 2;

    // X_rot staging indices: 128T x 2 uint4s = 8 rows x 256 FP16 per k256!
    const int x_r0 = tid >> 5;       // 0..3
    const int x_r1 = x_r0 + 4;       // 4..7
    const int x_c  = (tid & 31) * 8; // 0, 8, ..., 248 (FP16 elems)

    const int shift4 = t * 8;
    const int shift2 = t * 4;

    auto load_x_stage = [&](int stage, int k256) {
        const int k_base = k256 * 256 + x_c;
        *reinterpret_cast<uint4*>(&sh.x[stage][x_r0][x_c]) = (x_r0 < rows)
            ? __ldg(reinterpret_cast<const uint4*>(X_rot + static_cast<int64_t>(x_r0) * H + k_base))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh.x[stage][x_r1][x_c]) = (x_r1 < rows)
            ? __ldg(reinterpret_cast<const uint4*>(X_rot + static_cast<int64_t>(x_r1) * H + k_base))
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_lo = [&](int k256, int kb_sub) -> uint4 {
        return w_ok
            ? kernels::ldg_stream_na_u4(
                  reinterpret_cast<const uint4*>(wlo_base + k256 * 32 + kb_sub * 8), l2_pol)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_hi = [&](int k256) -> uint4 {
        return w_ok
            ? kernels::ldg_stream_na_u4(
                  reinterpret_cast<const uint4*>(whi_base + k256 * 32), l2_pol)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_sc = [&](int k256) -> uint32_t {
        return sc_ok
            ? kernels::ldg_stream_na_u32(
                  reinterpret_cast<const uint32_t*>(wsc_base + k256 * 4), l2_pol)
            : 0u;
    };

    auto run_h64_mma = [&](int cur, int kb_sub, const uint4& lo_vec, const uint4& hi_vec, float (&dg)[4]) {
        dg[0] = dg[1] = dg[2] = dg[3] = 0.0f;
        const int src_hi0 = 2 * g + kb_sub;
        const int src_hi1 = 16 + src_hi0;
        const int kc_base = kh_warp * 128 + kb_sub * 64;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int src_lo0 = 2 * g + (s >> 1);
            const int src_lo1 = 16 + src_lo0;
            const uint32_t lo_a_src = (s & 1) ? lo_vec.z : lo_vec.x;
            const uint32_t lo_b_src = (s & 1) ? lo_vec.w : lo_vec.y;
            const uint32_t hi_src   = (s == 0) ? hi_vec.x : ((s == 1) ? hi_vec.y : ((s == 2) ? hi_vec.z : hi_vec.w));

            const uint32_t lo0_0 = __shfl_sync(0xffffffffu, lo_a_src, src_lo0);
            const uint32_t lo0_1 = __shfl_sync(0xffffffffu, lo_b_src, src_lo0);
            const uint32_t lo1_0 = __shfl_sync(0xffffffffu, lo_a_src, src_lo1);
            const uint32_t lo1_1 = __shfl_sync(0xffffffffu, lo_b_src, src_lo1);
            const uint32_t hi0   = __shfl_sync(0xffffffffu, hi_src,   src_hi0);
            const uint32_t hi1   = __shfl_sync(0xffffffffu, hi_src,   src_hi1);

            const uint32_t a0 = dmtp_unpack_int6x2_fp16(lo0_0, hi0,       shift4, shift2, bias);
            const uint32_t a1 = dmtp_unpack_int6x2_fp16(lo1_0, hi1,       shift4, shift2, bias);
            const uint32_t a2 = dmtp_unpack_int6x2_fp16(lo0_1, hi0 >> 16, shift4, shift2, bias);
            const uint32_t a3 = dmtp_unpack_int6x2_fp16(lo1_1, hi1 >> 16, shift4, shift2, bias);

            const int kc = kc_base + s * 16;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.x[cur][g][kc + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.x[cur][g][kc + 8 + t * 2]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(dg[0]), "+f"(dg[1]), "+f"(dg[2]), "+f"(dg[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
            (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
        }
    };

    if (n_h256 > 0) {
        load_x_stage(0, 0);
        uint4    lo_cur = load_lo(0, 0);
        uint4    hi_cur = load_hi(0);
        uint32_t sc_cur = load_sc(0);
        __syncthreads();

        for (int k256 = 0; k256 < n_h256; ++k256) {
            const int cur = k256 & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k256 + 1 < n_h256);

            // Sub-block 0: prefetch sub-block 1 lo4 BEFORE running 4 MMAs!
            const uint4 lo_b1 = load_lo(k256, 1);

            float dg[4];
            run_h64_mma(cur, 0, lo_cur, hi_cur, dg);

            const uint32_t sp0 = __shfl_sync(0xffffffffu, sc_cur, g);
            const uint32_t sp1 = __shfl_sync(0xffffffffu, sc_cur, g + 8);
            const float2 sf0   = __half22float2(*reinterpret_cast<const __half2*>(&sp0));
            const float2 sf1   = __half22float2(*reinterpret_cast<const __half2*>(&sp1));
            tot[0] = fmaf(dg[0], sf0.x, tot[0]);
            tot[1] = fmaf(dg[1], sf0.x, tot[1]);
            tot[2] = fmaf(dg[2], sf1.x, tot[2]);
            tot[3] = fmaf(dg[3], sf1.x, tot[3]);

            // Sub-block 1: prefetch NEXT k256 (lo4, hi4, sc2, sh.x[nxt]) BEFORE running 4 MMAs!
            uint4    lo_nxt{};
            uint4    hi_nxt{};
            uint32_t sc_nxt = 0u;
            if (has_next) {
                lo_nxt = load_lo(k256 + 1, 0);
                hi_nxt = load_hi(k256 + 1);
                sc_nxt = load_sc(k256 + 1);
                load_x_stage(nxt, k256 + 1);
            }

            run_h64_mma(cur, 1, lo_b1, hi_cur, dg);
            tot[0] = fmaf(dg[0], sf0.y, tot[0]);
            tot[1] = fmaf(dg[1], sf0.y, tot[1]);
            tot[2] = fmaf(dg[2], sf1.y, tot[2]);
            tot[3] = fmaf(dg[3], sf1.y, tot[3]);

            if (has_next) {
                lo_cur = lo_nxt;
                hi_cur = hi_nxt;
                sc_cur = sc_nxt;
                __syncthreads();
            }
        }
    }

    // Intra-CTA kh=0 + kh=1 reduction in unioned SMEM `sh.out[8][36]`
    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        sh.out[t * 2 + 0][r0_loc] = tot[0];
        sh.out[t * 2 + 1][r0_loc] = tot[1];
        sh.out[t * 2 + 0][r1_loc] = tot[2];
        sh.out[t * 2 + 1][r1_loc] = tot[3];
    }
    __syncthreads();
    if (kh_warp == 1) {
        sh.out[t * 2 + 0][r0_loc] += tot[0];
        sh.out[t * 2 + 1][r0_loc] += tot[1];
        sh.out[t * 2 + 0][r1_loc] += tot[2];
        sh.out[t * 2 + 1][r1_loc] += tot[3];
    }
    __syncthreads();

    // Coalesced float4 Epilogue: 8 rows x 8 float4s (32 floats = 128B/row!)
    if (tid < 64) {
        const int out_r  = tid >> 3;      // 0..7
        const int out_c4 = (tid & 7) * 4; // 0, 4, ..., 28
        const int v_col  = cta_row + out_c4;
        if (out_r < rows && v_col < V) {
            const float4 v4 = *reinterpret_cast<const float4*>(&sh.out[out_r][out_c4]);
            if (((V & 3) == 0) && (v_col + 3 < V)) {
                *reinterpret_cast<float4*>(Logits + static_cast<int64_t>(out_r) * V + v_col) = v4;
            } else {
                const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (v_col + j < V) Logits[static_cast<int64_t>(out_r) * V + v_col + j] = vals[j];
                }
            }
        }
    }
}

inline void launch_dmtp_h64_int6_head_logits_tc(
    const __half*   X_rot,
    const uint32_t* W_qlo,
    const uint16_t* W_qhi,
    const __half*   W_sc,
    float*          Logits,
    int32_t rows, int32_t V, int32_t H,
    cudaStream_t stream = nullptr
) {
    if (rows <= 0 || V <= 0 || H <= 0) return;
    const unsigned grid_v = static_cast<unsigned>((V + 31) / 32);
    dmtp_h64_int6_head_logits_tc_kernel<<<grid_v, 128, 0, stream>>>(
        X_rot, W_qlo, W_qhi, W_sc, Logits, rows, V, H);
}

// Scores <= 512 OOV supplement rows directly from target `LmHeadInt6View` (INT6-g32 split-plane!)
template <int MAX_ROWS>
__global__ __launch_bounds__(128, 4)
void dmtp_score_supplement_int6_g32_kernel(
    const __nv_bfloat16* __restrict__ X,              // [rows, H]
    int32_t rows,
    const uint32_t*      __restrict__ lm_qlo,         // [V_full, H/8]
    const uint16_t*      __restrict__ lm_qhi,         // [V_full, H/8]
    const __half*        __restrict__ lm_sc,          // [V_full, H/32]
    const int32_t*       __restrict__ supp_ids,       // [<= 512]
    const int32_t*       __restrict__ supp_count_dev, // [1]
    float*               __restrict__ supp_logits,    // [rows, kDmtpMaxSupp]
    int32_t H
) {
    const int n_supp = min(*supp_count_dev, kDmtpMaxSupp);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int u    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (u >= n_supp) return;

    const int32_t tok = supp_ids[u];
    const int n_h256 = H >> 8;
    const int n_g32  = H >> 5;
    const int64_t stride_w = static_cast<int64_t>(H >> 3);
    const uint32_t* wlo = lm_qlo + static_cast<int64_t>(tok) * stride_w;
    const uint16_t* whi = lm_qhi + static_cast<int64_t>(tok) * stride_w;
    const __half*   wsc = lm_sc  + static_cast<int64_t>(tok) * n_g32;
    const __half2 bias  = __float2half2_rn(-1055.0f);
    const int grp_in_256 = lane >> 2; // 8 groups of 32 weights per 256 weights

    float acc[MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const uint32_t lo = __ldg(wlo + h256 * 32 + lane);
        const uint16_t hi = __ldg(whi + h256 * 32 + lane);
        const float sc    = __half2float(__ldg(wsc + h256 * 8 + grp_in_256));

        __half2 qh[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i0 = p * 2, i1 = i0 + 1;
            const uint32_t a0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
            const uint32_t a1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
            const uint32_t b  = 0x64006400u | a0 | (a1 << 16);
            qh[p] = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        }

        const int k_base = h256 * 256 + lane * 8;
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r) * H + k_base);
                const auto* bv   = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                __half2 ha = __hmul2(__float22half2_rn(__bfloat1622float2(bv[0])), qh[0]);
                ha = __hfma2(__float22half2_rn(__bfloat1622float2(bv[1])), qh[1], ha);
                ha = __hfma2(__float22half2_rn(__bfloat1622float2(bv[2])), qh[2], ha);
                ha = __hfma2(__float22half2_rn(__bfloat1622float2(bv[3])), qh[3], ha);
                const float2 hf = __half22float2(ha);
                acc[r] = fmaf(hf.x + hf.y, sc, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r < rows) {
            const float tot = dmtp_warp_sum(acc[r]);
            if (lane == 0) supp_logits[static_cast<int64_t>(r) * kDmtpMaxSupp + u] = tot;
        }
    }
}

// Exact 2-stage descending top-16 extraction via 32-lane bitonic merge
__device__ __forceinline__ uint64_t dmtp_warp_sort32_desc(uint64_t v, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane  = ((lane & stride) == 0);
            const bool take_max = (lo_lane != asc);
            v = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t dmtp_warp_merge_top16(uint64_t top16, uint64_t in16, int lane) {
    const uint64_t from_lo = __shfl_xor_sync(0xffffffffu, in16, 16);
    const uint64_t v       = (lane < 16) ? top16 : from_lo;
    return dmtp_warp_sort32_desc(v, lane);
}

__global__ __launch_bounds__(256, 4)
void dflash_topk16_stage1_kernel(
    const float* __restrict__ logits,  // [rows, vocab]
    int32_t vocab,
    uint64_t*    __restrict__ tile_ws  // [rows, 64, 16]
) {
    const int tile = static_cast<int>(blockIdx.x);
    const int row  = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float* row_ptr = logits + static_cast<int64_t>(row) * vocab;
    const int tile_len   = (vocab + kDmtpTopkTiles - 1) / kDmtpTopkTiles;
    const int t_begin    = tile * tile_len;
    const int t_end      = min(vocab, t_begin + tile_len);

    uint64_t top16 = 0ull;
    for (int base = t_begin + warp * 32; base < t_end; base += 256) {
        const int v = base + lane;
        const uint64_t key    = (v < t_end) ? dmtp_score_id_order_key(row_ptr[v], v) : 0ull;
        const uint64_t thresh = __shfl_sync(0xffffffffu, top16, 15);
        if (__any_sync(0xffffffffu, key > thresh)) {
            if ((__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u) {
                top16 = dmtp_warp_merge_top16(top16, key, lane);
            }
            const uint64_t hi_key  = __shfl_xor_sync(0xffffffffu, key, 16);
            const uint64_t thresh2 = __shfl_sync(0xffffffffu, top16, 15);
            if ((__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u) {
                top16 = dmtp_warp_merge_top16(top16, hi_key, lane);
            }
        }
    }

    __shared__ uint64_t smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    if (warp == 0) {
        uint64_t merged = (lane < 16) ? smem[0][lane] : 0ull;
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged = dmtp_warp_merge_top16(merged, cand, lane);
        }
        if (lane < 16) {
            tile_ws[(static_cast<int64_t>(row) * kDmtpTopkTiles + tile) * kDmtpSelectorTopK + lane] = merged;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void dflash_topk16_stage2_kernel(
    const uint64_t* __restrict__ tile_ws,        // [rows, 64, 16]
    const int32_t*  __restrict__ id_map,         // nullable [V_draft]
    const float*    __restrict__ supp_logits,    // nullable [rows, 512]
    const int32_t*  __restrict__ supp_ids,       // nullable [512]
    const int32_t*  __restrict__ supp_count_dev, // nullable [1]
    float*          __restrict__ out_vals,       // [rows, 16]
    int32_t*        __restrict__ out_ids         // [rows, 16]
) {
    const int row  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const uint64_t* row_tiles = tile_ws + static_cast<int64_t>(row) * kDmtpTopkTiles * kDmtpSelectorTopK;
    uint64_t top16 = 0ull;
    for (int t = warp; t < kDmtpTopkTiles; t += 8) {
        const uint64_t cand = (lane < 16) ? row_tiles[t * kDmtpSelectorTopK + lane] : 0ull;
        top16 = dmtp_warp_merge_top16(top16, cand, lane);
    }

    __shared__ uint64_t smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    uint64_t merged = 0ull;
    if (warp == 0) {
        merged = (lane < 16) ? smem[0][lane] : 0ull;
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged = dmtp_warp_merge_top16(merged, cand, lane);
        }
        if (id_map != nullptr && lane < 16 && merged != 0ull) {
            const int local_id = dmtp_id_from_order_key(merged);
            const float score  = dmtp_score_from_order_key(merged);
            merged = dmtp_score_id_order_key(score, id_map[local_id]);
        }
        if (id_map != nullptr) {
            merged = dmtp_warp_merge_top16(merged, 0ull, lane);
        }
    }

    if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
        const int n_supp = min(*supp_count_dev, kDmtpMaxSupp);
        if (n_supp > 0) {
            const float* srow = supp_logits + static_cast<int64_t>(row) * kDmtpMaxSupp;
            uint64_t stop16 = 0ull;
            for (int base = warp * 32; base < n_supp; base += 256) {
                const int j = base + lane;
                const uint64_t key = (j < n_supp) ? dmtp_score_id_order_key(srow[j], supp_ids[j]) : 0ull;
                const uint64_t thresh = __shfl_sync(0xffffffffu, stop16, 15);
                if (__any_sync(0xffffffffu, key > thresh)) {
                    if ((__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u) {
                        stop16 = dmtp_warp_merge_top16(stop16, key, lane);
                    }
                    const uint64_t hi_key  = __shfl_xor_sync(0xffffffffu, key, 16);
                    const uint64_t thresh2 = __shfl_sync(0xffffffffu, stop16, 15);
                    if ((__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u) {
                        stop16 = dmtp_warp_merge_top16(stop16, hi_key, lane);
                    }
                }
            }
            __syncthreads();
            if (lane < 16) smem[warp][lane] = stop16;
            __syncthreads();
            if (warp == 0) {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
                    merged = dmtp_warp_merge_top16(merged, cand, lane);
                }
            }
        }
    }

    if (warp == 0 && lane < 16) {
        out_vals[row * kDmtpSelectorTopK + lane] = dmtp_score_from_order_key(merged);
        out_ids[row * kDmtpSelectorTopK + lane]  = dmtp_id_from_order_key(merged);
    }
}

// ============================================================================
// Wave W2: Blackwell sm_120a LDG.256 + Fused Online Top-16 H64-INT6 Draft Head
//   1) `dmtp_h64_int6_head_t1_topk16_w2_kernel` (rows==1, H==2048):
//        - Inline WHT64 -> 0-way bank-conflict SMEM `sh_x[32][72]` (eliminates separate rotate launch!)
//        - Zero-K-loop: 32 lanes x 64 weights/lane = 1x LDG.256 (W_qlo) + 1x LDG.128 (W_qhi) + 1x LDG.16 (W_sc)
//          with `L1::no_allocate.L2::evict_first` + 2-row software prefetch!
//        - Persistent 340-CTA (2.00 CTAs/SM on RTX 5090) + inline warp/CTA Top-16 -> ZERO logit writes!
//   2) `dmtp_h64_int6_head_topk16_tc_w2_kernel<T_MAX>` (2<=rows<=16, H%256==0):
//        - Blackwell `m16n8k16.f16` TC + `BK=256` `LDG.256` (`L1::no_allocate.L2::evict_first`),
//          BM_CTA=64 (512 CTAs = 3.01 waves on 170 SMs, zero tail waste!), H64 single-scale per lane `p`!
//        - Fused online per-CTA Top-16 in unioned SMEM -> ZERO 1.84 MB logit write & ZERO stage1 launch!
//   3) `dmtp_score_supplement_w2_kernel<T_MAX>`:
//        - SMEM-staged FP16 `X` (amortized 4x, hardware `cvt.rn.satfinite.f16x2.f32`) + `L1::no_allocate`!
//   4) `dflash_topk16_stage2_nblk_kernel`:
//        - Arbitrary `n_tiles` reducer with bit-exact `cand > thresh` early-skip!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dmtp_h64_int6_head_t1_topk16_w2_kernel(
    const __nv_bfloat16* __restrict__ X,       // [1, 2048] BF16 (unrotated!)
    const uint32_t*      __restrict__ W_qlo,   // [V, 256] uint32_t
    const uint16_t*      __restrict__ W_qhi,   // [V, 256] uint16_t
    const __half*        __restrict__ W_sc,    // [V, 32]  __half
    uint64_t*            __restrict__ tile_ws, // [gridDim.x, 16]
    int32_t V
) {
    constexpr int H = 2048;
    constexpr int STRIDE_W = H >> 3; // 256
    constexpr int N_G64    = H >> 6; // 32

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31

    // 4.5 KB SMEM, +8 half pad per 64-elem block (9 uint4s/row -> 0-way bank conflict on LDS.128!)
    __shared__ alignas(16) __half sh_x[32][72];
    __shared__ uint64_t sm_top[8][16];

    // 1) Inline WHT64 rotation of X[0..2047] directly into SMEM
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int kb = warp + iter * 8;
        const int i  = kb * 64 + lane * 2;
        const __nv_bfloat162 xb = *reinterpret_cast<const __nv_bfloat162*>(X + i);
        const float2 xf = __bfloat1622float2(xb);
        float a = xf.x, b = xf.y;
        kernels::wht64_warp(a, b);
        *reinterpret_cast<__half2*>(&sh_x[kb][lane * 2]) = __floats2half2_rn(a, b);
    }
    __syncthreads();

    const __half2  bias   = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();
    const int r_step      = static_cast<int>(gridDim.x) * 8;
    int r = static_cast<int>(blockIdx.x) * 8 + warp;

    uint64_t top16     = 0ull;
    uint64_t batch_key = 0ull;
    int      b_cnt     = 0;
    bool     has_top16 = false;

    if (r < V) {
        uint4 lo_a, lo_b;
        kernels::lmh_r2_ldg_stream_256b_nopf(
            W_qlo + static_cast<size_t>(r) * STRIDE_W + lane * 8, l2_pol, lo_a, lo_b);
        uint4    hi_u4 = kernels::lmh_r2_ldg_stream_na_u4(
            W_qhi + static_cast<size_t>(r) * STRIDE_W + lane * 8, l2_pol);
        uint16_t sc_u16 = kernels::lmh_r2_ldg_stream_na_u16(
            W_sc + static_cast<size_t>(r) * N_G64 + lane, l2_pol);

        for (; r < V; r += r_step) {
            const int r_nxt = r + r_step;
            uint4 lo_na{}, lo_nb{}, hi_n{};
            uint16_t sc_n = 0u;
            if (r_nxt < V) {
                kernels::lmh_r2_ldg_stream_256b_nopf(
                    W_qlo + static_cast<size_t>(r_nxt) * STRIDE_W + lane * 8, l2_pol, lo_na, lo_nb);
                hi_n = kernels::lmh_r2_ldg_stream_na_u4(
                    W_qhi + static_cast<size_t>(r_nxt) * STRIDE_W + lane * 8, l2_pol);
                sc_n = kernels::lmh_r2_ldg_stream_na_u16(
                    W_sc + static_cast<size_t>(r_nxt) * N_G64 + lane, l2_pol);
            }

            const uint32_t lo_w[8] = {lo_a.x, lo_a.y, lo_a.z, lo_a.w, lo_b.x, lo_b.y, lo_b.z, lo_b.w};
            const uint16_t hi_w[8] = {
                static_cast<uint16_t>(hi_u4.x),       static_cast<uint16_t>(hi_u4.x >> 16),
                static_cast<uint16_t>(hi_u4.y),       static_cast<uint16_t>(hi_u4.y >> 16),
                static_cast<uint16_t>(hi_u4.z),       static_cast<uint16_t>(hi_u4.z >> 16),
                static_cast<uint16_t>(hi_u4.w),       static_cast<uint16_t>(hi_u4.w >> 16)
            };

            const uint4* x_row = reinterpret_cast<const uint4*>(&sh_x[lane][0]);
            float gsum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                __half2 q[4];
                kernels::lmh_r2_unpack8_int6_fp16(lo_w[c], hi_w[c], bias, q);
                const uint4 xraw = x_row[c];
                const auto* xv   = reinterpret_cast<const __half2*>(&xraw);
                __half2 ha = __hmul2(xv[0], q[0]);
                ha = __hfma2(xv[1], q[1], ha);
                ha = __hfma2(xv[2], q[2], ha);
                ha = __hfma2(xv[3], q[3], ha);
                const float2 hf = __half22float2(ha);
                gsum += (hf.x + hf.y);
            }
            const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
            const float score = dmtp_warp_sum(gsum * sc);

            if (lane == b_cnt) {
                batch_key = dmtp_score_id_order_key(score, r);
            }
            if (++b_cnt == 32) {
                batch_key = dmtp_warp_sort32_desc(batch_key, lane);
                top16 = has_top16 ? dmtp_warp_merge_top16(top16, batch_key, lane) : batch_key;
                has_top16 = true;
                batch_key = 0ull;
                b_cnt = 0;
            }

            lo_a = lo_na; lo_b = lo_nb; hi_u4 = hi_n; sc_u16 = sc_n;
        }
    }

    if (b_cnt > 0) {
        batch_key = dmtp_warp_sort32_desc(batch_key, lane);
        top16 = has_top16 ? dmtp_warp_merge_top16(top16, batch_key, lane) : batch_key;
    }

    if (lane < 16) sm_top[warp][lane] = top16;
    __syncthreads();

    if (warp == 0) {
        uint64_t merged = (lane < 16) ? sm_top[0][lane] : 0ull;
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const uint64_t cand = (lane < 16) ? sm_top[w][lane] : 0ull;
            merged = dmtp_warp_merge_top16(merged, cand, lane);
        }
        if (lane < 16) {
            tile_ws[static_cast<int64_t>(blockIdx.x) * kDmtpSelectorTopK + lane] = merged;
        }
    }
}

// Wave W2 L1::no_allocate.L2::evict_first SIMT 32K H64-INT6 Head for `R=2..6` (`B=8` DMTP -> 1,550+ GB/s, 0B spills!)
template <int MAX_ROWS>
__global__ __launch_bounds__(128, 4)
void dmtp_h64_int6_head_logits_w2_kernel(
    const __half*   __restrict__ X_rot,  // [rows, H]
    const uint32_t* __restrict__ W_qlo,  // [V, H/8]
    const uint16_t* __restrict__ W_qhi,  // [V, H/8]
    const __half*   __restrict__ W_sc,   // [V, H/64]
    float*          __restrict__ Logits, // [rows, V]
    int32_t rows, int32_t V, int32_t H
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= V) return;

    const int n_kb64 = H >> 6;
    const int n_h256 = H >> 8;
    const int64_t stride_w = static_cast<int64_t>(H >> 3);
    const uint32_t* wlo = W_qlo + static_cast<int64_t>(row) * stride_w;
    const uint16_t* whi = W_qhi + static_cast<int64_t>(row) * stride_w;
    const __half*   wsc = W_sc  + static_cast<int64_t>(row) * n_kb64;
    const __half2 bias  = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();
    const int grp_in_256 = lane >> 3;

    float acc[MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const uint32_t lo = kernels::lmh_r2_ldg_stream_na_u32(wlo + h256 * 32 + lane, l2_pol);
        const uint16_t hi = kernels::lmh_r2_ldg_stream_na_u16(whi + h256 * 32 + lane, l2_pol);
        const uint16_t sc_raw = kernels::lmh_r2_ldg_stream_na_u16(wsc + h256 * 4 + grp_in_256, l2_pol);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));

        __half2 qh[4];
        kernels::lmh_r2_unpack8_int6_fp16(lo, hi, bias, qh);

        const int k_base = h256 * 256 + lane * 8;
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_rot + static_cast<int64_t>(r) * H + k_base));
                const auto* xv   = reinterpret_cast<const __half2*>(&xraw);
                __half2 ha = __hmul2(xv[0], qh[0]);
                ha = __hfma2(xv[1], qh[1], ha);
                ha = __hfma2(xv[2], qh[2], ha);
                ha = __hfma2(xv[3], qh[3], ha);
                const float2 hf = __half22float2(ha);
                acc[r] = fmaf(hf.x + hf.y, sc, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r < rows) {
            const float tot = dmtp_warp_sum(acc[r]);
            if (lane == 0) Logits[static_cast<int64_t>(r) * V + row] = tot;
        }
    }
}

template <int T_MAX>
__device__ __forceinline__ void dmtp_w2_tc_load_x256_h16(
    const __half* __restrict__ X_rot,
    uint2 (&sm_x_buf)[2][8][T_MAX + 1][4],
    int k_base,
    int H,
    int T_act,
    int tid
) {
    constexpr int TOTAL_U4 = T_MAX * 32;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int t   = idx >> 5;
        const int c   = idx & 31;
        const int p   = c >> 3;
        const int sub = c & 7;
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                X_rot + static_cast<size_t>(t) * H + k_base + c * 8));
            u0 = make_uint2(raw.x, raw.y);
            u1 = make_uint2(raw.z, raw.w);
        }
        sm_x_buf[0][sub][t][p] = u0;
        sm_x_buf[1][sub][t][p] = u1;
    }
}

template <int T_MAX>
__global__ __launch_bounds__(256, 3)
void dmtp_h64_int6_head_topk16_tc_w2_kernel(
    const __half*   __restrict__ X_rot,   // [T_act, H] FP16 rotated (H % 256 == 0)
    const uint32_t* __restrict__ W_qlo,   // [V, H/8]
    const uint16_t* __restrict__ W_qhi,   // [V, H/8]
    const __half*   __restrict__ W_sc,    // [V, H/64]
    uint64_t*       __restrict__ tile_ws, // [T_act, gridDim.x, 16]
    int32_t V,
    int32_t H,
    int32_t T_act
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int NWARPS  = 8;
    constexpr int BM_CTA  = NWARPS * 16; // 128 vocab rows/CTA -> 256 CTAs on V=32,768 (2x fewer X reloads & tiles!)
    constexpr int N_TILES = T_MAX / 8;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int p    = lane & 3;                      // 0..3 (exact H64 group within k256!)

    const int row_base = static_cast<int>(blockIdx.x) * BM_CTA;
    if (row_base >= V) return;

    union ShDraftHeadW2 {
        uint2 sm_x[2][2][8][T_MAX + 1][4]; // 9.2 KB (T=8) or 17.4 KB (T=16)
        float sh_ep[T_MAX][BM_CTA];        // 4 KB (T=8) or 8 KB (T=16)
    };
    __shared__ alignas(16) ShDraftHeadW2 sh_buf;

    const int n_k256      = H >> 8;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g64       = H >> 6;
    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    const int r0 = row_base + warp * 16 + g;
    const int r1 = r0 + 8;
    const size_t s0_row = static_cast<size_t>((r0 < V) ? r0 : 0);
    const size_t s1_row = static_cast<size_t>((r1 < V) ? r1 : 0);
    const uint32_t* wlo0 = W_qlo + s0_row * stride_w;
    const uint32_t* wlo1 = W_qlo + s1_row * stride_w;
    const uint16_t* whi0 = W_qhi + s0_row * stride_w;
    const uint16_t* whi1 = W_qhi + s1_row * stride_w;
    const __half*   sc0  = W_sc  + s0_row * n_g64;
    const __half*   sc1  = W_sc  + s1_row * n_g64;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    dmtp_w2_tc_load_x256_h16<T_MAX>(X_rot, sh_buf.sm_x[0], 0, H, T_act, tid);
    uint4 lo0_a, lo0_b, lo1_a, lo1_b;
    kernels::lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, lo0_a, lo0_b);
    kernels::lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, lo1_a, lo1_b);
    uint4 hi0_u4     = kernels::lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
    uint4 hi1_u4     = kernels::lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
    uint16_t sc0_u16 = kernels::lmh_r2_ldg_stream_na_u16(sc0 + p, l2_pol);
    uint16_t sc1_u16 = kernels::lmh_r2_ldg_stream_na_u16(sc1 + p, l2_pol);
    __syncthreads();

    for (int k256 = 0; k256 < n_k256; ++k256) {
        const int cur_buf  = k256 & 1;
        const int next_buf = cur_buf ^ 1;
        if (k256 + 1 < n_k256) {
            dmtp_w2_tc_load_x256_h16<T_MAX>(X_rot, sh_buf.sm_x[next_buf], (k256 + 1) * 256, H, T_act, tid);
        }

        const __half2 s0 = __half2half2(*reinterpret_cast<const __half*>(&sc0_u16));
        const __half2 s1 = __half2half2(*reinterpret_cast<const __half*>(&sc1_u16));

        const uint32_t lo0_w[8] = {lo0_a.x, lo0_a.y, lo0_a.z, lo0_a.w, lo0_b.x, lo0_b.y, lo0_b.z, lo0_b.w};
        const uint32_t lo1_w[8] = {lo1_a.x, lo1_a.y, lo1_a.z, lo1_a.w, lo1_b.x, lo1_b.y, lo1_b.z, lo1_b.w};
        const uint32_t hi0_w[8] = {
            hi0_u4.x, hi0_u4.x >> 16, hi0_u4.y, hi0_u4.y >> 16,
            hi0_u4.z, hi0_u4.z >> 16, hi0_u4.w, hi0_u4.w >> 16
        };
        const uint32_t hi1_w[8] = {
            hi1_u4.x, hi1_u4.x >> 16, hi1_u4.y, hi1_u4.y >> 16,
            hi1_u4.z, hi1_u4.z >> 16, hi1_u4.w, hi1_u4.w >> 16
        };

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t wl0 = lo0_w[sub];
            const uint32_t wl1 = lo1_w[sub];
            const uint32_t wh0 = hi0_w[sub];
            const uint32_t wh1 = hi1_w[sub];
            {
                uint32_t a0, a1, a2, a3;
                kernels::lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                kernels::lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint2 b = sh_buf.sm_x[cur_buf][0][sub][nt * 8 + g][p];
                    kernels::lmh_r2_tc_mma_m16n8k16_f32_f16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0, a1, a2, a3, b.x, b.y);
                }
            }
            {
                uint32_t a0, a1, a2, a3;
                kernels::lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                kernels::lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint2 b = sh_buf.sm_x[cur_buf][1][sub][nt * 8 + g][p];
                    kernels::lmh_r2_tc_mma_m16n8k16_f32_f16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0, a1, a2, a3, b.x, b.y);
                }
            }
        }

        if (k256 + 1 < n_k256) {
            const int nk = k256 + 1;
            kernels::lmh_r2_ldg_stream_256b_nopf(wlo0 + nk * 32 + p * 8, l2_pol, lo0_a, lo0_b);
            kernels::lmh_r2_ldg_stream_256b_nopf(wlo1 + nk * 32 + p * 8, l2_pol, lo1_a, lo1_b);
            hi0_u4  = kernels::lmh_r2_ldg_stream_na_u4(whi0 + nk * 32 + p * 8, l2_pol);
            hi1_u4  = kernels::lmh_r2_ldg_stream_na_u4(whi1 + nk * 32 + p * 8, l2_pol);
            sc0_u16 = kernels::lmh_r2_ldg_stream_na_u16(sc0 + nk * 4 + p, l2_pol);
            sc1_u16 = kernels::lmh_r2_ldg_stream_na_u16(sc1 + nk * 4 + p, l2_pol);
            __syncthreads();
        }
    }

    // Fused Online Per-CTA Top-16 in unioned SMEM `sh_buf.sh_ep[T_act][128]` (ZERO logit global write!)
    __syncthreads();
    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int t_even = nt * 8 + 2 * p;
        const int t_odd  = t_even + 1;
        if (t_even < T_act) {
            sh_buf.sh_ep[t_even][lr0] = acc[nt][0];
            sh_buf.sh_ep[t_even][lr1] = acc[nt][2];
        }
        if (t_odd < T_act) {
            sh_buf.sh_ep[t_odd][lr0] = acc[nt][1];
            sh_buf.sh_ep[t_odd][lr1] = acc[nt][3];
        }
    }
    __syncthreads();

    const int n_tiles = static_cast<int>(gridDim.x);
    const int tile_id = static_cast<int>(blockIdx.x);
    for (int t = warp; t < T_act; t += NWARPS) {
        uint64_t top16 = 0ull;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int loc = c * 32 + lane;
            const int id  = row_base + loc;
            uint64_t k = (id < V) ? dmtp_score_id_order_key(sh_buf.sh_ep[t][loc], id) : 0ull;
            k = dmtp_warp_sort32_desc(k, lane);
            top16 = (c == 0) ? k : dmtp_warp_merge_top16(top16, k, lane);
        }
        if (lane < 16) {
            tile_ws[(static_cast<int64_t>(t) * n_tiles + tile_id) * kDmtpSelectorTopK + lane] = top16;
        }
    }
}

// Fast Wave W2 SMEM-staged FP16 + L1::no_allocate OOV Supplement (`<= 512` rows from INT6-g32 target LM Head)
template <int MAX_ROWS>
__global__ __launch_bounds__(128, 4)
void dmtp_score_supplement_int6_g32_w2_kernel(
    const __nv_bfloat16* __restrict__ X,              // [rows, H]
    int32_t rows,
    const uint32_t*      __restrict__ lm_qlo,         // [V_full, H/8]
    const uint16_t*      __restrict__ lm_qhi,         // [V_full, H/8]
    const __half*        __restrict__ lm_sc,          // [V_full, H/32]
    const int32_t*       __restrict__ supp_ids,       // [<= 512]
    const int32_t*       __restrict__ supp_count_dev, // [1]
    float*               __restrict__ supp_logits,    // [rows, kDmtpMaxSupp]
    int32_t H
) {
    const int n_supp = min(*supp_count_dev, kDmtpMaxSupp);
    if (static_cast<int>(blockIdx.x) * 4 >= n_supp) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int u    = static_cast<int>(blockIdx.x) * 4 + warp;
    const bool u_ok = (u < n_supp);

    const int32_t tok      = u_ok ? supp_ids[u] : 0;
    const int n_h256       = H >> 8;
    const int n_g32        = H >> 5;
    const int64_t stride_w = static_cast<int64_t>(H >> 3);
    const uint32_t* wlo    = lm_qlo + static_cast<int64_t>(tok) * stride_w;
    const uint16_t* whi    = lm_qhi + static_cast<int64_t>(tok) * stride_w;
    const __half*   wsc    = lm_sc  + static_cast<int64_t>(tok) * n_g32;
    const __half2   bias   = __float2half2_rn(-1055.0f);
    const uint64_t  l2_pol = kernels::optc_l2_evict_first_policy();
    const int grp_in_256   = lane >> 2;

    __shared__ uint4 sm_x[MAX_ROWS][32]; // <= 7 KB SMEM (0-way conflict!)

    float acc[MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const int k_base = h256 * 256 + lane * 8;
        #pragma unroll
        for (int r = warp; r < MAX_ROWS; r += 4) {
            if (r < rows) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r) * H + k_base));
                uint4 conv;
                conv.x = kernels::lmh_v3_bf16x2_to_f16x2_satf_u32(raw.x);
                conv.y = kernels::lmh_v3_bf16x2_to_f16x2_satf_u32(raw.y);
                conv.z = kernels::lmh_v3_bf16x2_to_f16x2_satf_u32(raw.z);
                conv.w = kernels::lmh_v3_bf16x2_to_f16x2_satf_u32(raw.w);
                sm_x[r][lane] = conv;
            }
        }
        uint32_t lo = 0u;
        uint16_t hi = 0u;
        float sc = 0.0f;
        if (u_ok) {
            lo = kernels::lmh_r2_ldg_stream_na_u32(wlo + h256 * 32 + lane, l2_pol);
            hi = kernels::lmh_r2_ldg_stream_na_u16(whi + h256 * 32 + lane, l2_pol);
            const uint16_t sc_raw = kernels::lmh_r2_ldg_stream_na_u16(wsc + h256 * 8 + grp_in_256, l2_pol);
            sc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        }
        __syncthreads();

        if (u_ok) {
            __half2 qh[4];
            kernels::lmh_r2_unpack8_int6_fp16(lo, hi, bias, qh);
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const uint4 xraw = sm_x[r][lane];
                    const auto* xv   = reinterpret_cast<const __half2*>(&xraw);
                    __half2 ha = __hmul2(xv[0], qh[0]);
                    ha = __hfma2(xv[1], qh[1], ha);
                    ha = __hfma2(xv[2], qh[2], ha);
                    ha = __hfma2(xv[3], qh[3], ha);
                    const float2 hf = __half22float2(ha);
                    acc[r] = fmaf(hf.x + hf.y, sc, acc[r]);
                }
            }
        }
        __syncthreads();
    }

    if (u_ok) {
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                const float tot = dmtp_warp_sum(acc[r]);
                if (lane == 0) supp_logits[static_cast<int64_t>(r) * kDmtpMaxSupp + u] = tot;
            }
        }
    }
}

// Wave W2 16-Warp (512T) Global-Threshold Pruned Stage-2 Top-16 Reducer:
//   1) All 512 threads load each tile's top-1 key (`row_tiles[t*16]`) -> find exact 16th-largest tile max `global_thresh`!
//   2) Any tile with `t_max < global_thresh` is 100% mathematically proven to hold ZERO global top-16 entries -> SKIPPED!
//   3) Only the <= 16 surviving tiles (<= 1/warp!) are loaded and merged -> 100% bit-exact in ~3-4 us!
__global__ __launch_bounds__(512, 2)
void dflash_topk16_stage2_nblk_kernel(
    const uint64_t* __restrict__ tile_ws,        // [rows, n_tiles, 16] (n_tiles <= 512)
    int32_t n_tiles,
    const int32_t*  __restrict__ id_map,         // nullable [V_draft]
    const float*    __restrict__ supp_logits,    // nullable [rows, 512]
    const int32_t*  __restrict__ supp_ids,       // nullable [512]
    const int32_t*  __restrict__ supp_count_dev, // nullable [1]
    float*          __restrict__ out_vals,       // [rows, 16]
    int32_t*        __restrict__ out_ids         // [rows, 16]
) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    const uint64_t* row_tiles = tile_ws + static_cast<int64_t>(row) * n_tiles * kDmtpSelectorTopK;

    __shared__ uint64_t sm_tmax[kDmtpMaxTopkTiles];
    __shared__ uint64_t smem[16][16];
    __shared__ int32_t  sm_surv[kDmtpMaxTopkTiles];
    __shared__ int32_t  sm_nsurv;
    __shared__ uint64_t sm_thresh;

    // 1) Load every tile's top-1 key and find exact 16th-largest tile max (`sm_thresh`)
    uint64_t tmax_w = 0ull;
    if (tid < n_tiles) {
        tmax_w = row_tiles[static_cast<int64_t>(tid) * kDmtpSelectorTopK];
        sm_tmax[tid] = tmax_w;
    }
    uint64_t sorted_m = dmtp_warp_sort32_desc(tmax_w, lane);
    if (lane < 16) smem[warp][lane] = sorted_m;
    if (tid == 0) sm_nsurv = 0;
    __syncthreads();

    if (warp == 0) {
        uint64_t m16 = (lane < 16) ? smem[0][lane] : 0ull;
        const int active_w = (n_tiles + 31) >> 5;
        for (int w = 1; w < active_w; ++w) {
            const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
            m16 = dmtp_warp_merge_top16(m16, cand, lane);
        }
        if (lane == 15) sm_thresh = m16;
    }
    __syncthreads();

    // 2) Compact the surviving tiles (`t_max >= sm_thresh`, typically 16-24 out of 256-512!)
    const uint64_t g_thresh = sm_thresh;
    if (tid < n_tiles && sm_tmax[tid] >= g_thresh) {
        const int pos = atomicAdd(&sm_nsurv, 1);
        sm_surv[pos] = tid;
    }
    __syncthreads();

    // 3) Each of the 16 warps merges only its <= 2 surviving tiles!
    const int n_surv = sm_nsurv;
    uint64_t top16 = 0ull;
    for (int idx = warp; idx < n_surv; idx += 16) {
        const int t = sm_surv[idx];
        const uint64_t cand = (lane < 16) ? row_tiles[static_cast<int64_t>(t) * kDmtpSelectorTopK + lane] : 0ull;
        top16 = (idx == warp) ? cand : dmtp_warp_merge_top16(top16, cand, lane);
    }
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    uint64_t merged = 0ull;
    if (warp == 0) {
        merged = (lane < 16) ? smem[0][lane] : 0ull;
        const int active_w = min(16, n_surv);
        for (int w = 1; w < active_w; ++w) {
            const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged = dmtp_warp_merge_top16(merged, cand, lane);
        }
        if (id_map != nullptr && lane < 16 && merged != 0ull) {
            const int local_id = dmtp_id_from_order_key(merged);
            const float score  = dmtp_score_from_order_key(merged);
            merged = dmtp_score_id_order_key(score, id_map[local_id]);
        }
        if (id_map != nullptr) {
            merged = dmtp_warp_merge_top16(merged, 0ull, lane);
        }
    }

    if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
        const int n_supp = min(*supp_count_dev, kDmtpMaxSupp);
        if (n_supp > 0) {
            const float* srow = supp_logits + static_cast<int64_t>(row) * kDmtpMaxSupp;
            uint64_t stop16 = (tid < n_supp) ? dmtp_score_id_order_key(srow[tid], supp_ids[tid]) : 0ull;
            stop16 = dmtp_warp_sort32_desc(stop16, lane);
            __syncthreads();
            if (lane < 16) smem[warp][lane] = stop16;
            __syncthreads();
            if (warp == 0) {
                const int active_sw = (n_supp + 31) >> 5;
                for (int w = 0; w < active_sw; ++w) {
                    const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
                    const uint64_t thr  = __shfl_sync(0xffffffffu, merged, 15);
                    if (__any_sync(0xffffffffu, cand > thr)) {
                        merged = dmtp_warp_merge_top16(merged, cand, lane);
                    }
                }
            }
        }
    }

    if (warp == 0 && lane < 16) {
        out_vals[row * kDmtpSelectorTopK + lane] = dmtp_score_from_order_key(merged);
        out_ids[row * kDmtpSelectorTopK + lane]  = dmtp_id_from_order_key(merged);
    }
}

inline void launch_dflash_topk16_stage2_nblk(
    const uint64_t* tile_ws, int32_t rows, int32_t n_tiles,
    const int32_t* id_map, float* out_vals, int32_t* out_ids,
    cudaStream_t stream,
    const float* supp_logits = nullptr, const int32_t* supp_ids = nullptr, const int32_t* supp_count_dev = nullptr
) {
    if (rows <= 0 || n_tiles <= 0) return;
    dflash_topk16_stage2_nblk_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        tile_ws, n_tiles, id_map, supp_logits, supp_ids, supp_count_dev, out_vals, out_ids);
}

inline void launch_dflash_topk16(
    const float* logits, int32_t rows, int32_t vocab,
    const int32_t* id_map, uint64_t* tile_ws, float* out_vals, int32_t* out_ids,
    cudaStream_t stream,
    const float* supp_logits = nullptr, const int32_t* supp_ids = nullptr, const int32_t* supp_count_dev = nullptr
) {
    if (rows <= 0) return;
    dflash_topk16_stage1_kernel<<<dim3(kDmtpTopkTiles, static_cast<unsigned>(rows)), 256, 0, stream>>>(
        logits, vocab, tile_ws);
    dflash_topk16_stage2_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        tile_ws, id_map, supp_logits, supp_ids, supp_count_dev, out_vals, out_ids);
}

// ============================================================================
// 9) T1 Selector & Lazy Sequential Rank-256 Codebook Walk (`dflash_select_candidates`)
// ============================================================================
__global__ __launch_bounds__(32, 1)
void dmtp_t1_select_kernel(
    const float*              __restrict__ vals,          // [16] descending
    const int32_t*            __restrict__ ids,           // [16]
    const DmtpSamplingConfig* __restrict__ cfg_ptr,       // nullable -> greedy
    const int32_t*            __restrict__ pos0_dev,      // [1]
    const int32_t*            __restrict__ add_count_dev, // nullable
    const uint32_t*           __restrict__ seq_dev,       // nullable
    int32_t*                  __restrict__ frontier_out,  // [1]
    int32_t*                  __restrict__ t1_out,        // [1] (drafts[0])
    DmtpDraftDist*            __restrict__ dist_out,      // nullable
    int32_t*                  __restrict__ t1_alt_out = nullptr // nullable [1] (Wave I3 Branch 1 root)
) {
    __shared__ float s_probs[kDmtpSelectorTopK];
    __shared__ float s_unshaped[kDmtpSelectorTopK];
    if (threadIdx.x != 0) return;
    const int32_t frontier = (pos0_dev ? *pos0_dev : 0) + (add_count_dev ? *add_count_dev : 0);
    if (frontier_out != nullptr) *frontier_out = frontier;

    const float temp = (cfg_ptr != nullptr) ? cfg_ptr->temperature : 0.0f;
    const bool greedy = !(temp > 0.0f);
    int32_t t1_primary = ids[0];
    if (greedy) {
        *t1_out = t1_primary;
        if (dist_out != nullptr) {
            // Keep n = 0 for backward-compatible greedy semantics while recording exact T=1.0 softmax probs
            // for Wave Q3 greedy causal confidence truncation (`OPTC_DMTP_SPEC_CONF_GREEDY`).
            dist_out->n = 0;
            float max_s = vals[0];
            for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, vals[c]);
            float z = 0.0f;
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                s_unshaped[c] = expf(vals[c] - max_s);
                z += s_unshaped[c];
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                dist_out->ids[c]   = ids[c];
                dist_out->probs[c] = s_unshaped[c] * inv_z;
            }
        }
    } else {
        const float u = dmtp_sampling_uniform(cfg_ptr->seed, frontier, kSamplePurposeDraft, seq_dev ? *seq_dev : 0u);
        const int best = dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
            vals, temp, cfg_ptr->draft_temp_scale[0], cfg_ptr->draft_cut[0], u, s_probs);
        t1_primary = ids[best];
        *t1_out = t1_primary;
        if (dist_out != nullptr) {
            dist_out->n = kDmtpSelectorTopK;
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                dist_out->ids[c]   = ids[c];
                dist_out->probs[c] = s_probs[c];
            }
        }
    }

    if (t1_alt_out != nullptr) {
        int32_t best_alt = -1;
        if (greedy) {
            // vals[] is sorted descending -> first valid id distinct from t1_primary is exact top-2!
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                if (ids[c] >= 0 && ids[c] != t1_primary) {
                    best_alt = ids[c];
                    break;
                }
            }
        } else {
            float max_s = vals[0];
            for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, vals[c]);
            const float inv_t = 1.0f / temp;
            float z = 0.0f;
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                s_unshaped[c] = expf((vals[c] - max_s) * inv_t);
                z += s_unshaped[c];
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            float best_sc = -1.0f;
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                const int32_t tid_c = ids[c];
                if (tid_c < 0 || tid_c == t1_primary) continue;
                const float pv = s_unshaped[c] * inv_z;
                const float sc = fmaxf(0.0f, pv - s_probs[c]) + 0.25f * pv;
                if (sc > best_sc) {
                    best_sc  = sc;
                    best_alt = tid_c;
                }
            }
        }
        *t1_alt_out = (best_alt >= 0) ? best_alt : t1_primary;
    }
}

// 1 CTA, 256 threads (rank=256), lazy sequential codebook walk across `slots` (6 -> drafts[1..6]!).
// When `EMIT_TREE_EXTRAS == true`, also records unshaped slot softmax distributions (for both greedy
// and sampled modes) and scores 4 conditioned alternate-branch continuations using `pred_cb * g_proj . succ_cb`
// at zero extra NN cost (~10 us inside the same CTA!).
template <bool EMIT_TREE_EXTRAS = false>
__global__ __launch_bounds__(256, 1)
void dflash_select_candidates_kernel(
    const float*              __restrict__ topk_vals,    // [slots, 16]
    const int32_t*            __restrict__ topk_ids,     // [slots, 16]
    const float*              __restrict__ g_proj,       // [slots, 256]
    const __nv_bfloat16*      __restrict__ pred_cb,      // [V, 256]
    const __nv_bfloat16*      __restrict__ succ_cb,      // [V, 256]
    const int32_t*            __restrict__ anchor_dev,   // [1] (= drafts[0] = T1!)
    const int32_t*            __restrict__ frontier_dev, // [1]
    const uint32_t*           __restrict__ seq_dev,      // nullable
    const DmtpSamplingConfig* __restrict__ cfg_ptr,      // nullable -> greedy
    int32_t slots,
    int32_t*                  __restrict__ drafts_out,   // [slots] (= drafts[1..6])
    DmtpDraftDist*            __restrict__ dists_out,    // nullable [slots]
    int32_t slot_base,
    const float*              __restrict__ t1_topk_vals = nullptr, // nullable [16] (when EMIT_TREE_EXTRAS)
    const int32_t*            __restrict__ t1_topk_ids  = nullptr, // nullable [16] (when EMIT_TREE_EXTRAS)
    DmtpTreeExtras*           __restrict__ tree_extras  = nullptr  // nullable (when EMIT_TREE_EXTRAS)
) {
    const int r = static_cast<int>(threadIdx.x); // 0..255

    __shared__ float   warp_smem[8];
    __shared__ float   scores[kDmtpSelectorTopK];
    __shared__ float   s_probs[kDmtpSelectorTopK];
    __shared__ int32_t s_pred;
    __shared__ int32_t s_cids[kDmtpSelectorTopK];
    __shared__ int32_t s_cond_parent;
    __shared__ int32_t s_cond_slot;
    __shared__ int32_t s_t1_alts[2];
    __shared__ int32_t s_t1_alt1_best_d2;
    __shared__ int32_t s_t2_alt1;

    const bool greedy = (cfg_ptr == nullptr) || !(cfg_ptr->temperature > 0.0f);
    const float eff_temp = greedy ? 1.0f : cfg_ptr->temperature;
    const float inv_eff_t = 1.0f / eff_temp;
    const int32_t frontier = (frontier_dev != nullptr) ? *frontier_dev : 0;
    const uint32_t seq     = (seq_dev != nullptr) ? *seq_dev : 0u;

    if (r == 0) {
        s_pred = *anchor_dev;
        s_t1_alts[0] = -1;
        s_t1_alts[1] = -1;
        s_t1_alt1_best_d2 = -1;
        s_t2_alt1 = -1;
    }
    __syncthreads();

    for (int i = 0; i < slots; ++i) {
        const int32_t pred = s_pred;
        if (r < kDmtpSelectorTopK) {
            s_cids[r] = topk_ids[i * kDmtpSelectorTopK + r];
        }
        __syncthreads();

        const float p_g = __bfloat162float(pred_cb[static_cast<int64_t>(pred) * kDmtpSelectorRank + r]) *
                          g_proj[i * kDmtpSelectorRank + r];

        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            const int32_t cid = s_cids[c];
            const float prod  = p_g * __bfloat162float(succ_cb[static_cast<int64_t>(cid) * kDmtpSelectorRank + r]);
            const float dot   = dmtp_block_sum_256(prod, warp_smem);
            if (r == 0) scores[c] = topk_vals[i * kDmtpSelectorTopK + c] + dot;
            __syncthreads();
        }

        if (r == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDmtpSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                if (dists_out != nullptr) {
                    // Keep n = 0 for greedy semantics while publishing exact T=1.0 top-16 softmax probs
                    // so Wave Q3 greedy `choose_dmtp_spec_width` uses exact draft top-1 confidence `conf_j`.
                    dists_out[i].n = 0;
                    float z = 0.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        s_probs[c] = expf(scores[c] - best_s);
                        z += s_probs[c];
                    }
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        dists_out[i].ids[c]   = s_cids[c];
                        dists_out[i].probs[c] = s_probs[c] * inv_z;
                    }
                }
            } else {
                const int slot = min(slot_base + i, kDmtpMaxBlock - 1);
                const float u = dmtp_sampling_uniform(cfg_ptr->seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                best = dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
                    scores, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[slot], cfg_ptr->draft_cut[slot], u, s_probs);
                if (dists_out != nullptr) {
                    dists_out[i].n = kDmtpSelectorTopK;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        dists_out[i].ids[c]   = s_cids[c];
                        dists_out[i].probs[c] = s_probs[c];
                    }
                }
            }
            const int32_t chosen = s_cids[best];
            drafts_out[i] = chosen;
            s_pred        = chosen;

            if constexpr (EMIT_TREE_EXTRAS) {
                if (tree_extras != nullptr && (1 + i) < kDmtpMaxTotalDrafts) {
                    float max_s = scores[0];
                    for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, scores[c]);
                    float z = 0.0f;
                    float unshaped[kDmtpSelectorTopK];
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        unshaped[c] = expf((scores[c] - max_s) * inv_eff_t);
                        z += unshaped[c];
                    }
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    int best_alt = -1;
                    float best_alt_sc = -1.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        const float pv = unshaped[c] * inv_z;
                        tree_extras->slot_ids[1 + i][c]   = s_cids[c];
                        tree_extras->slot_probs[1 + i][c] = pv;
                        if (i == 0 && s_cids[c] != chosen && s_cids[c] >= 0) {
                            const float qv = (!greedy && dists_out != nullptr) ? s_probs[c] : 0.0f;
                            const float sc = (!greedy) ? (fmaxf(0.0f, pv - qv) + 0.25f * pv) : pv;
                            if (sc > best_alt_sc) {
                                best_alt_sc = sc;
                                best_alt    = s_cids[c];
                            }
                        }
                    }
                    if (i == 0) s_t2_alt1 = best_alt;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (EMIT_TREE_EXTRAS) {
        if (tree_extras != nullptr && t1_topk_vals != nullptr && t1_topk_ids != nullptr) {
            if (r == 0) {
                const int32_t t1_primary = *anchor_dev;
                float max_s = t1_topk_vals[0];
                for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, t1_topk_vals[c]);
                float z = 0.0f;
                float unshaped[kDmtpSelectorTopK];
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    unshaped[c] = expf((t1_topk_vals[c] - max_s) * inv_eff_t);
                    z += unshaped[c];
                }
                const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                // Compute shaped Q_1 for slot 0 into shared `s_probs` (0B stack frame!) to rank root alternates by residual gain!
                if (!greedy) {
                    dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
                        t1_topk_vals, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[0], cfg_ptr->draft_cut[0], 0.5f, s_probs);
                } else {
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) s_probs[c] = 0.0f;
                }
                int32_t a0 = -1, a1 = -1;
                float sc0 = -1.0f, sc1 = -1.0f;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    const int32_t tid_c = t1_topk_ids[c];
                    const float pv = unshaped[c] * inv_z;
                    tree_extras->slot_ids[0][c]   = tid_c;
                    tree_extras->slot_probs[0][c] = pv;
                    if (tid_c != t1_primary && tid_c >= 0) {
                        const float sc = (!greedy) ? (fmaxf(0.0f, pv - s_probs[c]) + 0.25f * pv) : pv;
                        if (sc > sc0) {
                            sc1 = sc0; a1 = a0;
                            sc0 = sc;  a0 = tid_c;
                        } else if (tid_c != a0 && sc > sc1) {
                            sc1 = sc;  a1 = tid_c;
                        }
                    }
                }
                s_t1_alts[0] = a0;
                s_t1_alts[1] = a1;
                // Zero-init continuation outputs + clear Dual-Root fields (populated by dmtp_select_dual_branch1_kernel if active)
                tree_extras->t1_alt_d2[0].parent_tok = -1; tree_extras->t1_alt_d2[0].count = 0;
                tree_extras->t1_alt_d2[1].parent_tok = -1; tree_extras->t1_alt_d2[1].count = 0;
                tree_extras->t1_alt1_d3.parent_tok   = -1; tree_extras->t1_alt1_d3.count   = 0;
                tree_extras->t2_alt1_d3.parent_tok   = -1; tree_extras->t2_alt1_d3.count   = 0;
                tree_extras->dual_root_active        = 0;
                tree_extras->branch1_t1              = -1;
                tree_extras->t1_top0_prob            = tree_extras->slot_probs[0][0];
                tree_extras->branch1_t1_prob         = 0.0f;
                tree_extras->branch2_t1              = -1;
                tree_extras->branch2_t1_prob         = 0.0f;
            }
            __syncthreads();

            // 4 conditioned branch continuations (each takes ~2.5 us in-CTA):
            //   step 0: slot 0 conditioned on T1_alt1       -> t1_alt_d2[0] (+ saves best_d2)
            //   step 1: slot 0 conditioned on T1_alt2       -> t1_alt_d2[1]
            //   step 2: slot 1 conditioned on T1_alt1_d2[0] -> t1_alt1_d3
            //   step 3: slot 1 conditioned on T2_alt1       -> t2_alt1_d3
            for (int step = 0; step < 4; ++step) {
                if (r == 0) {
                    int32_t par = -1;
                    int32_t sl  = 0;
                    if (step == 0)      { par = s_t1_alts[0];      sl = 0; }
                    else if (step == 1) { par = s_t1_alts[1];      sl = 0; }
                    else if (step == 2) { par = s_t1_alt1_best_d2; sl = 1; }
                    else                { par = s_t2_alt1;         sl = 1; }
                    s_cond_parent = (sl < slots && par >= 0) ? par : -1;
                    s_cond_slot   = sl;
                }
                __syncthreads();

                const int32_t par = s_cond_parent;
                const int32_t sl  = s_cond_slot;
                if (par >= 0) {
                    if (r < kDmtpSelectorTopK) {
                        s_cids[r] = topk_ids[sl * kDmtpSelectorTopK + r];
                    }
                    __syncthreads();

                    const float p_g = __bfloat162float(pred_cb[static_cast<int64_t>(par) * kDmtpSelectorRank + r]) *
                                      g_proj[sl * kDmtpSelectorRank + r];

                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        const int32_t cid = s_cids[c];
                        const float prod  = p_g * __bfloat162float(succ_cb[static_cast<int64_t>(cid) * kDmtpSelectorRank + r]);
                        const float dot   = dmtp_block_sum_256(prod, warp_smem);
                        if (r == 0) scores[c] = topk_vals[sl * kDmtpSelectorTopK + c] + dot;
                        __syncthreads();
                    }

                    if (r == 0) {
                        float max_s = scores[0];
                        for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, scores[c]);
                        float z = 0.0f;
                        float unshaped[kDmtpSelectorTopK];
                        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                            unshaped[c] = expf((scores[c] - max_s) * inv_eff_t);
                            z += unshaped[c];
                        }
                        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                        for (int c = 0; c < kDmtpSelectorTopK; ++c) unshaped[c] *= inv_z;

                        DmtpBranchContinuations* dst =
                            (step == 0) ? &tree_extras->t1_alt_d2[0] :
                            (step == 1) ? &tree_extras->t1_alt_d2[1] :
                            (step == 2) ? &tree_extras->t1_alt1_d3 :
                                          &tree_extras->t2_alt1_d3;
                        dst->parent_tok = par;
                        dst->count = 0;
                        uint32_t used_mask = 0u;
                        for (int k = 0; k < 4; ++k) {
                            int best_c = -1;
                            float best_p = -1.0f;
                            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                                if (((used_mask >> c) & 1u) != 0u) continue;
                                const int32_t cid = s_cids[c];
                                if (cid < 0) continue;
                                bool dup = false;
                                for (int j = 0; j < dst->count; ++j) {
                                    if (dst->ids[j] == cid) { dup = true; break; }
                                }
                                if (dup) continue;
                                if (unshaped[c] > best_p) {
                                    best_p = unshaped[c];
                                    best_c = c;
                                }
                            }
                            if (best_c < 0) break;
                            used_mask |= (1u << best_c);
                            dst->ids[dst->count]   = s_cids[best_c];
                            dst->probs[dst->count] = best_p;
                            ++dst->count;
                        }
                        if (step == 0 && dst->count > 0) {
                            s_t1_alt1_best_d2 = dst->ids[0];
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}

inline void launch_dmtp_t1_select(
    const float* vals, const int32_t* ids, const DmtpSamplingConfig* cfg_ptr,
    const int32_t* pos0_dev, const int32_t* add_count_dev, const uint32_t* seq_dev,
    int32_t* frontier_out, int32_t* t1_out, DmtpDraftDist* dist_out, cudaStream_t stream,
    int32_t* t1_alt_out = nullptr
) {
    dmtp_t1_select_kernel<<<1, 32, 0, stream>>>(
        vals, ids, cfg_ptr, pos0_dev, add_count_dev, seq_dev, frontier_out, t1_out, dist_out, t1_alt_out);
}

// Wave I3: 1-CTA (256T) Dual-Root Branch-1 Candidate Selector (exact rank-256 codebook walk for T2_b..T7_b!)
// Uses independent RNG stream (`purpose = kSamplePurposeDraft + 1`) so Branch 1's stochastic proposal
// distributions `branch1_dists[0..5]` yield exact TVD = 0 with full stochastic acceptance rate!
__global__ __launch_bounds__(256, 1)
void dmtp_select_dual_branch1_kernel(
    const float*              __restrict__ topk_vals_b1,   // [slots, 16]
    const int32_t*            __restrict__ topk_ids_b1,    // [slots, 16]
    const float*              __restrict__ g_proj_b1,      // [slots, 256]
    const __nv_bfloat16*      __restrict__ pred_cb,        // [V, 256]
    const __nv_bfloat16*      __restrict__ succ_cb,        // [V, 256]
    const int32_t*            __restrict__ t1_primary_dev, // [1] (= drafts[0] = T1_0)
    const int32_t*            __restrict__ t1_alt_dev,     // [1] (= Branch 1 root = T1_1)
    const float*              __restrict__ t1_topk_vals,   // [16]
    const int32_t*            __restrict__ t1_topk_ids,    // [16]
    const int32_t*            __restrict__ frontier_dev,   // [1]
    const uint32_t*           __restrict__ seq_dev,        // nullable
    const DmtpSamplingConfig* __restrict__ cfg_ptr,        // nullable -> greedy
    int32_t slots,
    int32_t slot_base,
    DmtpTreeExtras*           __restrict__ tree_extras
) {
    const int r = static_cast<int>(threadIdx.x); // 0..255
    if (tree_extras == nullptr) return;

    __shared__ float   warp_smem[8];
    __shared__ float   scores[kDmtpSelectorTopK];
    __shared__ float   s_probs[kDmtpSelectorTopK];
    __shared__ float   s_unshaped[kDmtpSelectorTopK];
    __shared__ int32_t s_pred;
    __shared__ int32_t s_cids[kDmtpSelectorTopK];

    const bool greedy      = (cfg_ptr == nullptr) || !(cfg_ptr->temperature > 0.0f);
    const float eff_temp   = greedy ? 1.0f : cfg_ptr->temperature;
    const float inv_eff_t  = 1.0f / eff_temp;
    const int32_t frontier = (frontier_dev != nullptr) ? *frontier_dev : 0;
    const uint32_t seq     = (seq_dev != nullptr) ? *seq_dev : 0u;

    if (r == 0) {
        const int32_t t1_primary = *t1_primary_dev;
        const int32_t t1_alt     = *t1_alt_dev;
        float max_s = t1_topk_vals[0];
        for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, t1_topk_vals[c]);
        float z = 0.0f;
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            s_unshaped[c] = expf((t1_topk_vals[c] - max_s) * inv_eff_t);
            z += s_unshaped[c];
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int c = 0; c < kDmtpSelectorTopK; ++c) s_unshaped[c] *= inv_z;

        if (!greedy) {
            dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
                t1_topk_vals, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[0], cfg_ptr->draft_cut[0], 0.5f, s_probs);
        } else {
            for (int c = 0; c < kDmtpSelectorTopK; ++c) s_probs[c] = 0.0f;
        }

        float p_top0 = 0.0f;
        float p_b1   = 0.0f;
        int32_t b2_tok = -1;
        float b2_prob  = 0.0f;
        float b2_sc    = -1.0f;
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            const float pv = s_unshaped[c];
            const int32_t tid_c = t1_topk_ids[c];
            if (pv > p_top0) p_top0 = pv;
            if (tid_c == t1_alt) p_b1 += pv;
            if (tid_c >= 0 && tid_c != t1_primary && tid_c != t1_alt) {
                const float sc = (!greedy) ? (fmaxf(0.0f, pv - s_probs[c]) + 0.25f * pv) : pv;
                if (sc > b2_sc) {
                    b2_sc   = sc;
                    b2_tok  = tid_c;
                    b2_prob = pv;
                }
            }
        }

        tree_extras->dual_root_active = (t1_alt >= 0 && t1_alt != t1_primary) ? 1 : 0;
        tree_extras->branch1_t1       = t1_alt;
        tree_extras->t1_top0_prob     = p_top0;
        tree_extras->branch1_t1_prob  = p_b1;
        tree_extras->branch2_t1       = b2_tok;
        tree_extras->branch2_t1_prob  = b2_prob;
        s_pred = (t1_alt >= 0) ? t1_alt : t1_primary;
    }
    __syncthreads();

    const int n_slots = min(slots, kDmtpMaxScoredSlots);
    for (int i = 0; i < n_slots; ++i) {
        const int32_t pred = s_pred;
        if (r < kDmtpSelectorTopK) {
            s_cids[r] = topk_ids_b1[i * kDmtpSelectorTopK + r];
        }
        __syncthreads();

        const float p_g = __bfloat162float(pred_cb[static_cast<int64_t>(pred) * kDmtpSelectorRank + r]) *
                          g_proj_b1[i * kDmtpSelectorRank + r];

        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            const int32_t cid = s_cids[c];
            const float prod  = p_g * __bfloat162float(succ_cb[static_cast<int64_t>(cid) * kDmtpSelectorRank + r]);
            const float dot   = dmtp_block_sum_256(prod, warp_smem);
            if (r == 0) scores[c] = topk_vals_b1[i * kDmtpSelectorTopK + c] + dot;
            __syncthreads();
        }

        if (r == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDmtpSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                tree_extras->branch1_dists[i].n = 0;
            } else {
                const int slot = min(slot_base + i, kDmtpMaxBlock - 1);
                const float u = dmtp_sampling_uniform(cfg_ptr->seed, frontier + 1 + i, kSamplePurposeDraft + 1, seq);
                best = dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
                    scores, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[slot], cfg_ptr->draft_cut[slot], u, s_probs);
                tree_extras->branch1_dists[i].n = kDmtpSelectorTopK;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    tree_extras->branch1_dists[i].ids[c]   = s_cids[c];
                    tree_extras->branch1_dists[i].probs[c] = s_probs[c];
                }
            }

            float max_s = scores[0];
            for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, scores[c]);
            float z = 0.0f;
            for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                s_unshaped[c] = expf((scores[c] - max_s) * inv_eff_t);
                z += s_unshaped[c];
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;

            const int32_t chosen = s_cids[best];
            tree_extras->branch1_drafts[i] = chosen;
            tree_extras->branch1_probs[i]  = s_unshaped[best] * inv_z;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

inline void launch_dmtp_select_dual_branch1(
    const float* topk_vals_b1, const int32_t* topk_ids_b1, const float* g_proj_b1,
    const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* t1_primary_dev, const int32_t* t1_alt_dev,
    const float* t1_topk_vals, const int32_t* t1_topk_ids,
    const int32_t* frontier_dev, const uint32_t* seq_dev, const DmtpSamplingConfig* cfg_ptr,
    int32_t slots, DmtpTreeExtras* tree_extras, cudaStream_t stream, int32_t slot_base = 1
) {
    if (tree_extras == nullptr) return;
    dmtp_select_dual_branch1_kernel<<<1, 256, 0, stream>>>(
        topk_vals_b1, topk_ids_b1, g_proj_b1, pred_cb, succ_cb,
        t1_primary_dev, t1_alt_dev, t1_topk_vals, t1_topk_ids,
        frontier_dev, seq_dev, cfg_ptr, slots, slot_base, tree_extras);
}

// Wave I3: Pack 2*scored_slots Dual-Root scored rows (`dmtp_out[1..S]` and `dmtp_out[B_br+1..B_br+S]`) into contiguous `[2*S, H]`!
__global__ __launch_bounds__(256, 4)
void dmtp_pack_dual_scored_rows_kernel(
    const __nv_bfloat16* __restrict__ dmtp_out, // [2*B_br, H]
    __nv_bfloat16*       __restrict__ packed,   // [2*scored_slots, H]
    int32_t B_br, int32_t H, int32_t scored_slots
) {
    const int row     = static_cast<int>(blockIdx.x); // 0..(2*scored_slots-1)
    const int br      = row / scored_slots;           // 0 or 1
    const int s       = row - br * scored_slots;      // 0..(scored_slots-1)
    const int src_row = br * B_br + 1 + s;            // 1..S or B_br+1..B_br+S
    const int tid     = static_cast<int>(threadIdx.x);
    const int chunks  = H >> 3;
    const auto* src = reinterpret_cast<const uint4*>(dmtp_out + static_cast<int64_t>(src_row) * H);
    auto*       dst = reinterpret_cast<uint4*>(packed + static_cast<int64_t>(row) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_pack_dual_scored_rows(
    const __nv_bfloat16* dmtp_out, __nv_bfloat16* packed,
    int32_t B_br, int32_t H, cudaStream_t stream,
    int32_t scored_slots = kDmtpScoredSlots
) {
    const int32_t total_rows = kDmtpMaxBranches * scored_slots;
    if (total_rows <= 0) return;
    dmtp_pack_dual_scored_rows_kernel<<<static_cast<unsigned>(total_rows), 256, 0, stream>>>(
        dmtp_out, packed, B_br, H, scored_slots);
}

// Wave S2: Multi-CTA (`gridDim.x = slots`, 512T = 16 warps/CTA) Parallel Rank-256 Codebook Selector!
//   - Eliminates 1-CTA sequential HBM codebook gathers across 6-14 slots by precomputing all candidate
//     transition scores in parallel across `slots` SMs (1 warp = 1 coalesced 512B `uint4` codebook row!),
//     with exact IEEE-754 butterfly reduction (`diff_bits == 0` vs `dflash_select_candidates_kernel`!).
//   - Self-resetting atomic turnstile runs the tiny L2-only sequential walk + optional 4-step tree extras
//     in the final arriving CTA with ZERO extra kernel launches and 0B register spills!
template <bool EMIT_TREE_EXTRAS = false>
__global__ __launch_bounds__(512, 1)
void dflash_select_candidates_multicta_kernel(
    const float*              __restrict__ topk_vals,    // [slots, 16]
    const int32_t*            __restrict__ topk_ids,     // [slots, 16]
    const float*              __restrict__ g_proj,       // [slots, 256]
    const __nv_bfloat16*      __restrict__ pred_cb,      // [V, 256]
    const __nv_bfloat16*      __restrict__ succ_cb,      // [V, 256]
    const int32_t*            __restrict__ anchor_dev,   // [1] (= drafts[0] = T1!)
    const int32_t*            __restrict__ frontier_dev, // [1]
    const uint32_t*           __restrict__ seq_dev,      // nullable
    const DmtpSamplingConfig* __restrict__ cfg_ptr,      // nullable -> greedy
    int32_t slots,
    int32_t*                  __restrict__ drafts_out,   // [slots]
    DmtpDraftDist*            __restrict__ dists_out,    // nullable [slots]
    int32_t slot_base,
    float*                    __restrict__ score_ws,     // [slots, 16, 16] L2-resident scratch
    uint32_t*                 __restrict__ done_counter, // [1] zero-init self-resetting turnstile
    const float*              __restrict__ t1_topk_vals = nullptr,
    const int32_t*            __restrict__ t1_topk_ids  = nullptr,
    DmtpTreeExtras*           __restrict__ tree_extras  = nullptr
) {
    const int slot_i = static_cast<int>(blockIdx.x); // 0..slots-1
    const int tid    = static_cast<int>(threadIdx.x); // 0..511
    const int warp   = tid >> 5;                      // 0..15
    const int lane   = tid & 31;                      // 0..31

    union ShSel {
        struct {
            __nv_bfloat16 succ[kDmtpSelectorTopK][kDmtpSelectorRank]; // 8 KB
            __nv_bfloat16 pred[kDmtpSelectorTopK][kDmtpSelectorRank]; // 8 KB
            float         g[kDmtpSelectorRank];                       // 1 KB
        } s1;
        struct {
            float   scores[kDmtpSelectorTopK];
            float   probs[kDmtpSelectorTopK];
            float   unshaped[kDmtpSelectorTopK];
            int32_t cids[kDmtpSelectorTopK];
        } ep;
    };
    __shared__ alignas(16) ShSel sh;
    __shared__ int32_t s_pids[kDmtpSelectorTopK];
    __shared__ int32_t s_cids[kDmtpSelectorTopK];
    __shared__ float   s_tvals[kDmtpSelectorTopK];
    __shared__ float   s_t1_unshaped[kDmtpSelectorTopK];
    __shared__ float   s_t1_probs[kDmtpSelectorTopK];
    __shared__ int32_t s_n_preds;
    __shared__ int     s_is_last;

    const bool greedy      = (cfg_ptr == nullptr) || !(cfg_ptr->temperature > 0.0f);
    const float eff_temp   = greedy ? 1.0f : cfg_ptr->temperature;
    const float inv_eff_t  = 1.0f / eff_temp;

    // 1) Load slot `slot_i` g_proj, candidate IDs, base topk_vals, and predecessor IDs
    if (tid < 64) {
        *reinterpret_cast<float4*>(&sh.s1.g[tid * 4]) =
            *reinterpret_cast<const float4*>(g_proj + static_cast<int64_t>(slot_i) * kDmtpSelectorRank + tid * 4);
    }
    if (tid < kDmtpSelectorTopK) {
        s_cids[tid]  = topk_ids[slot_i * kDmtpSelectorTopK + tid];
        s_tvals[tid] = topk_vals[slot_i * kDmtpSelectorTopK + tid];
    }
    if (slot_i == 0) {
        if (tid == 0) {
            const int32_t t1_primary = *anchor_dev;
            s_pids[0] = t1_primary;
            s_n_preds = 1;
            if constexpr (EMIT_TREE_EXTRAS) {
                if (tree_extras != nullptr && t1_topk_vals != nullptr && t1_topk_ids != nullptr) {
                    float max_s = t1_topk_vals[0];
                    for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, t1_topk_vals[c]);
                    float z = 0.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        s_t1_unshaped[c] = expf((t1_topk_vals[c] - max_s) * inv_eff_t);
                        z += s_t1_unshaped[c];
                    }
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    if (!greedy) {
                        dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
                            t1_topk_vals, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[0], cfg_ptr->draft_cut[0], 0.5f, s_t1_probs);
                    } else {
                        for (int c = 0; c < kDmtpSelectorTopK; ++c) s_t1_probs[c] = 0.0f;
                    }
                    int32_t a0 = -1, a1 = -1;
                    float sc0 = -1.0f, sc1 = -1.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        const int32_t tid_c = t1_topk_ids[c];
                        const float pv = s_t1_unshaped[c] * inv_z;
                        tree_extras->slot_ids[0][c]   = tid_c;
                        tree_extras->slot_probs[0][c] = pv;
                        if (tid_c != t1_primary && tid_c >= 0) {
                            const float sc = (!greedy) ? (fmaxf(0.0f, pv - s_t1_probs[c]) + 0.25f * pv) : pv;
                            if (sc > sc0) {
                                sc1 = sc0; a1 = a0;
                                sc0 = sc;  a0 = tid_c;
                            } else if (tid_c != a0 && sc > sc1) {
                                sc1 = sc;  a1 = tid_c;
                            }
                        }
                    }
                    s_pids[1] = a0;
                    s_pids[2] = a1;
                    s_n_preds = 3;
                    // Publish a0, a1 and zero-init remaining tree_extras fields before turnstile fence
                    tree_extras->t1_alt_d2[0].parent_tok = a0; tree_extras->t1_alt_d2[0].count = 0;
                    tree_extras->t1_alt_d2[1].parent_tok = a1; tree_extras->t1_alt_d2[1].count = 0;
                    tree_extras->t1_alt1_d3.parent_tok   = -1; tree_extras->t1_alt1_d3.count   = 0;
                    tree_extras->t2_alt1_d3.parent_tok   = -1; tree_extras->t2_alt1_d3.count   = 0;
                    tree_extras->dual_root_active        = 0;
                    tree_extras->branch1_t1              = -1;
                    tree_extras->t1_top0_prob            = tree_extras->slot_probs[0][0];
                    tree_extras->branch1_t1_prob         = 0.0f;
                    tree_extras->branch2_t1              = -1;
                    tree_extras->branch2_t1_prob         = 0.0f;
                }
            }
        }
    } else {
        if (tid < kDmtpSelectorTopK) {
            s_pids[tid] = topk_ids[(slot_i - 1) * kDmtpSelectorTopK + tid];
        }
        if (tid == 0) s_n_preds = kDmtpSelectorTopK;
    }
    __syncthreads();

    // 2) Parallel coalesced 1-row-per-warp HBM codebook loads (512B/warp = 1 uint4/lane!)
    const int n_preds = s_n_preds;
    {
        const int32_t cid = s_cids[warp];
        *reinterpret_cast<uint4*>(&sh.s1.succ[warp][lane * 8]) = (cid >= 0)
            ? __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<int64_t>(cid) * kDmtpSelectorRank + lane * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (warp < n_preds) {
        const int32_t pid = s_pids[warp];
        *reinterpret_cast<uint4*>(&sh.s1.pred[warp][lane * 8]) = (pid >= 0)
            ? __ldg(reinterpret_cast<const uint4*>(pred_cb + static_cast<int64_t>(pid) * kDmtpSelectorRank + lane * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 3) Bit-exact rank-256 transition dot products (exact `dmtp_block_sum_256` butterfly tree!)
    if (warp < n_preds && s_pids[warp] >= 0) {
        float pg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = k * 32 + lane;
            pg[k] = __bfloat162float(sh.s1.pred[warp][r]) * sh.s1.g[r];
        }
        float* row_out = score_ws + (static_cast<int64_t>(slot_i) * kDmtpSelectorTopK + warp) * kDmtpSelectorTopK;
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            float ws[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = k * 32 + lane;
                ws[k] = dmtp_warp_sum(pg[k] * __bfloat162float(sh.s1.succ[c][r]));
            }
            const float dot = ((ws[0] + ws[4]) + (ws[2] + ws[6])) + ((ws[1] + ws[5]) + (ws[3] + ws[7]));
            if (lane == 0) row_out[c] = s_tvals[c] + dot;
        }
    }

    // 4) Self-resetting turnstile: last arriving CTA performs L2-only sequential walk!
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(done_counter, 1u);
        s_is_last = (prev == static_cast<uint32_t>(slots - 1)) ? 1 : 0;
        if (s_is_last) *done_counter = 0u;
    }
    __syncthreads();
    if (!s_is_last || tid != 0) return;

    const int32_t frontier = (frontier_dev != nullptr) ? *frontier_dev : 0;
    const uint32_t seq     = (seq_dev != nullptr) ? *seq_dev : 0u;
    int32_t t2_alt1_tok = -1;
    int32_t t2_alt1_idx = -1;

    int prev_idx = 0; // slot 0 always uses row 0 (`*anchor_dev`)
    for (int i = 0; i < slots; ++i) {
        const float* sc_ptr = score_ws + (static_cast<int64_t>(i) * kDmtpSelectorTopK + prev_idx) * kDmtpSelectorTopK;
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            sh.ep.scores[c] = __ldcg(sc_ptr + c);
            sh.ep.cids[c]   = topk_ids[i * kDmtpSelectorTopK + c];
        }

        int best = 0;
        if (greedy) {
            float best_s = sh.ep.scores[0];
            for (int c = 1; c < kDmtpSelectorTopK; ++c) {
                if (sh.ep.scores[c] > best_s) {
                    best_s = sh.ep.scores[c];
                    best   = c;
                }
            }
            if (dists_out != nullptr) {
                dists_out[i].n = 0;
                float z = 0.0f;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    sh.ep.probs[c] = expf(sh.ep.scores[c] - best_s);
                    z += sh.ep.probs[c];
                }
                const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    dists_out[i].ids[c]   = sh.ep.cids[c];
                    dists_out[i].probs[c] = sh.ep.probs[c] * inv_z;
                }
            }
        } else {
            const int slot = min(slot_base + i, kDmtpMaxBlock - 1);
            const float u = dmtp_sampling_uniform(cfg_ptr->seed, frontier + 1 + i, kSamplePurposeDraft, seq);
            best = dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
                sh.ep.scores, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[slot], cfg_ptr->draft_cut[slot], u, sh.ep.probs);
            if (dists_out != nullptr) {
                dists_out[i].n = kDmtpSelectorTopK;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    dists_out[i].ids[c]   = sh.ep.cids[c];
                    dists_out[i].probs[c] = sh.ep.probs[c];
                }
            }
        }
        const int32_t chosen = sh.ep.cids[best];
        drafts_out[i] = chosen;
        prev_idx      = best;

        if constexpr (EMIT_TREE_EXTRAS) {
            if (tree_extras != nullptr && (1 + i) < kDmtpMaxTotalDrafts) {
                float max_s = sh.ep.scores[0];
                for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, sh.ep.scores[c]);
                float z = 0.0f;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    sh.ep.unshaped[c] = expf((sh.ep.scores[c] - max_s) * inv_eff_t);
                    z += sh.ep.unshaped[c];
                }
                const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                int best_alt = -1;
                int best_alt_c = -1;
                float best_alt_sc = -1.0f;
                for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                    const float pv = sh.ep.unshaped[c] * inv_z;
                    tree_extras->slot_ids[1 + i][c]   = sh.ep.cids[c];
                    tree_extras->slot_probs[1 + i][c] = pv;
                    if (i == 0 && sh.ep.cids[c] != chosen && sh.ep.cids[c] >= 0) {
                        const float qv = (!greedy && dists_out != nullptr) ? sh.ep.probs[c] : 0.0f;
                        const float sc = (!greedy) ? (fmaxf(0.0f, pv - qv) + 0.25f * pv) : pv;
                        if (sc > best_alt_sc) {
                            best_alt_sc = sc;
                            best_alt    = sh.ep.cids[c];
                            best_alt_c  = c;
                        }
                    }
                }
                if (i == 0) {
                    t2_alt1_tok = best_alt;
                    t2_alt1_idx = best_alt_c;
                }
            }
        }
    }

    if constexpr (EMIT_TREE_EXTRAS) {
        if (tree_extras != nullptr && t1_topk_vals != nullptr && t1_topk_ids != nullptr) {
            const int32_t a0 = tree_extras->t1_alt_d2[0].parent_tok;
            const int32_t a1 = tree_extras->t1_alt_d2[1].parent_tok;
            tree_extras->t1_alt_d2[0].parent_tok = -1;
            tree_extras->t1_alt_d2[1].parent_tok = -1;
            int32_t t1_alt1_best_d2_tok = -1;
            int32_t t1_alt1_best_d2_idx = -1;

            for (int step = 0; step < 4; ++step) {
                int32_t par = -1;
                int32_t sl  = 0;
                int32_t row_idx = -1;
                if (step == 0)      { par = a0;                  sl = 0; row_idx = 1; }
                else if (step == 1) { par = a1;                  sl = 0; row_idx = 2; }
                else if (step == 2) { par = t1_alt1_best_d2_tok; sl = 1; row_idx = t1_alt1_best_d2_idx; }
                else                { par = t2_alt1_tok;         sl = 1; row_idx = t2_alt1_idx; }

                if (sl < slots && par >= 0 && row_idx >= 0) {
                    const float* sc_ptr = score_ws + (static_cast<int64_t>(sl) * kDmtpSelectorTopK + row_idx) * kDmtpSelectorTopK;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        sh.ep.scores[c] = __ldcg(sc_ptr + c);
                        sh.ep.cids[c]   = topk_ids[sl * kDmtpSelectorTopK + c];
                    }
                    float max_s = sh.ep.scores[0];
                    for (int c = 1; c < kDmtpSelectorTopK; ++c) max_s = fmaxf(max_s, sh.ep.scores[c]);
                    float z = 0.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                        sh.ep.unshaped[c] = expf((sh.ep.scores[c] - max_s) * inv_eff_t);
                        z += sh.ep.unshaped[c];
                    }
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    for (int c = 0; c < kDmtpSelectorTopK; ++c) sh.ep.unshaped[c] *= inv_z;

                    DmtpBranchContinuations* dst =
                        (step == 0) ? &tree_extras->t1_alt_d2[0] :
                        (step == 1) ? &tree_extras->t1_alt_d2[1] :
                        (step == 2) ? &tree_extras->t1_alt1_d3 :
                                      &tree_extras->t2_alt1_d3;
                    dst->parent_tok = par;
                    dst->count = 0;
                    uint32_t used_mask = 0u;
                    int32_t first_best_c = -1;
                    for (int k = 0; k < 4; ++k) {
                        int best_c = -1;
                        float best_p = -1.0f;
                        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
                            if (((used_mask >> c) & 1u) != 0u) continue;
                            const int32_t cid = sh.ep.cids[c];
                            if (cid < 0) continue;
                            bool dup = false;
                            for (int j = 0; j < dst->count; ++j) {
                                if (dst->ids[j] == cid) { dup = true; break; }
                            }
                            if (dup) continue;
                            if (sh.ep.unshaped[c] > best_p) {
                                best_p = sh.ep.unshaped[c];
                                best_c = c;
                            }
                        }
                        if (best_c < 0) break;
                        if (dst->count == 0) first_best_c = best_c;
                        used_mask |= (1u << best_c);
                        dst->ids[dst->count]   = sh.ep.cids[best_c];
                        dst->probs[dst->count] = best_p;
                        ++dst->count;
                    }
                    if (step == 0 && dst->count > 0) {
                        t1_alt1_best_d2_tok = dst->ids[0];
                        t1_alt1_best_d2_idx = first_best_c;
                    }
                }
            }
        }
    }
}

// Wave Y2a: Warp-16 Bit-Exact Helper Primitives for Candidate Selector (`0` diff bits vs `dmtp_draft_shaped_sample<16>`)
__device__ __forceinline__ void dmtp_warp16_argmax(float val, int idx, float& out_v, int& out_i) {
    float mv = val;
    int   mi = idx;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0x0000ffffu, mv, off, 16);
        const int   oi = __shfl_xor_sync(0x0000ffffu, mi, off, 16);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
    out_v = mv;
    out_i = mi;
}

__device__ __forceinline__ float dmtp_warp16_exact_seq_sum(float v) {
    float z = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        z += __shfl_sync(0x0000ffffu, v, c, 16);
    }
    return z;
}

__device__ __forceinline__ int dmtp_warp16_shaped_sample(
    float sc_c, int lane, float temperature, float scale, float cut, float u, float& p_out,
    float* unshaped_out = nullptr
) {
    float max_s = sc_c;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        max_s = fmaxf(max_s, __shfl_xor_sync(0x0000ffffu, max_s, off, 16));
    }
    const float inv_t = 1.0f / (temperature * scale);
    float p_c = expf((sc_c - max_s) * inv_t);
    const float z = dmtp_warp16_exact_seq_sum(p_c);
    const float inv_z = 1.0f / z;
    p_c *= inv_z;
    if (unshaped_out != nullptr) *unshaped_out = p_c;
    if (cut < 1.0f) {
        // 10-step branchless bitonic sort (descending by p_c, ties broken by ascending lane!) -> exact 0-bit-diff top-p!
        uint64_t key = (static_cast<uint64_t>(dmtp_ordered_score_bits(p_c)) << 32) |
                       static_cast<uint32_t>(0xffffffffu - static_cast<uint32_t>(lane));
        auto bstep = [&](int j, bool desc) {
            const uint64_t other = __shfl_xor_sync(0x0000ffffu, key, j, 16);
            const bool is_hi = (lane & j) != 0;
            const bool want_max = desc ? !is_hi : is_hi;
            key = want_max ? ((key > other) ? key : other) : ((key < other) ? key : other);
        };
        const bool d2 = (lane & 2) == 0;
        const bool d4 = (lane & 4) == 0;
        const bool d8 = (lane & 8) == 0;
        bstep(1, d2);
        bstep(2, d4); bstep(1, d4);
        bstep(4, d8); bstep(2, d8); bstep(1, d8);
        bstep(8, true); bstep(4, true); bstep(2, true); bstep(1, true);

        const float   sp_k  = dmtp_score_from_order_key(key);
        const int32_t sid_k = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(key));
        uint32_t keep_mask = 0u;
        float mass = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (!(mass < cut)) break;
            const float   pk = __shfl_sync(0x0000ffffu, sp_k,  k, 16);
            const int32_t ik = __shfl_sync(0x0000ffffu, sid_k, k, 16);
            keep_mask |= (1u << ik);
            mass += pk;
        }
        const float inv_m = 1.0f / mass;
        p_c = ((keep_mask >> lane) & 1u) ? (p_c * inv_m) : 0.0f;
    }
    p_out = p_c;
    int picked = -1;
    float cdf = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const float pc = __shfl_sync(0x0000ffffu, p_c, c, 16);
        if (!(pc > 0.0f)) continue;
        picked = c;
        cdf += pc;
        if (u < cdf) break;
    }
    return (picked < 0) ? 0 : picked;
}

// Wave Y2a: High-Parallelism (`1 + (slots-1)*4` CTAs x 512T) + Warp-16 Bit-Exact Epilogue Candidate Selector!
//   - Phase 1-3: Splits predecessors across 4 CTAs/slot (`53` CTAs for B=16, 4 warps/pred = 4x fewer shuffles/warp, 11.7 KB SMEM!)
//     keeping the EXACT `dmtp_block_sum_256` butterfly order (`0` bit diffs!).
//   - Phase 4: Replaces the 60-90 us `tid==0` serial epilogue with a 16-lane warp-parallel epilogue (`0` bit diffs across
//     greedy, sampled `T=1.0` + `cut<1.0`, `dists_out`, and `EMIT_TREE_EXTRAS`!).
template <bool EMIT_TREE_EXTRAS = false>
__global__ __launch_bounds__(512, 1)
void dflash_select_candidates_y2_kernel(
    const float*              __restrict__ topk_vals,    // [slots, 16]
    const int32_t*            __restrict__ topk_ids,     // [slots, 16]
    const float*              __restrict__ g_proj,       // [slots, 256]
    const __nv_bfloat16*      __restrict__ pred_cb,      // [V, 256]
    const __nv_bfloat16*      __restrict__ succ_cb,      // [V, 256]
    const int32_t*            __restrict__ anchor_dev,   // [1] (= drafts[0] = T1!)
    const int32_t*            __restrict__ frontier_dev, // [1]
    const uint32_t*           __restrict__ seq_dev,      // nullable
    const DmtpSamplingConfig* __restrict__ cfg_ptr,      // nullable -> greedy
    int32_t slots,
    int32_t*                  __restrict__ drafts_out,   // [slots]
    DmtpDraftDist*            __restrict__ dists_out,    // nullable [slots]
    int32_t slot_base,
    float*                    __restrict__ score_ws,     // [slots, 16, 16] L2-resident scratch
    uint32_t*                 __restrict__ done_counter, // [1] zero-init self-resetting turnstile
    const float*              __restrict__ t1_topk_vals = nullptr,
    const int32_t*            __restrict__ t1_topk_ids  = nullptr,
    DmtpTreeExtras*           __restrict__ tree_extras  = nullptr
) {
    const int bid        = static_cast<int>(blockIdx.x);
    const int total_ctas = (slots > 1) ? (1 + (slots - 1) * 4) : 1;
    const int slot_i     = (bid == 0) ? 0 : (1 + ((bid - 1) >> 2));
    const int p_base     = (bid == 0) ? 0 : (((bid - 1) & 3) * 4);
    const int tid        = static_cast<int>(threadIdx.x); // 0..511
    const int warp       = tid >> 5;                      // 0..15
    const int lane       = tid & 31;                      // 0..31

    __shared__ alignas(16) __nv_bfloat16 sh_succ[kDmtpSelectorTopK][kDmtpSelectorRank]; // 8 KB
    __shared__ alignas(16) __nv_bfloat16 sh_pred[4][kDmtpSelectorRank];                 // 2 KB
    __shared__ alignas(16) float         sh_g[kDmtpSelectorRank];                       // 1 KB
    __shared__ int32_t s_pids[4];
    __shared__ int32_t s_cids[kDmtpSelectorTopK];
    __shared__ float   s_tvals[kDmtpSelectorTopK];
    __shared__ int32_t s_n_preds;
    __shared__ int     s_is_last;

    const bool  greedy    = (cfg_ptr == nullptr) || !(cfg_ptr->temperature > 0.0f);
    const float eff_temp  = greedy ? 1.0f : cfg_ptr->temperature;
    const float inv_eff_t = 1.0f / eff_temp;

    // 1) Load slot `slot_i` g_proj, candidate IDs, base topk_vals, and local predecessor IDs (<= 4)
    if (tid < 64) {
        *reinterpret_cast<float4*>(&sh_g[tid * 4]) =
            *reinterpret_cast<const float4*>(g_proj + static_cast<int64_t>(slot_i) * kDmtpSelectorRank + tid * 4);
    }
    if (tid < kDmtpSelectorTopK) {
        s_cids[tid]  = __ldg(topk_ids  + slot_i * kDmtpSelectorTopK + tid);
        s_tvals[tid] = __ldg(topk_vals + slot_i * kDmtpSelectorTopK + tid);
    }
    if (bid == 0) {
        if constexpr (EMIT_TREE_EXTRAS) {
            if (tree_extras != nullptr && t1_topk_vals != nullptr && t1_topk_ids != nullptr) {
                if (tid < 16) {
                    const int32_t t1_primary = *anchor_dev;
                    const float   v_c        = __ldg(t1_topk_vals + tid);
                    const int32_t tid_c      = __ldg(t1_topk_ids + tid);
                    float max_s = v_c;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        max_s = fmaxf(max_s, __shfl_xor_sync(0x0000ffffu, max_s, off, 16));
                    }
                    const float un_c  = expf((v_c - max_s) * inv_eff_t);
                    const float z     = dmtp_warp16_exact_seq_sum(un_c);
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    const float pv_c  = un_c * inv_z;
                    float sp_c = 0.0f;
                    if (!greedy) {
                        (void)dmtp_warp16_shaped_sample(
                            v_c, tid, cfg_ptr->temperature, cfg_ptr->draft_temp_scale[0], cfg_ptr->draft_cut[0], 0.5f, sp_c);
                    }
                    tree_extras->slot_ids[0][tid]   = tid_c;
                    tree_extras->slot_probs[0][tid] = pv_c;
                    const float sc_c = (!greedy) ? (fmaxf(0.0f, pv_c - sp_c) + 0.25f * pv_c) : pv_c;

                    int32_t a0 = -1, a1 = -1;
                    float sc0 = -1.0f, sc1 = -1.0f;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const int32_t cid_k = __shfl_sync(0x0000ffffu, tid_c, c, 16);
                        const float   sc_k  = __shfl_sync(0x0000ffffu, sc_c, c, 16);
                        if (cid_k != t1_primary && cid_k >= 0) {
                            if (sc_k > sc0) {
                                sc1 = sc0; a1 = a0;
                                sc0 = sc_k; a0 = cid_k;
                            } else if (cid_k != a0 && sc_k > sc1) {
                                sc1 = sc_k; a1 = cid_k;
                            }
                        }
                    }
                    const float pv0 = __shfl_sync(0x0000ffffu, pv_c, 0, 16);
                    if (tid == 0) {
                        s_pids[0] = t1_primary;
                        s_pids[1] = a0;
                        s_pids[2] = a1;
                        s_n_preds = 3;
                        tree_extras->t1_alt_d2[0].parent_tok = a0; tree_extras->t1_alt_d2[0].count = 0;
                        tree_extras->t1_alt_d2[1].parent_tok = a1; tree_extras->t1_alt_d2[1].count = 0;
                        tree_extras->t1_alt1_d3.parent_tok   = -1; tree_extras->t1_alt1_d3.count   = 0;
                        tree_extras->t2_alt1_d3.parent_tok   = -1; tree_extras->t2_alt1_d3.count   = 0;
                        tree_extras->dual_root_active        = 0;
                        tree_extras->branch1_t1              = -1;
                        tree_extras->t1_top0_prob            = pv0;
                        tree_extras->branch1_t1_prob         = 0.0f;
                        tree_extras->branch2_t1              = -1;
                        tree_extras->branch2_t1_prob         = 0.0f;
                    }
                }
            } else if (tid == 0) {
                s_pids[0] = *anchor_dev;
                s_n_preds = 1;
            }
        } else {
            if (tid == 0) {
                s_pids[0] = *anchor_dev;
                s_n_preds = 1;
            }
        }
    } else {
        if (tid < 4) {
            s_pids[tid] = __ldg(topk_ids + (slot_i - 1) * kDmtpSelectorTopK + p_base + tid);
        }
        if (tid == 0) s_n_preds = 4;
    }
    __syncthreads();

    // 2) Parallel coalesced 1-row-per-warp HBM codebook loads (16 succ + <=4 pred)
    const int n_preds = s_n_preds;
    {
        const int32_t cid = s_cids[warp];
        *reinterpret_cast<uint4*>(&sh_succ[warp][lane * 8]) = (cid >= 0)
            ? __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<int64_t>(cid) * kDmtpSelectorRank + lane * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (warp < n_preds) {
        const int32_t pid = s_pids[warp];
        *reinterpret_cast<uint4*>(&sh_pred[warp][lane * 8]) = (pid >= 0)
            ? __ldg(reinterpret_cast<const uint4*>(pred_cb + static_cast<int64_t>(pid) * kDmtpSelectorRank + lane * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 3) 4-warps-per-pred bit-exact rank-256 dot products (ONLY 4 c's per warp -> 4x fewer shuffles!)
    const int lp = warp >> 2; // 0..3
    const int cq = warp & 3;  // 0..3 -> c = cq*4 .. cq*4+3
    if (lp < n_preds && s_pids[lp] >= 0) {
        float pg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = k * 32 + lane;
            pg[k] = __bfloat162float(sh_pred[lp][r]) * sh_g[r];
        }
        float* row_out = score_ws + (static_cast<int64_t>(slot_i) * kDmtpSelectorTopK + (p_base + lp)) * kDmtpSelectorTopK;
        for (int cc = 0; cc < 4; ++cc) {
            const int c = cq * 4 + cc;
            float ws[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = k * 32 + lane;
                ws[k] = dmtp_warp_sum(pg[k] * __bfloat162float(sh_succ[c][r]));
            }
            const float dot = ((ws[0] + ws[4]) + (ws[2] + ws[6])) + ((ws[1] + ws[5]) + (ws[3] + ws[7]));
            if (lane == 0) row_out[c] = s_tvals[c] + dot;
        }
    }

    // 4) Self-resetting GPU-scope turnstile -> final CTA runs 16-lane warp-parallel bit-exact walk!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
    __syncthreads();
    if (tid == 0) {
        uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(done_counter) : "memory");
#else
        prev = atomicAdd(done_counter, 1u);
#endif
        s_is_last = (prev == static_cast<uint32_t>(total_ctas - 1)) ? 1 : 0;
        if (s_is_last) *done_counter = 0u;
    }
    __syncthreads();
    if (!s_is_last || tid >= 16) return;

    const int32_t frontier = (frontier_dev != nullptr) ? *frontier_dev : 0;
    const uint32_t seq     = (seq_dev != nullptr) ? *seq_dev : 0u;
    int32_t t2_alt1_tok    = -1;
    int32_t t2_alt1_idx    = -1;

    int prev_idx = 0;
    for (int i = 0; i < slots; ++i) {
        const float* sc_ptr = score_ws + (static_cast<int64_t>(i) * kDmtpSelectorTopK + prev_idx) * kDmtpSelectorTopK;
        const float   sc_c  = __ldcg(sc_ptr + lane);
        const int32_t cid_c = __ldg(topk_ids + i * kDmtpSelectorTopK + lane);

        int best = 0;
        float p_c = 0.0f;
        float greedy_pv_c = 0.0f;
        bool have_greedy_pv = false;
        if (greedy) {
            float best_s;
            dmtp_warp16_argmax(sc_c, lane, best_s, best);
            if (dists_out != nullptr || (EMIT_TREE_EXTRAS && tree_extras != nullptr && (1 + i) < kDmtpMaxTotalDrafts)) {
                const float e_c   = expf(sc_c - best_s);
                const float z     = dmtp_warp16_exact_seq_sum(e_c);
                const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                greedy_pv_c       = e_c * inv_z;
                have_greedy_pv    = true;
                if (dists_out != nullptr) {
                    if (lane == 0) dists_out[i].n = 0;
                    dists_out[i].ids[lane]   = cid_c;
                    dists_out[i].probs[lane] = greedy_pv_c;
                }
            }
        } else {
            const int slot = min(slot_base + i, kDmtpMaxBlock - 1);
            const float u = dmtp_sampling_uniform(cfg_ptr->seed, frontier + 1 + i, kSamplePurposeDraft, seq);
            const float sc_scale = cfg_ptr->draft_temp_scale[slot];
            best = dmtp_warp16_shaped_sample(
                sc_c, lane, cfg_ptr->temperature, sc_scale, cfg_ptr->draft_cut[slot], u, p_c,
                (sc_scale == 1.0f) ? &greedy_pv_c : nullptr);
            if (sc_scale == 1.0f) have_greedy_pv = true;
            if (dists_out != nullptr) {
                if (lane == 0) dists_out[i].n = kDmtpSelectorTopK;
                dists_out[i].ids[lane]   = cid_c;
                dists_out[i].probs[lane] = p_c;
            }
        }
        const int32_t chosen = __shfl_sync(0x0000ffffu, cid_c, best, 16);
        if (lane == 0) drafts_out[i] = chosen;
        prev_idx = best;

        if constexpr (EMIT_TREE_EXTRAS) {
            if (tree_extras != nullptr && (1 + i) < kDmtpMaxTotalDrafts) {
                float pv_c;
                if (have_greedy_pv) {
                    pv_c = greedy_pv_c;
                } else {
                    float max_s = sc_c;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        max_s = fmaxf(max_s, __shfl_xor_sync(0x0000ffffu, max_s, off, 16));
                    }
                    const float un_c  = expf((sc_c - max_s) * inv_eff_t);
                    const float z     = dmtp_warp16_exact_seq_sum(un_c);
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    pv_c = un_c * inv_z;
                }
                tree_extras->slot_ids[1 + i][lane]   = cid_c;
                tree_extras->slot_probs[1 + i][lane] = pv_c;
                if (i == 0) {
                    const float qv = (!greedy && dists_out != nullptr) ? p_c : 0.0f;
                    const float sc_alt = (cid_c != chosen && cid_c >= 0)
                        ? ((!greedy) ? (fmaxf(0.0f, pv_c - qv) + 0.25f * pv_c) : pv_c)
                        : -2.0f;
                    float bv;
                    int bi;
                    dmtp_warp16_argmax(sc_alt, lane, bv, bi);
                    if (bv > -1.0f) {
                        t2_alt1_tok = __shfl_sync(0x0000ffffu, cid_c, bi, 16);
                        t2_alt1_idx = bi;
                    }
                }
            }
        }
    }

    if constexpr (EMIT_TREE_EXTRAS) {
        if (tree_extras != nullptr && t1_topk_vals != nullptr && t1_topk_ids != nullptr) {
            const int32_t a0 = __ldcg(&tree_extras->t1_alt_d2[0].parent_tok);
            const int32_t a1 = __ldcg(&tree_extras->t1_alt_d2[1].parent_tok);
            if (lane == 0) {
                tree_extras->t1_alt_d2[0].parent_tok = -1;
                tree_extras->t1_alt_d2[1].parent_tok = -1;
            }
            int32_t t1_alt1_best_d2_tok = -1;
            int32_t t1_alt1_best_d2_idx = -1;

            for (int step = 0; step < 4; ++step) {
                int32_t par = -1;
                int32_t sl  = 0;
                int32_t row_idx = -1;
                if (step == 0)      { par = a0;                  sl = 0; row_idx = 1; }
                else if (step == 1) { par = a1;                  sl = 0; row_idx = 2; }
                else if (step == 2) { par = t1_alt1_best_d2_tok; sl = 1; row_idx = t1_alt1_best_d2_idx; }
                else                { par = t2_alt1_tok;         sl = 1; row_idx = t2_alt1_idx; }

                if (sl < slots && par >= 0 && row_idx >= 0) {
                    const float* sc_ptr = score_ws + (static_cast<int64_t>(sl) * kDmtpSelectorTopK + row_idx) * kDmtpSelectorTopK;
                    const float   sc_c  = __ldcg(sc_ptr + lane);
                    const int32_t cid_c = __ldg(topk_ids + sl * kDmtpSelectorTopK + lane);
                    float max_s = sc_c;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        max_s = fmaxf(max_s, __shfl_xor_sync(0x0000ffffu, max_s, off, 16));
                    }
                    const float un_e  = expf((sc_c - max_s) * inv_eff_t);
                    const float z     = dmtp_warp16_exact_seq_sum(un_e);
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                    const float un_c  = un_e * inv_z;

                    DmtpBranchContinuations* dst =
                        (step == 0) ? &tree_extras->t1_alt_d2[0] :
                        (step == 1) ? &tree_extras->t1_alt_d2[1] :
                        (step == 2) ? &tree_extras->t1_alt1_d3 :
                                      &tree_extras->t2_alt1_d3;
                    if (lane == 0) {
                        dst->parent_tok = par;
                        dst->count = 0;
                    }
                    bool eligible = (cid_c >= 0);
                    int32_t first_best_c = -1;
                    int32_t first_best_tok = -1;
                    int cnt = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float best_p;
                        int   best_c;
                        dmtp_warp16_argmax(eligible ? un_c : -2.0f, lane, best_p, best_c);
                        if (best_p <= -1.0f) break;
                        const int32_t best_tok = __shfl_sync(0x0000ffffu, cid_c, best_c, 16);
                        if (cnt == 0) {
                            first_best_c   = best_c;
                            first_best_tok = best_tok;
                        }
                        if (lane == 0) {
                            dst->ids[cnt]   = best_tok;
                            dst->probs[cnt] = best_p;
                        }
                        if (lane == best_c || cid_c == best_tok) eligible = false;
                        ++cnt;
                    }
                    if (lane == 0) dst->count = cnt;
                    if (step == 0 && cnt > 0) {
                        t1_alt1_best_d2_tok = first_best_tok;
                        t1_alt1_best_d2_idx = first_best_c;
                    }
                }
            }
        }
    }
}

inline void launch_dflash_select_candidates(
    const float* topk_vals, const int32_t* topk_ids, const float* g_proj,
    const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* anchor_dev, const int32_t* frontier_dev, const uint32_t* seq_dev,
    const DmtpSamplingConfig* cfg_ptr, int32_t slots,
    int32_t* drafts_out, DmtpDraftDist* dists_out, cudaStream_t stream, int32_t slot_base = 1,
    const float* t1_topk_vals = nullptr, const int32_t* t1_topk_ids = nullptr,
    DmtpTreeExtras* tree_extras = nullptr,
    float* score_ws = nullptr, uint32_t* done_counter = nullptr
) {
    if (slots <= 0) return;
    if (score_ws != nullptr && done_counter != nullptr) {
        if (dmtp_select_y2_enabled()) {
            const unsigned total_ctas = static_cast<unsigned>((slots > 1) ? (1 + (slots - 1) * 4) : 1);
            if (tree_extras != nullptr) {
                dflash_select_candidates_y2_kernel<true><<<total_ctas, 512, 0, stream>>>(
                    topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, cfg_ptr,
                    slots, drafts_out, dists_out, slot_base, score_ws, done_counter,
                    t1_topk_vals, t1_topk_ids, tree_extras);
            } else {
                dflash_select_candidates_y2_kernel<false><<<total_ctas, 512, 0, stream>>>(
                    topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, cfg_ptr,
                    slots, drafts_out, dists_out, slot_base, score_ws, done_counter);
            }
            return;
        }
        if (tree_extras != nullptr) {
            dflash_select_candidates_multicta_kernel<true><<<static_cast<unsigned>(slots), 512, 0, stream>>>(
                topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, cfg_ptr,
                slots, drafts_out, dists_out, slot_base, score_ws, done_counter,
                t1_topk_vals, t1_topk_ids, tree_extras);
        } else {
            dflash_select_candidates_multicta_kernel<false><<<static_cast<unsigned>(slots), 512, 0, stream>>>(
                topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, cfg_ptr,
                slots, drafts_out, dists_out, slot_base, score_ws, done_counter);
        }
        return;
    }
    if (tree_extras != nullptr) {
        dflash_select_candidates_kernel<true><<<1, 256, 0, stream>>>(
            topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, cfg_ptr,
            slots, drafts_out, dists_out, slot_base, t1_topk_vals, t1_topk_ids, tree_extras);
    } else {
        dflash_select_candidates_kernel<false><<<1, 256, 0, stream>>>(
            topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, cfg_ptr,
            slots, drafts_out, dists_out, slot_base);
    }
}

// ============================================================================
// 9b) Wave S2: Specialized 2-Kernel DMTP HC Readout (`DO_WB=false`, H=2048, R=256, T<=16)
//   - Kernel S1 (`dmtp_hc_s1_fast2_kernel`): `DO_WB=false` specialized, 2-stage SMEM ping-pong
//     (4 barriers vs 8!), `__frcp_rn` fast reciprocal, prefetched FP16 TC `W_inj` (cos=0.99999998 vs FP64),
//     and direct FP16 `M_down` output (eliminating BF16->FP16 unpack in S2!).
//   - Kernel S2 (`dmtp_hc_s2_fast2_kernel`): zero-conversion `uint4` `M_down` load overlapped with
//     `W_up_q8` prefetch, coalesced `uint4` `X` epilogue load (eliminating 16x strided 2B loads!),
//     and coalesced `uint4` `Y_out` store!
// ============================================================================
template <bool HAS_INJ, int T_MAX>
__global__ __launch_bounds__(256, 2)
void dmtp_hc_s1_fast2_kernel(
    const __nv_bfloat16* __restrict__ X,           // [T, 8192] BF16
    const float*         __restrict__ gamma,       // [8192] FP32
    const int8_t*        __restrict__ W_down_q8,   // [256, 8192] INT8
    const float*         __restrict__ W_down_sc,   // [256] FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192] BF16 (if HAS_INJ)
    float*               __restrict__ partial,     // [8, R_tot, T_MAX] FP32
    float*               __restrict__ ss_part,     // [17, 8, T_MAX] FP32
    __half*              __restrict__ M_down_h16,  // [T, 256] FP16 (BF16-rounded SiLU!)
    float*               __restrict__ Inj_out,     // [T, 4] FP32 (if HAS_INJ)
    float*               __restrict__ inv_rms_out, // [T, 4] FP32
    uint32_t*            __restrict__ sk_done,     // [17] self-resetting turnstile
    int32_t T,
    float eps = 1e-6f
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H       = 2048;
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int R_tot   = HAS_INJ ? 260 : 256;
    constexpr int SK      = 8;
    constexpr int N_TILES = T_MAX / 8;
    constexpr int TK_MASK = T_MAX - 1;
    constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;

    const int bx   = static_cast<int>(blockIdx.x); // 0..15 (W_down) or 16 (W_inj)
    const int sk   = static_cast<int>(blockIdx.y); // 0..7
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;
    const int k_beg = sk * 1024;

    constexpr int kStages = (T_MAX == 8) ? 2 : 1; // T=8: 16 KB ping-pong (4 CTAs/SM); T=16: 12 KB 1-stage (4 CTAs/SM!)
    union ShFastS1 {
        struct {
            int8_t w[kStages][16][256];     // 8 KB (T=8) or 4 KB (T=16)
            __half x[kStages][T_MAX][256];  // 8 KB (T=8) or 8 KB (T=16)
            float  xsc[kStages][T_MAX];     // <= 64 B
        } k;
        struct {
            __half xh[16][256];       // 8 KB
            __half wi[8][256];        // 4 KB
            float  xsc[T_MAX];        // 64 B
        } inj_k;
        float sm[8][16][T_MAX];       // <= 8 KB
        float inj_sm[8][T_MAX][4];    // <= 2 KB
    };
    __shared__ alignas(16) ShFastS1 sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ int sh_is_last;

    // ---- bx == 16: Prefetched FP16 TC `W_inj` (cos=0.99999998 vs FP64!) ----
    if (bx >= 16) {
        if constexpr (!HAS_INJ) return;
        const int wr = tid >> 5;
        const int wc = (tid & 31) * 8;
        uint4 w_all[4];
        if (tid < 128) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                w_all[p] = __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(wr) * H4 + k_beg + p * 256 + wc));
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ss_tok[N_TILES];
        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) ss_tok[pt] = 0.0f;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = k_beg + p * 256;
            if (tid < 128) {
                const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_all[p]);
                auto* wdst = reinterpret_cast<__half2*>(&sh.inj_k.wi[wr][wc]);
                wdst[0] = __float22half2_rn(__bfloat1622float2(w2[0]));
                wdst[1] = __float22half2_rn(__bfloat1622float2(w2[1]));
                wdst[2] = __float22half2_rn(__bfloat1622float2(w2[2]));
                wdst[3] = __float22half2_rn(__bfloat1622float2(w2[3]));
                *reinterpret_cast<uint4*>(&sh.inj_k.wi[wr + 4][wc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            const int xc = lane * 8;
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + xc));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + xc + 4));
            #pragma unroll
            for (int pt = 0; pt < N_TILES; ++pt) {
                const int tk = warp + pt * 8;
                __half2* xdst = reinterpret_cast<__half2*>(&sh.inj_k.xh[tk][xc]);
                if (tk < T) {
                    const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + k0 + xc));
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                    float v[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(xv[q]);
                        ss_tok[pt] = fmaf(xf.x, xf.x, ss_tok[pt]);
                        ss_tok[pt] = fmaf(xf.y, xf.y, ss_tok[pt]);
                        v[q * 2 + 0] = xf.x;
                        v[q * 2 + 1] = xf.y;
                    }
                    v[0] *= g0.x; v[1] *= g0.y; v[2] *= g0.z; v[3] *= g0.w;
                    v[4] *= g1.x; v[5] *= g1.y; v[6] *= g1.z; v[7] *= g1.w;
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float xsc     = (amax > 1e-12f) ? (amax * 0.0625f) : 0.0f;
                    const float inv_xsc = (amax > 1e-12f) ? (16.0f * __frcp_rn(amax)) : 0.0f;
                    if (lane == 0) sh.inj_k.xsc[tk] = xsc;
                    xdst[0] = __floats2half2_rn(v[0] * inv_xsc, v[1] * inv_xsc);
                    xdst[1] = __floats2half2_rn(v[2] * inv_xsc, v[3] * inv_xsc);
                    xdst[2] = __floats2half2_rn(v[4] * inv_xsc, v[5] * inv_xsc);
                    xdst[3] = __floats2half2_rn(v[6] * inv_xsc, v[7] * inv_xsc);
                } else {
                    if (lane == 0) sh.inj_k.xsc[tk] = 0.0f;
                    *reinterpret_cast<uint4*>(xdst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr (T_MAX == 8) {
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[8 + warp][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            float st_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int wk = warp * 32;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + 8 + tl * 2]);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g][kc + tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g + 8][kc + tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g][kc + 8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g + 8][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(st_acc[0]), "+f"(st_acc[1]), "+f"(st_acc[2]), "+f"(st_acc[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float sc_a = sh.inj_k.xsc[g];
            acc[0] = fmaf(st_acc[0], sc_a, acc[0]);
            acc[1] = fmaf(st_acc[1], sc_a, acc[1]);
            if constexpr (T_MAX == 16) {
                const float sc_b = sh.inj_k.xsc[g + 8];
                acc[2] = fmaf(st_acc[2], sc_b, acc[2]);
                acc[3] = fmaf(st_acc[3], sc_b, acc[3]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) {
            float ss = ss_tok[pt];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            const int tk = warp + pt * 8;
            if (lane == 0 && tk < T) ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk] = ss;
        }
        if (tl < 2) {
            sh.inj_sm[warp][g][tl * 2 + 0] = acc[0];
            sh.inj_sm[warp][g][tl * 2 + 1] = acc[1];
            if constexpr (T_MAX == 16) {
                sh.inj_sm[warp][g + 8][tl * 2 + 0] = acc[2];
                sh.inj_sm[warp][g + 8][tl * 2 + 1] = acc[3];
            }
        }
        __syncthreads();
        if (tid < T_MAX * 4) {
            const int tk = tid >> 2;
            const int rr = tid & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh.inj_sm[w][tk][rr];
            partial[(static_cast<size_t>(sk) * R_tot + (R + rr)) * T_MAX + tk] = sum;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
            sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (!sh_is_last) return;
        if (tid < 4 * T_MAX) {
            const int s = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            if (tk < T) {
                const float s0 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 0)) * T_MAX + tk]);
                const float s1 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 1)) * T_MAX + tk]);
                sh_ir[tk][s] = rsqrtf((s0 + s1) * (1.0f / static_cast<float>(H)) + eps);
            } else {
                sh_ir[tk][s] = 0.0f;
            }
        }
        __syncthreads();
        if (tid < 4 * T_MAX) {
            const int rr = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            if (tk < T) {
                float v = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + (R + rr)) * T_MAX + tk]);
                    const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + (R + rr)) * T_MAX + tk]);
                    v = fmaf(p0 + p1, sh_ir[tk][s], v);
                }
                Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
            }
        }
        return;
    }

    // ---- Main bx < 16: Ping-pong SMEM FP16 TC `W_down` (4 barriers instead of 8!) ----
    const int r_base = bx * 16;
    const int w_row  = tid >> 4;
    const int w_col  = (tid & 15) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    const int8_t* wptr = W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k_beg + w_col;
    int4 w_all[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_all[p] = kernels::ldg_stream_i4(reinterpret_cast<const int4*>(wptr + p * 256), l2_pol);
    }

    float d_tot[N_TILES][4];
    float ss_tok[N_TILES];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_tot[nt_i][0] = d_tot[nt_i][1] = d_tot[nt_i][2] = d_tot[nt_i][3] = 0.0f;
        ss_tok[nt_i] = 0.0f;
    }

    auto load_stage = [&](int stage, int k0, const int4& w_val) {
        *reinterpret_cast<int4*>(&sh.k.w[stage][w_row][w_col]) = w_val;
        const int xc = lane * 8;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + xc));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + xc + 4));
        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) {
            const int tk = warp + pt * 8;
            __half2* xdst = reinterpret_cast<__half2*>(&sh.k.x[stage][tk][xc]);
            if (tk < T) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + k0 + xc));
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                float v[8];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(xv[q]);
                    ss_tok[pt] = fmaf(xf.x, xf.x, ss_tok[pt]);
                    ss_tok[pt] = fmaf(xf.y, xf.y, ss_tok[pt]);
                    v[q * 2 + 0] = xf.x;
                    v[q * 2 + 1] = xf.y;
                }
                v[0] *= g0.x; v[1] *= g0.y; v[2] *= g0.z; v[3] *= g0.w;
                v[4] *= g1.x; v[5] *= g1.y; v[6] *= g1.z; v[7] *= g1.w;
                float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                                   fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float xsc     = (amax > 1e-12f) ? (amax * 0.0625f) : 0.0f;
                const float inv_xsc = (amax > 1e-12f) ? (16.0f * __frcp_rn(amax)) : 0.0f;
                if (lane == 0) sh.k.xsc[stage][tk] = xsc;
                xdst[0] = __floats2half2_rn(v[0] * inv_xsc, v[1] * inv_xsc);
                xdst[1] = __floats2half2_rn(v[2] * inv_xsc, v[3] * inv_xsc);
                xdst[2] = __floats2half2_rn(v[4] * inv_xsc, v[5] * inv_xsc);
                xdst[3] = __floats2half2_rn(v[6] * inv_xsc, v[7] * inv_xsc);
            } else {
                if (lane == 0) sh.k.xsc[stage][tk] = 0.0f;
                *reinterpret_cast<uint4*>(xdst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto compute_stage = [&](int stage) {
        float d_step[N_TILES][4];
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            d_step[nt_i][0] = d_step[nt_i][1] = d_step[nt_i][2] = d_step[nt_i][3] = 0.0f;
        }
        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g][kc + tl * 2]), bias);
            const uint32_t a1 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g + 8][kc + tl * 2]), bias);
            const uint32_t a2 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g][kc + 8 + tl * 2]), bias);
            const uint32_t a3 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g + 8][kc + 8 + tl * 2]), bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[stage][nt_i * 8 + g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[stage][nt_i * 8 + g][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d_step[nt_i][0]), "+f"(d_step[nt_i][1]),
                      "+f"(d_step[nt_i][2]), "+f"(d_step[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const float sc0 = sh.k.xsc[stage][nt_i * 8 + tl * 2 + 0];
            const float sc1 = sh.k.xsc[stage][nt_i * 8 + tl * 2 + 1];
            d_tot[nt_i][0] = fmaf(d_step[nt_i][0], sc0, d_tot[nt_i][0]);
            d_tot[nt_i][1] = fmaf(d_step[nt_i][1], sc1, d_tot[nt_i][1]);
            d_tot[nt_i][2] = fmaf(d_step[nt_i][2], sc0, d_tot[nt_i][2]);
            d_tot[nt_i][3] = fmaf(d_step[nt_i][3], sc1, d_tot[nt_i][3]);
        }
    };

    if constexpr (kStages == 2) {
        // 4-step ping-pong (T=8): only 4 __syncthreads() instead of 8!
        load_stage(0, k_beg + 0 * 256, w_all[0]);
        __syncthreads();
        load_stage(1, k_beg + 1 * 256, w_all[1]);
        compute_stage(0);
        __syncthreads();
        load_stage(0, k_beg + 2 * 256, w_all[2]);
        compute_stage(1);
        __syncthreads();
        load_stage(1, k_beg + 3 * 256, w_all[3]);
        compute_stage(0);
        __syncthreads();
        compute_stage(1);
        __syncthreads();
    } else {
        // Single-stage (T=16): <= 12.4 KB SMEM & <= 56 regs -> 4 CTAs/SM occupancy!
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            load_stage(0, k_beg + p * 256, w_all[p]);
            __syncthreads();
            compute_stage(0);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int pt = 0; pt < N_TILES; ++pt) {
        float ss = ss_tok[pt];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        const int tk = warp + pt * 8;
        if (lane == 0 && tk < T) ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk] = ss;
    }
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 0]     = d_tot[nt_i][0];
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 1]     = d_tot[nt_i][1];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 0] = d_tot[nt_i][2];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 1] = d_tot[nt_i][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh.sm[w][rr][tk];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * T_MAX + tk] = sum;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < 4 * T_MAX) {
        const int s  = tid >> RR_SH;
        const int tk = tid & TK_MASK;
        if (tk < T) {
            const float s0 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 0)) * T_MAX + tk]);
            const float s1 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 1)) * T_MAX + tk]);
            const float ir = rsqrtf((s0 + s1) * (1.0f / static_cast<float>(H)) + eps);
            sh_ir[tk][s] = ir;
            if (bx == 0 && inv_rms_out != nullptr) inv_rms_out[static_cast<size_t>(tk) * 4 + s] = ir;
        } else {
            sh_ir[tk][s] = 0.0f;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        if (tk < T) {
            const int r = r_base + rr;
            float v = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + r) * T_MAX + tk]);
                const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + r) * T_MAX + tk]);
                v = fmaf(p0 + p1, sh_ir[tk][s], v);
            }
            const float scaled = v * __ldg(W_down_sc + r) * 0.25f;
            const float m_bf16 = __bfloat162float(__float2bfloat16(scaled / (1.0f + __expf(-scaled))));
            M_down_h16[static_cast<size_t>(tk) * R + r] = __float2half_rn(m_bf16);
        }
    }
}

template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void dmtp_hc_s2_fast2_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, 8192] BF16
    const float*         __restrict__ inv_rms,    // [T, 4] FP32
    const float*         __restrict__ gamma,      // [8192] FP32
    const __half*        __restrict__ M_down_h16, // [T, 256] FP16 (pre-converted in S1!)
    const int8_t*        __restrict__ W_up_q8,    // [8192, 256] INT8
    const float*         __restrict__ W_up_sc,    // [8192] FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T, 2048] BF16
    int32_t T
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H       = 2048;
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;

    const int i_base = static_cast<int>(blockIdx.x) * 16;
    const int tid    = static_cast<int>(threadIdx.x); // 128T = 4 warps (warp s = stream 0..3)
    const int s      = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tl     = lane & 3;
    const int row_base = s * H + i_base;

    union ShFastS2 {
        struct {
            __half m[T_MAX][256];      // 4 KB (T=8) or 8 KB (T=16)
            int8_t w[4][16][64];       // 4 KB
        } k;
        struct {
            __nv_bfloat16 x[4][T_MAX][16]; // <= 2 KB (coalesced uint4 X staging!)
            float         y[4][T_MAX][17]; // <= 4.4 KB (padded +1 -> 0 bank conflicts!)
        } ep;
    };
    __shared__ alignas(16) ShFastS2 sh;
    __shared__ float sh_ir[T_MAX][4];

    // 1) Prefetch ALL 4 tiles of `W_up_q8` UPFRONT!
    const int ld_r0 = lane >> 2;
    const int ld_r1 = ld_r0 + 8;
    const int ld_c  = (lane & 3) * 16;
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();
    int4 wr0[4], wr1[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int k0 = p * 64;
        wr0[p] = kernels::ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
        wr1[p] = kernels::ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
    }

    // 2) Zero-conversion `uint4` copy of `M_down_h16` + `inv_rms` into SMEM
    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
    }
    constexpr int kU4PerRow = R >> 3; // 32
    for (int idx = tid; idx < T_MAX * kU4PerRow; idx += 128) {
        const int tk = idx >> 5;
        const int ki = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&sh.k.m[tk][ki]) = (tk < T)
            ? __ldg(reinterpret_cast<const uint4*>(M_down_h16 + static_cast<size_t>(tk) * R + ki))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 3) FP16 TC `W_up_q8 @ M_down_h16`
    const __half2 bias = __float2half2_rn(-1152.0f);
    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int k0 = p * 64;
        *reinterpret_cast<int4*>(&sh.k.w[s][ld_r0][ld_c]) = wr0[p];
        *reinterpret_cast<int4*>(&sh.k.w[s][ld_r1][ld_c]) = wr1[p];
        __syncwarp();
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const uint32_t a0 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + tl * 2]), bias);
            const uint32_t a1 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + tl * 2]), bias);
            const uint32_t a2 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + 8 + tl * 2]), bias);
            const uint32_t a3 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + 8 + tl * 2]), bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // 4) Coalesced `uint4` staging of `X[0..T-1, s, i_base..i_base+15]` (2 lanes per token -> 16 or 32 uint4 loads!)
    if (lane < T_MAX * 2) {
        const int tk = lane >> 1;
        const int hf = (lane & 1) * 8;
        *reinterpret_cast<uint4*>(&sh.ep.x[s][tk][hf]) = (tk < T)
            ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + row_base + hf))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();

    const int r0 = row_base + g;
    const int r1 = row_base + g + 8;
    const float sc0 = __ldg(W_up_sc + r0), sc1 = __ldg(W_up_sc + r1);
    const float gm0 = __ldg(gamma + r0),   gm1 = __ldg(gamma + r1);

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh.ep.y[s][tk0][g]     = (tk0 < T) ? (__bfloat162float(sh.ep.x[s][tk0][g])     * sh_ir[tk0][s] * gm0) / (1.0f + __expf(-(d[nt_i][0] * sc0))) : 0.0f;
        sh.ep.y[s][tk1][g]     = (tk1 < T) ? (__bfloat162float(sh.ep.x[s][tk1][g])     * sh_ir[tk1][s] * gm0) / (1.0f + __expf(-(d[nt_i][1] * sc0))) : 0.0f;
        sh.ep.y[s][tk0][g + 8] = (tk0 < T) ? (__bfloat162float(sh.ep.x[s][tk0][g + 8]) * sh_ir[tk0][s] * gm1) / (1.0f + __expf(-(d[nt_i][2] * sc1))) : 0.0f;
        sh.ep.y[s][tk1][g + 8] = (tk1 < T) ? (__bfloat162float(sh.ep.x[s][tk1][g + 8]) * sh_ir[tk1][s] * gm1) / (1.0f + __expf(-(d[nt_i][3] * sc1))) : 0.0f;
    }
    __syncthreads();

    // 5) Coalesced `uint4` store of `Y_out[tk, i_base..i_base+15]` (2 threads per token -> 16 or 32 uint4 stores!)
    if (tid < T * 2) {
        const int tk = tid >> 1;
        const int hf = (tid & 1) * 8;
        uint4 yv;
        auto* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int c0 = hf + q * 2;
            const float a = (sh.ep.y[0][tk][c0]     + sh.ep.y[1][tk][c0]     + sh.ep.y[2][tk][c0]     + sh.ep.y[3][tk][c0])     * 0.25f;
            const float b = (sh.ep.y[0][tk][c0 + 1] + sh.ep.y[1][tk][c0 + 1] + sh.ep.y[2][tk][c0 + 1] + sh.ep.y[3][tk][c0 + 1]) * 0.25f;
            yb[q] = __floats2bfloat162_rn(a, b);
        }
        *reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(tk) * H + i_base + hf) = yv;
    }
}

inline void launch_dmtp_hc_readout_fast(
    const __nv_bfloat16* X, const float* gamma,
    const int8_t* W_down_q8, const float* W_down_sc,
    const int8_t* W_up_q8,   const float* W_up_sc,
    const __nv_bfloat16* W_inj, float* Inj_out, __nv_bfloat16* Y_out,
    void* workspace_buf, uint32_t* sk_done_buf,
    int32_t T, int32_t H, int32_t R, float eps, cudaStream_t stream
) {
    auto align256_ptr = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };
    const int t_max = (T <= 8) ? 8 : 16;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    const int r_tot = has_inj ? (R + 4) : R;
    uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
    __half* m_down_h16 = reinterpret_cast<__half*>(cur);
    cur = align256_ptr(cur + static_cast<size_t>(t_max) * static_cast<size_t>(R) * sizeof(__half));
    float* inv_rms_buf = reinterpret_cast<float*>(cur);
    cur = align256_ptr(cur + static_cast<size_t>(t_max) * 4ULL * sizeof(float));
    float* partial     = reinterpret_cast<float*>(cur);
    cur = align256_ptr(cur + 8ULL * static_cast<size_t>(r_tot) * static_cast<size_t>(t_max) * sizeof(float));
    float* ss_part     = reinterpret_cast<float*>(cur);

    const unsigned n_bx = has_inj ? 17u : 16u;
    if (t_max == 8) {
        if (has_inj) {
            dmtp_hc_s1_fast2_kernel<true, 8><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X, gamma, W_down_q8, W_down_sc, W_inj, partial, ss_part, m_down_h16, Inj_out, inv_rms_buf, sk_done_buf, T, eps);
        } else {
            dmtp_hc_s1_fast2_kernel<false, 8><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X, gamma, W_down_q8, W_down_sc, nullptr, partial, ss_part, m_down_h16, nullptr, inv_rms_buf, sk_done_buf, T, eps);
        }
        dmtp_hc_s2_fast2_kernel<8><<<static_cast<unsigned>(H >> 4), 128, 0, stream>>>(
            X, inv_rms_buf, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
    } else {
        if (has_inj) {
            dmtp_hc_s1_fast2_kernel<true, 16><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X, gamma, W_down_q8, W_down_sc, W_inj, partial, ss_part, m_down_h16, Inj_out, inv_rms_buf, sk_done_buf, T, eps);
        } else {
            dmtp_hc_s1_fast2_kernel<false, 16><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X, gamma, W_down_q8, W_down_sc, nullptr, partial, ss_part, m_down_h16, nullptr, inv_rms_buf, sk_done_buf, T, eps);
        }
        dmtp_hc_s2_fast2_kernel<16><<<static_cast<unsigned>(H >> 4), 128, 0, stream>>>(
            X, inv_rms_buf, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
    }
}

// ============================================================================
// 9c) Wave W2: Bit-Exact Pre-Normed Blackwell `LDG.256` DMTP INT8 HC Readout (`T <= 16`, H=2048, R=256)
//   - Consumes L2-hot pre-scaled `X_h16[T, 8192]` + `X_sc[T, 32]` + `inv_rms[T, 4]` fused directly into
//     `dmtp_embed_block` and `dmtp_conv_finish_combine` -> eliminates 17x redundant X/gamma/RMSNorm/amax + `ss_part`!
//   - Streams `W_down_q8` via Blackwell `LDG.256` (`L1::no_allocate.L2::evict_first.v4.b64`), 2-stage ping-pong SMEM
//     for BOTH T=8 and T=16 (only 4 barriers!), GPU-scope acquire-release turnstile, and reuses bit-exact
//     `dmtp_hc_s2_fast2_kernel` (0/32768 diffs even under 500x outlier channels!).
// ============================================================================
template <bool HAS_INJ, int T_MAX>
__global__ __launch_bounds__(256, 2)
void dmtp_hc_s1_prenorm_w2_kernel(
    const __half*        __restrict__ X_h16,       // [T, 8192] FP16 pre-scaled (X * gamma)
    const float*         __restrict__ X_sc,        // [T, 32] FP32 per-256 scale
    const float*         __restrict__ inv_rms,     // [T, 4] FP32 per-stream inv_rms
    const int8_t*        __restrict__ W_down_q8,   // [256, 8192] INT8
    const float*         __restrict__ W_down_sc,   // [256] FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192] BF16 (if HAS_INJ)
    float*               __restrict__ partial,     // [8, R_tot, T_MAX] FP32
    __half*              __restrict__ M_down_h16,  // [T, 256] FP16
    float*               __restrict__ Inj_out,     // [T, 4] FP32 (if HAS_INJ)
    uint32_t*            __restrict__ sk_done,     // [17] self-resetting turnstile
    int32_t T
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int R_tot   = HAS_INJ ? 260 : 256;
    constexpr int SK      = 8;
    constexpr int N_TILES = T_MAX / 8;
    constexpr int TK_MASK = T_MAX - 1;
    constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;

    const int bx    = static_cast<int>(blockIdx.x); // 0..15 (W_down) or 16 (W_inj)
    const int sk    = static_cast<int>(blockIdx.y); // 0..7
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tl    = lane & 3;
    const int k_beg = sk * 1024;

    union ShPreS1W2 {
        struct {
            int8_t w[2][16][256];     // 8 KB
            __half x[2][T_MAX][256];  // 8 KB (T=8) or 16 KB (T=16)
            float  xsc[2][T_MAX];     // <= 128 B
        } k;
        struct {
            __half xh[16][256];       // 8 KB
            __half wi[8][256];        // 4 KB
            float  xsc[T_MAX];        // 64 B
        } inj_k;
        float sm[8][16][T_MAX];       // <= 8 KB
        float inj_sm[8][T_MAX][4];    // <= 2 KB
    };
    __shared__ alignas(16) ShPreS1W2 sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ int sh_is_last;

    // ---- bx == 16: Pre-scaled FP16 TC `W_inj` (ZERO X/gamma/ss_tok/amax!) ----
    if (bx >= 16) {
        if constexpr (!HAS_INJ) return;
        const int wr = tid >> 5;
        const int wc = (tid & 31) * 8;
        uint4 w_all[4];
        if (tid < 128) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                w_all[p] = __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(wr) * H4 + k_beg + p * 256 + wc));
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int xc = lane * 8;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = k_beg + p * 256;
            const int chunk_id = sk * 4 + p;
            if (tid < 128) {
                const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_all[p]);
                auto* wdst = reinterpret_cast<__half2*>(&sh.inj_k.wi[wr][wc]);
                wdst[0] = __float22half2_rn(__bfloat1622float2(w2[0]));
                wdst[1] = __float22half2_rn(__bfloat1622float2(w2[1]));
                wdst[2] = __float22half2_rn(__bfloat1622float2(w2[2]));
                wdst[3] = __float22half2_rn(__bfloat1622float2(w2[3]));
                *reinterpret_cast<uint4*>(&sh.inj_k.wi[wr + 4][wc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int pt = 0; pt < N_TILES; ++pt) {
                const int tk = warp + pt * 8;
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[tk][xc]) = (tk < T)
                    ? __ldg(reinterpret_cast<const uint4*>(X_h16 + static_cast<size_t>(tk) * H4 + k0 + xc))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (T_MAX == 8) {
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[8 + warp][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < T_MAX) {
                sh.inj_k.xsc[tid] = (tid < T) ? __ldg(X_sc + static_cast<size_t>(tid) * 32 + chunk_id) : 0.0f;
            }
            __syncthreads();

            float st_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int wk = warp * 32;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + 8 + tl * 2]);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g][kc + tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g + 8][kc + tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g][kc + 8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g + 8][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(st_acc[0]), "+f"(st_acc[1]), "+f"(st_acc[2]), "+f"(st_acc[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float sc_a = sh.inj_k.xsc[g];
            acc[0] = fmaf(st_acc[0], sc_a, acc[0]);
            acc[1] = fmaf(st_acc[1], sc_a, acc[1]);
            if constexpr (T_MAX == 16) {
                const float sc_b = sh.inj_k.xsc[g + 8];
                acc[2] = fmaf(st_acc[2], sc_b, acc[2]);
                acc[3] = fmaf(st_acc[3], sc_b, acc[3]);
            }
            __syncthreads();
        }

        if (tl < 2) {
            sh.inj_sm[warp][g][tl * 2 + 0] = acc[0];
            sh.inj_sm[warp][g][tl * 2 + 1] = acc[1];
            if constexpr (T_MAX == 16) {
                sh.inj_sm[warp][g + 8][tl * 2 + 0] = acc[2];
                sh.inj_sm[warp][g + 8][tl * 2 + 1] = acc[3];
            }
        }
        __syncthreads();
        if (tid < T_MAX * 4) {
            const int tk = tid >> 2;
            const int rr = tid & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh.inj_sm[w][tk][rr];
            partial[(static_cast<size_t>(sk) * R_tot + (R + rr)) * T_MAX + tk] = sum;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
        __threadfence();
#endif
        __syncthreads();
        if (tid == 0) {
            uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&sk_done[bx]) : "memory");
#else
            prev = atomicAdd(&sk_done[bx], 1u);
#endif
            sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (!sh_is_last) return;
        if (tid < 4 * T_MAX) {
            const int s  = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            sh_ir[tk][s] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + s) : 0.0f;
        }
        __syncthreads();
        if (tid < 4 * T_MAX) {
            const int rr = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            if (tk < T) {
                float v = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + (R + rr)) * T_MAX + tk]);
                    const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + (R + rr)) * T_MAX + tk]);
                    v = fmaf(p0 + p1, sh_ir[tk][s], v);
                }
                Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
            }
        }
        return;
    }

    // ---- Main bx < 16: 2x LDG.256 Prefetch + 2-Stage Ping-Pong Pre-Scaled FP16 TC `W_down` ----
    const int r_base   = bx * 16;
    const int w_row    = tid >> 4;        // 0..15
    const int sub_half = (tid >> 3) & 1;  // 0 -> p in {0,2}; 1 -> p in {1,3}
    const int w_c32    = (tid & 7) * 32;  // 0..224 (100% 32B aligned!)
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    const int8_t* wptr = W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k_beg + sub_half * 256 + w_c32;
    uint4 wa0, wb0, wa1, wb1;
    kernels::lmh_r2_ldg_stream_256b_nopf(wptr + 0,   l2_pol, wa0, wb0);
    kernels::lmh_r2_ldg_stream_256b_nopf(wptr + 512, l2_pol, wa1, wb1);

    float d_tot[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_tot[nt_i][0] = d_tot[nt_i][1] = d_tot[nt_i][2] = d_tot[nt_i][3] = 0.0f;
    }
    const int xc = lane * 8;

    auto load_stage = [&](int stage, int p) {
        if (sub_half == (p & 1)) {
            const uint4 va = (p < 2) ? wa0 : wa1;
            const uint4 vb = (p < 2) ? wb0 : wb1;
            *reinterpret_cast<uint4*>(&sh.k.w[stage][w_row][w_c32])      = va;
            *reinterpret_cast<uint4*>(&sh.k.w[stage][w_row][w_c32 + 16]) = vb;
        }
        const int k0 = k_beg + p * 256;
        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) {
            const int tk = warp + pt * 8;
            *reinterpret_cast<uint4*>(&sh.k.x[stage][tk][xc]) = (tk < T)
                ? __ldg(reinterpret_cast<const uint4*>(X_h16 + static_cast<size_t>(tk) * H4 + k0 + xc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < T_MAX) {
            sh.k.xsc[stage][tid] = (tid < T) ? __ldg(X_sc + static_cast<size_t>(tid) * 32 + sk * 4 + p) : 0.0f;
        }
    };

    auto compute_stage = [&](int stage) {
        float d_step[N_TILES][4];
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            d_step[nt_i][0] = d_step[nt_i][1] = d_step[nt_i][2] = d_step[nt_i][3] = 0.0f;
        }
        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g][kc + tl * 2]), bias);
            const uint32_t a1 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g + 8][kc + tl * 2]), bias);
            const uint32_t a2 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g][kc + 8 + tl * 2]), bias);
            const uint32_t a3 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[stage][g + 8][kc + 8 + tl * 2]), bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[stage][nt_i * 8 + g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[stage][nt_i * 8 + g][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d_step[nt_i][0]), "+f"(d_step[nt_i][1]),
                      "+f"(d_step[nt_i][2]), "+f"(d_step[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const float sc0 = sh.k.xsc[stage][nt_i * 8 + tl * 2 + 0];
            const float sc1 = sh.k.xsc[stage][nt_i * 8 + tl * 2 + 1];
            d_tot[nt_i][0] = fmaf(d_step[nt_i][0], sc0, d_tot[nt_i][0]);
            d_tot[nt_i][1] = fmaf(d_step[nt_i][1], sc1, d_tot[nt_i][1]);
            d_tot[nt_i][2] = fmaf(d_step[nt_i][2], sc0, d_tot[nt_i][2]);
            d_tot[nt_i][3] = fmaf(d_step[nt_i][3], sc1, d_tot[nt_i][3]);
        }
    };

    // 4-step ping-pong (ONLY 4 __syncthreads() for BOTH T=8 and T=16!)
    load_stage(0, 0);
    __syncthreads();
    load_stage(1, 1);
    compute_stage(0);
    __syncthreads();
    load_stage(0, 2);
    compute_stage(1);
    __syncthreads();
    load_stage(1, 3);
    compute_stage(0);
    __syncthreads();
    compute_stage(1);
    __syncthreads();

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 0]     = d_tot[nt_i][0];
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 1]     = d_tot[nt_i][1];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 0] = d_tot[nt_i][2];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 1] = d_tot[nt_i][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh.sm[w][rr][tk];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * T_MAX + tk] = sum;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
    __syncthreads();
    if (tid == 0) {
        uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&sk_done[bx]) : "memory");
#else
        prev = atomicAdd(&sk_done[bx], 1u);
#endif
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < 4 * T_MAX) {
        const int s  = tid >> RR_SH;
        const int tk = tid & TK_MASK;
        sh_ir[tk][s] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + s) : 0.0f;
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        if (tk < T) {
            const int r = r_base + rr;
            float v = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + r) * T_MAX + tk]);
                const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + r) * T_MAX + tk]);
                v = fmaf(p0 + p1, sh_ir[tk][s], v);
            }
            const float scaled = v * __ldg(W_down_sc + r) * 0.25f;
            const float m_bf16 = __bfloat162float(__float2bfloat16(scaled / (1.0f + __expf(-scaled))));
            M_down_h16[static_cast<size_t>(tk) * R + r] = __float2half_rn(m_bf16);
        }
    }
}

// ============================================================================
// 9d) Wave Y2a: Blackwell Hardware Early-PDL + High-MLP `LDG.256` DMTP INT8 HC Readout (`T <= 16`, H=2048, R=256)
//   - S1 (`dmtp_hc_s1_prenorm_y2_kernel`): `SK=16` (`272`/`256` CTAs saturating all 170 SMs!), single `LDG.256` per thread
//     for `W_down_q8` & `X_h16`, 16.7 KB SMEM, ~46 regs, and Early `cudaTriggerProgrammaticLaunchCompletion()`!
//   - S2 (`dmtp_hc_s2_y2_kernel`): `512` CTAs (`4` ch/CTA = `3.0 CTAs/SM`!), `4`-warp Split-K=4 in-CTA packing ALL 4 streams
//     into ONE `m16n8k16` (`4` ch x `4` streams = 16 rows!), ONLY `1x LDG.256` per thread for `W_up_q8` issued BEFORE
//     `cudaGridDependencySynchronize()`, ONLY `4` MMA steps/warp, `12.8 KB` SMEM, `0B` spills!
// ============================================================================
template <bool HAS_INJ, int T_MAX>
__global__ __launch_bounds__(256, 3)
void dmtp_hc_s1_prenorm_y2_kernel(
    const __half*        __restrict__ X_h16,       // [T, 8192] FP16 pre-scaled (X * gamma)
    const float*         __restrict__ X_sc,        // [T, 32] FP32 per-256 scale
    const float*         __restrict__ inv_rms,     // [T, 4] FP32 per-stream inv_rms
    const int8_t*        __restrict__ W_down_q8,   // [256, 8192] INT8
    const float*         __restrict__ W_down_sc,   // [256] FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192] BF16 (if HAS_INJ)
    float*               __restrict__ partial,     // [16, R_tot, T_MAX] FP32
    __half*              __restrict__ M_down_h16,  // [T, 256] FP16
    float*               __restrict__ Inj_out,     // [T, 4] FP32 (if HAS_INJ)
    uint32_t*            __restrict__ sk_done,     // [17] self-resetting turnstile
    int32_t T
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int R_tot   = HAS_INJ ? 260 : 256;
    constexpr int SK      = 16;
    constexpr int N_TILES = T_MAX / 8;
    constexpr int TK_MASK = T_MAX - 1;
    constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;

    const int bx    = static_cast<int>(blockIdx.x); // 0..15 (W_down) or 16 (W_inj)
    const int sk    = static_cast<int>(blockIdx.y); // 0..15 (4 per stream!)
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tl    = lane & 3;
    const int k_beg = sk * 512;

    union ShPreS1Y2 {
        struct {
            int8_t w[2][16][256];     // 8 KB (both p=0 and p=1 loaded upfront!)
            __half x[T_MAX][256];     // 4 KB (T=8) or 8 KB (T=16)
            float  xsc[T_MAX];        // <= 64 B
        } k;
        struct {
            __half wi[2][8][256];     // 8 KB
            __half xh[16][256];       // 8 KB
            float  xsc[T_MAX];        // <= 64 B
        } inj_k;
        float sm[8][16][T_MAX];       // <= 8 KB
        float inj_sm[8][T_MAX][4];    // <= 2 KB
    };
    __shared__ alignas(16) ShPreS1Y2 sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ int sh_is_last;

    // ---- bx == 16: Pre-scaled FP16 TC `W_inj` (1x LDG.256 per thread + Early PDL!) ----
    if (bx >= 16) {
        if constexpr (!HAS_INJ) return;
        const int wr    = tid >> 5;       // 0..3 for tid < 128
        const int sub_p = (tid >> 4) & 1; // 0 or 1
        const int wc16  = (tid & 15) * 16;
        uint4 wa, wb;
        if (tid < 128) {
            dmtp_ldg256_evict(W_inj + static_cast<size_t>(wr) * H4 + k_beg + sub_p * 256 + wc16, wa, wb);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        if (tid < 128) {
            const auto* w0 = reinterpret_cast<const __nv_bfloat162*>(&wa);
            const auto* w1 = reinterpret_cast<const __nv_bfloat162*>(&wb);
            auto* wdst = reinterpret_cast<__half2*>(&sh.inj_k.wi[sub_p][wr][wc16]);
            #pragma unroll
            for (int q = 0; q < 4; ++q) wdst[q]     = __float22half2_rn(__bfloat1622float2(w0[q]));
            #pragma unroll
            for (int q = 0; q < 4; ++q) wdst[q + 4] = __float22half2_rn(__bfloat1622float2(w1[q]));
            *reinterpret_cast<uint4*>(&sh.inj_k.wi[sub_p][wr + 4][wc16])     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.inj_k.wi[sub_p][wr + 4][wc16 + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int x_tk = tid >> 4;
        const int x_c  = (tid & 15) * 16;

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k0 = k_beg + p * 256;
            const int chunk_id = sk * 2 + p;
            if (x_tk < T) {
                uint4 xa, xb;
                dmtp_ldg256_cached(X_h16 + static_cast<size_t>(x_tk) * H4 + k0 + x_c, xa, xb);
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[x_tk][x_c])     = xa;
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[x_tk][x_c + 8]) = xb;
            } else {
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[x_tk][x_c])     = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.inj_k.xh[x_tk][x_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < T_MAX) {
                sh.inj_k.xsc[tid] = (tid < T) ? __ldg(X_sc + static_cast<size_t>(tid) * 32 + chunk_id) : 0.0f;
            }
            __syncthreads();

            float st_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int wk = warp * 32;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[p][g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[p][g][kc + 8 + tl * 2]);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g][kc + tl * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g + 8][kc + tl * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g][kc + 8 + tl * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xh[g + 8][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(st_acc[0]), "+f"(st_acc[1]), "+f"(st_acc[2]), "+f"(st_acc[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float sc_a = sh.inj_k.xsc[g];
            acc[0] = fmaf(st_acc[0], sc_a, acc[0]);
            acc[1] = fmaf(st_acc[1], sc_a, acc[1]);
            if constexpr (T_MAX == 16) {
                const float sc_b = sh.inj_k.xsc[g + 8];
                acc[2] = fmaf(st_acc[2], sc_b, acc[2]);
                acc[3] = fmaf(st_acc[3], sc_b, acc[3]);
            }
            __syncthreads();
        }

        if (tl < 2) {
            sh.inj_sm[warp][g][tl * 2 + 0] = acc[0];
            sh.inj_sm[warp][g][tl * 2 + 1] = acc[1];
            if constexpr (T_MAX == 16) {
                sh.inj_sm[warp][g + 8][tl * 2 + 0] = acc[2];
                sh.inj_sm[warp][g + 8][tl * 2 + 1] = acc[3];
            }
        }
        __syncthreads();
        if (tid < T_MAX * 4) {
            const int tk = tid >> 2;
            const int rr = tid & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh.inj_sm[w][tk][rr];
            partial[(static_cast<size_t>(sk) * R_tot + (R + rr)) * T_MAX + tk] = sum;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
        __threadfence();
#endif
        __syncthreads();
        if (tid == 0) {
            uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&sk_done[bx]) : "memory");
#else
            prev = atomicAdd(&sk_done[bx], 1u);
#endif
            sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (!sh_is_last) return;
        if (tid < 4 * T_MAX) {
            const int s  = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            sh_ir[tk][s] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + s) : 0.0f;
        }
        __syncthreads();
        if (tid < 4 * T_MAX) {
            const int rr = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            if (tk < T) {
                float v = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 0) * R_tot + (R + rr)) * T_MAX + tk]);
                    const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 1) * R_tot + (R + rr)) * T_MAX + tk]);
                    const float p2 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 2) * R_tot + (R + rr)) * T_MAX + tk]);
                    const float p3 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 3) * R_tot + (R + rr)) * T_MAX + tk]);
                    v = fmaf((p0 + p1) + (p2 + p3), sh_ir[tk][s], v);
                }
                Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
            }
        }
        return;
    }

    // ---- Main bx < 16: 1x LDG.256 Upfront Weight Load + Early PDL + 2-Step FP16 TC `W_down` ----
    const int r_base   = bx * 16;
    const int w_row    = tid >> 4;       // 0..15
    const int sub_p    = (tid >> 3) & 1; // 0 -> p=0, 1 -> p=1
    const int w_c32    = (tid & 7) * 32; // 0..224 (32B aligned)
    const __half2 bias = __float2half2_rn(-1152.0f);

    uint4 wa, wb;
    dmtp_ldg256_evict(W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k_beg + sub_p * 256 + w_c32, wa, wb);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    *reinterpret_cast<uint4*>(&sh.k.w[sub_p][w_row][w_c32])      = wa;
    *reinterpret_cast<uint4*>(&sh.k.w[sub_p][w_row][w_c32 + 16]) = wb;

    float d_tot[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_tot[nt_i][0] = d_tot[nt_i][1] = d_tot[nt_i][2] = d_tot[nt_i][3] = 0.0f;
    }

    const int x_tk = (T_MAX == 16) ? (tid >> 4) : (tid >> 5);
    const int x_c  = (T_MAX == 16) ? ((tid & 15) * 16) : ((tid & 31) * 8);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int k0 = k_beg + p * 256;
        if constexpr (T_MAX == 16) {
            if (x_tk < T) {
                uint4 xa, xb;
                dmtp_ldg256_cached(X_h16 + static_cast<size_t>(x_tk) * H4 + k0 + x_c, xa, xb);
                *reinterpret_cast<uint4*>(&sh.k.x[x_tk][x_c])     = xa;
                *reinterpret_cast<uint4*>(&sh.k.x[x_tk][x_c + 8]) = xb;
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[x_tk][x_c])     = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.k.x[x_tk][x_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            *reinterpret_cast<uint4*>(&sh.k.x[x_tk][x_c]) = (x_tk < T)
                ? __ldg(reinterpret_cast<const uint4*>(X_h16 + static_cast<size_t>(x_tk) * H4 + k0 + x_c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < T_MAX) {
            sh.k.xsc[tid] = (tid < T) ? __ldg(X_sc + static_cast<size_t>(tid) * 32 + sk * 2 + p) : 0.0f;
        }
        __syncthreads();

        float d_step[N_TILES][4];
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            d_step[nt_i][0] = d_step[nt_i][1] = d_step[nt_i][2] = d_step[nt_i][3] = 0.0f;
        }
        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[p][g][kc + tl * 2]), bias);
            const uint32_t a1 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[p][g + 8][kc + tl * 2]), bias);
            const uint32_t a2 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[p][g][kc + 8 + tl * 2]), bias);
            const uint32_t a3 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[p][g + 8][kc + 8 + tl * 2]), bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt_i * 8 + g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt_i * 8 + g][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d_step[nt_i][0]), "+f"(d_step[nt_i][1]),
                      "+f"(d_step[nt_i][2]), "+f"(d_step[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const float sc0 = sh.k.xsc[nt_i * 8 + tl * 2 + 0];
            const float sc1 = sh.k.xsc[nt_i * 8 + tl * 2 + 1];
            d_tot[nt_i][0] = fmaf(d_step[nt_i][0], sc0, d_tot[nt_i][0]);
            d_tot[nt_i][1] = fmaf(d_step[nt_i][1], sc1, d_tot[nt_i][1]);
            d_tot[nt_i][2] = fmaf(d_step[nt_i][2], sc0, d_tot[nt_i][2]);
            d_tot[nt_i][3] = fmaf(d_step[nt_i][3], sc1, d_tot[nt_i][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 0]     = d_tot[nt_i][0];
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 1]     = d_tot[nt_i][1];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 0] = d_tot[nt_i][2];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 1] = d_tot[nt_i][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh.sm[w][rr][tk];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * T_MAX + tk] = sum;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
    __syncthreads();
    if (tid == 0) {
        uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&sk_done[bx]) : "memory");
#else
        prev = atomicAdd(&sk_done[bx], 1u);
#endif
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < 4 * T_MAX) {
        const int s  = tid >> RR_SH;
        const int tk = tid & TK_MASK;
        sh_ir[tk][s] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + s) : 0.0f;
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        if (tk < T) {
            const int r = r_base + rr;
            float v = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 0) * R_tot + r) * T_MAX + tk]);
                const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 1) * R_tot + r) * T_MAX + tk]);
                const float p2 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 2) * R_tot + r) * T_MAX + tk]);
                const float p3 = __ldcg(&partial[(static_cast<size_t>(s * 4 + 3) * R_tot + r) * T_MAX + tk]);
                v = fmaf((p0 + p1) + (p2 + p3), sh_ir[tk][s], v);
            }
            const float scaled = v * __ldg(W_down_sc + r) * 0.25f;
            const float m_bf16 = __bfloat162float(__float2bfloat16(scaled / (1.0f + __expf(-scaled))));
            M_down_h16[static_cast<size_t>(tk) * R + r] = __float2half_rn(m_bf16);
        }
    }
}

template <int T_MAX, bool USE_PDL = false>
__global__ __launch_bounds__(128, 6)
void dmtp_hc_s2_y2_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, 8192] BF16
    const float*         __restrict__ inv_rms,    // [T, 4] FP32
    const float*         __restrict__ gamma,      // [8192] FP32
    const __half*        __restrict__ M_down_h16, // [T, 256] FP16
    const int8_t*        __restrict__ W_up_q8,    // [8192, 256] INT8
    const float*         __restrict__ W_up_sc,    // [8192] FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T, 2048] BF16
    int32_t T
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H       = 2048;
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;

    const int i_base = static_cast<int>(blockIdx.x) * 4; // 512 CTAs covering H=2048 (3.0 CTAs/SM!)
    const int tid    = static_cast<int>(threadIdx.x);    // 128T = 4 warps (Split-K = 4 across K=0..255!)
    const int kh     = tid >> 5;                         // 0..3 -> K = kh*64 .. kh*64+63
    const int lane   = tid & 31;
    const int g      = lane >> 2;                        // 0..7
    const int tl     = lane & 3;                         // 0..3

    union ShFastS2Y2 {
        struct {
            __half m[T_MAX][256];     // 4 KB (T=8) or 8 KB (T=16)
            int8_t w[4][16][64];      // 4 KB (16 rows = 4 streams x 4 ch, 64 cols/warp!)
        } k;
        struct {
            float         d[4][T_MAX][16]; // <= 4 KB
            __nv_bfloat16 y16[T_MAX][4];   // <= 128 B
        } ep;
    };
    __shared__ alignas(16) ShFastS2Y2 sh;
    __shared__ alignas(8)  __nv_bfloat16 sh_x[T_MAX][4][4]; // <= 512 B
    __shared__ float sh_ir[T_MAX][4];                       // <= 256 B
    __shared__ float sh_wsc[16];                            // 64 B
    __shared__ float sh_gm[16];                             // 64 B

    // 1) Issue ALL independent cold loads (ONLY 1x LDG.256 per thread for W_up_q8!) BEFORE PDL sync!
    const int ld_r   = lane >> 1;               // 0..15 -> stream = ld_r>>2, ch = ld_r&3
    const int ld_c   = (lane & 1) * 32;         // 0 or 32
    const int ld_c32 = kh * 64 + ld_c;          // 32B aligned
    const int w_row  = (ld_r >> 2) * H + i_base + (ld_r & 3);
    uint4 wa, wb;
    dmtp_ldg256_evict(W_up_q8 + static_cast<size_t>(w_row) * R + ld_c32, wa, wb);

    float wsc_r = 0.0f, gm_r = 0.0f, ir_r = 0.0f;
    uint2 x_r = make_uint2(0u, 0u);
    if (tid < 16) {
        const int r = (tid >> 2) * H + i_base + (tid & 3);
        wsc_r = __ldg(W_up_sc + r);
        gm_r  = __ldg(gamma + r);
    }
    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        if (tk < T) {
            ir_r = __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st);
            x_r  = __ldg(reinterpret_cast<const uint2*>(X + static_cast<size_t>(tk) * H4 + st * H + i_base));
        }
    }

    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaGridDependencySynchronize();
#endif
    }

    // 2) Commit prefetched metadata/weights + coherent L2 `LDG.256` copy of `M_down_h16` into SMEM
    if (tid < 16) {
        sh_wsc[tid] = wsc_r;
        sh_gm[tid]  = gm_r;
    }
    if (tid < T_MAX * 4) {
        sh_ir[tid >> 2][tid & 3] = ir_r;
        *reinterpret_cast<uint2*>(&sh_x[tid >> 2][tid & 3][0]) = x_r;
    }
    *reinterpret_cast<uint4*>(&sh.k.w[kh][ld_r][ld_c])      = wa;
    *reinterpret_cast<uint4*>(&sh.k.w[kh][ld_r][ld_c + 16]) = wb;

    constexpr int kChunks256 = T_MAX * 16; // 128 (T=8) or 256 (T=16) chunks of 16 halfs (32B)
    for (int idx = tid; idx < kChunks256; idx += 128) {
        const int tk = idx >> 4;
        const int ki = (idx & 15) * 16;
        if (tk < T) {
            uint4 ma, mb;
            dmtp_ld256_cached(M_down_h16 + static_cast<size_t>(tk) * R + ki, ma, mb);
            *reinterpret_cast<uint4*>(&sh.k.m[tk][ki])     = ma;
            *reinterpret_cast<uint4*>(&sh.k.m[tk][ki + 8]) = mb;
        } else {
            *reinterpret_cast<uint4*>(&sh.k.m[tk][ki])     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.m[tk][ki + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    // 3) FP16 TC `W_up_q8 @ M_down_h16` (ONLY 4 k=16 steps/warp! ALL 4 streams x 4 ch packed in M=16!)
    const __half2 bias = __float2half2_rn(-1152.0f);
    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    const int k_m_base = kh * 64;
    #pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        const uint32_t a0 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[kh][g][ks + tl * 2]), bias);
        const uint32_t a1 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[kh][g + 8][ks + tl * 2]), bias);
        const uint32_t a2 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[kh][g][ks + 8 + tl * 2]), bias);
        const uint32_t a3 = kernels::hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[kh][g + 8][ks + 8 + tl * 2]), bias);
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k_m_base + ks + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k_m_base + ks + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __syncthreads();

    // 4) Reduce Split-K=4 across warps, apply sigmoid gate + RMSNorm mix, and coalesced `uint2` store!
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.ep.d[kh][nt_i * 8 + tl * 2 + 0][g]     = d[nt_i][0];
        sh.ep.d[kh][nt_i * 8 + tl * 2 + 1][g]     = d[nt_i][1];
        sh.ep.d[kh][nt_i * 8 + tl * 2 + 0][g + 8] = d[nt_i][2];
        sh.ep.d[kh][nt_i * 8 + tl * 2 + 1][g + 8] = d[nt_i][3];
    }
    __syncthreads();

    if (tid < T * 4) {
        const int tk = tid >> 2;
        const int ch = tid & 3;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r_i  = s * 4 + ch;
            const float dv = (sh.ep.d[0][tk][r_i] + sh.ep.d[1][tk][r_i]) + (sh.ep.d[2][tk][r_i] + sh.ep.d[3][tk][r_i]);
            const float xn = __bfloat162float(sh_x[tk][s][ch]) * sh_ir[tk][s] * sh_gm[r_i];
            acc += xn / (1.0f + __expf(-(dv * sh_wsc[r_i])));
        }
        sh.ep.y16[tk][ch] = __float2bfloat16_rn(acc * 0.25f);
    }
    __syncwarp();
    if (tid < T * 4 && (tid & 3) == 0) {
        const int tk = tid >> 2;
        *reinterpret_cast<uint2*>(Y_out + static_cast<size_t>(tk) * H + i_base) =
            *reinterpret_cast<const uint2*>(&sh.ep.y16[tk][0]);
    }
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

inline void launch_dmtp_hc_readout_prenorm_w2(
    const __nv_bfloat16* X, const float* gamma,
    const __half* X_h16, const float* X_sc, const float* inv_rms,
    const int8_t* W_down_q8, const float* W_down_sc,
    const int8_t* W_up_q8,   const float* W_up_sc,
    const __nv_bfloat16* W_inj, float* Inj_out, __nv_bfloat16* Y_out,
    void* workspace_buf, uint32_t* sk_done_buf,
    int32_t T, int32_t H, int32_t R, cudaStream_t stream
) {
    auto align256_ptr = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };
    const int t_max = (T <= 8) ? 8 : 16;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
    __half* m_down_h16 = reinterpret_cast<__half*>(cur);
    cur = align256_ptr(cur + static_cast<size_t>(t_max) * static_cast<size_t>(R) * sizeof(__half));
    float* partial     = reinterpret_cast<float*>(cur);

    const unsigned n_bx = has_inj ? 17u : 16u;
    if (dmtp_hc_y2_enabled() && H == kHidden && R == 256) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
        if (dmtp_pdl_supported()) {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.stream   = stream;
            cfg.attrs    = attr;
            cfg.numAttrs = 1;
            cfg.gridDim  = dim3(n_bx, 16u, 1u);
            cfg.blockDim = dim3(256u, 1u, 1u);
            if (t_max == 8) {
                if (has_inj) {
                    (void)cudaLaunchKernelEx(&cfg, dmtp_hc_s1_prenorm_y2_kernel<true, 8>,
                        X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, W_inj, partial, m_down_h16, Inj_out, sk_done_buf, T);
                } else {
                    (void)cudaLaunchKernelEx(&cfg, dmtp_hc_s1_prenorm_y2_kernel<false, 8>,
                        X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, nullptr, partial, m_down_h16, nullptr, sk_done_buf, T);
                }
                cfg.gridDim  = dim3(static_cast<unsigned>(H >> 2), 1u, 1u);
                cfg.blockDim = dim3(128u, 1u, 1u);
                (void)cudaLaunchKernelEx(&cfg, dmtp_hc_s2_y2_kernel<8, true>,
                    X, inv_rms, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
            } else {
                if (has_inj) {
                    (void)cudaLaunchKernelEx(&cfg, dmtp_hc_s1_prenorm_y2_kernel<true, 16>,
                        X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, W_inj, partial, m_down_h16, Inj_out, sk_done_buf, T);
                } else {
                    (void)cudaLaunchKernelEx(&cfg, dmtp_hc_s1_prenorm_y2_kernel<false, 16>,
                        X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, nullptr, partial, m_down_h16, nullptr, sk_done_buf, T);
                }
                cfg.gridDim  = dim3(static_cast<unsigned>(H >> 2), 1u, 1u);
                cfg.blockDim = dim3(128u, 1u, 1u);
                (void)cudaLaunchKernelEx(&cfg, dmtp_hc_s2_y2_kernel<16, true>,
                    X, inv_rms, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
            }
            return;
        }
#endif
        if (t_max == 8) {
            if (has_inj) {
                dmtp_hc_s1_prenorm_y2_kernel<true, 8><<<dim3(n_bx, 16u), 256, 0, stream>>>(
                    X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, W_inj, partial, m_down_h16, Inj_out, sk_done_buf, T);
            } else {
                dmtp_hc_s1_prenorm_y2_kernel<false, 8><<<dim3(n_bx, 16u), 256, 0, stream>>>(
                    X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, nullptr, partial, m_down_h16, nullptr, sk_done_buf, T);
            }
            dmtp_hc_s2_y2_kernel<8, false><<<static_cast<unsigned>(H >> 2), 128, 0, stream>>>(
                X, inv_rms, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
        } else {
            if (has_inj) {
                dmtp_hc_s1_prenorm_y2_kernel<true, 16><<<dim3(n_bx, 16u), 256, 0, stream>>>(
                    X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, W_inj, partial, m_down_h16, Inj_out, sk_done_buf, T);
            } else {
                dmtp_hc_s1_prenorm_y2_kernel<false, 16><<<dim3(n_bx, 16u), 256, 0, stream>>>(
                    X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, nullptr, partial, m_down_h16, nullptr, sk_done_buf, T);
            }
            dmtp_hc_s2_y2_kernel<16, false><<<static_cast<unsigned>(H >> 2), 128, 0, stream>>>(
                X, inv_rms, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
        }
        return;
    }

    if (t_max == 8) {
        if (has_inj) {
            dmtp_hc_s1_prenorm_w2_kernel<true, 8><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, W_inj, partial, m_down_h16, Inj_out, sk_done_buf, T);
        } else {
            dmtp_hc_s1_prenorm_w2_kernel<false, 8><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, nullptr, partial, m_down_h16, nullptr, sk_done_buf, T);
        }
        dmtp_hc_s2_fast2_kernel<8><<<static_cast<unsigned>(H >> 4), 128, 0, stream>>>(
            X, inv_rms, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
    } else {
        if (has_inj) {
            dmtp_hc_s1_prenorm_w2_kernel<true, 16><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, W_inj, partial, m_down_h16, Inj_out, sk_done_buf, T);
        } else {
            dmtp_hc_s1_prenorm_w2_kernel<false, 16><<<dim3(n_bx, 8u), 256, 0, stream>>>(
                X_h16, X_sc, inv_rms, W_down_q8, W_down_sc, nullptr, partial, m_down_h16, nullptr, sk_done_buf, T);
        }
        dmtp_hc_s2_fast2_kernel<16><<<static_cast<unsigned>(H >> 4), 128, 0, stream>>>(
            X, inv_rms, gamma, m_down_h16, W_up_q8, W_up_sc, Y_out, T);
    }
}

// ============================================================================
// 10) Small Utility Kernels (Tap Repack, Embed Gather, SwiGLU Split, MTP KV-only Scatter)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dmtp_repack_taps_kernel(
    const __nv_bfloat16* __restrict__ taps_5xTxH, // [n_taps, tap_T, H]
    __nv_bfloat16*       __restrict__ feat_Tx5H,  // [T, n_taps * H]
    int32_t T, int32_t tap_T, int32_t n_taps, int32_t H
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tp = static_cast<int>(blockIdx.y);
    if (t >= T || tp >= n_taps) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const auto* src = reinterpret_cast<const uint4*>(
        taps_5xTxH + (static_cast<int64_t>(tp) * tap_T + t) * H);
    auto* dst = reinterpret_cast<uint4*>(
        feat_Tx5H + (static_cast<int64_t>(t) * n_taps + tp) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

// Compute-engine strided copy of `n_copy` tap rows `[n_taps, src_T, H]` -> `[n_taps, dst_T, H]`
// (avoids WDDM compute->DMA engine handoff and handles variable `T_verify in {2..8}` cleanly!)
__global__ __launch_bounds__(256, 4)
void dmtp_copy_taps_strided_kernel(
    const __nv_bfloat16* __restrict__ src_taps, // [n_taps, src_T, H]
    __nv_bfloat16*       __restrict__ dst_taps, // [n_taps, dst_T, H]
    int32_t n_copy, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H
) {
    const int t  = static_cast<int>(blockIdx.x);
    const int tp = static_cast<int>(blockIdx.y);
    if (t >= n_copy || tp >= n_taps) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const auto* src = reinterpret_cast<const uint4*>(
        src_taps + (static_cast<int64_t>(tp) * src_T + t) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_taps + (static_cast<int64_t>(tp) * dst_T + t) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_copy_taps_strided(
    const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps,
    int32_t n_copy, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H, cudaStream_t stream
) {
    if (n_copy <= 0 || n_taps <= 0) return;
    dmtp_copy_taps_strided_kernel<<<dim3(static_cast<unsigned>(n_copy), static_cast<unsigned>(n_taps)), 256, 0, stream>>>(
        src_taps, dst_taps, n_copy, src_T, dst_T, n_taps, H);
}

// Wave Q3: Fused Compute-Engine Handoff Kernel — copies `n_commit` accepted tap rows AND `dX` rows
// (`dst_x_all[0] <- src_dX[n_commit-1]`, optional `dst_x_all[1..n_commit-1] <- src_dX[0..n_commit-2]`)
// in ONE compute-engine launch! Eliminates BOTH post-verify D2D `cudaMemcpyAsync` calls (`49KB` + `16KB`)
// and their WDDM Compute -> DMA -> Compute engine switch (~41.5 us/r)!
__global__ __launch_bounds__(256, 4)
void dmtp_copy_taps_and_x_for_mtp_kernel(
    const __nv_bfloat16* __restrict__ src_taps,  // nullable [n_taps, src_T, H]
    __nv_bfloat16*       __restrict__ dst_taps,  // nullable [n_taps, dst_T, H]
    const __nv_bfloat16* __restrict__ src_dX,    // nullable [src_T, 4, H]
    __nv_bfloat16*       __restrict__ dst_x_all, // nullable [dst_T, 4, H]
    int32_t n_commit, int32_t src_T, int32_t dst_T,
    int32_t n_taps, int32_t H, int32_t copy_all_x
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);
    if (t >= n_commit) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const int tap_planes = (src_taps != nullptr && dst_taps != nullptr) ? n_taps : 0;

    if (plane < tap_planes) {
        const auto* src = reinterpret_cast<const uint4*>(
            src_taps + (static_cast<int64_t>(plane) * src_T + t) * H);
        auto* dst = reinterpret_cast<uint4*>(
            dst_taps + (static_cast<int64_t>(plane) * dst_T + t) * H);
        for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
        return;
    }

    const int s = plane - tap_planes; // 0..3 HC stream slice
    if (s >= 4 || src_dX == nullptr || dst_x_all == nullptr) return;
    if (!copy_all_x && t > 0) return;

    const int src_row = (t == 0) ? (n_commit - 1) : (t - 1);
    const auto* src = reinterpret_cast<const uint4*>(
        src_dX + (static_cast<int64_t>(src_row) * 4 + s) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_x_all + (static_cast<int64_t>(t) * 4 + s) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_copy_taps_and_x_for_mtp(
    const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps,
    const __nv_bfloat16* src_dX, __nv_bfloat16* dst_x_all,
    int32_t n_commit, int32_t src_T, int32_t dst_T,
    int32_t n_taps, int32_t H, bool copy_all_x, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    const bool do_taps = (src_taps != nullptr && dst_taps != nullptr && n_taps > 0);
    const bool do_x    = (src_dX != nullptr && dst_x_all != nullptr);
    if (!do_taps && !do_x) return;
    const int32_t grid_x = (do_taps || copy_all_x) ? n_commit : 1;
    const int32_t grid_y = (do_taps ? n_taps : 0) + (do_x ? 4 : 0);
    dmtp_copy_taps_and_x_for_mtp_kernel<<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)), 256, 0, stream>>>(
        do_taps ? src_taps : nullptr, do_taps ? dst_taps : nullptr,
        do_x ? src_dX : nullptr, do_x ? dst_x_all : nullptr,
        n_commit, src_T, dst_T, do_taps ? n_taps : 0, H, copy_all_x ? 1 : 0);
}

// Wave Y3 (Goal 1a): Fused Compute-Engine Handoff Kernel for precomputed target-tail speculative scratch!
// Copies `n_commit` accepted `d_dmtp_ctx_n_spec_[0..n_commit-1, H]` -> `dst_ctx_n[0..n_commit-1, H]` (5x smaller than 5 taps!)
// AND `d_mtp_fc_hid_spec_` (`dst_mtp_h[0] <- src[n_commit-1]`, optional `dst_mtp_h[1..n_commit-1] <- src[0..n_commit-2]`)
// in ONE 5-plane Compute-Engine launch (zero D2D DMA switch!).
__global__ __launch_bounds__(256, 4)
void dmtp_copy_spec_ctx_and_h_kernel(
    const __nv_bfloat16* __restrict__ src_ctx_n,  // nullable [src_T, H]
    __nv_bfloat16*       __restrict__ dst_ctx_n,  // nullable [dst_T, H]
    const __nv_bfloat16* __restrict__ src_fc_hid, // nullable [src_T, 4, H]
    __nv_bfloat16*       __restrict__ dst_mtp_h,  // nullable [dst_T, 4, H]
    int32_t n_commit, int32_t H, int32_t copy_all_h
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);
    if (t >= n_commit) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const int ctx_planes = (src_ctx_n != nullptr && dst_ctx_n != nullptr) ? 1 : 0;

    if (plane < ctx_planes) {
        const auto* src = reinterpret_cast<const uint4*>(src_ctx_n + static_cast<int64_t>(t) * H);
        auto*       dst = reinterpret_cast<uint4*>(dst_ctx_n + static_cast<int64_t>(t) * H);
        for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
        return;
    }

    const int s = plane - ctx_planes; // 0..3 HC stream slice
    if (s >= 4 || src_fc_hid == nullptr || dst_mtp_h == nullptr) return;
    if (!copy_all_h && t > 0) return;

    const int src_row = (t == 0) ? (n_commit - 1) : (t - 1);
    const auto* src = reinterpret_cast<const uint4*>(
        src_fc_hid + (static_cast<int64_t>(src_row) * 4 + s) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_mtp_h + (static_cast<int64_t>(t) * 4 + s) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_copy_spec_ctx_and_h(
    const __nv_bfloat16* src_ctx_n, __nv_bfloat16* dst_ctx_n,
    const __nv_bfloat16* src_fc_hid, __nv_bfloat16* dst_mtp_h,
    int32_t n_commit, int32_t H, bool copy_all_h, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    const bool do_ctx = (src_ctx_n != nullptr && dst_ctx_n != nullptr);
    const bool do_h   = (src_fc_hid != nullptr && dst_mtp_h != nullptr);
    if (!do_ctx && !do_h) return;
    const int32_t grid_x = (do_ctx || copy_all_h) ? n_commit : 1;
    const int32_t grid_y = (do_ctx ? 1 : 0) + (do_h ? 4 : 0);
    dmtp_copy_spec_ctx_and_h_kernel<<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)), 256, 0, stream>>>(
        do_ctx ? src_ctx_n : nullptr, do_ctx ? dst_ctx_n : nullptr,
        do_h ? src_fc_hid : nullptr, do_h ? dst_mtp_h : nullptr,
        n_commit, H, copy_all_h ? 1 : 0);
}

// Wave Y3 (Goal 1a): Fused Tree Winning-Path Gather for precomputed `d_dmtp_ctx_n_spec_` + `d_mtp_fc_hid_spec_`!
__global__ __launch_bounds__(256, 4)
void dmtp_gather_tree_spec_ctx_and_h_kernel(
    const __nv_bfloat16* __restrict__ src_ctx_n,  // nullable [T_tree, H]
    __nv_bfloat16*       __restrict__ dst_ctx_n,  // nullable [dst_T, H]
    const __nv_bfloat16* __restrict__ src_fc_hid, // nullable [T_tree, 4, H]
    __nv_bfloat16*       __restrict__ dst_mtp_h,  // nullable [dst_T, 4, H]
    DmtpWinNodes16 win,
    int32_t n_commit, int32_t H, int32_t copy_all_h
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);
    if (t >= n_commit) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const int ctx_planes = (src_ctx_n != nullptr && dst_ctx_n != nullptr) ? 1 : 0;

    if (plane < ctx_planes) {
        const int src_node = win.nodes[t];
        const auto* src = reinterpret_cast<const uint4*>(src_ctx_n + static_cast<int64_t>(src_node) * H);
        auto*       dst = reinterpret_cast<uint4*>(dst_ctx_n + static_cast<int64_t>(t) * H);
        for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
        return;
    }

    const int s = plane - ctx_planes;
    if (s >= 4 || src_fc_hid == nullptr || dst_mtp_h == nullptr) return;
    if (!copy_all_h && t > 0) return;

    const int src_node = (t == 0) ? win.nodes[n_commit - 1] : win.nodes[t - 1];
    const auto* src = reinterpret_cast<const uint4*>(
        src_fc_hid + (static_cast<int64_t>(src_node) * 4 + s) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_mtp_h + (static_cast<int64_t>(t) * 4 + s) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_gather_tree_spec_ctx_and_h(
    const __nv_bfloat16* src_ctx_n, __nv_bfloat16* dst_ctx_n,
    const __nv_bfloat16* src_fc_hid, __nv_bfloat16* dst_mtp_h,
    const DmtpWinNodes16& win, int32_t n_commit, int32_t H, bool copy_all_h, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    const bool do_ctx = (src_ctx_n != nullptr && dst_ctx_n != nullptr);
    const bool do_h   = (src_fc_hid != nullptr && dst_mtp_h != nullptr);
    if (!do_ctx && !do_h) return;
    const int32_t grid_x = (do_ctx || copy_all_h) ? n_commit : 1;
    const int32_t grid_y = (do_ctx ? 1 : 0) + (do_h ? 4 : 0);
    dmtp_gather_tree_spec_ctx_and_h_kernel<<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)), 256, 0, stream>>>(
        do_ctx ? src_ctx_n : nullptr, do_ctx ? dst_ctx_n : nullptr,
        do_h ? src_fc_hid : nullptr, do_h ? dst_mtp_h : nullptr,
        win, n_commit, H, copy_all_h ? 1 : 0);
}

// Wave Z8-D1 (Rank 4a): Fused 6-plane Compute-Engine handoff copying precomputed `early4_out[0..n_commit-1]`,
// final tap `src_tap4[0..n_commit-1]` (= `dTapBuf[4, 0..n_commit-1]`), AND `src_dX` for MTP-T1 in ONE launch!
__global__ __launch_bounds__(256, 4)
void dmtp_copy_early4_tap4_and_x_kernel(
    const __nv_bfloat16* __restrict__ src_early4, // nullable [src_T, H]
    __nv_bfloat16*       __restrict__ dst_early4, // nullable [dst_T, H]
    const __nv_bfloat16* __restrict__ src_tap4,   // nullable [src_T, H]
    __nv_bfloat16*       __restrict__ dst_tap4,   // nullable [dst_T, H]
    const __nv_bfloat16* __restrict__ src_dX,     // nullable [src_T, 4, H]
    __nv_bfloat16*       __restrict__ dst_x_all,  // nullable [dst_T, 4, H]
    int32_t n_commit, int32_t H, int32_t copy_all_x
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);
    if (t >= n_commit) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const int early_planes = (src_early4 != nullptr && dst_early4 != nullptr && src_tap4 != nullptr && dst_tap4 != nullptr) ? 2 : 0;

    if (plane < early_planes) {
        const __nv_bfloat16* sptr = (plane == 0) ? src_early4 : src_tap4;
        __nv_bfloat16*       dptr = (plane == 0) ? dst_early4 : dst_tap4;
        const auto* src = reinterpret_cast<const uint4*>(sptr + static_cast<int64_t>(t) * H);
        auto*       dst = reinterpret_cast<uint4*>(dptr + static_cast<int64_t>(t) * H);
        for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
        return;
    }

    const int s = plane - early_planes;
    if (s >= 4 || src_dX == nullptr || dst_x_all == nullptr) return;
    if (!copy_all_x && t > 0) return;

    const int src_row = (t == 0) ? (n_commit - 1) : (t - 1);
    const auto* src = reinterpret_cast<const uint4*>(
        src_dX + (static_cast<int64_t>(src_row) * 4 + s) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_x_all + (static_cast<int64_t>(t) * 4 + s) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_copy_early4_tap4_and_x_for_mtp(
    const __nv_bfloat16* src_early4, __nv_bfloat16* dst_early4,
    const __nv_bfloat16* src_tap4,   __nv_bfloat16* dst_tap4,
    const __nv_bfloat16* src_dX,     __nv_bfloat16* dst_x_all,
    int32_t n_commit, int32_t H, bool copy_all_x, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    const bool do_e4 = (src_early4 != nullptr && dst_early4 != nullptr && src_tap4 != nullptr && dst_tap4 != nullptr);
    const bool do_x  = (src_dX != nullptr && dst_x_all != nullptr);
    if (!do_e4 && !do_x) return;
    const int32_t grid_x = (do_e4 || copy_all_x) ? n_commit : 1;
    const int32_t grid_y = (do_e4 ? 2 : 0) + (do_x ? 4 : 0);
    dmtp_copy_early4_tap4_and_x_kernel<<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)), 256, 0, stream>>>(
        do_e4 ? src_early4 : nullptr, do_e4 ? dst_early4 : nullptr,
        do_e4 ? src_tap4 : nullptr,   do_e4 ? dst_tap4 : nullptr,
        do_x ? src_dX : nullptr,      do_x ? dst_x_all : nullptr,
        n_commit, H, copy_all_x ? 1 : 0);
}

// Wave Z8-D1 (Rank 4a): Fused 6-plane Tree Winning-Path Gather for `early4_out` + `tap4` + `dX`!
__global__ __launch_bounds__(256, 4)
void dmtp_gather_tree_early4_tap4_and_x_kernel(
    const __nv_bfloat16* __restrict__ src_early4, // nullable [T_tree, H]
    __nv_bfloat16*       __restrict__ dst_early4, // nullable [dst_T, H]
    const __nv_bfloat16* __restrict__ src_tap4,   // nullable [T_tree, H]
    __nv_bfloat16*       __restrict__ dst_tap4,   // nullable [dst_T, H]
    const __nv_bfloat16* __restrict__ src_dX,     // nullable [T_tree, 4, H]
    __nv_bfloat16*       __restrict__ dst_x_all,  // nullable [dst_T, 4, H]
    DmtpWinNodes16 win,
    int32_t n_commit, int32_t H, int32_t copy_all_x
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);
    if (t >= n_commit) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const int early_planes = (src_early4 != nullptr && dst_early4 != nullptr && src_tap4 != nullptr && dst_tap4 != nullptr) ? 2 : 0;

    if (plane < early_planes) {
        const int src_node = win.nodes[t];
        const __nv_bfloat16* sptr = (plane == 0) ? src_early4 : src_tap4;
        __nv_bfloat16*       dptr = (plane == 0) ? dst_early4 : dst_tap4;
        const auto* src = reinterpret_cast<const uint4*>(sptr + static_cast<int64_t>(src_node) * H);
        auto*       dst = reinterpret_cast<uint4*>(dptr + static_cast<int64_t>(t) * H);
        for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
        return;
    }

    const int s = plane - early_planes;
    if (s >= 4 || src_dX == nullptr || dst_x_all == nullptr) return;
    if (!copy_all_x && t > 0) return;

    const int src_node = (t == 0) ? win.nodes[n_commit - 1] : win.nodes[t - 1];
    const auto* src = reinterpret_cast<const uint4*>(
        src_dX + (static_cast<int64_t>(src_node) * 4 + s) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_x_all + (static_cast<int64_t>(t) * 4 + s) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_gather_tree_early4_tap4_and_x(
    const __nv_bfloat16* src_early4, __nv_bfloat16* dst_early4,
    const __nv_bfloat16* src_tap4,   __nv_bfloat16* dst_tap4,
    const __nv_bfloat16* src_dX,     __nv_bfloat16* dst_x_all,
    const DmtpWinNodes16& win, int32_t n_commit, int32_t H, bool copy_all_x, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    const bool do_e4 = (src_early4 != nullptr && dst_early4 != nullptr && src_tap4 != nullptr && dst_tap4 != nullptr);
    const bool do_x  = (src_dX != nullptr && dst_x_all != nullptr);
    if (!do_e4 && !do_x) return;
    const int32_t grid_x = (do_e4 || copy_all_x) ? n_commit : 1;
    const int32_t grid_y = (do_e4 ? 2 : 0) + (do_x ? 4 : 0);
    dmtp_gather_tree_early4_tap4_and_x_kernel<<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)), 256, 0, stream>>>(
        do_e4 ? src_early4 : nullptr, do_e4 ? dst_early4 : nullptr,
        do_e4 ? src_tap4 : nullptr,   do_e4 ? dst_tap4 : nullptr,
        do_x ? src_dX : nullptr,      do_x ? dst_x_all : nullptr,
        win, n_commit, H, copy_all_x ? 1 : 0);
}

// Wave Q3: Compute-Engine Small Struct / Mapped-IO Copy Kernels (zero WDDM Compute->DMA switches!)
__global__ __launch_bounds__(128, 1)
void dmtp_copy_u32_kernel(
    const uint32_t* __restrict__ src,
    uint32_t*       __restrict__ dst,
    int32_t n_words
) {
    for (int i = static_cast<int>(threadIdx.x); i < n_words; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

inline void launch_dmtp_copy_u32(
    const uint32_t* src, uint32_t* dst, int32_t n_words, cudaStream_t stream
) {
    if (n_words <= 0 || src == nullptr || dst == nullptr) return;
    dmtp_copy_u32_kernel<<<1, 128, 0, stream>>>(src, dst, n_words);
}

// Wave Y1a (SG-4): Single-launch 2D-grid Wave V3 (`BM_W=32, 2M x 2K, BK=256, T_TILE=16`) BF16-act x NVFP4
// dense linear kernel for MTP-T1 `fc_hidden` (`T=32..64`, e.g. `16*4=64` on B=16).
//   - Eliminates `mxf4_dense_bf16act_tc_batched_kernel<16>` (128 CTAs, ~23-27.5 us) AND avoids 4x sequential
//     Split-K launches: 256 CTAs in 1 launch (`dim3(N/32, ceil(T/16))`), L2-cached W across `t_tile`s, 0B spills!
//   - Optional `valid_mtp_dev`: when non-null (in-graph `run_mtp_single_step_batched_`), skips `t_tile`s beyond
//     `(1 + *valid_mtp_dev) * 4` rows (anchor + valid pending MTP rows) in 2 ns with zero graph re-capture!
__global__ __launch_bounds__(128, 3)
void dmtp_mxf4_v3_m32_bk256_t16_batched_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,        // [T, K]
    const uint8_t*       __restrict__ W_q4_u8,       // [N, K/2]
    const uint8_t*       __restrict__ W_s1,          // [N, K/16]
    const float*         __restrict__ W_s2,          // [1] (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16,        // [T, N]
    int T, int N, int K,
    const int32_t*       __restrict__ valid_mtp_dev  // optional [1] pending MTP count (rows = (1 + valid_mtp) * 4)
) {
    constexpr int T_MAX = 16;
    const int n_tile   = static_cast<int>(blockIdx.x);
    const int t_tile   = static_cast<int>(blockIdx.y);
    const int row_base = n_tile * 32;
    const int t_base   = t_tile * T_MAX;
    if (row_base >= N || t_base >= T) return;

    int t_lim = T;
    if (valid_mtp_dev != nullptr) {
        const int v = *valid_mtp_dev;
        const int active_rows = (1 + (v > 0 ? v : 0)) * 4;
        if (active_rows < t_lim) t_lim = active_rows;
    }
    if (t_base >= t_lim) return;
    const int tc = min(T_MAX, t_lim - t_base);

    const int n_k  = K >> 8;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = warp >> 1; // 0..1 (16 rows/warp)
    const int kw   = warp & 1;  // 0..1 (K=0..127 or 128..255)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = kw * 128;

    union ShY1V3M32T16 {
        struct {
            alignas(16) uint8_t       w[2][32][128];     //  8 KB
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];  // 16 KB
            alignas(16) uint8_t       s1[2][32][48];     //  3 KB -> 27 KB (3 CTAs/SM)
        } k;
        struct {
            alignas(16) float sm[2][T_MAX][36];          //  4.5 KB
        } ep;
    };
    __shared__ ShY1V3M32T16 sh;

    float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const size_t k_bytes = static_cast<size_t>(K >> 1);
    const size_t k_s1    = static_cast<size_t>(K >> 4);
    const __nv_bfloat16* X_base = X_bf16 + static_cast<size_t>(t_base) * K;
    __nv_bfloat16*       Y_base = Y_bf16 + static_cast<size_t>(t_base) * N;

    const int w_r0   = tid >> 3;
    const int w_r1   = w_r0 + 16;
    const int w_c16  = tid & 7;
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const uint8_t* w_ptr0 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r0, N - 1)) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r1, N - 1)) * k_bytes + (w_c16 << 4);
    const int s_r = tid >> 1, s_h = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);
    const int a_row = lane & 15, a_sub = (lane >> 4) & 1;

    if (n_k > 0) {
        if (tc < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= tc) {
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(idx & 31) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = ki_idx << 8;
            const size_t kb = static_cast<size_t>(k0 >> 1);
            // L2-cached cp.async.ca.L2::256B so all `t_tile`s hit shared W_q4/W_s1 in 96 MiB L2!
            kernels::mxf4_p2_cp_async_ca_16_l2_256b(&sh.k.w[stage][w_r0][w_swz0], w_ptr0 + kb);
            kernels::mxf4_p2_cp_async_ca_16_l2_256b(&sh.k.w[stage][w_r1][w_swz1], w_ptr1 + kb);
            if ((ki_idx & 1) == 0 && tid < 64) {
                if (s_h == 0 || (k0 + 256 < K)) {
                    kernels::mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.s1[(ki_idx >> 1) & 1][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4));
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < tc) {
                    const int c16 = idx & 31;
                    kernels::mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][(c16 ^ (xr & 7)) * 8],
                        X_base + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            kernels::mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        kernels::mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        const int r_base_w = mw * 16;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) issue_tile(nxt_stage, ki + 1);

            const int s1_st   = (ki >> 1) & 1;
            const int s1_base = ((ki & 1) << 4) + (kw << 3);

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = kernels::mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = kernels::mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = kernels::mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = kernels::mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

                #pragma unroll
                for (int ks_i = 0; ks_i < 4; ++ks_i) {
                    const int kc    = wk + kh * 64 + ks_i * 16;
                    const int kb    = kc >> 1;
                    const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                    const int c16_x = kc >> 3;
                    const int sc_x  = ((c16_x + a_sub) ^ (a_row & 7)) * 8;

                    uint32_t r0, r1, r2, r3;
                    const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur_stage][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                    r0 = r1 = r2 = r3 = 0u;
                    (void)x_saddr;
#endif
                    const uint32_t a0 = kernels::mxf4_p2_bf16x2_to_f16x2_satf_u32(r0);
                    const uint32_t a1 = kernels::mxf4_p2_bf16x2_to_f16x2_satf_u32(r1);
                    const uint32_t a2 = kernels::mxf4_p2_bf16x2_to_f16x2_satf_u32(r2);
                    const uint32_t a3 = kernels::mxf4_p2_bf16x2_to_f16x2_satf_u32(r3);

                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                      : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                      : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                    const uint32_t b00 = kernels::mxf4_j3_hmul2_u32(kernels::mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g][swz_w + t]), sc0);
                    const uint32_t b01 = kernels::mxf4_j3_hmul2_u32(kernels::mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g][swz_w + 4 + t]), sc0);
                    const uint32_t b10 = kernels::mxf4_j3_hmul2_u32(kernels::mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g + 8][swz_w + t]), sc1);
                    const uint32_t b11 = kernels::mxf4_j3_hmul2_u32(kernels::mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g + 8][swz_w + 4 + t]), sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[1][0]), "+f"(tot[1][1]), "+f"(tot[1][2]), "+f"(tot[1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)b00; (void)b01; (void)b10; (void)b11;
#endif
                }
            }
            if (ki + 1 < n_k) {
                kernels::mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    const int c_off = mw * 16;
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2    ] = tot[rn][0];
        sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2 + 1] = tot[rn][1];
        sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2    ] = tot[rn][2];
        sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2 + 1] = tot[rn][3];
    }
    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    if (tid < tc * 8) {
        const int tk = tid >> 3, r4 = (tid & 7) << 2, ro = row_base + r4;
        if (ro < N) {
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            const float s0  = (v0.x + v1.x) * s2;
            const float s1  = (v0.y + v1.y) * s2;
            const float s2v = (v0.z + v1.z) * s2;
            const float s3  = (v0.w + v1.w) * s2;
            __nv_bfloat16* y_dst = Y_base + static_cast<size_t>(tk) * N + ro;
            if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                uint2 pack;
                pack.x = kernels::mxf4_p2_pack_bf16x2(s0, s1);
                pack.y = kernels::mxf4_p2_pack_bf16x2(s2v, s3);
                *reinterpret_cast<uint2*>(y_dst) = pack;
            } else {
                y_dst[0] = __float2bfloat16(s0);
                if (ro + 1 < N) y_dst[1] = __float2bfloat16(s1);
                if (ro + 2 < N) y_dst[2] = __float2bfloat16(s2v);
                if (ro + 3 < N) y_dst[3] = __float2bfloat16(s3);
            }
        }
    }
}

inline void launch_dmtp_mxf4_v3_batched(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream,
    const int32_t* valid_mtp_dev = nullptr
) {
    if (T <= 0 || N <= 0 || K < 256 || (K % 256) != 0) return;
    const int n_tiles = (N + 31) / 32;
    const int t_tiles = (T + 15) / 16;
    dmtp_mxf4_v3_m32_bk256_t16_batched_kernel<<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>(t_tiles)), 128, 0, stream>>>(
        X_bf16, reinterpret_cast<const uint8_t*>(W_q4), W_s1, W_s2, Y_bf16, T, N, K, valid_mtp_dev);
}

__global__ __launch_bounds__(256, 1)
void dmtp_publish_step_out_kernel(
    const uint32_t* __restrict__ src_drafts, uint32_t* __restrict__ dst_drafts, int32_t n_drafts_u32,
    const uint32_t* __restrict__ src_dists,  uint32_t* __restrict__ dst_dists,  int32_t n_dists_u32,
    const uint32_t* __restrict__ src_tree,   uint32_t* __restrict__ dst_tree,   int32_t n_tree_u32
) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < n_drafts_u32; i += 256) dst_drafts[i] = src_drafts[i];
    if (src_dists != nullptr && dst_dists != nullptr) {
        for (int i = tid; i < n_dists_u32; i += 256) dst_dists[i] = src_dists[i];
    }
    if (src_tree != nullptr && dst_tree != nullptr) {
        for (int i = tid; i < n_tree_u32; i += 256) dst_tree[i] = src_tree[i];
    }
}

inline void launch_dmtp_publish_step_out(
    const int32_t* d_drafts, int32_t* d_drafts_mapped, int32_t n_drafts,
    const DmtpDraftDist* d_dists, DmtpDraftDist* d_dists_mapped, int32_t n_dists,
    const DmtpTreeExtras* d_tree, DmtpTreeExtras* d_tree_mapped,
    cudaStream_t stream
) {
    const int32_t nd_u32 = static_cast<int32_t>((static_cast<size_t>(n_drafts) * sizeof(int32_t)) >> 2);
    const int32_t ns_u32 = (d_dists && d_dists_mapped)
        ? static_cast<int32_t>((static_cast<size_t>(n_dists) * sizeof(DmtpDraftDist)) >> 2) : 0;
    const int32_t nt_u32 = (d_tree && d_tree_mapped)
        ? static_cast<int32_t>(sizeof(DmtpTreeExtras) >> 2) : 0;
    dmtp_publish_step_out_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(d_drafts), reinterpret_cast<uint32_t*>(d_drafts_mapped), nd_u32,
        reinterpret_cast<const uint32_t*>(d_dists),  reinterpret_cast<uint32_t*>(d_dists_mapped),  ns_u32,
        reinterpret_cast<const uint32_t*>(d_tree),   reinterpret_cast<uint32_t*>(d_tree_mapped),   nt_u32);
}

struct DmtpSuppBatch16 {
    int32_t ids[16]{};
};

__global__ __launch_bounds__(32, 1)
void dmtp_append_supp_ids_kernel(
    int32_t* __restrict__ d_supp_ids,
    int32_t* __restrict__ d_supp_count,
    int32_t prev_sz,
    int32_t added,
    int32_t new_total,
    DmtpSuppBatch16 batch
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < added) d_supp_ids[prev_sz + tid] = batch.ids[tid];
    if (tid == 0) *d_supp_count = new_total;
}

inline void launch_dmtp_append_supp_ids(
    int32_t* d_supp_ids, int32_t* d_supp_count,
    int32_t prev_sz, const int32_t* added_ids, int32_t added, int32_t new_total,
    cudaStream_t stream
) {
    if (added <= 0 || added > 16) return;
    DmtpSuppBatch16 b{};
    for (int i = 0; i < added; ++i) b.ids[i] = added_ids[i];
    dmtp_append_supp_ids_kernel<<<1, 32, 0, stream>>>(d_supp_ids, d_supp_count, prev_sz, added, new_total, b);
}

struct DmtpTokBatch64 {
    int32_t ids[64]{};
};

__global__ __launch_bounds__(64, 1)
void dmtp_write_tok_pos_kernel(
    int32_t* __restrict__ d_toks,
    int32_t* __restrict__ d_pos,
    int32_t pos0,
    int32_t count,
    DmtpTokBatch64 batch
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        d_toks[tid] = batch.ids[tid];
        d_pos[tid]  = pos0 + tid;
    }
}

inline void launch_dmtp_write_tok_pos(
    int32_t* d_toks, int32_t* d_pos, const int32_t* h_toks, int32_t pos0, int32_t count, cudaStream_t stream
) {
    if (count <= 0 || count > 64) return;
    DmtpTokBatch64 b{};
    for (int i = 0; i < count; ++i) b.ids[i] = h_toks[i];
    dmtp_write_tok_pos_kernel<<<1, 64, 0, stream>>>(d_toks, d_pos, pos0, count, b);
}

__global__ __launch_bounds__(256, 4)
void dmtp_iota_i32_kernel(int32_t* __restrict__ dst, int32_t base, int32_t count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < count) dst[idx] = base + idx;
}

inline void launch_dmtp_iota_i32(int32_t* dst, int32_t base, int32_t count, cudaStream_t stream) {
    if (count <= 0) return;
    dmtp_iota_i32_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(dst, base, count);
}

// Wave G4: Gather non-contiguous tree winning-path taps `[n_taps, src_T, H]` -> `[n_taps, dst_T, H]`
// in exact winning-path order (`win.nodes[0..n_copy-1]`) for DMTP 5L context KV!
__global__ __launch_bounds__(256, 4)
void dmtp_gather_tree_taps_kernel(
    const __nv_bfloat16* __restrict__ src_taps, // [n_taps, src_T, H]
    __nv_bfloat16*       __restrict__ dst_taps, // [n_taps, dst_T, H]
    DmtpWinNodes8 win,
    int32_t n_copy, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H
) {
    const int t  = static_cast<int>(blockIdx.x);
    const int tp = static_cast<int>(blockIdx.y);
    if (t >= n_copy || tp >= n_taps) return;
    const int node = win.nodes[t];
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = H >> 3;
    const auto* src = reinterpret_cast<const uint4*>(
        src_taps + (static_cast<int64_t>(tp) * src_T + node) * H);
    auto* dst = reinterpret_cast<uint4*>(
        dst_taps + (static_cast<int64_t>(tp) * dst_T + t) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_gather_tree_taps(
    const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps,
    const DmtpWinNodes8& win, int32_t n_copy, int32_t src_T, int32_t dst_T,
    int32_t n_taps, int32_t H, cudaStream_t stream
) {
    if (n_copy <= 0 || n_taps <= 0) return;
    dmtp_gather_tree_taps_kernel<<<dim3(static_cast<unsigned>(n_copy), static_cast<unsigned>(n_taps)), 256, 0, stream>>>(
        src_taps, dst_taps, win, n_copy, src_T, dst_T, n_taps, H);
}

// Wave G4: Gather non-contiguous tree winning-path target `dX[T_tree, 4*H]` -> `dst_x_all[8, 4*H]` for MTP-T1:
//   dst_x_all[0]     <- src_dX[win.nodes[n_commit - 1]]  (new anchor state for next round's draft_step)
//   dst_x_all[1 + i] <- src_dX[win.nodes[i]]             (for i = 0 .. n_commit - 2, pending intermediate MTP rows)
__global__ __launch_bounds__(256, 4)
void dmtp_gather_tree_x_for_mtp_kernel(
    const __nv_bfloat16* __restrict__ src_dX,    // [T_tree, 4*H]
    __nv_bfloat16*       __restrict__ dst_x_all, // [8, 4*H]
    DmtpWinNodes8 win,
    int32_t n_commit, int32_t H4
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_commit) return;
    const int src_node = (row == 0) ? win.nodes[n_commit - 1] : win.nodes[row - 1];
    const int tid = static_cast<int>(threadIdx.x);
    const int chunks = H4 >> 3;
    const auto* src = reinterpret_cast<const uint4*>(src_dX    + static_cast<int64_t>(src_node) * H4);
    auto*       dst = reinterpret_cast<uint4*>(      dst_x_all + static_cast<int64_t>(row) * H4);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

inline void launch_dmtp_gather_tree_x_for_mtp(
    const __nv_bfloat16* src_dX, __nv_bfloat16* dst_x_all,
    const DmtpWinNodes8& win, int32_t n_commit, int32_t H4, cudaStream_t stream
) {
    if (n_commit <= 0) return;
    dmtp_gather_tree_x_for_mtp_kernel<<<static_cast<unsigned>(n_commit), 256, 0, stream>>>(
        src_dX, dst_x_all, win, n_commit, H4);
}

__global__ __launch_bounds__(256, 4)
void dmtp_embed_gather_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [V, H]
    const int32_t*       __restrict__ tok_ids,     // [T]
    __nv_bfloat16*       __restrict__ out,         // [T, H]
    int32_t T, int32_t H
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t tok = tok_ids[t];
    const int chunks = H >> 3;
    const auto* src = reinterpret_cast<const uint4*>(embed_table + static_cast<int64_t>(tok) * H);
    auto* dst       = reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * H);
    for (int c = tid; c < chunks; c += 256) dst[c] = src[c];
}

__global__ __launch_bounds__(256, 4)
void dmtp_swiglu_split_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [T, 2*I]
    __nv_bfloat16*       __restrict__ out,     // [T, I]
    int32_t T, int32_t I
) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= T * I) return;
    const int t = idx / I;
    const int i = idx - t * I;
    const int64_t base = static_cast<int64_t>(t) * (2 * I);
    const float g = __bfloat162float(gate_up[base + i]);
    const float u = __bfloat162float(gate_up[base + I + i]);
    out[idx] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

// Wave G2a/G2b: KV-only MTP QSA K8V8 scatter (skips discarded 9.44 MB qsa_q_gate + 16 Q-heads!)
// Bit-for-bit identical KV norm/RoPE/K8V8 quant to `qsa_fused_norm_rope_scatter_k8v8_kernel`,
// with optional device-side `valid_count_dev` masking for CUDA-Graphed batched MTP-KV ingest!
template <int D = 256, int N_ROT = 64>
__global__ __launch_bounds__(256, 4)
void dmtp_mtp_kv_only_scatter_k8v8_kernel(
    const __nv_bfloat16* __restrict__ KV_in,   // [T, 2*Hkv*D]
    const float*         __restrict__ k_gamma, // [D]
    uint8_t*             __restrict__ KV_pages_k8v8,
    float*               __restrict__ KV_pages_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    int T, int Hkv,
    float rope_theta,
    float eps,
    const int32_t*       __restrict__ valid_count_dev = nullptr
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    if (t >= T || h_idx >= Hkv) return;
    if (valid_count_dev != nullptr && t >= *valid_count_dev) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int pos = pos_ids[t];
    const int C_kv = Hkv * D;

    const __nv_bfloat16* src = KV_in + static_cast<size_t>(t) * (2 * C_kv) + h_idx * D;

    __shared__ float sh_vec[D];
    __shared__ float sh_red[8];

    float val = __bfloat162float(src[tid]);
    float ss = val * val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) sh_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();

    sh_vec[tid] = val * sh_red[0] * k_gamma[tid];
    __syncthreads();

    float out_v = sh_vec[tid];
    if (tid < N_ROT) {
        const int half_r = N_ROT >> 1;
        const int pair_i = (tid < half_r) ? tid : (tid - half_r);
        float freq = powf(rope_theta, -static_cast<float>(2 * pair_i) / static_cast<float>(N_ROT));
        float angle = static_cast<float>(pos) * freq;
        float c, s;
        __sincosf(angle, &s, &c);
        float x0 = sh_vec[pair_i];
        float x1 = sh_vec[pair_i + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    const __nv_bfloat16 k_bf = __float2bfloat16(out_v);
    const __nv_bfloat16 v_bf = KV_in[static_cast<size_t>(t) * (2 * C_kv) + C_kv + h_idx * D + tid];

    const float kf = __bfloat162float(k_bf);
    const float vf = __bfloat162float(v_bf);
    float kamax = fabsf(kf);
    float vamax = fabsf(vf);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        kamax = fmaxf(kamax, __shfl_down_sync(0xffffffffu, kamax, o));
        vamax = fmaxf(vamax, __shfl_down_sync(0xffffffffu, vamax, o));
    }
    __shared__ float sh_vred[8];
    if ((tid & 31) == 0) {
        sh_red[tid >> 5]  = kamax;
        sh_vred[tid >> 5] = vamax;
    }
    __syncthreads();
    const int k8_page_id  = page_table[pos >> 9];
    const int blk_in_page = (pos & 511) >> 2;
    const int tok_in_blk  = pos & 3;
    const size_t blk_idx  = (static_cast<size_t>(k8_page_id) * Hkv + h_idx) * 128 + blk_in_page;
    if (tid < 32) {
        float km = (tid < 8) ? sh_red[tid]  : 0.0f;
        float vm = (tid < 8) ? sh_vred[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
            vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
        }
        if (tid == 0) {
            float ksc = fmaxf(km * (1.0f / 127.0f), 1e-12f);
            float vsc = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
            sh_red[0]  = 1.0f / ksc;
            sh_vred[0] = 1.0f / vsc;
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
    __syncthreads();
    const int8_t kq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * sh_red[0]))));
    const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * sh_vred[0]))));
    uint8_t* blk_ptr = KV_pages_k8v8 + blk_idx * 2048;
    blk_ptr[tok_in_blk * D + tid]         = static_cast<uint8_t>(kq);
    blk_ptr[1024 + tid * 4 + tok_in_blk]  = static_cast<uint8_t>(vq);
}

// Wave G2a/G2b: K-only MTP Indexer raw ring store (with optional row_stride/col_off & device valid_count_dev)
template <int D_IDX = 128>
__global__ __launch_bounds__(128, 4)
void dmtp_mtp_idx_k_store_kernel(
    const __nv_bfloat16* __restrict__ K_raw,
    const int32_t*       __restrict__ pos_ids,
    float*               __restrict__ K_ring_raw,
    int T, int row_stride, int col_off, int raw_ring_mask,
    const int32_t*       __restrict__ valid_count_dev = nullptr
) {
    const int t = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= T || d >= D_IDX) return;
    if (valid_count_dev != nullptr && t >= *valid_count_dev) return;
    const int pos = pos_ids[t];
    const float kv = __bfloat162float(K_raw[static_cast<size_t>(t) * row_stride + col_off + d]);
    K_ring_raw[static_cast<size_t>(pos & raw_ring_mask) * D_IDX + d] = kv;
}

// Wave G2b: Device-masked Indexer 4-token block packer for batched step `[pos_end - valid_mtp .. pos_end]`
// Bit-for-bit identical to `qsa_indexer_pack_blocks_kernel`!
template <int D_IDX = 128, int N_ROT = 64>
__global__ __launch_bounds__(128, 4)
void dmtp_mtp_idx_pack_blocks_step_kernel(
    const float*   __restrict__ K_ring_raw,
    const float*   __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_end_dev,
    const int32_t* __restrict__ valid_prev_dev,
    int32_t*       __restrict__ K_blk_i8x4,
    float*         __restrict__ K_blk_sc,
    float rope_theta, float eps, int raw_ring_mask
) {
    const int pos_end   = *pos_end_dev;
    const int n_prev    = (valid_prev_dev != nullptr) ? max(0, *valid_prev_dev) : 0;
    const int pos_start = max(0, pos_end - n_prev);
    const int blk_beg   = pos_start >> 2;
    const int blk_end   = pos_end >> 2;
    const int blk       = blk_beg + static_cast<int>(blockIdx.x);
    const int d         = static_cast<int>(threadIdx.x);
    if (blk > blk_end || d >= D_IDX) return;

    const int p0  = blk * 4;
    const int cnt = min(4, pos_end - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
    mean_v /= static_cast<float>(cnt);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];
    float ss = mean_v * mean_v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * k_norm_w[d];
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        const int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();
    const float sc = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) K_blk_sc[blk] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        K_blk_i8x4[static_cast<size_t>(blk) * (D_IDX >> 2) + d] = packed;
    }
}

// ============================================================================
// Weight View Structs & Snapshot Struct
// ============================================================================
struct DmtpLinearView {
    H64Int6WeightView h64{}; // Holds q4/s1/s2 (NVFP4), q8/sc (H64-INT8), or qlo/qhi/sc (H64-INT6)
    const __nv_bfloat16* bf16 = nullptr;
    int N = 0;
    int K = 0;
    bool is_bf16()  const { return bf16 != nullptr; }
    bool is_nvfp4() const { return h64.is_nvfp4(); }
    bool is_int8()  const { return h64.is_int8(); }
};

struct DmtpHcWeights {
    const float* gamma = nullptr; // [4, H] FP32 (1+w)
    HcMatrixView w_down;          // [R, 4*H]
    HcMatrixView w_up;            // [4*H, R]
    const __nv_bfloat16* w_inj = nullptr; // [4, 4*H] BF16 (nullptr for final mixer)
};

struct DmtpConvWeights {
    const __nv_bfloat16* base_kernel = nullptr; // [4, H] BF16
    DmtpLinearView kernel_projection;           // [4*G=512, H]
};

struct DmtpLayerWeights {
    DmtpHcWeights   attn_hc;
    DmtpHcWeights   mlp_hc;
    DmtpConvWeights attention_conv;
    DmtpConvWeights mlp_conv;
    DmtpLinearView  qkvg;      // [9216, 2048]
    DmtpLinearView  kv_slice;  // Zero-copy [1024, 2048] view of qkvg rows 8192..9215!
    const float*    q_norm = nullptr; // [256] (1+w)
    const float*    k_norm = nullptr; // [256] (1+w)
    DmtpLinearView  o_proj;    // [2048, 4096]
    DmtpLinearView  gate_up;   // [1024, 2048]
    DmtpLinearView  down_proj; // [2048, 512]
};

struct MtpWeightsView {
    const float*   pre_fc_norm_embedding = nullptr; // [H] (1+w)
    const float*   pre_fc_norm_hidden    = nullptr; // [4*H] FLAT (1+w)
    DmtpLinearView fc_embedding;                    // [H, H]
    DmtpLinearView fc_hidden;                       // [H, H]
    DmtpHcWeights  attn_hc;
    DmtpHcWeights  mlp_hc;
    DmtpHcWeights  final_hc;
    DmtpLinearView qsa_q_gate;                      // [2 * Hq * D_qsa, H]
    DmtpLinearView qsa_kv;                          // [2 * Hkv * D_qsa, H]
    DmtpLinearView qsa_o_proj;                      // [H, Hq * D_qsa]
    const float*   qsa_q_norm = nullptr;            // [D_qsa] (1+w)
    const float*   qsa_k_norm = nullptr;            // [D_qsa] (1+w)
    const __nv_bfloat16* qsa_idx_qk = nullptr;      // [(H_idx+1)*D_idx, H]
    const float*   qsa_idx_qn = nullptr;            // [D_idx] (1+w)
    const float*   qsa_idx_kn = nullptr;            // [D_idx] (1+w)
    Nvfp4ExpertBankView moe{};
    DmtpLinearView shared_gate_up;                  // [2*Is, H]
    DmtpLinearView shared_down;                     // [H, Is]
    const __nv_bfloat16* shared_expert_gate = nullptr; // [H]
};

struct DmtpConditionerWeights {
    const float*         norm = nullptr; // [H] PLAIN w (NOT 1+w!)
    const __nv_bfloat16* down = nullptr; // [R_cond, H]
    const __nv_bfloat16* proj = nullptr; // [H, R_cond]
};

struct DmtpSelectorWeights {
    const __nv_bfloat16* hidden_projection    = nullptr; // [256, H]
    const __nv_bfloat16* predecessor_codebook = nullptr; // [V, 256]
    const __nv_bfloat16* successor_codebook   = nullptr; // [V, 256]
};

struct DmtpStateSnapshot {
    int32_t kv_len = 0;
    // MTP-T1 QSA K8V8 + Indexer snapshot
    std::vector<uint8_t> mtp_kv_k8v8_host;
    std::vector<float>   mtp_kv_sc_host;
    std::vector<float>   mtp_idx_k_raw_host;
    std::vector<int32_t> mtp_idx_k_i8_host;
    std::vector<float>   mtp_idx_k_sc_host;
    // DMTP 5-Layer KV snapshot (L0..3 SWA-2048 BF16 rings + L4 full cache)
    std::array<std::vector<__nv_bfloat16>, 4> dmtp_swa_k_host;
    std::array<std::vector<__nv_bfloat16>, 4> dmtp_swa_v_host;
    std::vector<uint8_t> dmtp_full_k_host; // E4M3 bytes (or BF16 bytes if !full_fp8)
    std::vector<uint8_t> dmtp_full_v_host;
    std::vector<float>   dmtp_full_sc_host;
    // Session OOV supplement table
    std::vector<int32_t> oov_ids_host;
    // Wave Z5-D: Optional O(1)-size in-place prefix snapshot metadata (skips untouched append-only KV!)
    bool    inplace_prefix_only = false;
    int32_t boundary_page       = -1;
    int32_t boundary_block      = -1;
    // Wave Z6-1b: Event-fenced reusable pinned host slab for zero-bounce async inplace-prefix save/restore!
    // Destructor synchronizes `done_ev` before `cudaFreeHost` so in-flight D2H transfers can NEVER race teardown.
    struct PinnedSlabBox {
        uint8_t*    ptr     = nullptr;
        size_t      cap     = 0;
        cudaEvent_t done_ev = nullptr;
        bool        pending = false;

        PinnedSlabBox() = default;
        ~PinnedSlabBox() {
            if (done_ev != nullptr) {
                if (pending) (void)cudaEventSynchronize(done_ev);
                (void)cudaEventDestroy(done_ev);
                done_ev = nullptr;
            }
            if (ptr != nullptr) {
                (void)cudaFreeHost(ptr);
                ptr = nullptr;
            }
        }
        PinnedSlabBox(const PinnedSlabBox&) = delete;
        PinnedSlabBox& operator=(const PinnedSlabBox&) = delete;

        void wait_host() noexcept {
            if (pending && done_ev != nullptr) {
                (void)cudaEventSynchronize(done_ev);
                pending = false;
            }
        }
        void wait_stream(cudaStream_t st) const {
            if (pending && done_ev != nullptr) {
                OPTC_CK(cudaStreamWaitEvent(st, done_ev, 0));
            }
        }
    };
    std::shared_ptr<PinnedSlabBox> pinned_slab;
    size_t pin_off_k8        = 0, pin_bytes_k8      = 0;
    size_t pin_off_sc        = 0, pin_bytes_sc      = 0;
    size_t pin_off_raw       = 0, pin_bytes_raw     = 0;
    size_t pin_off_i8        = 0, pin_bytes_i8      = 0;
    size_t pin_off_isc       = 0, pin_bytes_isc     = 0;
    std::array<size_t, 4> pin_off_swa_k{};
    std::array<size_t, 4> pin_off_swa_v{};
    size_t pin_bytes_swa_per  = 0;
    size_t pin_off_pending_x  = 0;
    size_t pin_bytes_pending_x = 0;
};

// ============================================================================
// PR #39 Batched Speculation (`c = 2..8`): Uniform 8-Slot Lazy DMTP KV Slab & Kernels
// ============================================================================
static constexpr int kDmtpBatchMaxSlots    = 8;
static constexpr int kDmtpBatchMaxDraftT   = 32;
static constexpr int kDmtpBatchWindow      = 2048;
static constexpr int kDmtpBatchRingCap     = 2112; // W_batch = 2048 + 64 guard
static constexpr int kDmtpBatchMtpWindow   = 512;
static constexpr int kDmtpBatchMtpRingCap  = 528;  // W_mtp = 512 + 16 guard
static constexpr int kDmtpBatchSwaSplits   = 16;   // 4x smaller than solo S=64 -> 8.13 MiB at T=32!
static constexpr int kDmtpBatchHeadChunk   = 8;    // Caps d_head_logits <= 7.58 MiB without draft_head!

struct DmtpBatchKvSlabDesc {
    void* const* d_slot_ptrs   = nullptr; // [max_slots] -> slot base ptr (LazySlotStateSlab, slot0_aliased=false)
    size_t       off_dmtp_kv   = 0;       // [n_dmtp_layers, 2 (K,V), rcap_dmtp, 512] BF16
    size_t       off_mtp_kv    = 0;       // [2 (K,V), rcap_mtp, mtp_kv_dim] BF16
    int32_t      rcap_dmtp     = kDmtpBatchRingCap;
    int32_t      w_dmtp        = kDmtpBatchWindow;
    int32_t      rcap_mtp      = kDmtpBatchMtpRingCap;
    int32_t      w_mtp         = kDmtpBatchMtpWindow;
    int32_t      n_dmtp_layers = kDmtpLayers;
    int32_t      mtp_kv_dim    = kDmtpKvDim; // mtp_qsa_kv_heads * mtp_qsa_head_dim
    int32_t      max_slots     = kDmtpBatchMaxSlots;

    __device__ __forceinline__ __nv_bfloat16* dmtp_k_ptr(int32_t slot, int32_t layer) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot]) + off_dmtp_kv;
        const size_t plane = static_cast<size_t>(rcap_dmtp) * kDmtpKvDim;
        return reinterpret_cast<__nv_bfloat16*>(base) + static_cast<size_t>(layer * 2) * plane;
    }
    __device__ __forceinline__ __nv_bfloat16* dmtp_v_ptr(int32_t slot, int32_t layer) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot]) + off_dmtp_kv;
        const size_t plane = static_cast<size_t>(rcap_dmtp) * kDmtpKvDim;
        return reinterpret_cast<__nv_bfloat16*>(base) + static_cast<size_t>(layer * 2 + 1) * plane;
    }
    __device__ __forceinline__ __nv_bfloat16* mtp_k_ptr(int32_t slot) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot]) + off_mtp_kv;
        return reinterpret_cast<__nv_bfloat16*>(base);
    }
    __device__ __forceinline__ __nv_bfloat16* mtp_v_ptr(int32_t slot) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot]) + off_mtp_kv;
        const size_t plane = static_cast<size_t>(rcap_mtp) * static_cast<size_t>(mtp_kv_dim);
        return reinterpret_cast<__nv_bfloat16*>(base) + plane;
    }
};

inline void compute_batch_kv_slab_layout(
    int32_t n_dmtp_layers, int32_t mtp_kv_dim,
    size_t& out_off_mtp_kv, size_t& out_total_bytes
) noexcept {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t dmtp_bytes = static_cast<size_t>(n_dmtp_layers) * 2ULL *
                              static_cast<size_t>(kDmtpBatchRingCap) * kDmtpKvDim * sizeof(__nv_bfloat16);
    const size_t mtp_bytes  = 2ULL * static_cast<size_t>(kDmtpBatchMtpRingCap) *
                              static_cast<size_t>(mtp_kv_dim) * sizeof(__nv_bfloat16);
    out_off_mtp_kv  = align256(dmtp_bytes);
    out_total_bytes = align256(out_off_mtp_kv + mtp_bytes);
}

struct DmtpBatchIngestSeq {
    int32_t kv_slot         = -1; // [0..7] in dmtp_kv_slab_
    int32_t row_start       = 0;  // start row in target dTapBuf[5, T_verify, H] and dX[T_verify, 4*H]
    int32_t n_commit        = 0;  // exact accepted count a_i >= 1
    int32_t start_pos       = 0;  // abs_pos of row_start
    int32_t emitted_toks[8] = {}; // emitted_toks[0..n_commit-2] paired with dX[row_start + j] for intermediate MTP KV
};

struct DmtpBatchDraftSeq {
    int32_t kv_slot       = -1; // [0..7] in dmtp_kv_slab_
    int32_t anchor_tok    = 0;  // anchor token for MTP-T1 & DMTP slot 0
    int32_t frontier      = 0;  // abs_pos of next verify anchor (= op.start_pos; MTP runs at frontier - 1)
    int32_t dmtp_pos_base = 0;  // earliest valid abs_pos in dmtp_kv_slab_ for this slot
    int32_t mtp_pos_base  = 0;  // earliest valid abs_pos in mtp_kv_slab_ for this slot
    int32_t k_draft       = 0;  // desired draft count in [1..7]
};

struct alignas(64) DmtpBatchIngestMetaDevice {
    int32_t tap_src_row[kDmtpBatchMaxDraftT];
    int32_t tap_kv_slot[kDmtpBatchMaxDraftT];
    int32_t tap_pos[kDmtpBatchMaxDraftT];
    int32_t mtp_src_row[kDmtpBatchMaxDraftT];
    int32_t mtp_kv_slot[kDmtpBatchMaxDraftT];
    int32_t mtp_tok[kDmtpBatchMaxDraftT];
    int32_t mtp_pos[kDmtpBatchMaxDraftT];
    int32_t anchor_src_row[kDmtpBatchMaxSlots];
    int32_t anchor_kv_slot[kDmtpBatchMaxSlots];
    int32_t n_taps;
    int32_t n_mtp;
    int32_t n_anchors;
    int32_t pad0;
};

struct alignas(64) DmtpBatchDraftMetaDevice {
    int32_t seq_kv_slot[kDmtpBatchMaxSlots];
    int32_t seq_anchor_tok[kDmtpBatchMaxSlots];
    int32_t seq_frontier[kDmtpBatchMaxSlots];
    int32_t seq_dmtp_pos_base[kDmtpBatchMaxSlots];
    int32_t seq_mtp_pos_base[kDmtpBatchMaxSlots];
    int32_t seq_mtp_pos[kDmtpBatchMaxSlots];
    int32_t seq_k_draft[kDmtpBatchMaxSlots];
    int32_t seq_row_start[kDmtpBatchMaxSlots + 1];
    int32_t scored_seq_off[kDmtpBatchMaxSlots + 1];
    int32_t row_to_seq[kDmtpBatchMaxDraftT];
    int32_t row_local_idx[kDmtpBatchMaxDraftT];
    int32_t scored_row_src[kDmtpBatchMaxDraftT];
    int32_t n_seqs;
    int32_t n_dmtp_rows;
    int32_t n_scored_rows;
    int32_t pad0;
};

// 1) Compact accepted taps `[5, T_verify, H]` -> `d_dmtp_feat[n_taps, 5*H]` (0 B SMEM, 0 B spills)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_gather_taps_kernel(
    const __nv_bfloat16* __restrict__ d_taps_5xTxH, // [n_taps_l, T_verify, H]
    const int32_t*       __restrict__ tap_src_row,  // [n_rows]
    __nv_bfloat16*       __restrict__ d_feat_out,   // [n_rows, n_taps_l * H]
    int32_t n_rows, int32_t T_verify, int32_t n_taps_l, int32_t H
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tp  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= n_rows || tp >= n_taps_l) return;

    const int src_r  = __ldg(tap_src_row + r);
    const int chunks = H >> 3;
    const __nv_bfloat16* src = d_taps_5xTxH + (static_cast<size_t>(tp) * T_verify + src_r) * H;
    __nv_bfloat16*       dst = d_feat_out   + (static_cast<size_t>(r) * n_taps_l + tp) * H;
    for (int c = tid; c < chunks; c += 256) {
        reinterpret_cast<uint4*>(dst)[c] = __ldg(reinterpret_cast<const uint4*>(src) + c);
    }
}

// 2) Gather `dX[src_row[r], 4*H]` -> `dst[dst_row_or_r, 4*H]` (used for intermediate MTP rows & per-slot anchor_x)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_gather_x4h_kernel(
    const __nv_bfloat16* __restrict__ src_x,       // [T_src, 4*H]
    const int32_t*       __restrict__ src_row_idx, // [n_items]
    const int32_t*       __restrict__ dst_row_idx, // nullable -> identity r
    __nv_bfloat16*       __restrict__ dst_x,       // [*, 4*H]
    int32_t n_items, int32_t H4
) {
    const int i   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (i >= n_items) return;

    const int sr = __ldg(src_row_idx + i);
    const int dr = (dst_row_idx != nullptr) ? __ldg(dst_row_idx + i) : i;
    if (sr < 0 || dr < 0) return;

    const int chunks = H4 >> 3;
    const uint4* sp = reinterpret_cast<const uint4*>(src_x + static_cast<size_t>(sr) * H4);
    uint4*       dp = reinterpret_cast<uint4*>(dst_x + static_cast<size_t>(dr) * H4);
    for (int c = tid; c < chunks; c += 256) {
        dp[c] = __ldg(sp + c);
    }
}

// 3) Batched 5L DMTP Context KV Write into uniform 8-slot BF16 ring `dmtp_kv_slab_` (`rcap = 2112`)
__global__ __launch_bounds__(128, 4)
void dmtp_batch_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_raw,    // [n_rows, 2*512]
    const float*         __restrict__ k_norm,    // [256] (1+w)
    const int32_t*       __restrict__ kv_slot,   // [n_rows] in [0..7]
    const int32_t*       __restrict__ abs_pos,   // [n_rows]
    DmtpBatchKvSlabDesc               slab,
    int32_t layer_idx,
    int32_t n_rows
) {
    const int r    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y); // 0,1 K; 2,3 V
    const int tid  = static_cast<int>(threadIdx.x);
    if (r >= n_rows) return;

    const int32_t slot = __ldg(kv_slot + r);
    if (slot < 0 || slot >= slab.max_slots) return;
    const int32_t pos  = __ldg(abs_pos + r);
    const int32_t ring = pos % slab.rcap_dmtp;

    const __nv_bfloat16* row = kv_raw + static_cast<size_t>(r) * (2 * kDmtpKvDim);
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];

    if (head >= kDmtpKvHeads) {
        const int vh = head - kDmtpKvHeads;
        const __nv_bfloat16* src = row + kDmtpKvDim + vh * kDmtpHeadDim;
        __nv_bfloat16* dst = slab.dmtp_v_ptr(slot, layer_idx) + static_cast<size_t>(ring) * kDmtpKvDim + vh * kDmtpHeadDim;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }

    float y0, y1;
    dmtp_norm_rope_256(row + head * kDmtpHeadDim, k_norm, pos, red, xs, y0, y1);
    __nv_bfloat16* dst = slab.dmtp_k_ptr(slot, layer_idx) + static_cast<size_t>(ring) * kDmtpKvDim + head * kDmtpHeadDim;
    dst[tid]       = __float2bfloat16_rn(y0);
    dst[tid + 128] = __float2bfloat16_rn(y1);
}

// 4) Batched MTP-T1 QK-RMSNorm + IMRoPE(64) + BF16 Ring Scatter into `dmtp_kv_slab_` (`off_mtp_kv`, `rcap = 528`)
template <bool KV_ONLY>
__global__ __launch_bounds__(128, 4)
void dmtp_batch_mtp_kv_scatter_kernel(
    const __nv_bfloat16* __restrict__ qg_in,   // nullable when KV_ONLY: [n_rows, 2*Hq*256]
    const __nv_bfloat16* __restrict__ kv_in,   // [n_rows, 2*Hkv*256]
    const float*         __restrict__ q_norm,  // [256]
    const float*         __restrict__ k_norm,  // [256]
    const int32_t*       __restrict__ kv_slot, // [n_rows]
    const int32_t*       __restrict__ abs_pos, // [n_rows]
    DmtpBatchKvSlabDesc               slab,
    __nv_bfloat16*       __restrict__ q_out,   // nullable when KV_ONLY: [n_rows, Hq, 256]
    int32_t n_rows, int32_t Hq, int32_t Hkv,
    float rope_theta, float eps
) {
    constexpr int D     = 256;
    constexpr int N_ROT = 64;
    const int r    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    if (r >= n_rows) return;

    const int32_t slot = __ldg(kv_slot + r);
    if (slot < 0 || slot >= slab.max_slots) return;
    const int32_t pos  = __ldg(abs_pos + r);
    const int32_t ring = pos % slab.rcap_mtp;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;

    const int q_heads = KV_ONLY ? 0 : Hq;
    if (head >= q_heads + Hkv) {
        const int vh = head - q_heads - Hkv;
        const __nv_bfloat16* src = kv_in + static_cast<size_t>(r) * (2 * C_kv) + C_kv + vh * D;
        __nv_bfloat16* dst = slab.mtp_v_ptr(slot) + static_cast<size_t>(ring) * C_kv + vh * D;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }

    const bool is_q = (!KV_ONLY) && (head < Hq);
    const int h_idx = is_q ? head : (head - q_heads);
    const __nv_bfloat16* src = is_q
        ? (qg_in + static_cast<size_t>(r) * (2 * C_q) + h_idx * D)
        : (kv_in + static_cast<size_t>(r) * (2 * C_kv) + h_idx * D);
    const float* norm_w = is_q ? q_norm : k_norm;

    __shared__ float red[4];
    __shared__ float xs[D];

    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 128]);
    const float ss = dmtp_warp_sum(x0 * x0 + x1 * x1);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / static_cast<float>(D)) + eps);
    xs[tid]       = x0 * rstd * __ldg(norm_w + tid);
    xs[tid + 128] = x1 * rstd * __ldg(norm_w + tid + 128);
    __syncthreads();

    float y0 = xs[tid];
    if (tid < N_ROT) {
        constexpr int half = N_ROT >> 1;
        const int pi = (tid < half) ? tid : (tid - half);
        const float ang = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        y0 = (tid < half) ? (xs[pi] * c - xs[pi + half] * s) : (xs[pi + half] * c + xs[pi] * s);
    }
    const float y1 = xs[tid + 128];

    __nv_bfloat16* dst = is_q
        ? (q_out + (static_cast<size_t>(r) * Hq + h_idx) * D)
        : (slab.mtp_k_ptr(slot) + static_cast<size_t>(ring) * C_kv + h_idx * D);
    dst[tid]       = __float2bfloat16_rn(y0);
    dst[tid + 128] = __float2bfloat16_rn(y1);
}

// 5) Batched MTP-T1 GQA Attention over per-slot BF16 ring `dmtp_kv_slab_` (`<= 512` keys, 0 B SMEM, 0 B spills!)
__global__ __launch_bounds__(32, 8)
void dmtp_batch_mtp_attn_kernel(
    const __nv_bfloat16* __restrict__ q_in,         // [n_seqs, Hq, 256]
    const __nv_bfloat16* __restrict__ qg_in,        // [n_seqs, 2*Hq*256] (gate at +Hq*256)
    const int32_t*       __restrict__ seq_kv_slot,  // [n_seqs]
    const int32_t*       __restrict__ seq_mtp_pos,  // [n_seqs] (inclusive end pos)
    const int32_t*       __restrict__ seq_pos_base, // [n_seqs] (inclusive min valid pos)
    DmtpBatchKvSlabDesc               slab,
    __nv_bfloat16*       __restrict__ attn_out,     // [n_seqs, Hq, 256]
    int32_t n_seqs, int32_t Hq, int32_t Hkv
) {
    constexpr int D = 256;
    constexpr float kScale = 0.0625f; // 1 / sqrt(256)

    const int hq   = static_cast<int>(blockIdx.x);
    const int seq  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (8 dims/lane)
    if (hq >= Hq || seq >= n_seqs) return;

    const int32_t slot = __ldg(seq_kv_slot + seq);
    if (slot < 0 || slot >= slab.max_slots) return;

    const int32_t pos      = __ldg(seq_mtp_pos + seq);
    const int32_t pos_base = __ldg(seq_pos_base + seq);
    const int32_t lo       = max(pos_base, pos - slab.w_mtp + 1);
    const int32_t kvh      = hq / (Hq / Hkv);
    const int32_t C_kv     = Hkv * D;
    const int32_t d0       = lane * 8;

    float qr[8];
    dmtp_load8_bf16(q_in + (static_cast<size_t>(seq) * Hq + hq) * D + d0, qr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] *= kScale;

    const __nv_bfloat16* k_base = slab.mtp_k_ptr(slot);
    const __nv_bfloat16* v_base = slab.mtp_v_ptr(slot);

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = dmtp_neg_inf();
    float l = 0.0f;

    for (int32_t p = lo; p <= pos; ++p) {
        const int32_t ring = p % slab.rcap_mtp;
        const size_t kv_off = static_cast<size_t>(ring) * C_kv + static_cast<size_t>(kvh) * D + d0;
        float kf[8];
        dmtp_load8_bf16(k_base + kv_off, kf);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(qr[i], kf[i], acc);
        const float dot = dmtp_warp_sum(acc);

        const float m_new = fmaxf(m, dot);
        const float alpha = (m == dmtp_neg_inf()) ? 0.0f : __expf(m - m_new);
        const float w     = __expf(dot - m_new);
        l = fmaf(l, alpha, w);
        m = m_new;

        float vf[8];
        dmtp_load8_bf16(v_base + kv_off, vf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = fmaf(o[i], alpha, w * vf[i]);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const size_t C_q  = static_cast<size_t>(Hq) * D;
    float gf[8];
    dmtp_load8_bf16(qg_in + static_cast<size_t>(seq) * (2 * C_q) + C_q + static_cast<size_t>(hq) * D + d0, gf);

    uint4 out_u4;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float g0 = 1.0f / (1.0f + __expf(-gf[p * 2 + 0]));
        const float g1 = 1.0f / (1.0f + __expf(-gf[p * 2 + 1]));
        ob[p] = __floats2bfloat162_rn((o[p * 2 + 0] * inv_l) * g0, (o[p * 2 + 1] * inv_l) * g1);
    }
    *reinterpret_cast<uint4*>(attn_out + (static_cast<size_t>(seq) * Hq + hq) * D + d0) = out_u4;
}

// 6) Batched MTP-T1 MoE + Gated Shared Expert + HC Writeback Epilogue (0 B SMEM, 0 B spills!)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_mtp_moe_epilogue_kernel(
    const __nv_bfloat16* __restrict__ mix_in,      // [n_seqs, H]
    const __nv_bfloat16* __restrict__ moe_y,       // [n_seqs, H]
    const __nv_bfloat16* __restrict__ sh_y,        // [n_seqs, H]
    const __nv_bfloat16* __restrict__ sh_gate_w,   // nullable [H]
    const float*         __restrict__ inj_presig,  // [n_seqs, 4]
    __nv_bfloat16*       __restrict__ X_4h,        // [n_seqs, 4, H] updated in-place
    int32_t n_seqs, int32_t H
) {
    const int seq = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (seq >= n_seqs) return;

    __shared__ float s_red[8];
    __shared__ float s_gate;
    if (sh_gate_w != nullptr) {
        float acc = 0.0f;
        const __nv_bfloat16* mr = mix_in + static_cast<size_t>(seq) * H;
        for (int c = tid; c < H; c += 256) {
            acc = fmaf(__bfloat162float(__ldg(mr + c)), __bfloat162float(__ldg(sh_gate_w + c)), acc);
        }
        acc = dmtp_warp_sum(acc);
        if ((tid & 31) == 0) s_red[tid >> 5] = acc;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_gate = 1.0f / (1.0f + __expf(-tot));
        }
        __syncthreads();
    } else if (tid == 0) {
        s_gate = 1.0f;
    }
    if (sh_gate_w == nullptr) __syncthreads();

    const float sh_g = s_gate;
    const float4 ig  = reinterpret_cast<const float4*>(inj_presig)[seq];
    const float gs0  = 2.0f / (1.0f + __expf(-ig.x));
    const float gs1  = 2.0f / (1.0f + __expf(-ig.y));
    const float gs2  = 2.0f / (1.0f + __expf(-ig.z));
    const float gs3  = 2.0f / (1.0f + __expf(-ig.w));

    const __nv_bfloat16* my = moe_y + static_cast<size_t>(seq) * H;
    const __nv_bfloat16* sy = sh_y  + static_cast<size_t>(seq) * H;
    __nv_bfloat16* xrow = X_4h + static_cast<size_t>(seq) * 4 * H;
    for (int c = tid; c < H; c += 256) {
        const float comb = __bfloat162float(__ldg(my + c)) + sh_g * __bfloat162float(__ldg(sy + c));
        xrow[0 * H + c] = __float2bfloat16_rn(fmaf(comb, gs0, __bfloat162float(xrow[0 * H + c])));
        xrow[1 * H + c] = __float2bfloat16_rn(fmaf(comb, gs1, __bfloat162float(xrow[1 * H + c])));
        xrow[2 * H + c] = __float2bfloat16_rn(fmaf(comb, gs2, __bfloat162float(xrow[2 * H + c])));
        xrow[3 * H + c] = __float2bfloat16_rn(fmaf(comb, gs3, __bfloat162float(xrow[3 * H + c])));
    }
}

// 7) Batched T1 Greedy Argmax from Top-16 (`n_seqs <= 8`, 0 B SMEM, 0 B spills)
__global__ __launch_bounds__(32, 1)
void dmtp_batch_t1_greedy_kernel(
    const int32_t* __restrict__ topk_ids, // [n_seqs, 16] (sorted descending)
    int32_t*       __restrict__ t1_out,   // [n_seqs]
    int32_t*       __restrict__ drafts_out_8x8, // [8, 8] (sets slot [seq, 0] = t1!)
    int32_t n_seqs, int32_t vocab_size
) {
    const int seq = static_cast<int>(threadIdx.x);
    if (seq >= n_seqs) return;
    int32_t tok = topk_ids[seq * kDmtpSelectorTopK];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    t1_out[seq] = tok;
    drafts_out_8x8[seq * 8 + 0] = tok;
}

// 8) Batched MTP Prefix Conditioner (`n_seqs <= 8`)
inline void launch_mtp_prefix_conditioner_batched(
    const __nv_bfloat16* h_mtp,      // [n_seqs, H]
    const float*         norm_w,     // [H] PLAIN w
    const __nv_bfloat16* w_down,     // [R_cond, H]
    const __nv_bfloat16* w_proj,     // [H, R_cond]
    __nv_bfloat16*       tmp_norm,   // [n_seqs, H]
    __nv_bfloat16*       tmp_r,      // [n_seqs, R_cond]
    __nv_bfloat16*       delta_out,  // [n_seqs, H]
    int32_t n_seqs, int32_t H, int32_t R_cond, float eps, cudaStream_t stream
) {
    if (n_seqs <= 0) return;
    launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(h_mtp, norm_w, tmp_norm, n_seqs, H, eps, stream);
    launch_dmtp_bf16_gemv<false>(tmp_norm, w_down, tmp_r, n_seqs, R_cond, H, stream);
    launch_dmtp_bf16_gemv<false>(tmp_r, w_proj, delta_out, n_seqs, H, R_cond, stream);
}

// 9) Batched Ragged DMTP Block Embedding (`T_draft <= 32`, 0 B SMEM, 0 B spills)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_embed_block_kernel(
    const __nv_bfloat16* __restrict__ embed_table,   // [V, H]
    const int32_t*       __restrict__ row_to_seq,    // [T_draft]
    const int32_t*       __restrict__ row_local_idx, // [T_draft]
    const int32_t*       __restrict__ seq_anchor,    // [n_seqs]
    const int32_t*       __restrict__ t1_dev,        // [n_seqs]
    const __nv_bfloat16* __restrict__ delta_all,     // [n_seqs, H]
    __nv_bfloat16*       __restrict__ S,             // [T_draft, 4, H]
    int32_t T_draft, int32_t H, int32_t vocab_size, int32_t mask_base
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= T_draft) return;

    const int seq = __ldg(row_to_seq + r);
    const int s   = __ldg(row_local_idx + r);
    int32_t tok = (s == 0) ? __ldg(seq_anchor + seq)
                : ((s == 1) ? __ldg(t1_dev + seq) : (mask_base + s - 1));
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const __nv_bfloat16* delta = delta_all + static_cast<size_t>(seq) * H;
    const int chunks = H >> 3;
    for (int c = tid; c < chunks; c += 256) {
        const int off = c << 3;
        float ev[8];
        dmtp_load8_bf16(embed_table + static_cast<int64_t>(tok) * H + off, ev);
        if (s == 1 && delta != nullptr) {
            float dv[8];
            dmtp_load8_bf16(delta + off, dv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ev[i] = dmtp_bf16_round(ev[i] + dv[i]);
        }
        uint4 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(ev[i]);
        __nv_bfloat16* row = S + static_cast<int64_t>(r) * 4 * H + off;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            *reinterpret_cast<uint4*>(row + static_cast<int64_t>(st) * H) = ov;
        }
    }
}

// 10) Batched Ragged DFlash2 Dynamic Grouped 2-Tap Conv Prepare & Finish+Combine (ZERO cross-slot bleed!)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_conv_prepare_kernel(
    const __nv_bfloat16* __restrict__ x,             // [T_draft, H]
    const __nv_bfloat16* __restrict__ proj_out,      // [T_draft, 4*G]
    const __nv_bfloat16* __restrict__ base_kernel,   // [4, H]
    const int32_t*       __restrict__ row_local_idx, // [T_draft]
    __nv_bfloat16*       __restrict__ y_out,         // [T_draft, H]
    int32_t T_draft, int32_t H
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T_draft) return;

    const int s      = __ldg(row_local_idx + t);
    const int G      = H >> 4;
    const int chunks = H >> 3;
    const __nv_bfloat16* proj_row = proj_out + static_cast<int64_t>(t) * (4 * G);

    for (int c = tid; c < chunks; c += 256) {
        const int g   = c >> 1;
        const int off = c << 3;
        const float d0 = __bfloat162float(proj_row[0 * G + g]);
        const float d1 = __bfloat162float(proj_row[1 * G + g]);

        float b0[8], b1[8], x0[8], x1[8];
        dmtp_load8_bf16(base_kernel + 0 * H + off, b0);
        dmtp_load8_bf16(base_kernel + 1 * H + off, b1);
        dmtp_load8_bf16(x + static_cast<int64_t>(t) * H + off, x0);
        if (s >= 1) dmtp_load8_bf16(x + static_cast<int64_t>(t - 1) * H + off, x1);

        uint4 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = (b0[i] + d0) * x0[i];
            if (s >= 1) acc = fmaf(b1[i] + d1, x1[i], acc);
            ob[i] = __float2bfloat16_rn(acc);
        }
        *reinterpret_cast<uint4*>(y_out + static_cast<int64_t>(t) * H + off) = ov;
    }
}

__global__ __launch_bounds__(256, 4)
void dmtp_batch_conv_finish_combine_kernel(
    const __nv_bfloat16* __restrict__ sub_out,       // [T_draft, H]
    const __nv_bfloat16* __restrict__ proj_out,      // [T_draft, 4*G]
    const __nv_bfloat16* __restrict__ base_kernel,   // [4, H]
    const float*         __restrict__ inj,           // [T_draft, 4] pre-sigmoid
    const int32_t*       __restrict__ row_local_idx, // [T_draft]
    float clip,
    __nv_bfloat16*       __restrict__ S,             // [T_draft, 4, H]
    int32_t T_draft, int32_t H
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T_draft) return;

    const int s      = __ldg(row_local_idx + t);
    const int G      = H >> 4;
    const int chunks = H >> 3;
    const __nv_bfloat16* proj_row = proj_out + static_cast<int64_t>(t) * (4 * G);

    const float4 gates = reinterpret_cast<const float4*>(inj)[t];
    const float gs0 = 2.0f / (1.0f + __expf(-gates.x));
    const float gs1 = 2.0f / (1.0f + __expf(-gates.y));
    const float gs2 = 2.0f / (1.0f + __expf(-gates.z));
    const float gs3 = 2.0f / (1.0f + __expf(-gates.w));

    for (int c = tid; c < chunks; c += 256) {
        const int g   = c >> 1;
        const int off = c << 3;
        const float d0 = __bfloat162float(proj_row[2 * G + g]);
        const float d1 = __bfloat162float(proj_row[3 * G + g]);

        float b0[8], b1[8], x0[8], x1[8];
        dmtp_load8_bf16(base_kernel + 2 * H + off, b0);
        dmtp_load8_bf16(base_kernel + 3 * H + off, b1);
        dmtp_load8_bf16(sub_out + static_cast<int64_t>(t) * H + off, x0);
        if (s >= 1) dmtp_load8_bf16(sub_out + static_cast<int64_t>(t - 1) * H + off, x1);

        float a[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = (b0[i] + d0) * x0[i];
            if (s >= 1) acc = fmaf(b1[i] + d1, x1[i], acc);
            a[i] = dmtp_bf16_round(acc);
            if (clip > 0.0f) a[i] = fminf(fmaxf(a[i], -clip), clip);
        }

        __nv_bfloat16* row = S + static_cast<int64_t>(t) * 4 * H + off;
        const float gsv[4] = {gs0, gs1, gs2, gs3};
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float sv[8];
            dmtp_load8_bf16(row + static_cast<int64_t>(st) * H, sv);
            uint4 ov;
            auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(fmaf(a[i], gsv[st], sv[i]));
            *reinterpret_cast<uint4*>(row + static_cast<int64_t>(st) * H) = ov;
        }
    }
}

// 11) Batched Ragged DMTP Q/K Norm + RoPE (`D=256`, `rotary_dim=64`, `528 B` SMEM, 0 B spills)
__global__ __launch_bounds__(128, 4)
void dmtp_batch_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkvg,          // [T_draft, 9216]
    const float*         __restrict__ q_norm,        // [256] (1+w)
    const float*         __restrict__ k_norm,        // [256] (1+w)
    const int32_t*       __restrict__ row_to_seq,    // [T_draft]
    const int32_t*       __restrict__ row_local_idx, // [T_draft]
    const int32_t*       __restrict__ seq_frontier,  // [n_seqs]
    __nv_bfloat16*       __restrict__ q_out,         // [T_draft, 16, 256]
    __nv_bfloat16*       __restrict__ k_out,         // [T_draft, 2, 256]
    __nv_bfloat16*       __restrict__ v_out,         // [T_draft, 2, 256]
    int32_t T_draft
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y); // 0..15 Q, 16..17 K, 18..19 V
    const int tid  = static_cast<int>(threadIdx.x);
    if (t >= T_draft) return;

    const __nv_bfloat16* row = qkvg + static_cast<int64_t>(t) * kDmtpQkvgRows;
    const __nv_bfloat16* kv  = row + 2 * kDmtpQDim;

    if (head >= kDmtpQHeads + kDmtpKvHeads) {
        const int vh = head - kDmtpQHeads - kDmtpKvHeads;
        const __nv_bfloat16* src = kv + kDmtpKvDim + vh * kDmtpHeadDim;
        __nv_bfloat16* dst       = v_out + static_cast<int64_t>(t) * kDmtpKvDim + vh * kDmtpHeadDim;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }

    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    const int seq = __ldg(row_to_seq + t);
    const int s   = __ldg(row_local_idx + t);
    const int32_t pos = __ldg(seq_frontier + seq) + s;
    float y0, y1;
    if (head < kDmtpQHeads) {
        dmtp_norm_rope_256(row + head * kDmtpHeadDim, q_norm, pos, red, xs, y0, y1);
        __nv_bfloat16* dst = q_out + static_cast<int64_t>(t) * kDmtpQDim + head * kDmtpHeadDim;
        dst[tid]       = __float2bfloat16_rn(y0);
        dst[tid + 128] = __float2bfloat16_rn(y1);
    } else {
        const int kh = head - kDmtpQHeads;
        dmtp_norm_rope_256(kv + kh * kDmtpHeadDim, k_norm, pos, red, xs, y0, y1);
        __nv_bfloat16* dst = k_out + static_cast<int64_t>(t) * kDmtpKvDim + kh * kDmtpHeadDim;
        dst[tid]       = __float2bfloat16_rn(y0);
        dst[tid + 128] = __float2bfloat16_rn(y1);
    }
}

// 12) Batched Ragged 5L DMTP Attention Split Kernel (`S_SPLITS = 16`, `rcap = 2112`, `16 KiB` SMEM, 0 B spills)
//     Causal context keys in `[max(pos_base, frontier + s - W_batch) .. frontier - 1]` from `dmtp_kv_slab_[kv_slot]`
//     + bidirectional block keys `[r0 .. r0 + B_seq - 1]` from `k_block, v_block`!
__global__ __launch_bounds__(256, 2)
void dmtp_batch_attn_split_kernel(
    const __nv_bfloat16* __restrict__ q,             // [T_draft, 16, 256]
    const __nv_bfloat16* __restrict__ k_block,       // [T_draft, 2, 256]
    const __nv_bfloat16* __restrict__ v_block,       // [T_draft, 2, 256]
    DmtpBatchKvSlabDesc               slab,
    int32_t                           layer_idx,
    const int32_t*       __restrict__ row_to_seq,    // [T_draft]
    const int32_t*       __restrict__ row_local_idx, // [T_draft]
    const int32_t*       __restrict__ seq_kv_slot,   // [n_seqs]
    const int32_t*       __restrict__ seq_row_start, // [n_seqs + 1]
    const int32_t*       __restrict__ seq_frontier,  // [n_seqs]
    const int32_t*       __restrict__ seq_pos_base,  // [n_seqs]
    int32_t T_draft,
    int32_t splits,
    float*               __restrict__ split_ws       // [T_draft, 16, splits, 260]
) {
    constexpr int kGroupHeads = kDmtpQHeads / kDmtpKvHeads; // 8
    constexpr int kTileKeys   = 16;
    constexpr float kScale    = 0.0625f;

    const int split = static_cast<int>(blockIdx.x);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int j     = static_cast<int>(blockIdx.z);
    const int h     = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    if (j >= T_draft) return;

    const int seq      = __ldg(row_to_seq + j);
    const int s_loc    = __ldg(row_local_idx + j);
    const int kv_slot  = __ldg(seq_kv_slot + seq);
    const int r0       = __ldg(seq_row_start + seq);
    const int B_seq    = __ldg(seq_row_start + seq + 1) - r0;
    const int frontier = __ldg(seq_frontier + seq);
    const int pos_base = __ldg(seq_pos_base + seq);

    const int32_t my_lo   = max(pos_base, frontier + s_loc - slab.w_dmtp);
    const int32_t ctx_cnt = max(0, frontier - my_lo);
    const int32_t total_k = ctx_cnt + B_seq;

    const int32_t per     = (total_k + splits - 1) / splits;
    const int32_t k_begin = split * per;
    const int32_t k_end   = min(total_k, k_begin + per);

    float* out = split_ws +
        ((static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * splits + split) * kDmtpSplitStride;

    if (k_begin >= k_end || kv_slot < 0 || kv_slot >= slab.max_slots) {
        if (lane == 0) {
            out[kDmtpHeadDim]     = dmtp_neg_inf();
            out[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* k_cache = slab.dmtp_k_ptr(kv_slot, layer_idx);
    const __nv_bfloat16* v_cache = slab.dmtp_v_ptr(kv_slot, layer_idx);

    float qr[8];
    dmtp_load8_bf16(
        q + (static_cast<int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * kDmtpHeadDim + lane * 8,
        qr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] *= kScale;

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = dmtp_neg_inf();
    float l = 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_k[kTileKeys][kDmtpHeadDim];
    __shared__ alignas(16) __nv_bfloat16 s_v[kTileKeys][kDmtpHeadDim];

    for (int32_t idx0 = k_begin; idx0 < k_end; idx0 += kTileKeys) {
        const int count = min(kTileKeys, k_end - idx0);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = static_cast<int>(threadIdx.x) * 2 + r;
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            if (key < count) {
                const int32_t li = idx0 + key;
                if (li < ctx_cnt) {
                    const int32_t p    = my_lo + li;
                    const int32_t ring = p % slab.rcap_dmtp;
                    const int64_t off  = static_cast<int64_t>(ring) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    *reinterpret_cast<uint4*>(&s_k[key][col]) = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                    *reinterpret_cast<uint4*>(&s_v[key][col]) = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                } else {
                    const int32_t blk_row = r0 + (li - ctx_cnt);
                    const int64_t off     = static_cast<int64_t>(blk_row) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    *reinterpret_cast<uint4*>(&s_k[key][col]) = __ldg(reinterpret_cast<const uint4*>(k_block + off));
                    *reinterpret_cast<uint4*>(&s_v[key][col]) = __ldg(reinterpret_cast<const uint4*>(v_block + off));
                }
            }
        }
        __syncthreads();

        for (int tk = 0; tk < count; ++tk) {
            float kf[8];
            dmtp_load8_bf16(&s_k[tk][lane * 8], kf);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(qr[i], kf[i], acc);
            const float dot = dmtp_warp_sum(acc);

            const float m_new = fmaxf(m, dot);
            const float alpha = (m == dmtp_neg_inf()) ? 0.0f : __expf(m - m_new);
            const float w     = __expf(dot - m_new);
            l = fmaf(l, alpha, w);
            m = m_new;

            float vf[8];
            dmtp_load8_bf16(&s_v[tk][lane * 8], vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = fmaf(o[i], alpha, w * vf[i]);
        }
        __syncthreads();
    }

    reinterpret_cast<float4*>(out + lane * 8)[0] = make_float4(o[0], o[1], o[2], o[3]);
    reinterpret_cast<float4*>(out + lane * 8)[1] = make_float4(o[4], o[5], o[6], o[7]);
    if (lane == 0) {
        out[kDmtpHeadDim]     = m;
        out[kDmtpHeadDim + 1] = l;
    }
}

// 13) Compact scored DMTP output rows `[scored_row_src[r]]` -> `d_scored_rows[r, H]` (0 B SMEM, 0 B spills)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_gather_scored_rows_kernel(
    const __nv_bfloat16* __restrict__ dmtp_out,       // [T_draft, H]
    const int32_t*       __restrict__ scored_row_src, // [n_scored]
    __nv_bfloat16*       __restrict__ scored_out,     // [n_scored, H]
    int32_t n_scored, int32_t H
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= n_scored) return;
    const int sr     = __ldg(scored_row_src + r);
    const int chunks = H >> 3;
    const uint4* sp  = reinterpret_cast<const uint4*>(dmtp_out + static_cast<size_t>(sr) * H);
    uint4*       dp  = reinterpret_cast<uint4*>(scored_out + static_cast<size_t>(r) * H);
    for (int c = tid; c < chunks; c += 256) {
        dp[c] = __ldg(sp + c);
    }
}

// 14) Batched Greedy Bilinear Candidate Selector Walk (1 CTA / seq, 256T = kDmtpSelectorRank, 164 B SMEM, 0 B spills!)
__global__ __launch_bounds__(256, 4)
void dmtp_batch_select_candidates_kernel(
    const float*         __restrict__ topk_vals,      // [n_scored, 16]
    const int32_t*       __restrict__ topk_ids,       // [n_scored, 16]
    const float*         __restrict__ g_proj,         // [n_scored, 256]
    const __nv_bfloat16* __restrict__ pred_cb,        // [V, 256]
    const __nv_bfloat16* __restrict__ succ_cb,        // [V, 256]
    const int32_t*       __restrict__ t1_dev,         // [n_seqs]
    const int32_t*       __restrict__ scored_seq_off, // [n_seqs + 1]
    int32_t*             __restrict__ drafts_out_8x8, // [8, 8] (writes [seq, 1..k_draft-1])
    int32_t n_seqs, int32_t vocab_size
) {
    const int seq = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 == r in [0..kDmtpSelectorRank-1]
    if (seq >= n_seqs) return;

    const int s0 = __ldg(scored_seq_off + seq);
    const int s1 = __ldg(scored_seq_off + seq + 1);
    if (s0 >= s1) return;

    __shared__ float   sh_red[8];
    __shared__ float   sh_vals[kDmtpSelectorTopK];
    __shared__ int32_t sh_ids[kDmtpSelectorTopK];
    __shared__ int32_t sh_prev;

    if (tid == 0) {
        int32_t p = __ldg(t1_dev + seq);
        if (p < 0 || p >= vocab_size) p = 0;
        sh_prev = p;
    }
    __syncthreads();

    for (int idx = s0; idx < s1; ++idx) {
        const int slot_k = 1 + (idx - s0);
        if (tid < kDmtpSelectorTopK) {
            sh_vals[tid] = __ldg(topk_vals + static_cast<size_t>(idx) * kDmtpSelectorTopK + tid);
            int32_t cid  = __ldg(topk_ids  + static_cast<size_t>(idx) * kDmtpSelectorTopK + tid);
            if (cid < 0 || cid >= vocab_size) cid = 0;
            sh_ids[tid]  = cid;
        }
        __syncthreads();

        const int32_t prev = sh_prev;
        const float p_g = __bfloat162float(__ldg(pred_cb + static_cast<int64_t>(prev) * kDmtpSelectorRank + tid)) *
                          __ldg(g_proj + static_cast<int64_t>(idx) * kDmtpSelectorRank + tid);

        float   best_sc  = dmtp_neg_inf();
        int32_t best_tok = sh_ids[0];
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            const int32_t cid = sh_ids[c];
            const float prod  = p_g * __bfloat162float(__ldg(succ_cb + static_cast<int64_t>(cid) * kDmtpSelectorRank + tid));
            const float ws    = dmtp_warp_sum(prod);
            if ((tid & 31) == 0) sh_red[tid >> 5] = ws;
            __syncthreads();
            if (tid == 0) {
                float dot = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]) +
                            (sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7]);
                const float sc = sh_vals[c] + dot;
                if (sc > best_sc) {
                    best_sc  = sc;
                    best_tok = cid;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            sh_prev = best_tok;
            if (slot_k < 8) {
                drafts_out_8x8[seq * 8 + slot_k] = best_tok;
            }
        }
        __syncthreads();
    }
}

} // namespace dmtp

// ============================================================================
// Main Class: `optc::OptcDmtpDrafter`
// ============================================================================
class OptcDmtpDrafter {
public:
    // Loaded geometry (populated from `optc_dmtp_v1` metadata)
    int H                 = dmtp::kHidden;
    int vocab_size        = 248320;
    int hc_lowrank        = 256;
    float rms_norm_eps    = dmtp::kDmtpEps;
    float rope_theta      = 10000000.0f;

    // MTP geometry
    int mtp_n_experts     = 256;
    int mtp_top_k         = 8;
    int mtp_moe_inter     = 512;
    int mtp_shared_inter  = 512;
    int mtp_qsa_q_heads   = 16;
    int mtp_qsa_kv_heads  = 2;
    int mtp_qsa_head_dim  = 256;
    int mtp_idx_n_heads   = 4;
    int mtp_idx_head_dim  = 128;
    int mtp_idx_budget    = 2048;

    // DMTP geometry
    int dmtp_num_layers   = dmtp::kDmtpLayers;
    int dmtp_n_taps       = dmtp::kDmtpTaps;
    int dmtp_block_size   = dmtp::kDmtpBlock;
    int dmtp_scored_slots = dmtp::kDmtpScoredSlots;
    int dmtp_total_drafts = dmtp::kDmtpTotalDrafts;
    std::array<int, dmtp::kDmtpTaps> target_layer_ids = {0, 10, 20, 30, 39};
    bool has_target_layer_ids = false;
    int dmtp_mask_base    = dmtp::kDmtpMaskBase;
    int dmtp_cond_rank    = 256;
    int dmtp_sel_rank     = dmtp::kDmtpSelectorRank;
    float dmtp_clip_attn  = 0.0f;
    float dmtp_clip_mlp   = dmtp::kDmtpMlpClip;
    bool has_draft_head   = false;
    int draft_vocab_size  = 0;
    bool dmtp_full_fp8    = true;

    int max_ctx           = 0;
    int max_pages         = 0;
    int max_blocks        = 0;
    int mtp_raw_ring_cap  = 4096;
    int mtp_raw_ring_mask = 4095;
    int cur_kv_len        = 0;
    bool aux_overlap_enabled = dmtp::dmtp_aux_overlap_enabled();
    bool dual_root_enabled   = dmtp::dmtp_tree_dual_root_enabled();
    bool chain2_enabled      = dmtp::dmtp_chain2_enabled();

    enum class Chain2KvMode {
        GapSkip         = 0, // Pass 2 skips [frontier .. block_pos-1] (no fake KV!)
        Pass1SelfKv     = 1, // Pass 2 reads Pass 1's own layer-wise normed+RoPE'd k_block/v_block[0..k1-2]
        Pass1OutHidden  = 2, // Pass 2 projects Pass 1's 5L DMTP output hidden via hidden_norm -> L.kv_slice
        AnchorTapRepeat = 3  // Pass 2 repeats last committed target anchor tap -> L.kv_slice at frontier..block_pos-1
    };

    OptcDmtpDrafter() = default;
    ~OptcDmtpDrafter() { release_early_tap4_(); free_batch_scratch(); release_host_and_streams_(); }
    OptcDmtpDrafter(const OptcDmtpDrafter&) = delete;
    OptcDmtpDrafter& operator=(const OptcDmtpDrafter&) = delete;
    OptcDmtpDrafter(OptcDmtpDrafter&&) = delete;
    OptcDmtpDrafter& operator=(OptcDmtpDrafter&&) = delete;

    struct ContiguousWeightSlice {
        uint8_t* d_base           = nullptr;
        size_t   payload_bytes    = 0;
        uint64_t base_file_offset = 0;
    };

    bool loaded() const noexcept { return arena_ != nullptr && dmtp_fc_.N > 0; }
    size_t vram_bytes() const noexcept {
        return (arena_ ? arena_->used_bytes() : 0) + external_weight_bytes_;
    }
    bool oov_initialized() const noexcept { return oov_initialized_; }
    const int32_t* draft_vocab_ids_device() const noexcept { return d_draft_vocab_ids_; }
    int32_t* supp_ids_device() const noexcept { return d_supp_ids_; }
    int32_t* supp_count_device() const noexcept { return d_supp_count_; }

    void set_target_views(
        const __nv_bfloat16* target_embed_ptr,
        const LmHeadInt6View& target_lm_head_view
    ) noexcept {
        target_embed_   = target_embed_ptr;
        target_lm_head_ = target_lm_head_view;
    }

    void set_target_vb1_embed(const kernels::vocab_block::VocabBlockV1View& v) noexcept {
        target_vb1_embed_ = v;
    }

    // ------------------------------------------------------------------------
    // Wave Z5-D: Zero-Copy Contiguous-Base Load Helpers for `OverlappedJaneBootLoader`
    // ------------------------------------------------------------------------
    // Two-phase drafter-owned arena path (ideal for multi-segment `OverlappedJaneBootLoader`):
    //   1. `auto s = drafter.prepare_contiguous_load(rd, max_ctx, emb, lm_head, stream, true);`
    //   2. Pass `s.d_base` to `fast_loader.start_streaming_async({d_tgt_base, s.d_base});`
    //   3. After `fast_loader.wait_streaming()`, call `drafter.finalize_preloaded_oov(stream);`
    ContiguousWeightSlice prepare_contiguous_load(
        const OptcReader& rd,
        int max_ctx_tokens,
        const __nv_bfloat16* target_embed_ptr,
        const LmHeadInt6View& target_lm_head_view,
        cudaStream_t stream = nullptr,
        bool use_full_layer_fp8 = true,
        bool init_oov_from_reader = false
    ) {
        uint64_t fstart = 0, fend = 0;
        if (!fast_boot::can_map_contiguous(rd, fstart, fend)) {
            throw std::runtime_error(
                "OptcDmtpDrafter::prepare_contiguous_load: container is not contiguous-mappable: " + rd.path());
        }
        const size_t payload_bytes = static_cast<size_t>(fend - fstart);
        const size_t payload_aligned = static_cast<size_t>(align_up(payload_bytes, StaticVramArena::kAlign));

        const size_t runtime_bytes = parse_metadata_and_budget_(
            rd, max_ctx_tokens, target_embed_ptr, target_lm_head_view, use_full_layer_fp8);
        init_host_and_streams_();

        external_weight_bytes_ = 0;
        oov_initialized_       = false;
        arena_ = std::make_unique<StaticVramArena>(payload_aligned + runtime_bytes);
        uint8_t* d_base = arena_->alloc_typed<uint8_t>(payload_bytes);

        bind_all_weights_contiguous_(rd, d_base, payload_bytes, fstart);
        allocate_caches_and_scratch_(stream);
        reset_state(stream);

        if (init_oov_from_reader) {
            init_oov_from_reader_(rd);
        }
        return ContiguousWeightSlice{d_base, payload_bytes, fstart};
    }

    // Complete OOV bitset init via one 128 KB D2H (<20 us, zero disk I/O) or optional host slice,
    // and synchronize `stream`. Safe to call multiple times (idempotent).
    void finalize_preloaded_oov(
        cudaStream_t stream = nullptr,
        const int32_t* host_draft_vocab_ids = nullptr
    ) {
        if (has_draft_head && draft_vocab_size > 0 && !oov_initialized_) {
            if (host_draft_vocab_ids != nullptr) {
                oov_filter_.init(vocab_size, host_draft_vocab_ids, draft_vocab_size);
                oov_initialized_ = true;
            } else if (d_draft_vocab_ids_ != nullptr) {
                std::vector<int32_t> h_vocab(static_cast<size_t>(draft_vocab_size));
                OPTC_CK(cudaMemcpyAsync(
                    h_vocab.data(), d_draft_vocab_ids_,
                    static_cast<size_t>(draft_vocab_size) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream));
                OPTC_CK(cudaStreamSynchronize(stream));
                oov_filter_.init(vocab_size, h_vocab.data(), draft_vocab_size);
                oov_initialized_ = true;
                return;
            }
        }
        OPTC_CK(cudaStreamSynchronize(stream));
    }

    // Zero-copy load from an externally owned contiguous GPU buffer holding `[base_file_offset, base_file_offset + base_bytes)`.
    // Only allocates KV caches + scratch in `arena_` (0 B duplicate weight VRAM!).
    // When `d_base_already_uploaded == true` and `host_draft_vocab_ids == nullptr`, populates `oov_filter_`
    // via a single 128 KB D2H (<20 us, 0 disk reads). When `d_base_already_uploaded == false`, populates
    // `oov_filter_` via a single 128 KB `rd.read_tensor` so setup overlaps an in-flight `OverlappedJaneBootLoader`.
    void load_from_preloaded_base(
        const OptcReader& rd,
        const void* d_base,
        size_t base_bytes,
        uint64_t base_file_offset,
        int max_ctx_tokens,
        const __nv_bfloat16* target_embed_ptr,
        const LmHeadInt6View& target_lm_head_view,
        cudaStream_t stream = nullptr,
        bool use_full_layer_fp8 = true,
        const int32_t* host_draft_vocab_ids = nullptr,
        bool d_base_already_uploaded = true
    ) {
        if (d_base == nullptr || base_bytes == 0) {
            throw std::invalid_argument("OptcDmtpDrafter::load_from_preloaded_base: null or empty d_base");
        }
        if ((reinterpret_cast<uintptr_t>(d_base) % kOptcAlign) != 0) {
            throw std::invalid_argument("OptcDmtpDrafter::load_from_preloaded_base: d_base must be 256-byte aligned");
        }

        const size_t runtime_bytes = parse_metadata_and_budget_(
            rd, max_ctx_tokens, target_embed_ptr, target_lm_head_view, use_full_layer_fp8);
        init_host_and_streams_();

        external_weight_bytes_ = base_bytes;
        oov_initialized_       = false;
        arena_ = std::make_unique<StaticVramArena>(runtime_bytes);

        bind_all_weights_contiguous_(rd, static_cast<const uint8_t*>(d_base), base_bytes, base_file_offset);
        allocate_caches_and_scratch_(stream);
        reset_state(stream);

        if (has_draft_head && draft_vocab_size > 0) {
            if (host_draft_vocab_ids != nullptr) {
                oov_filter_.init(vocab_size, host_draft_vocab_ids, draft_vocab_size);
                oov_initialized_ = true;
                OPTC_CK(cudaStreamSynchronize(stream));
            } else if (d_base_already_uploaded) {
                finalize_preloaded_oov(stream, nullptr);
            } else {
                init_oov_from_reader_(rd);
                OPTC_CK(cudaStreamSynchronize(stream));
            }
        } else {
            OPTC_CK(cudaStreamSynchronize(stream));
        }
    }

    void load_from_preloaded_base(
        const std::string& path,
        const void* d_base,
        size_t base_bytes,
        uint64_t base_file_offset,
        int max_ctx_tokens,
        const __nv_bfloat16* target_embed_ptr,
        const LmHeadInt6View& target_lm_head_view,
        cudaStream_t stream = nullptr,
        bool use_full_layer_fp8 = true,
        const int32_t* host_draft_vocab_ids = nullptr,
        bool d_base_already_uploaded = true
    ) {
        OptcReader rd(path);
        load_from_preloaded_base(
            rd, d_base, base_bytes, base_file_offset,
            max_ctx_tokens, target_embed_ptr, target_lm_head_view,
            stream, use_full_layer_fp8, host_draft_vocab_ids, d_base_already_uploaded);
    }

    // ------------------------------------------------------------------------
    // Load `arch == "optc_dmtp_v1"` container into a dedicated `StaticVramArena`
    // (100% backward-compatible signature; Wave Z5-D upgrades to contiguous
    // `OverlappedJaneBootLoader` / `OptcCudaBulkUploader` — 0 pageable tensor reads!)
    // ------------------------------------------------------------------------
    void load(
        const std::string& path,
        int max_ctx_tokens,
        const __nv_bfloat16* target_embed_ptr,
        const LmHeadInt6View& target_lm_head_view,
        cudaStream_t stream = nullptr,
        bool use_full_layer_fp8 = true,
        bool verify_checksum = true
    ) {
        OptcReader rd(path);
        uint64_t fstart = 0, fend = 0;
        const bool is_contig = !verify_checksum && fast_boot::can_map_contiguous(rd, fstart, fend);

        if (is_contig) {
            const size_t payload_bytes   = static_cast<size_t>(fend - fstart);
            const size_t payload_aligned = static_cast<size_t>(align_up(payload_bytes, StaticVramArena::kAlign));

            const size_t runtime_bytes = parse_metadata_and_budget_(
                rd, max_ctx_tokens, target_embed_ptr, target_lm_head_view, use_full_layer_fp8);

#if defined(_WIN32)
            // For standalone containers >= 2 GiB, `OverlappedJaneBootLoader` amortizes its 1 GiB
            // direct-pinned ring; for <= 2 GiB standalone DMTP (0.89 GiB), single-job contiguous
            // `OptcCudaBulkUploader` (128 MiB pinned ring, 8 Direct-I/O threads) avoids the ~150 ms
            // 1 GiB `cudaHostAlloc` penalty and streams ~2x faster with 8.5x lower host RAM!
            // (Multi-segment boot in `qwen4_runner.cu` uses `prepare_contiguous_load` /
            // `load_from_preloaded_base` with the shared 20.45 GiB `OverlappedJaneBootLoader`!)
            const auto req_mode = fast_boot::parse_boot_io_mode();
            const bool use_overlapped_loader =
                fast_boot::fast_boot_enabled() &&
                (req_mode != fast_boot::BootIoMode::LEGACY) &&
                (payload_bytes >= (2ULL << 30));
            if (use_overlapped_loader) {
                fast_boot::OverlappedJaneBootLoader fast_loader;
                std::vector<fast_boot::FastLoadSegment> segs;
                segs.push_back(fast_boot::FastLoadSegment{path, fstart, fend, nullptr});
                fast_loader.start_preread(std::move(segs));

                init_host_and_streams_();
                external_weight_bytes_ = 0;
                oov_initialized_       = false;
                arena_ = std::make_unique<StaticVramArena>(payload_aligned + runtime_bytes);
                uint8_t* d_base = arena_->alloc_typed<uint8_t>(payload_bytes);

                fast_loader.start_streaming_async({d_base});
                bind_all_weights_contiguous_(rd, d_base, payload_bytes, fstart);
                allocate_caches_and_scratch_(stream);
                reset_state(stream);
                (void)fast_loader.wait_streaming();
                finalize_preloaded_oov(stream, nullptr);
                return;
            }
#endif
            init_host_and_streams_();
            external_weight_bytes_ = 0;
            oov_initialized_       = false;
            arena_ = std::make_unique<StaticVramArena>(payload_aligned + runtime_bytes);
            uint8_t* d_base = arena_->alloc_typed<uint8_t>(payload_bytes);

            bind_all_weights_contiguous_(rd, d_base, payload_bytes, fstart);
            std::vector<OptcTensorUploadJob> jobs;
            jobs.push_back(OptcTensorUploadJob{fstart, static_cast<uint64_t>(payload_bytes), d_base, 0ULL, "dmtp.contiguous"});
            OptcCudaBulkUploader::upload_all(rd, std::move(jobs), /*verify_checksum=*/false, stream);

            allocate_caches_and_scratch_(stream);
            reset_state(stream);
            finalize_preloaded_oov(stream, nullptr);
            return;
        }

        // Non-contiguous or checksum-verified path: pinned multi-threaded bulk DMA uploader (0 pageable tensor reads!)
        const size_t runtime_bytes = parse_metadata_and_budget_(
            rd, max_ctx_tokens, target_embed_ptr, target_lm_head_view, use_full_layer_fp8);
        size_t weight_bytes = 0;
        for (const auto& e : rd.entries()) {
            weight_bytes += static_cast<size_t>(align_up(e.nbytes, StaticVramArena::kAlign));
        }
        weight_bytes = std::max(weight_bytes, static_cast<size_t>(rd.header().total_file_bytes));

        init_host_and_streams_();
        external_weight_bytes_ = 0;
        oov_initialized_       = false;
        arena_ = std::make_unique<StaticVramArena>(weight_bytes + runtime_bytes);

        std::vector<OptcTensorUploadJob> jobs;
        jobs.reserve(rd.entries().size());
        auto resolve_bulk = [&](const std::string& name) -> const uint8_t* {
            const auto& e = rd.entry(name);
            uint8_t* dst = arena_->alloc_typed<uint8_t>(static_cast<size_t>(e.nbytes));
            jobs.push_back(OptcTensorUploadJob{e.data_offset, e.nbytes, dst, e.fnv1a_64, name});
            return dst;
        };
        bind_all_weights_(rd, resolve_bulk);
        OptcCudaBulkUploader::upload_all(rd, std::move(jobs), verify_checksum, stream);

        allocate_caches_and_scratch_(stream);
        reset_state(stream);
        finalize_preloaded_oov(stream, nullptr);
    }

    // ------------------------------------------------------------------------
    // Wave Z8-S1: Async `st_ckpt_` Checkpoint Fences (0 ms GPU-side ordering!)
    // ------------------------------------------------------------------------
    void fence_ckpt_mtp_on(cudaStream_t st) const {
        if (!ckpt_mtp_in_flight_ || ev_ckpt_mtp_done_ == nullptr) return;
        const cudaError_t q = cudaEventQuery(ev_ckpt_mtp_done_);
        if (q == cudaSuccess) {
            ckpt_mtp_in_flight_ = false;
        } else if (q == cudaErrorNotReady) {
            OPTC_CK(cudaStreamWaitEvent(st, ev_ckpt_mtp_done_, 0));
        } else {
            OPTC_CK(q);
        }
    }

    void fence_ckpt_full_on(cudaStream_t st) const {
        if (!ckpt_full_in_flight_ || ev_ckpt_done_ == nullptr) return;
        const cudaError_t q = cudaEventQuery(ev_ckpt_done_);
        if (q == cudaSuccess) {
            ckpt_mtp_in_flight_  = false;
            ckpt_full_in_flight_ = false;
        } else if (q == cudaErrorNotReady) {
            OPTC_CK(cudaStreamWaitEvent(st, ev_ckpt_done_, 0));
        } else {
            OPTC_CK(q);
        }
    }

    void fence_ckpt_for_draft_step(cudaStream_t st, bool writes_dmtp_swa) const {
        if (writes_dmtp_swa) {
            fence_ckpt_full_on(st);
        } else {
            fence_ckpt_mtp_on(st);
        }
    }

    void sync_ckpt_host() const {
        if (!ckpt_full_in_flight_ && !ckpt_mtp_in_flight_) return;
        if (ev_ckpt_done_ != nullptr) {
            OPTC_CK(cudaEventSynchronize(ev_ckpt_done_));
        } else if (st_ckpt_ != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_ckpt_));
        }
        ckpt_mtp_in_flight_  = false;
        ckpt_full_in_flight_ = false;
    }

    // Appends OOV session tokens onto `st_ckpt_` when an async restore is in-flight so `st_main`
    // never stalls before `t_pre1` (TTFT); falls back to `fallback_st` otherwise.
    void observe_session_tokens_async_ckpt(const int32_t* tokens, int count, cudaStream_t fallback_st) {
        if (!has_draft_head || tokens == nullptr || count <= 0) return;
        if (ckpt_full_in_flight_ && st_ckpt_ != nullptr && ev_ckpt_done_ != nullptr && ev_ckpt_mtp_done_ != nullptr) {
            const int prev_sz = static_cast<int>(oov_filter_.oov_ids.size());
            const int added   = oov_filter_.observe(tokens, count);
            if (added > 0) {
                const int32_t n = static_cast<int32_t>(oov_filter_.oov_ids.size());
                if (added <= 16 && d_supp_ids_ != nullptr && d_supp_count_ != nullptr) {
                    dmtp::launch_dmtp_append_supp_ids(
                        d_supp_ids_, d_supp_count_, prev_sz,
                        oov_filter_.oov_ids.data() + prev_sz, added, n, st_ckpt_);
                } else if (h_supp_ids_ != nullptr && h_supp_count_ != nullptr) {
                    std::memcpy(h_supp_ids_ + prev_sz, oov_filter_.oov_ids.data() + prev_sz, static_cast<size_t>(added) * sizeof(int32_t));
                    *h_supp_count_ = n;
                    OPTC_CK(cudaMemcpyAsync(d_supp_ids_ + prev_sz, h_supp_ids_ + prev_sz, static_cast<size_t>(added) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, st_ckpt_));
                    OPTC_CK(cudaMemcpyAsync(d_supp_count_, h_supp_count_, sizeof(int32_t), cudaMemcpyHostToDevice, st_ckpt_));
                }
                OPTC_CK(cudaEventRecord(ev_ckpt_mtp_done_, st_ckpt_));
                OPTC_CK(cudaEventRecord(ev_ckpt_done_, st_ckpt_));
                (void)cudaStreamQuery(st_ckpt_);
            }
            return;
        }
        observe_session_tokens(tokens, count, fallback_st);
    }

    // ------------------------------------------------------------------------
    // Reset all streaming KV caches, indexer state, and OOV supplement table
    // ------------------------------------------------------------------------
    void reset_state(cudaStream_t stream = nullptr) {
        fence_ckpt_full_on(stream);
        cur_kv_len = 0;
        oov_filter_.reset();
        if (d_supp_count_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_supp_count_, 0, sizeof(int32_t), stream));
        }
        if (d_mtp_idx_k_raw_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(
                d_mtp_idx_k_raw_, 0,
                static_cast<size_t>(mtp_raw_ring_cap) * mtp_idx_head_dim * sizeof(float), stream));
        }
        if (d_mtp_idx_k_sc_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_mtp_idx_k_sc_, 0, static_cast<size_t>(max_blocks) * sizeof(float), stream));
        }
        if (d_mtp_sparse_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_mtp_sparse_, 0xFF, static_cast<size_t>(std::max(1, mtp_idx_budget / 4)) * sizeof(int32_t), stream));
        }
    }

    const std::vector<int32_t>& oov_ids() const noexcept { return oov_filter_.oov_ids; }
    const __nv_bfloat16* dmtp_out_dev() const noexcept { return d_dmtp_out_; }

    // Register out-of-draft-vocab session tokens (capped at 512) for supplement scoring.
    // Wave Q3: L1-resident 31 KB bitset scan + pass-by-value compute-engine upload for decode (`added <= 16`)!
    void observe_session_tokens(const int32_t* tokens, int count, cudaStream_t stream = nullptr) {
        if (!has_draft_head || tokens == nullptr || count <= 0) return;
        const int prev_sz = static_cast<int>(oov_filter_.oov_ids.size());
        const int added   = oov_filter_.observe(tokens, count);
        if (added > 0) {
            fence_ckpt_full_on(stream);
            const int32_t n = static_cast<int32_t>(oov_filter_.oov_ids.size());
            if (added <= 16 && d_supp_ids_ != nullptr && d_supp_count_ != nullptr) {
                dmtp::launch_dmtp_append_supp_ids(
                    d_supp_ids_, d_supp_count_, prev_sz,
                    oov_filter_.oov_ids.data() + prev_sz, added, n, stream);
            } else if (h_supp_ids_ != nullptr && h_supp_count_ != nullptr) {
                std::memcpy(h_supp_ids_ + prev_sz, oov_filter_.oov_ids.data() + prev_sz, static_cast<size_t>(added) * sizeof(int32_t));
                *h_supp_count_ = n;
                OPTC_CK(cudaMemcpyAsync(d_supp_ids_ + prev_sz, h_supp_ids_ + prev_sz, static_cast<size_t>(added) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
                OPTC_CK(cudaMemcpyAsync(d_supp_count_, h_supp_count_, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            } else {
                OPTC_CK(cudaMemcpyAsync(d_supp_ids_, oov_filter_.oov_ids.data(), static_cast<size_t>(n) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
                OPTC_CK(cudaMemcpyAsync(d_supp_count_, &n, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
        }
    }

    // ------------------------------------------------------------------------
    // Snapshot Save / Restore (MTP-T1 QSA K8V8 + Indexer + DMTP 5L KV + OOV)
    // ------------------------------------------------------------------------
    void save_snapshot(dmtp::DmtpStateSnapshot& snap, cudaStream_t stream = nullptr) const {
        sync_ckpt_host();
        snap.kv_len = cur_kv_len;
        snap.inplace_prefix_only = false;
        snap.boundary_page = -1;
        snap.boundary_block = -1;
        const int pages_used  = std::min(max_pages, (cur_kv_len + 511) / 512);
        const int blocks_used = std::min(max_blocks, (cur_kv_len + 3) / 4);

        const size_t k8_bytes = static_cast<size_t>(pages_used) * mtp_qsa_kv_heads * 128ULL * 2048ULL;
        const size_t sc_cnt   = static_cast<size_t>(pages_used) * mtp_qsa_kv_heads * 128ULL * 8ULL;
        snap.mtp_kv_k8v8_host.resize(k8_bytes);
        snap.mtp_kv_sc_host.resize(sc_cnt);
        if (k8_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(snap.mtp_kv_k8v8_host.data(), d_mtp_kv_k8v8_, k8_bytes, cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(snap.mtp_kv_sc_host.data(), d_mtp_kv_sc_, sc_cnt * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }

        const size_t raw_cnt = static_cast<size_t>(mtp_raw_ring_cap) * mtp_idx_head_dim;
        snap.mtp_idx_k_raw_host.resize(raw_cnt);
        OPTC_CK(cudaMemcpyAsync(snap.mtp_idx_k_raw_host.data(), d_mtp_idx_k_raw_, raw_cnt * sizeof(float), cudaMemcpyDeviceToHost, stream));

        const size_t i8_cnt = static_cast<size_t>(blocks_used) * (mtp_idx_head_dim / 4);
        snap.mtp_idx_k_i8_host.resize(i8_cnt);
        snap.mtp_idx_k_sc_host.resize(static_cast<size_t>(blocks_used));
        if (blocks_used > 0) {
            OPTC_CK(cudaMemcpyAsync(snap.mtp_idx_k_i8_host.data(), d_mtp_idx_k_i8_, i8_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(snap.mtp_idx_k_sc_host.data(), d_mtp_idx_k_sc_, static_cast<size_t>(blocks_used) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }

        const size_t swa_elems = static_cast<size_t>(dmtp::kDmtpRing) * dmtp::kDmtpKvDim;
        for (int l = 0; l < 4; ++l) {
            snap.dmtp_swa_k_host[static_cast<size_t>(l)].resize(swa_elems);
            snap.dmtp_swa_v_host[static_cast<size_t>(l)].resize(swa_elems);
            OPTC_CK(cudaMemcpyAsync(snap.dmtp_swa_k_host[static_cast<size_t>(l)].data(), d_dmtp_k_[l],
                                    swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(snap.dmtp_swa_v_host[static_cast<size_t>(l)].data(), d_dmtp_v_[l],
                                    swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        }

        const size_t full_b = static_cast<size_t>(cur_kv_len) * dmtp::kDmtpKvDim * (dmtp_full_fp8 ? 1ULL : sizeof(__nv_bfloat16));
        snap.dmtp_full_k_host.resize(full_b);
        snap.dmtp_full_v_host.resize(full_b);
        if (full_b > 0) {
            OPTC_CK(cudaMemcpyAsync(snap.dmtp_full_k_host.data(), d_dmtp_k_[4], full_b, cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(snap.dmtp_full_v_host.data(), d_dmtp_v_[4], full_b, cudaMemcpyDeviceToHost, stream));
        }
        if (dmtp_full_fp8) {
            snap.dmtp_full_sc_host.resize(static_cast<size_t>(cur_kv_len) * 4ULL);
            if (cur_kv_len > 0) {
                OPTC_CK(cudaMemcpyAsync(snap.dmtp_full_sc_host.data(), d_dmtp_full_scales_,
                                        snap.dmtp_full_sc_host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
        }
        snap.oov_ids_host = oov_filter_.oov_ids;
        OPTC_CK(cudaStreamSynchronize(stream));
    }

    // Wave Z5-D: O(1)-VRAM-bandwidth In-Place Prefix Snapshot Save/Restore (<=18.5 MiB even at 1M ctx!).
    // For exact in-place prefix reuse (where append-only KV `[0..kv_len-1]` stays intact in GPU VRAM),
    // only the circular rings (`dmtp_swa[0..3]` 16 MiB + `mtp_idx_k_raw` 2 MiB), the single partial
    // boundary MTP page (<=512 KB), single partial indexer block (<=132 B), and OOV IDs need saving/restoring!
    void save_snapshot_inplace_prefix(
        dmtp::DmtpStateSnapshot& snap,
        cudaStream_t stream = nullptr,
        bool sync = true,
        const __nv_bfloat16* d_pending_x = nullptr,
        size_t pending_x_bytes = 0,
        bool use_async_ckpt_stream = false
    ) const {
        const bool async_ckpt = use_async_ckpt_stream && (st_ckpt_ != nullptr) &&
                                (ev_ckpt_fork_ != nullptr) && (ev_ckpt_mtp_done_ != nullptr) &&
                                (ev_ckpt_done_ != nullptr);
        sync_ckpt_host();
        snap.kv_len              = cur_kv_len;
        snap.inplace_prefix_only = true;
        snap.boundary_page       = -1;
        snap.boundary_block      = -1;

        auto align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };
        const size_t k8_page_bytes = static_cast<size_t>(mtp_qsa_kv_heads) * 128ULL * 2048ULL;
        const size_t sc_page_bytes = static_cast<size_t>(mtp_qsa_kv_heads) * 128ULL * 8ULL * sizeof(float);
        const size_t raw_bytes     = static_cast<size_t>(mtp_raw_ring_cap) * mtp_idx_head_dim * sizeof(float);
        const size_t blk_i8_bytes  = static_cast<size_t>(mtp_idx_head_dim / 4) * sizeof(int32_t);
        const size_t swa_rows      = static_cast<size_t>(std::min(cur_kv_len, dmtp::kDmtpRing));
        const size_t swa_bytes     = swa_rows * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16);
        const size_t px_bytes      = (d_pending_x != nullptr && pending_x_bytes > 0) ? pending_x_bytes : 0ULL;

        const bool want_bp = (cur_kv_len > 0 && (cur_kv_len % 512) != 0 && (cur_kv_len / 512) < max_pages);
        const bool want_bb = (cur_kv_len > 0 && (cur_kv_len % 4) != 0 && (cur_kv_len / 4) < max_blocks);
        if (want_bp) snap.boundary_page  = cur_kv_len / 512;
        if (want_bb) snap.boundary_block = cur_kv_len / 4;

        size_t off = 0;
        snap.pin_off_pending_x = off; snap.pin_bytes_pending_x = px_bytes;              off = align64(off + px_bytes);
        snap.pin_off_k8        = off; snap.pin_bytes_k8        = want_bp ? k8_page_bytes : 0ULL; off = align64(off + snap.pin_bytes_k8);
        snap.pin_off_sc        = off; snap.pin_bytes_sc        = want_bp ? sc_page_bytes : 0ULL; off = align64(off + snap.pin_bytes_sc);
        snap.pin_off_raw       = off; snap.pin_bytes_raw       = raw_bytes;             off = align64(off + snap.pin_bytes_raw);
        snap.pin_off_i8        = off; snap.pin_bytes_i8        = want_bb ? blk_i8_bytes  : 0ULL; off = align64(off + snap.pin_bytes_i8);
        snap.pin_off_isc       = off; snap.pin_bytes_isc       = want_bb ? sizeof(float) : 0ULL; off = align64(off + snap.pin_bytes_isc);
        snap.pin_bytes_swa_per = swa_bytes;
        for (int l = 0; l < 4; ++l) {
            snap.pin_off_swa_k[static_cast<size_t>(l)] = off; off = align64(off + swa_bytes);
            snap.pin_off_swa_v[static_cast<size_t>(l)] = off; off = align64(off + swa_bytes);
        }

        // Reuse event-fenced pinned slab when exclusively owned (`use_count() == 1`); allocate fresh if shared or too small.
        if (snap.pinned_slab && snap.pinned_slab.use_count() == 1 && snap.pinned_slab->cap >= off) {
            snap.pinned_slab->wait_host();
        } else {
            const size_t alloc_b = std::max<size_t>(off, align64(
                px_bytes + k8_page_bytes + sc_page_bytes + raw_bytes + blk_i8_bytes + sizeof(float) +
                8ULL * static_cast<size_t>(dmtp::kDmtpRing) * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16) + 65536ULL));
            auto box = std::make_shared<dmtp::DmtpStateSnapshot::PinnedSlabBox>();
            void* raw_pin = nullptr;
            OPTC_CK(cudaMallocHost(&raw_pin, alloc_b));
            box->ptr = static_cast<uint8_t*>(raw_pin);
            box->cap = alloc_b;
            OPTC_CK(cudaEventCreateWithFlags(&box->done_ev, cudaEventDisableTiming));
            snap.pinned_slab = std::move(box);
        }
        uint8_t* base = snap.pinned_slab->ptr;
        cudaStream_t copy_st = async_ckpt ? st_ckpt_ : stream;

        try {
            if (async_ckpt) {
                OPTC_CK(cudaEventRecord(ev_ckpt_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(copy_st, ev_ckpt_fork_, 0));
            }

            // Phase 1 (~2.5 MiB): pending_x_4H + MTP boundary page/block + indexer raw ring
            if (px_bytes > 0) {
                OPTC_CK(cudaMemcpyAsync(
                    base + snap.pin_off_pending_x, d_pending_x, px_bytes, cudaMemcpyDeviceToHost, copy_st));
            }
            if (want_bp) {
                OPTC_CK(cudaMemcpyAsync(
                    base + snap.pin_off_k8,
                    d_mtp_kv_k8v8_ + static_cast<size_t>(snap.boundary_page) * k8_page_bytes,
                    snap.pin_bytes_k8, cudaMemcpyDeviceToHost, copy_st));
                OPTC_CK(cudaMemcpyAsync(
                    base + snap.pin_off_sc,
                    d_mtp_kv_sc_ + static_cast<size_t>(snap.boundary_page) * (sc_page_bytes / sizeof(float)),
                    snap.pin_bytes_sc, cudaMemcpyDeviceToHost, copy_st));
            }
            if (raw_bytes > 0) {
                OPTC_CK(cudaMemcpyAsync(
                    base + snap.pin_off_raw, d_mtp_idx_k_raw_, raw_bytes, cudaMemcpyDeviceToHost, copy_st));
            }
            if (want_bb) {
                const size_t blk_i32s = static_cast<size_t>(mtp_idx_head_dim / 4);
                OPTC_CK(cudaMemcpyAsync(
                    base + snap.pin_off_i8,
                    d_mtp_idx_k_i8_ + static_cast<size_t>(snap.boundary_block) * blk_i32s,
                    snap.pin_bytes_i8, cudaMemcpyDeviceToHost, copy_st));
                OPTC_CK(cudaMemcpyAsync(
                    base + snap.pin_off_isc,
                    d_mtp_idx_k_sc_ + static_cast<size_t>(snap.boundary_block),
                    snap.pin_bytes_isc, cudaMemcpyDeviceToHost, copy_st));
            }
            if (async_ckpt) {
                // Round-0 `draft_step` writes MTP KV but NOT DMTP SWA rings (`valid_taps == 0`), so fencing
                // `ev_ckpt_mtp_done_` lets Phase 2 (16 MiB SWA D2H) overlap 100% behind Round-0 Draft + Verify!
                OPTC_CK(cudaEventRecord(ev_ckpt_mtp_done_, copy_st));
            }

            // Phase 2 (~16 MiB): DMTP L0..3 SWA rings
            if (swa_bytes > 0) {
                for (int l = 0; l < 4; ++l) {
                    OPTC_CK(cudaMemcpyAsync(
                        base + snap.pin_off_swa_k[static_cast<size_t>(l)], d_dmtp_k_[l],
                        swa_bytes, cudaMemcpyDeviceToHost, copy_st));
                    OPTC_CK(cudaMemcpyAsync(
                        base + snap.pin_off_swa_v[static_cast<size_t>(l)], d_dmtp_v_[l],
                        swa_bytes, cudaMemcpyDeviceToHost, copy_st));
                }
            }
            OPTC_CK(cudaEventRecord(snap.pinned_slab->done_ev, copy_st));
            snap.pinned_slab->pending = true;
            if (async_ckpt) {
                OPTC_CK(cudaEventRecord(ev_ckpt_done_, copy_st));
                ckpt_mtp_in_flight_  = true;
                ckpt_full_in_flight_ = true;
                // Flush WDDM user-mode command buffer immediately so PCIe DMA overlaps CPU/decode!
                (void)cudaStreamQuery(copy_st);
            }
        } catch (...) {
            if (async_ckpt && copy_st != nullptr) (void)cudaStreamSynchronize(copy_st);
            ckpt_mtp_in_flight_  = false;
            ckpt_full_in_flight_ = false;
            throw;
        }
        // Clear any stale legacy pageable vectors if this snapshot was recycled from `save_snapshot`.
        snap.mtp_kv_k8v8_host.clear();
        snap.mtp_kv_sc_host.clear();
        snap.mtp_idx_k_raw_host.clear();
        snap.mtp_idx_k_i8_host.clear();
        snap.mtp_idx_k_sc_host.clear();
        for (int l = 0; l < 4; ++l) {
            snap.dmtp_swa_k_host[static_cast<size_t>(l)].clear();
            snap.dmtp_swa_v_host[static_cast<size_t>(l)].clear();
        }
        snap.dmtp_full_k_host.clear();
        snap.dmtp_full_v_host.clear();
        snap.dmtp_full_sc_host.clear();
        snap.oov_ids_host = oov_filter_.oov_ids;
        if (sync) {
            OPTC_CK(cudaStreamSynchronize(copy_st));
            snap.pinned_slab->pending = false;
            if (async_ckpt) {
                ckpt_mtp_in_flight_  = false;
                ckpt_full_in_flight_ = false;
            }
        }
    }

    // Restores ONLY ring buffers + boundary page/block + OOV state (+ optional pinned pending_x_4H),
    // leaving intact append-only GPU prefix KV (`[0..snap.kv_len-1]`) untouched in VRAM (works with BOTH
    // `save_snapshot` and `save_snapshot_inplace_prefix` snapshots!).
    void restore_snapshot_inplace_prefix(
        const dmtp::DmtpStateSnapshot& snap,
        cudaStream_t stream = nullptr,
        __nv_bfloat16* d_pending_x_out = nullptr,
        size_t pending_x_bytes = 0,
        bool use_async_ckpt_stream = false
    ) {
        const bool can_async_ckpt = use_async_ckpt_stream && (st_ckpt_ != nullptr) &&
                                    (ev_ckpt_fork_ != nullptr) && (ev_ckpt_mtp_done_ != nullptr) &&
                                    (ev_ckpt_done_ != nullptr) &&
                                    snap.inplace_prefix_only && snap.pinned_slab != nullptr &&
                                    snap.pinned_slab->ptr != nullptr;
        if (can_async_ckpt) {
            sync_ckpt_host();
        } else {
            fence_ckpt_full_on(stream);
        }
        cur_kv_len = snap.kv_len;
        const size_t k8_page_bytes = static_cast<size_t>(mtp_qsa_kv_heads) * 128ULL * 2048ULL;
        const size_t sc_page_cnt   = static_cast<size_t>(mtp_qsa_kv_heads) * 128ULL * 8ULL;
        const size_t blk_i32s      = static_cast<size_t>(mtp_idx_head_dim / 4);
        cudaStream_t copy_st = can_async_ckpt ? st_ckpt_ : stream;

        if (snap.inplace_prefix_only && snap.pinned_slab != nullptr && snap.pinned_slab->ptr != nullptr) {
            try {
                if (can_async_ckpt) {
                    OPTC_CK(cudaEventRecord(ev_ckpt_fork_, stream));
                    OPTC_CK(cudaStreamWaitEvent(copy_st, ev_ckpt_fork_, 0));
                }
                snap.pinned_slab->wait_stream(copy_st);
                const uint8_t* base = snap.pinned_slab->ptr;
                if (d_pending_x_out != nullptr && pending_x_bytes > 0 &&
                    snap.pin_bytes_pending_x == pending_x_bytes) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_pending_x_out, base + snap.pin_off_pending_x,
                        pending_x_bytes, cudaMemcpyHostToDevice, copy_st));
                }
                if (snap.boundary_page >= 0 && snap.boundary_page < max_pages &&
                    snap.pin_bytes_k8 == k8_page_bytes && snap.pin_bytes_sc == sc_page_cnt * sizeof(float)) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_kv_k8v8_ + static_cast<size_t>(snap.boundary_page) * k8_page_bytes,
                        base + snap.pin_off_k8, snap.pin_bytes_k8, cudaMemcpyHostToDevice, copy_st));
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_kv_sc_ + static_cast<size_t>(snap.boundary_page) * sc_page_cnt,
                        base + snap.pin_off_sc, snap.pin_bytes_sc, cudaMemcpyHostToDevice, copy_st));
                }
                if (snap.boundary_block >= 0 && snap.boundary_block < max_blocks &&
                    snap.pin_bytes_i8 == blk_i32s * sizeof(int32_t) && snap.pin_bytes_isc == sizeof(float)) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_idx_k_i8_ + static_cast<size_t>(snap.boundary_block) * blk_i32s,
                        base + snap.pin_off_i8, snap.pin_bytes_i8, cudaMemcpyHostToDevice, copy_st));
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_idx_k_sc_ + static_cast<size_t>(snap.boundary_block),
                        base + snap.pin_off_isc, snap.pin_bytes_isc, cudaMemcpyHostToDevice, copy_st));
                }
                if (snap.pin_bytes_raw > 0) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_idx_k_raw_, base + snap.pin_off_raw, snap.pin_bytes_raw, cudaMemcpyHostToDevice, copy_st));
                }
                if (snap.pin_bytes_swa_per > 0) {
                    for (int l = 0; l < 4; ++l) {
                        OPTC_CK(cudaMemcpyAsync(
                            d_dmtp_k_[l], base + snap.pin_off_swa_k[static_cast<size_t>(l)],
                            snap.pin_bytes_swa_per, cudaMemcpyHostToDevice, copy_st));
                        OPTC_CK(cudaMemcpyAsync(
                            d_dmtp_v_[l], base + snap.pin_off_swa_v[static_cast<size_t>(l)],
                            snap.pin_bytes_swa_per, cudaMemcpyHostToDevice, copy_st));
                    }
                }
            } catch (...) {
                if (can_async_ckpt && copy_st != nullptr) (void)cudaStreamSynchronize(copy_st);
                ckpt_mtp_in_flight_  = false;
                ckpt_full_in_flight_ = false;
                throw;
            }
        } else {
            if (snap.inplace_prefix_only) {
            if (snap.boundary_page >= 0 && snap.boundary_page < max_pages &&
                snap.mtp_kv_k8v8_host.size() == k8_page_bytes &&
                snap.mtp_kv_sc_host.size() == sc_page_cnt) {
                OPTC_CK(cudaMemcpyAsync(
                    d_mtp_kv_k8v8_ + static_cast<size_t>(snap.boundary_page) * k8_page_bytes,
                    snap.mtp_kv_k8v8_host.data(), k8_page_bytes, cudaMemcpyHostToDevice, stream));
                OPTC_CK(cudaMemcpyAsync(
                    d_mtp_kv_sc_ + static_cast<size_t>(snap.boundary_page) * sc_page_cnt,
                    snap.mtp_kv_sc_host.data(), sc_page_cnt * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
            if (snap.boundary_block >= 0 && snap.boundary_block < max_blocks &&
                snap.mtp_idx_k_i8_host.size() == blk_i32s &&
                snap.mtp_idx_k_sc_host.size() == 1) {
                OPTC_CK(cudaMemcpyAsync(
                    d_mtp_idx_k_i8_ + static_cast<size_t>(snap.boundary_block) * blk_i32s,
                    snap.mtp_idx_k_i8_host.data(), blk_i32s * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                OPTC_CK(cudaMemcpyAsync(
                    d_mtp_idx_k_sc_ + static_cast<size_t>(snap.boundary_block),
                    snap.mtp_idx_k_sc_host.data(), sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        } else {
            if (snap.kv_len > 0 && (snap.kv_len % 512) != 0) {
                const int bp = snap.kv_len / 512;
                const size_t off_k8 = static_cast<size_t>(bp) * k8_page_bytes;
                const size_t off_sc = static_cast<size_t>(bp) * sc_page_cnt;
                if (bp < max_pages &&
                    off_k8 + k8_page_bytes <= snap.mtp_kv_k8v8_host.size() &&
                    off_sc + sc_page_cnt <= snap.mtp_kv_sc_host.size()) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_kv_k8v8_ + off_k8, snap.mtp_kv_k8v8_host.data() + off_k8,
                        k8_page_bytes, cudaMemcpyHostToDevice, stream));
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_kv_sc_ + off_sc, snap.mtp_kv_sc_host.data() + off_sc,
                        sc_page_cnt * sizeof(float), cudaMemcpyHostToDevice, stream));
                }
            }
            if (snap.kv_len > 0 && (snap.kv_len % 4) != 0) {
                const int bb = snap.kv_len / 4;
                const size_t off_i8 = static_cast<size_t>(bb) * blk_i32s;
                if (bb < max_blocks &&
                    off_i8 + blk_i32s <= snap.mtp_idx_k_i8_host.size() &&
                    static_cast<size_t>(bb) < snap.mtp_idx_k_sc_host.size()) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_idx_k_i8_ + off_i8, snap.mtp_idx_k_i8_host.data() + off_i8,
                        blk_i32s * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    OPTC_CK(cudaMemcpyAsync(
                        d_mtp_idx_k_sc_ + static_cast<size_t>(bb), snap.mtp_idx_k_sc_host.data() + bb,
                        sizeof(float), cudaMemcpyHostToDevice, stream));
                }
            }
        }

        if (!snap.mtp_idx_k_raw_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(
                d_mtp_idx_k_raw_, snap.mtp_idx_k_raw_host.data(),
                snap.mtp_idx_k_raw_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        const size_t want_swa_elems = static_cast<size_t>(std::min(snap.kv_len, dmtp::kDmtpRing)) * dmtp::kDmtpKvDim;
        for (int l = 0; l < 4; ++l) {
            const size_t avail = std::min(
                want_swa_elems,
                std::min(snap.dmtp_swa_k_host[static_cast<size_t>(l)].size(),
                         snap.dmtp_swa_v_host[static_cast<size_t>(l)].size()));
            if (avail > 0) {
                OPTC_CK(cudaMemcpyAsync(
                    d_dmtp_k_[l], snap.dmtp_swa_k_host[static_cast<size_t>(l)].data(),
                    avail * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                OPTC_CK(cudaMemcpyAsync(
                    d_dmtp_v_[l], snap.dmtp_swa_v_host[static_cast<size_t>(l)].data(),
                    avail * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            }
        }
        }

        oov_filter_.restore(snap.oov_ids_host);
        const int32_t n = static_cast<int32_t>(oov_filter_.oov_ids.size());
        if (h_supp_ids_ != nullptr && h_supp_count_ != nullptr) {
            if (n > 0) {
                std::memcpy(h_supp_ids_, oov_filter_.oov_ids.data(), static_cast<size_t>(n) * sizeof(int32_t));
                OPTC_CK(cudaMemcpyAsync(d_supp_ids_, h_supp_ids_, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, copy_st));
            }
            *h_supp_count_ = n;
            OPTC_CK(cudaMemcpyAsync(d_supp_count_, h_supp_count_, sizeof(int32_t), cudaMemcpyHostToDevice, copy_st));
        } else {
            if (n > 0) {
                OPTC_CK(cudaMemcpyAsync(d_supp_ids_, oov_filter_.oov_ids.data(), static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, copy_st));
            }
            OPTC_CK(cudaMemcpyAsync(d_supp_count_, &n, sizeof(int32_t), cudaMemcpyHostToDevice, copy_st));
        }
        if (can_async_ckpt) {
            OPTC_CK(cudaEventRecord(ev_ckpt_mtp_done_, copy_st));
            OPTC_CK(cudaEventRecord(ev_ckpt_done_, copy_st));
            ckpt_mtp_in_flight_  = true;
            ckpt_full_in_flight_ = true;
            (void)cudaStreamQuery(copy_st);
        }
    }

    void restore_snapshot(const dmtp::DmtpStateSnapshot& snap, cudaStream_t stream = nullptr) {
        fence_ckpt_full_on(stream);
        cur_kv_len = snap.kv_len;
        if (!snap.mtp_kv_k8v8_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_mtp_kv_k8v8_, snap.mtp_kv_k8v8_host.data(), snap.mtp_kv_k8v8_host.size(), cudaMemcpyHostToDevice, stream));
            OPTC_CK(cudaMemcpyAsync(d_mtp_kv_sc_, snap.mtp_kv_sc_host.data(), snap.mtp_kv_sc_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        if (!snap.mtp_idx_k_raw_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_mtp_idx_k_raw_, snap.mtp_idx_k_raw_host.data(), snap.mtp_idx_k_raw_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        if (!snap.mtp_idx_k_i8_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_mtp_idx_k_i8_, snap.mtp_idx_k_i8_host.data(), snap.mtp_idx_k_i8_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            OPTC_CK(cudaMemcpyAsync(d_mtp_idx_k_sc_, snap.mtp_idx_k_sc_host.data(), snap.mtp_idx_k_sc_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        const size_t swa_elems = static_cast<size_t>(dmtp::kDmtpRing) * dmtp::kDmtpKvDim;
        for (int l = 0; l < 4; ++l) {
            OPTC_CK(cudaMemcpyAsync(d_dmtp_k_[l], snap.dmtp_swa_k_host[static_cast<size_t>(l)].data(),
                                    swa_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            OPTC_CK(cudaMemcpyAsync(d_dmtp_v_[l], snap.dmtp_swa_v_host[static_cast<size_t>(l)].data(),
                                    swa_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        }
        if (!snap.dmtp_full_k_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_dmtp_k_[4], snap.dmtp_full_k_host.data(), snap.dmtp_full_k_host.size(), cudaMemcpyHostToDevice, stream));
            OPTC_CK(cudaMemcpyAsync(d_dmtp_v_[4], snap.dmtp_full_v_host.data(), snap.dmtp_full_v_host.size(), cudaMemcpyHostToDevice, stream));
        }
        if (dmtp_full_fp8 && !snap.dmtp_full_sc_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_dmtp_full_scales_, snap.dmtp_full_sc_host.data(),
                                    snap.dmtp_full_sc_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        oov_filter_.restore(snap.oov_ids_host);
        const int32_t n = static_cast<int32_t>(oov_filter_.oov_ids.size());
        if (h_supp_ids_ != nullptr && h_supp_count_ != nullptr) {
            if (n > 0) {
                std::memcpy(h_supp_ids_, oov_filter_.oov_ids.data(), static_cast<size_t>(n) * sizeof(int32_t));
                OPTC_CK(cudaMemcpyAsync(d_supp_ids_, h_supp_ids_, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
            *h_supp_count_ = n;
            OPTC_CK(cudaMemcpyAsync(d_supp_count_, h_supp_count_, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            if (n > 0) {
                OPTC_CK(cudaMemcpyAsync(d_supp_ids_, oov_filter_.oov_ids.data(), static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
            OPTC_CK(cudaMemcpyAsync(d_supp_count_, &n, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    // ------------------------------------------------------------------------
    // Ingest Prefill Chunk:
    //   1) DMTP context KV materialize (`fc -> hidden_norm -> 5L kv -> ctx_kv_write`)
    //   2) Optional MTP-T1 prefill KV + indexer append (when `d_x_pre_mixer` & `d_next_tokens` non-null)
    // ------------------------------------------------------------------------
    void ingest_prefill_chunk(
        const __nv_bfloat16* d_taps_5xTxH,       // [5, tap_T, H] target taps at [0, 10, 20, 30, 39]
        const __nv_bfloat16* d_x_pre_mixer_Tx4H, // nullable [T, 4, H] BF16 pre-mixer target streams for MTP KV
        const int32_t*       d_next_tokens,      // nullable [T] shifted tokens for MTP front-end
        const int32_t*       d_positions,        // nullable [T] positions for MTP QSA+indexer
        int32_t T,
        int32_t pos0_host,
        cudaStream_t stream = nullptr,
        bool skip_swa = false,
        int32_t tap_T = -1,
        bool precomputed_fc_hid = false
    ) {
        if (T <= 0) return;
        if (d_taps_5xTxH != nullptr) {
            fence_ckpt_full_on(stream);
        } else if (d_x_pre_mixer_Tx4H != nullptr) {
            fence_ckpt_mtp_on(stream);
        }
        const int32_t eff_tap_T = (tap_T > 0) ? tap_T : T;

        // Chunked execution to fit inside fixed prefill scratch (`kMaxChunkT = 256`)
        constexpr int32_t kMaxChunkT = 256;
        for (int32_t off = 0; off < T; off += kMaxChunkT) {
            const int32_t tc = std::min(kMaxChunkT, T - off);

            // A) DMTP context KV materialize
            if (d_taps_5xTxH != nullptr) {
                dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(tc), static_cast<unsigned>(dmtp_n_taps)), 256, 0, stream>>>(
                    d_taps_5xTxH + static_cast<int64_t>(off) * H,
                    d_dmtp_feat_, tc, eff_tap_T, dmtp_n_taps, H);
                run_linear_(d_dmtp_feat_, dmtp_fc_, d_dmtp_ctx_, tc, stream);
                dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                    d_dmtp_ctx_, dmtp_hidden_norm_, d_dmtp_ctx_n_, tc, H, rms_norm_eps, stream);
                if (chain2_enabled && d_chain2_last_ctx_n_ != nullptr) {
                    dmtp::dmtp_chain2_copy_last_ctx_row_kernel<<<1, 256, 0, stream>>>(
                        d_dmtp_ctx_n_, nullptr, tc - 1, d_chain2_last_ctx_n_, H);
                }
                for (int l = 0; l < dmtp_num_layers; ++l) {
                    const bool ring = (l + 1 < dmtp_num_layers);
                    if (ring && skip_swa) continue;
                    run_linear_(d_dmtp_ctx_n_, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, tc, stream);
                    dmtp::launch_dmtp_ctx_kv_write(
                        d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm,
                        nullptr, nullptr, tc, 0, pos0_host + off,
                        ring ? (dmtp::kDmtpRing - 1) : 0x7fffffff,
                        d_dmtp_k_[l], d_dmtp_v_[l], stream,
                        ring ? nullptr : (dmtp_full_fp8 ? d_dmtp_full_scales_ : nullptr));
                }
            }

            // B) MTP-T1 prefill KV + indexer append (skips attention/O/MoE AND skips 9.44 MB qsa_q_gate + 16 Q-heads + 4 idx Q-heads!)
            if (d_x_pre_mixer_Tx4H != nullptr && d_next_tokens != nullptr && d_positions != nullptr) {
                run_mtp_kv_prep_(
                    d_x_pre_mixer_Tx4H + static_cast<int64_t>(off) * 4 * H,
                    d_next_tokens + off,
                    d_positions + off,
                    tc, stream, /*kv_only=*/dmtp::dmtp_kv_only_prefill_enabled(), precomputed_fc_hid);
            }
        }
        cur_kv_len = std::max(cur_kv_len, pos0_host + T);
    }

    // ------------------------------------------------------------------------
    // Wave Z8-D1 (Rank 4a): Early 4/5 Tap-FC Pre-Projection on Target `st_early_tap4` (L31..39!)
    // Splits `dmtp.fc` [N=H, K=5*H] once at boot into `W_early4` [H, 4*H] + `W_tap4` [H, H]
    // (100% exact zero-requantization split along K!). Computes 80% of `dmtp.fc` during L31..39
    // with strict pre-LM_HEAD fence (ZERO LM_HEAD co-residency, Dead-End #6 honored!).
    // ------------------------------------------------------------------------
    static constexpr int early_tap4_max_T() noexcept {
        return (kTailSpecMaxT_ < kMaxTapsScratchT_) ? kTailSpecMaxT_ : kMaxTapsScratchT_;
    }
    bool has_early_tap4() const noexcept { return early_tap4_ready_; }
    const __nv_bfloat16* early4_out_device() const noexcept { return d_early4_out_; }

    bool prepare_early_tap4_weights(cudaStream_t stream = nullptr) {
        if (early_tap4_ready_) return true;
        if (!loaded() || dmtp_n_taps < 2 || H <= 0 || (H % 64) != 0 || dmtp_fc_.K != dmtp_n_taps * H) {
            return false;
        }
        release_early_tap4_();

        const int N       = dmtp_fc_.N;
        const int K_full  = dmtp_fc_.K;
        const int K_early = (dmtp_n_taps - 1) * H;
        const int K_last  = H;
        auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };

        size_t off_e_a = 0, off_e_b = 0, off_e_c = 0;
        size_t off_l_a = 0, off_l_b = 0, off_l_c = 0;
        size_t total_b = 0;

        if (dmtp_fc_.is_nvfp4()) {
            const size_t e_q4 = static_cast<size_t>(N) * static_cast<size_t>(K_early / 16) * sizeof(uint64_t);
            const size_t e_s1 = static_cast<size_t>(N) * static_cast<size_t>(K_early / 16) * sizeof(uint8_t);
            const size_t l_q4 = static_cast<size_t>(N) * static_cast<size_t>(K_last  / 16) * sizeof(uint64_t);
            const size_t l_s1 = static_cast<size_t>(N) * static_cast<size_t>(K_last  / 16) * sizeof(uint8_t);
            off_e_a = total_b; total_b = align256(total_b + e_q4);
            off_e_b = total_b; total_b = align256(total_b + e_s1);
            off_l_a = total_b; total_b = align256(total_b + l_q4);
            off_l_b = total_b; total_b = align256(total_b + l_s1);
        } else if (dmtp_fc_.is_int8()) {
            const size_t e_q8 = static_cast<size_t>(N) * static_cast<size_t>(K_early);
            const size_t e_sc = static_cast<size_t>(N) * static_cast<size_t>(K_early / 64) * sizeof(__half);
            const size_t l_q8 = static_cast<size_t>(N) * static_cast<size_t>(K_last);
            const size_t l_sc = static_cast<size_t>(N) * static_cast<size_t>(K_last  / 64) * sizeof(__half);
            off_e_a = total_b; total_b = align256(total_b + e_q8);
            off_e_b = total_b; total_b = align256(total_b + e_sc);
            off_l_a = total_b; total_b = align256(total_b + l_q8);
            off_l_b = total_b; total_b = align256(total_b + l_sc);
        } else if (dmtp_fc_.h64.qlo != nullptr) {
            const size_t e_qlo = static_cast<size_t>(N) * static_cast<size_t>(K_early / 8) * sizeof(uint32_t);
            const size_t e_qhi = static_cast<size_t>(N) * static_cast<size_t>(K_early / 8) * sizeof(uint16_t);
            const size_t e_sc  = static_cast<size_t>(N) * static_cast<size_t>(K_early / 64) * sizeof(__half);
            const size_t l_qlo = static_cast<size_t>(N) * static_cast<size_t>(K_last  / 8) * sizeof(uint32_t);
            const size_t l_qhi = static_cast<size_t>(N) * static_cast<size_t>(K_last  / 8) * sizeof(uint16_t);
            const size_t l_sc  = static_cast<size_t>(N) * static_cast<size_t>(K_last  / 64) * sizeof(__half);
            off_e_a = total_b; total_b = align256(total_b + e_qlo);
            off_e_b = total_b; total_b = align256(total_b + e_qhi);
            off_e_c = total_b; total_b = align256(total_b + e_sc);
            off_l_a = total_b; total_b = align256(total_b + l_qlo);
            off_l_b = total_b; total_b = align256(total_b + l_qhi);
            off_l_c = total_b; total_b = align256(total_b + l_sc);
        } else if (dmtp_fc_.is_bf16()) {
            const size_t e_bf = static_cast<size_t>(N) * static_cast<size_t>(K_early) * sizeof(__nv_bfloat16);
            const size_t l_bf = static_cast<size_t>(N) * static_cast<size_t>(K_last)  * sizeof(__nv_bfloat16);
            off_e_a = total_b; total_b = align256(total_b + e_bf);
            off_l_a = total_b; total_b = align256(total_b + l_bf);
        } else {
            return false;
        }

        const size_t feat_bytes = static_cast<size_t>(early_tap4_max_T()) * static_cast<size_t>(K_early) * sizeof(__nv_bfloat16);
        const size_t out_bytes  = static_cast<size_t>(early_tap4_max_T()) * static_cast<size_t>(N) * sizeof(__nv_bfloat16);
        const size_t off_feat   = total_b; total_b = align256(total_b + feat_bytes);
        const size_t off_out    = total_b; total_b = align256(total_b + out_bytes);

        OPTC_CK(cudaMalloc(&d_early4_w_buf_, total_b));
        auto* base = static_cast<uint8_t*>(d_early4_w_buf_);
        d_early4_feat_ = reinterpret_cast<__nv_bfloat16*>(base + off_feat);
        d_early4_out_  = reinterpret_cast<__nv_bfloat16*>(base + off_out);
        OPTC_CK(cudaMemsetAsync(d_early4_feat_, 0, feat_bytes, stream));
        OPTC_CK(cudaMemsetAsync(d_early4_out_,  0, out_bytes,  stream));

        dmtp_fc_early4_ = dmtp::DmtpLinearView{};
        dmtp_fc_tap4_   = dmtp::DmtpLinearView{};
        dmtp_fc_early4_.N = N; dmtp_fc_early4_.K = K_early;
        dmtp_fc_early4_.h64.N = N; dmtp_fc_early4_.h64.K = K_early;
        dmtp_fc_tap4_.N   = N; dmtp_fc_tap4_.K   = K_last;
        dmtp_fc_tap4_.h64.N   = N; dmtp_fc_tap4_.h64.K   = K_last;

        auto split_2d = [&](void* dst_e, void* dst_l, const void* src_full,
                            size_t full_row_b, size_t early_row_b, size_t last_row_b) {
            const auto* sb = static_cast<const uint8_t*>(src_full);
            OPTC_CK(cudaMemcpy2DAsync(dst_e, early_row_b, sb, full_row_b,
                                      early_row_b, static_cast<size_t>(N), cudaMemcpyDeviceToDevice, stream));
            OPTC_CK(cudaMemcpy2DAsync(dst_l, last_row_b, sb + early_row_b, full_row_b,
                                      last_row_b, static_cast<size_t>(N), cudaMemcpyDeviceToDevice, stream));
        };

        if (dmtp_fc_.is_nvfp4()) {
            dmtp_fc_early4_.h64.q4 = reinterpret_cast<const uint64_t*>(base + off_e_a);
            dmtp_fc_early4_.h64.s1 = base + off_e_b;
            dmtp_fc_early4_.h64.s2 = dmtp_fc_.h64.s2;
            dmtp_fc_tap4_.h64.q4   = reinterpret_cast<const uint64_t*>(base + off_l_a);
            dmtp_fc_tap4_.h64.s1   = base + off_l_b;
            dmtp_fc_tap4_.h64.s2   = dmtp_fc_.h64.s2;
            split_2d(base + off_e_a, base + off_l_a, dmtp_fc_.h64.q4,
                     static_cast<size_t>(K_full / 16) * sizeof(uint64_t),
                     static_cast<size_t>(K_early / 16) * sizeof(uint64_t),
                     static_cast<size_t>(K_last / 16) * sizeof(uint64_t));
            split_2d(base + off_e_b, base + off_l_b, dmtp_fc_.h64.s1,
                     static_cast<size_t>(K_full / 16),
                     static_cast<size_t>(K_early / 16),
                     static_cast<size_t>(K_last / 16));
        } else if (dmtp_fc_.is_int8()) {
            dmtp_fc_early4_.h64.q8 = reinterpret_cast<const int8_t*>(base + off_e_a);
            dmtp_fc_early4_.h64.sc = reinterpret_cast<const __half*>(base + off_e_b);
            dmtp_fc_tap4_.h64.q8   = reinterpret_cast<const int8_t*>(base + off_l_a);
            dmtp_fc_tap4_.h64.sc   = reinterpret_cast<const __half*>(base + off_l_b);
            split_2d(base + off_e_a, base + off_l_a, dmtp_fc_.h64.q8,
                     static_cast<size_t>(K_full), static_cast<size_t>(K_early), static_cast<size_t>(K_last));
            split_2d(base + off_e_b, base + off_l_b, dmtp_fc_.h64.sc,
                     static_cast<size_t>(K_full / 64) * sizeof(__half),
                     static_cast<size_t>(K_early / 64) * sizeof(__half),
                     static_cast<size_t>(K_last / 64) * sizeof(__half));
        } else if (dmtp_fc_.h64.qlo != nullptr) {
            dmtp_fc_early4_.h64.qlo = reinterpret_cast<const uint32_t*>(base + off_e_a);
            dmtp_fc_early4_.h64.qhi = reinterpret_cast<const uint16_t*>(base + off_e_b);
            dmtp_fc_early4_.h64.sc  = reinterpret_cast<const __half*>(base + off_e_c);
            dmtp_fc_tap4_.h64.qlo   = reinterpret_cast<const uint32_t*>(base + off_l_a);
            dmtp_fc_tap4_.h64.qhi   = reinterpret_cast<const uint16_t*>(base + off_l_b);
            dmtp_fc_tap4_.h64.sc    = reinterpret_cast<const __half*>(base + off_l_c);
            split_2d(base + off_e_a, base + off_l_a, dmtp_fc_.h64.qlo,
                     static_cast<size_t>(K_full / 8) * sizeof(uint32_t),
                     static_cast<size_t>(K_early / 8) * sizeof(uint32_t),
                     static_cast<size_t>(K_last / 8) * sizeof(uint32_t));
            split_2d(base + off_e_b, base + off_l_b, dmtp_fc_.h64.qhi,
                     static_cast<size_t>(K_full / 8) * sizeof(uint16_t),
                     static_cast<size_t>(K_early / 8) * sizeof(uint16_t),
                     static_cast<size_t>(K_last / 8) * sizeof(uint16_t));
            split_2d(base + off_e_c, base + off_l_c, dmtp_fc_.h64.sc,
                     static_cast<size_t>(K_full / 64) * sizeof(__half),
                     static_cast<size_t>(K_early / 64) * sizeof(__half),
                     static_cast<size_t>(K_last / 64) * sizeof(__half));
        } else {
            dmtp_fc_early4_.bf16 = reinterpret_cast<const __nv_bfloat16*>(base + off_e_a);
            dmtp_fc_tap4_.bf16   = reinterpret_cast<const __nv_bfloat16*>(base + off_l_a);
            split_2d(base + off_e_a, base + off_l_a, dmtp_fc_.bf16,
                     static_cast<size_t>(K_full) * sizeof(__nv_bfloat16),
                     static_cast<size_t>(K_early) * sizeof(__nv_bfloat16),
                     static_cast<size_t>(K_last) * sizeof(__nv_bfloat16));
        }
        early_tap4_ready_ = true;
        return true;
    }

    // 100% read-only & CUDA-Graph-safe pre-projection of taps 0..3 invoked on target `st_early_tap4`
    // right after L30/L31 tap capture, overlapping L31..39 and strictly fencing BEFORE LM_HEAD!
    void early_tap4_precompute(
        const __nv_bfloat16* d_taps_5xTxH, // [5, T, H] (taps 0..3 already populated!)
        int32_t T,
        cudaStream_t stream
    ) {
        if (!early_tap4_ready_ || T <= 0 || T > early_tap4_max_T() || d_taps_5xTxH == nullptr) return;
        const int32_t n_early = dmtp_n_taps - 1;
        dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(n_early)), 256, 0, stream>>>(
            d_taps_5xTxH, d_early4_feat_, T, T, n_early, H);
        run_linear_(d_early4_feat_, dmtp_fc_early4_, d_early4_out_, T, stream, LinearScratchSlot::Taps);
    }

    // Fallback materializer for non-verify boundaries (prefill/SAM/T=1) so `draft_graph` never reads stale scratch!
    void precompute_early4_from_taps(
        const __nv_bfloat16* d_taps_5xTxH,
        __nv_bfloat16*       dst_early4_out,
        __nv_bfloat16*       dst_tap4,
        int32_t T,
        int32_t tap_T,
        cudaStream_t stream
    ) {
        if (!early_tap4_ready_ || T <= 0 || d_taps_5xTxH == nullptr || dst_early4_out == nullptr || dst_tap4 == nullptr) return;
        const int32_t eff_tap_T = (tap_T > 0) ? tap_T : T;
        const int32_t n_early   = dmtp_n_taps - 1;
        constexpr int32_t kChunk = 32;
        for (int32_t off = 0; off < T; off += kChunk) {
            const int32_t tc = std::min(kChunk, T - off);
            dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(tc), static_cast<unsigned>(n_early)), 256, 0, stream>>>(
                d_taps_5xTxH + static_cast<int64_t>(off) * H,
                d_early4_feat_, tc, eff_tap_T, n_early, H);
            run_linear_(d_early4_feat_, dmtp_fc_early4_, dst_early4_out + static_cast<size_t>(off) * H,
                        tc, stream, LinearScratchSlot::Main);
            OPTC_CK(cudaMemcpyAsync(
                dst_tap4 + static_cast<size_t>(off) * H,
                d_taps_5xTxH + (static_cast<int64_t>(n_early) * eff_tap_T + off) * H,
                static_cast<size_t>(tc) * H * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
    }

    // Flush precomputed `d_early4_out + d_tap4` directly into 5L DMTP KV caches (e.g., SAM hit boundary).
    void ingest_early4_and_tap4(
        const __nv_bfloat16* d_early4_out,
        const __nv_bfloat16* d_tap4,
        int32_t T,
        int32_t pos0_host,
        cudaStream_t stream,
        bool skip_swa = false
    ) {
        if (!early_tap4_ready_ || T <= 0 || d_early4_out == nullptr || d_tap4 == nullptr) return;
        fence_ckpt_full_on(stream);
        constexpr int32_t kMaxChunkT = 256;
        for (int32_t off = 0; off < T; off += kMaxChunkT) {
            const int32_t tc = std::min(kMaxChunkT, T - off);
            run_linear_(d_tap4 + static_cast<size_t>(off) * H, dmtp_fc_tap4_, d_dmtp_ctx_, tc, stream, LinearScratchSlot::Main);
            dmtp::launch_dmtp_add_rmsnorm_bf16(
                d_early4_out + static_cast<size_t>(off) * H, d_dmtp_ctx_,
                dmtp_hidden_norm_, d_dmtp_ctx_n_, tc, H, rms_norm_eps, stream);
            if (chain2_enabled && d_chain2_last_ctx_n_ != nullptr) {
                dmtp::dmtp_chain2_copy_last_ctx_row_kernel<<<1, 256, 0, stream>>>(
                    d_dmtp_ctx_n_, nullptr, tc - 1, d_chain2_last_ctx_n_, H);
            }
            for (int l = 0; l < dmtp_num_layers; ++l) {
                const bool ring = (l + 1 < dmtp_num_layers);
                if (ring && skip_swa) continue;
                run_linear_(d_dmtp_ctx_n_, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, tc, stream);
                dmtp::launch_dmtp_ctx_kv_write(
                    d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm,
                    nullptr, nullptr, tc, 0, pos0_host + off,
                    ring ? (dmtp::kDmtpRing - 1) : 0x7fffffff,
                    d_dmtp_k_[l], d_dmtp_v_[l], stream,
                    ring ? nullptr : (dmtp_full_fp8 ? d_dmtp_full_scales_ : nullptr));
            }
        }
        cur_kv_len = std::max(cur_kv_len, pos0_host + T);
    }

    // ------------------------------------------------------------------------
    // Wave Y3 (Goal 1a): Target-Tail `aux_stream` Speculative Precompute Hooks
    // ------------------------------------------------------------------------
    static constexpr int tail_spec_max_T() noexcept { return kTailSpecMaxT_; }
    const __nv_bfloat16* spec_dmtp_ctx_n_device() const noexcept { return d_dmtp_ctx_n_spec_; }
    const __nv_bfloat16* spec_mtp_fc_hid_device() const noexcept { return d_mtp_fc_hid_spec_; }

    // 100% read-only & CUDA-Graph-safe speculative scratch pre-computation invoked on engine `st_aux`
    // right after Layer-39 tap capture, concurrently with Target `LM_HEAD + SAMPLE` (~293 us)!
    // NEVER mutates committed KV caches, NEVER allocates, NEVER forks internal sub-streams!
    void tail_spec_precompute(
        const __nv_bfloat16* d_taps_5xTxH, // [dmtp_n_taps, T, H]
        const __nv_bfloat16* d_x_Tx4H,     // [T, 4*H]
        int32_t T,
        cudaStream_t stream
    ) {
        if (T <= 0 || T > kTailSpecMaxT_) return;
        if (d_taps_5xTxH != nullptr && d_dmtp_ctx_n_spec_ != nullptr) {
            dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(dmtp_n_taps)), 256, 0, stream>>>(
                d_taps_5xTxH, d_dmtp_feat_, T, T, dmtp_n_taps, H);
            run_linear_(d_dmtp_feat_, dmtp_fc_, d_dmtp_ctx_, T, stream, LinearScratchSlot::Main);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_dmtp_ctx_, dmtp_hidden_norm_, d_dmtp_ctx_n_spec_, T, H, rms_norm_eps, stream);
        }
        if (d_x_Tx4H != nullptr && d_mtp_fc_hid_spec_ != nullptr) {
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_x_Tx4H, mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, T, 4 * H, rms_norm_eps, stream);
            run_linear_(d_mtp_hid_n_, mtp_.fc_hidden, d_mtp_fc_hid_spec_, T * 4, stream, LinearScratchSlot::Main);
        }
    }

    // Materialize `dst_ctx_n[0..T-1, H]` from raw `d_taps_5xTxH[5, tap_T, H]` on non-overlapped fallback boundaries.
    void precompute_dmtp_ctx_n(
        const __nv_bfloat16* d_taps_5xTxH,
        __nv_bfloat16*       dst_ctx_n_TxH,
        int32_t T,
        int32_t tap_T,
        cudaStream_t stream
    ) {
        if (T <= 0 || d_taps_5xTxH == nullptr || dst_ctx_n_TxH == nullptr) return;
        const int32_t eff_tap_T = (tap_T > 0) ? tap_T : T;
        constexpr int32_t kChunk = 64;
        for (int32_t off = 0; off < T; off += kChunk) {
            const int32_t tc = std::min(kChunk, T - off);
            dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(tc), static_cast<unsigned>(dmtp_n_taps)), 256, 0, stream>>>(
                d_taps_5xTxH + static_cast<int64_t>(off) * H,
                d_dmtp_feat_, tc, eff_tap_T, dmtp_n_taps, H);
            run_linear_(d_dmtp_feat_, dmtp_fc_, d_dmtp_ctx_, tc, stream, LinearScratchSlot::Main);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_dmtp_ctx_, dmtp_hidden_norm_,
                dst_ctx_n_TxH + static_cast<size_t>(off) * H,
                tc, H, rms_norm_eps, stream);
        }
    }

    // Materialize `dst_fc_hid[0..T-1, 4*H]` from raw target `src_x[0..T-1, 4*H]` on cold/non-spec boundaries
    // (prefill end, prefix-cache restore, SAM round, T=1 fallback, think-wrap inject).
    void precompute_mtp_fc_hidden(
        const __nv_bfloat16* src_x_Tx4H,
        __nv_bfloat16*       dst_fc_hid_Tx4H,
        int32_t T,
        cudaStream_t stream
    ) {
        if (T <= 0 || src_x_Tx4H == nullptr || dst_fc_hid_Tx4H == nullptr) return;
        constexpr int32_t kChunk = 64;
        for (int32_t off = 0; off < T; off += kChunk) {
            const int32_t tc = std::min(kChunk, T - off);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                src_x_Tx4H + static_cast<size_t>(off) * 4 * H,
                mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, tc, 4 * H, rms_norm_eps, stream);
            run_linear_(
                d_mtp_hid_n_, mtp_.fc_hidden,
                dst_fc_hid_Tx4H + static_cast<size_t>(off) * 4 * H,
                tc * 4, stream, LinearScratchSlot::Main);
        }
    }

    // Flush precomputed `d_ctx_n[0..T-1, H]` directly into 5L DMTP KV caches (skips repack + fc + hidden_norm).
    void ingest_precomputed_dmtp_ctx_n(
        const __nv_bfloat16* d_ctx_n_TxH,
        int32_t T,
        int32_t pos0_host,
        cudaStream_t stream,
        bool skip_swa = false
    ) {
        if (T <= 0 || d_ctx_n_TxH == nullptr) return;
        fence_ckpt_full_on(stream);
        constexpr int32_t kMaxChunkT = 256;
        for (int32_t off = 0; off < T; off += kMaxChunkT) {
            const int32_t tc = std::min(kMaxChunkT, T - off);
            const __nv_bfloat16* src = d_ctx_n_TxH + static_cast<size_t>(off) * H;
            if (chain2_enabled && d_chain2_last_ctx_n_ != nullptr) {
                dmtp::dmtp_chain2_copy_last_ctx_row_kernel<<<1, 256, 0, stream>>>(
                    src, nullptr, tc - 1, d_chain2_last_ctx_n_, H);
            }
            for (int l = 0; l < dmtp_num_layers; ++l) {
                const bool ring = (l + 1 < dmtp_num_layers);
                if (ring && skip_swa) continue;
                run_linear_(src, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, tc, stream);
                dmtp::launch_dmtp_ctx_kv_write(
                    d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm,
                    nullptr, nullptr, tc, 0, pos0_host + off,
                    ring ? (dmtp::kDmtpRing - 1) : 0x7fffffff,
                    d_dmtp_k_[l], d_dmtp_v_[l], stream,
                    ring ? nullptr : (dmtp_full_fp8 ? d_dmtp_full_scales_ : nullptr));
            }
        }
        cur_kv_len = std::max(cur_kv_len, pos0_host + T);
    }

    // ------------------------------------------------------------------------
    // Draft Step (100% CUDA-Graphable! Zero allocations, zero host sync!):
    //   - Optional verify tap materialize (`d_taps_verify`, `T_taps`, `d_valid_taps`)
    //   - Runs MTP-T1 single-token forward -> `h_mtp` -> T1 top-16 + `dmtp_t1_select` (`drafts_out[0]`)
    //   - Runs `mtp_prefix_conditioner` -> `dmtp_embed_block` -> 5L DMTP B=8 block -> `hc_mixer`
    //   - Runs `rows[1..6]` readout (`32K H64-INT6` + `512` OOV supplement) + `dflash_topk16` +
    //     `dflash_select_candidates` -> writes `d_drafts_out_7[0..6]` (7 total drafts!)
    // ------------------------------------------------------------------------
    void draft_step(
        const __nv_bfloat16*            d_x_pre_mixer_4H, // [1, 4, H] BF16 pre-mixer streams at anchor pos
        const int32_t*                  d_anchor_tok,     // [1] anchor token id (last verified token)
        const int32_t*                  d_pos_mtp,        // [1] position for MTP layer (frontier - 1)
        const int32_t*                  d_pos0_dev,       // [1] base pos for frontier calculation & verify taps
        const int32_t*                  d_add_count_dev,  // nullable [1] accepted count added to pos0 -> frontier
        const uint32_t*                 d_seq_dev,        // nullable [1] RNG sequence sub-index
        const dmtp::DmtpSamplingConfig* d_sampling_cfg,   // nullable -> greedy
        int32_t*                        d_drafts_out_7,   // [7] output draft tokens [T1, T2..T7]
        dmtp::DmtpDraftDist*            d_dists_out_7 = nullptr, // nullable [7]
        cudaStream_t                    stream = nullptr,
        const __nv_bfloat16*            d_taps_verify = nullptr, // nullable [5, T_taps, H]
        int32_t                         T_taps = 0,
        const int32_t*                  d_valid_taps = nullptr,  // nullable [1] valid rows in verify taps
        const __nv_bfloat16*            d_pending_x_all_8x4H = nullptr, // Wave G2b: nullable [8, 4, H] (row 0=anchor, 1..7=pending MTP)
        const int32_t*                  d_mtp_toks_8 = nullptr,         // Wave G2b: nullable [8] ([0]=anchor, [1..7]=pending next toks)
        const int32_t*                  d_mtp_pos_8 = nullptr,          // Wave G2b: nullable [8] ([0]=pos_mtp, [1..7]=pending rel pos)
        const int32_t*                  d_valid_mtp = nullptr,          // Wave G2b: nullable [1] 0..7 valid pending MTP rows
        dmtp::DmtpTreeExtras*           d_tree_extras_out = nullptr,    // Wave G4: nullable tree candidate extras
        int32_t                         block_size_override = 0,        // Wave S2: optional M=8 runtime override on B=16 weights!
        bool                            capture_chain2_bridge = false,  // Arch A probe (OPTC_DMTP_CHAIN2=1 only!)
        bool                            precomputed_tail_spec = false,  // Wave Y3: d_taps_verify is [T_taps, H] ctx_n & d_x is precomputed fc_hidden!
        const __nv_bfloat16*            d_early4_verify = nullptr       // Wave Z8-D1 (Rank 4a): precomputed taps 0..3 proj [T_taps, H]; d_taps_verify is tap4 [T_taps, H]!
    ) {
        const bool use_aux = aux_overlap_enabled && (st_aux_ != nullptr);

        // 0) Optional verify-step DMTP context tap materialization (CUDA-graph safe!)
        //    When `aux_overlap_enabled`, overlaps on dedicated `st_taps_` concurrently with
        //    MTP-T1 + T1 proposal + conditioner + block embed, joining right BEFORE DMTP 5L!
        //    Wave Y3: When `precomputed_tail_spec == true`, `d_taps_verify` already holds `ctx_n[T_taps, H]`
        //    computed on target `st_aux` behind `LM_HEAD + SAMPLE` -> skips repack + 10.5 MB dmtp_fc + hidden_norm!
        //    Wave Z8-D1 (Rank 4a): When `d_early4_verify != nullptr`, taps 0..3 were pre-projected on target
        //    `st_early_tap4` during L31..39 -> runs ONLY 20% `dmtp_fc_tap4_` + fused `add_rmsnorm` (0 repack)!
        bool taps_on_aux = false;
        if (d_taps_verify != nullptr && T_taps > 0) {
            taps_on_aux = aux_overlap_enabled && (st_taps_ != nullptr) && (T_taps <= kMaxTapsScratchT_);
            cudaStream_t taps_st = taps_on_aux ? st_taps_ : stream;
            LinearScratchSlot taps_slot = taps_on_aux ? LinearScratchSlot::Taps : LinearScratchSlot::Main;
            if (taps_on_aux) {
                OPTC_CK(cudaEventRecord(ev_taps_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_taps_, ev_taps_fork_, 0));
            }
            const __nv_bfloat16* ctx_n_src = d_dmtp_ctx_n_;
            if (precomputed_tail_spec) {
                ctx_n_src = d_taps_verify;
            } else if (d_early4_verify != nullptr && early_tap4_ready_) {
                run_linear_(d_taps_verify, dmtp_fc_tap4_, d_dmtp_ctx_, T_taps, taps_st, taps_slot);
                dmtp::launch_dmtp_add_rmsnorm_bf16(
                    d_early4_verify, d_dmtp_ctx_, dmtp_hidden_norm_, d_dmtp_ctx_n_, T_taps, H, rms_norm_eps, taps_st);
            } else {
                dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(T_taps), static_cast<unsigned>(dmtp_n_taps)), 256, 0, taps_st>>>(
                    d_taps_verify, d_dmtp_feat_, T_taps, T_taps, dmtp_n_taps, H);
                run_linear_(d_dmtp_feat_, dmtp_fc_, d_dmtp_ctx_, T_taps, taps_st, taps_slot);
                dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                    d_dmtp_ctx_, dmtp_hidden_norm_, d_dmtp_ctx_n_, T_taps, H, rms_norm_eps, taps_st);
            }
            if (capture_chain2_bridge && chain2_enabled && d_chain2_last_ctx_n_ != nullptr) {
                dmtp::dmtp_chain2_copy_last_ctx_row_kernel<<<1, 256, 0, taps_st>>>(
                    ctx_n_src, d_valid_taps, T_taps - 1, d_chain2_last_ctx_n_, H);
            }
            for (int l = 0; l < dmtp_num_layers; ++l) {
                const bool ring = (l + 1 < dmtp_num_layers);
                run_linear_(ctx_n_src, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, T_taps, taps_st, taps_slot);
                dmtp::launch_dmtp_ctx_kv_write(
                    d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm,
                    d_pos0_dev, d_valid_taps, T_taps, 0, 0,
                    ring ? (dmtp::kDmtpRing - 1) : 0x7fffffff,
                    d_dmtp_k_[l], d_dmtp_v_[l], taps_st,
                    ring ? nullptr : (dmtp_full_fp8 ? d_dmtp_full_scales_ : nullptr));
            }
            if (taps_on_aux) {
                OPTC_CK(cudaEventRecord(ev_taps_done_, st_taps_));
            }
        }

        // 1) Run MTP-T1 single-token forward -> `d_h_mtp_` [1, H]
        //    (Wave G2b: when `d_pending_x_all_8x4H` & `d_valid_mtp` are provided, batches up to 7 pending
        //     intermediate MTP-KV rows with row-0 anchor in ONE shared-weight front-end pass inside the graph!)
        if (d_pending_x_all_8x4H != nullptr && d_mtp_toks_8 != nullptr &&
            d_mtp_pos_8 != nullptr && d_valid_mtp != nullptr) {
            run_mtp_single_step_batched_(d_pending_x_all_8x4H, d_mtp_toks_8, d_mtp_pos_8, d_valid_mtp, stream, precomputed_tail_spec);
        } else {
            run_mtp_single_step_(d_x_pre_mixer_4H, d_anchor_tok, d_pos_mtp, stream, precomputed_tail_spec);
        }

        // 2+3) Overlap MTP Prefix Conditioner (+ Wave W2 OOV Supp!) (`st_aux_`) || T1 proposal + `dmtp_t1_select` (`stream`)
        const bool w2_head_supp_aux = use_aux && dmtp::dmtp_draft_w2_enabled() &&
                                      has_draft_head && draft_vocab_size > 0 && !draft_head_.is_bf16() &&
                                      (H == dmtp::kHidden) && (target_lm_head_.qlo != nullptr) &&
                                      (((draft_vocab_size + 63) / 64) <= dmtp::kDmtpMaxTopkTiles);
        if (use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            dmtp::launch_mtp_prefix_conditioner(
                d_h_mtp_, dmtp_cond_.norm, dmtp_cond_.down, dmtp_cond_.proj,
                d_cond_norm_, d_cond_r_, d_cond_delta_, H, dmtp_cond_rank, rms_norm_eps, st_aux_);
            if (w2_head_supp_aux) {
                run_draft_head_supp_(d_h_mtp_, 1, st_aux_);
            }
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
        }

        const int B_br = (block_size_override >= 4 && block_size_override <= dmtp_block_size && (block_size_override & 1) == 0)
            ? block_size_override : dmtp_block_size;
        const int eff_scored_slots = B_br - dmtp::kDmtpKnownPrefix;
        const bool use_dual_root = (dmtp_block_size <= dmtp::kDmtpBlock) &&
                                   (d_tree_extras_out != nullptr) && dual_root_enabled && (d_t1_alt_ != nullptr);
        const int n_branches     = use_dual_root ? dmtp::kDmtpMaxBranches : 1;
        const int B_tot          = n_branches * B_br;

        propose_topk16_(d_h_mtp_, 1, d_topk_vals_, d_topk_ids_, stream, w2_head_supp_aux, ev_join_);
        dmtp::launch_dmtp_t1_select(
            d_topk_vals_, d_topk_ids_, d_sampling_cfg, d_pos0_dev, d_add_count_dev, d_seq_dev,
            d_frontier_, d_drafts_out_7, d_dists_out_7, stream,
            use_dual_root ? d_t1_alt_ : nullptr);

        if (use_aux) {
            if (!w2_head_supp_aux) {
                OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
            }
        } else {
            dmtp::launch_mtp_prefix_conditioner(
                d_h_mtp_, dmtp_cond_.norm, dmtp_cond_.down, dmtp_cond_.proj,
                d_cond_norm_, d_cond_r_, d_cond_delta_, H, dmtp_cond_rank, rms_norm_eps, stream);
        }
        const bool w2_prenorm_hc = can_use_w2_prenorm_hc_(B_tot);
        __half* w2_xh16 = w2_prenorm_hc ? reinterpret_cast<__half*>(d_hc_xnorm_) : nullptr;
        float*  w2_xsc  = w2_prenorm_hc ? reinterpret_cast<float*>(d_hc_mdown_)  : nullptr;
        float*  w2_ir   = w2_prenorm_hc ? (w2_xsc + 512)                         : nullptr;
        if (target_embed_ != nullptr) {
            dmtp::launch_dmtp_embed_block<__nv_bfloat16>(
                target_embed_, d_anchor_tok, d_drafts_out_7, d_cond_delta_,
                d_dmtp_S_, B_tot, H, dmtp_mask_base, stream,
                B_br, use_dual_root ? d_t1_alt_ : nullptr,
                w2_prenorm_hc ? dmtp_layers_[0].attn_hc.gamma : nullptr, w2_xh16, w2_xsc, w2_ir, rms_norm_eps);
        } else if (target_vb1_embed_.valid()) {
            const int vb_t = (target_vb1_embed_.n_chunks <= 32) ? 32 : 64;
            kernels::vocab_block::vb1_dmtp_embed_block_kernel<__nv_bfloat16><<<static_cast<unsigned>(B_tot), vb_t, 0, stream>>>(
                target_vb1_embed_, d_anchor_tok, d_drafts_out_7, d_cond_delta_,
                d_dmtp_S_, dmtp_mask_base, B_br, use_dual_root ? d_t1_alt_ : nullptr);
        }

        // Join overlapped DMTP context tap materialization BEFORE DMTP 5L reads DMTP KV!
        if (taps_on_aux) {
            OPTC_CK(cudaStreamWaitEvent(stream, ev_taps_done_, 0));
        }

        // 4) DMTP 5-Layer B=8 (or Wave I3 Dual-Root 2xB=8 = 16 batched!) Hyper-Connection Block Diffusion
        const bool cap_br = capture_chain2_bridge && chain2_enabled && (d_chain2_bridge_k_[0] != nullptr);
        for (int l = 0; l < dmtp_num_layers; ++l) {
            const float* next_gamma = w2_prenorm_hc
                ? ((l + 1 < dmtp_num_layers) ? dmtp_layers_[static_cast<size_t>(l + 1)].attn_hc.gamma : dmtp_hc_mixer_.gamma)
                : nullptr;
            run_dmtp_block_layer_(l, stream, n_branches, B_br, cap_br, w2_prenorm_hc, next_gamma);
        }

        // 5) Final `hc_mixer` -> `d_dmtp_out_` [B_tot, H]
        if (w2_prenorm_hc) {
            dmtp::launch_dmtp_hc_readout_prenorm_w2(
                d_dmtp_S_, dmtp_hc_mixer_.gamma, w2_xh16, w2_xsc, w2_ir,
                dmtp_hc_mixer_.w_down.q8, dmtp_hc_mixer_.w_down.sc,
                dmtp_hc_mixer_.w_up.q8, dmtp_hc_mixer_.w_up.sc, nullptr, nullptr, d_dmtp_out_,
                d_hc_ws_, d_hc_sk_done_, B_tot, H, hc_lowrank, stream);
        } else {
            run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, dmtp_hc_mixer_, nullptr, d_dmtp_out_, B_tot, stream);
        }

        // 6) Scored query slots: [1..eff_scored_slots] for 1-branch (`R=6` for B=8, `R=14` for B=16),
        //    or Dual-Root 2xB=8 packed into `d_dmtp_cin_` (`R=2*eff_scored_slots=12`)!
        const __nv_bfloat16* scored_rows = d_dmtp_out_ + static_cast<size_t>(H);
        const int R = use_dual_root ? (dmtp::kDmtpMaxBranches * eff_scored_slots) : eff_scored_slots;
        if (use_dual_root) {
            dmtp::launch_dmtp_pack_dual_scored_rows(d_dmtp_out_, d_dmtp_cin_, B_br, H, stream, eff_scored_slots);
            scored_rows = d_dmtp_cin_;
        }
        if (use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, R, dmtp_sel_rank, H, st_aux_);
            if (w2_head_supp_aux) {
                run_draft_head_supp_(scored_rows, R, st_aux_);
            }
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
            propose_topk16_(scored_rows, R, d_topk_vals_ + 16, d_topk_ids_ + 16, stream, w2_head_supp_aux, ev_join_);
            if (!w2_head_supp_aux) {
                OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
            }
        } else {
            propose_topk16_(scored_rows, R, d_topk_vals_ + 16, d_topk_ids_ + 16, stream);
            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, R, dmtp_sel_rank, H, stream);
        }
        dmtp::launch_dflash_select_candidates(
            d_topk_vals_ + 16, d_topk_ids_ + 16, d_g_proj_,
            dmtp_sel_.predecessor_codebook, dmtp_sel_.successor_codebook,
            d_drafts_out_7, d_frontier_, d_seq_dev, d_sampling_cfg, eff_scored_slots,
            d_drafts_out_7 + 1,
            d_dists_out_7 ? (d_dists_out_7 + 1) : nullptr,
            stream, /*slot_base=*/1,
            d_tree_extras_out ? d_topk_vals_ : nullptr,
            d_tree_extras_out ? d_topk_ids_  : nullptr,
            d_tree_extras_out,
            d_sel_scores_, d_sel_done_);
        if (use_dual_root) {
            dmtp::launch_dmtp_select_dual_branch1(
                d_topk_vals_ + (1 + eff_scored_slots) * dmtp::kDmtpSelectorTopK,
                d_topk_ids_  + (1 + eff_scored_slots) * dmtp::kDmtpSelectorTopK,
                d_g_proj_    + static_cast<size_t>(eff_scored_slots) * dmtp_sel_rank,
                dmtp_sel_.predecessor_codebook, dmtp_sel_.successor_codebook,
                d_drafts_out_7, d_t1_alt_,
                d_topk_vals_, d_topk_ids_,
                d_frontier_, d_seq_dev, d_sampling_cfg, eff_scored_slots,
                d_tree_extras_out, stream, /*slot_base=*/1);
        }
    }

    // Wave W2: Zero-distortion IN-GRAPH per-stage VSM profiler mirroring `draft_step`!
    // Captures `cudaEventRecord` nodes INSIDE a CUDA Graph (zero WDDM host-launch bubbles!) and runs
    // `iters` Cold-L2 replays with `flush_cb(stream)` before every replay, returning per-stage medians.
    template <typename FlushFn>
    void profile_draft_step_vsm_graph(
        const __nv_bfloat16*            d_x_pre_mixer_4H,
        const int32_t*                  d_anchor_tok,
        const int32_t*                  d_pos_mtp,
        const int32_t*                  d_pos0_dev,
        const int32_t*                  d_add_count_dev,
        const uint32_t*                 d_seq_dev,
        const dmtp::DmtpSamplingConfig* d_sampling_cfg,
        int32_t*                        d_drafts_out,
        dmtp::DmtpDraftDist*            d_dists_out,
        cudaStream_t                    stream,
        FlushFn&&                       flush_cb,
        int                             warmup,
        int                             iters,
        dmtp::DmtpStageVsm&             out_vsm,
        const __nv_bfloat16*            d_taps_verify = nullptr,
        int32_t                         T_taps = 0,
        const int32_t*                  d_valid_taps = nullptr,
        const __nv_bfloat16*            d_pending_x_all_8x4H = nullptr,
        const int32_t*                  d_mtp_toks_8 = nullptr,
        const int32_t*                  d_mtp_pos_8 = nullptr,
        const int32_t*                  d_valid_mtp = nullptr,
        dmtp::DmtpTreeExtras*           d_tree_extras_out = nullptr,
        int32_t                         block_size_override = 0
    ) {
        out_vsm = dmtp::DmtpStageVsm{};
        constexpr int kMaxEv = 128;
        std::array<cudaEvent_t, kMaxEv> ev{};
        for (int i = 0; i < kMaxEv; ++i) OPTC_CK(cudaEventCreate(&ev[i]));

        int ei = 0;
        auto mark = [&]() -> int {
            int id = ei++;
            OPTC_CK(cudaEventRecordWithFlags(ev[id], stream, cudaEventRecordExternal));
            return id;
        };
        auto elapsed_us = [&](int a, int b) -> double {
            float ms = 0.0f;
            OPTC_CK(cudaEventElapsedTime(&ms, ev[a], ev[b]));
            return static_cast<double>(ms) * 1000.0;
        };

        const int B_br = (block_size_override >= 4 && block_size_override <= dmtp_block_size && (block_size_override & 1) == 0)
            ? block_size_override : dmtp_block_size;
        const int eff_scored_slots = B_br - dmtp::kDmtpKnownPrefix;
        const int C_q  = mtp_qsa_q_heads * mtp_qsa_head_dim;
        const int C_kv = mtp_qsa_kv_heads * mtp_qsa_head_dim;

        int e_start = 0, e_taps0 = 0, e_taps1 = 0, e_taps2 = 0;
        int e_m0 = 0, e_m1 = 0, e_m2 = 0, e_m3 = 0, e_m4 = 0, e_m5 = 0, e_m6 = 0;
        int e_t1r = 0, e_t1l = 0, e_t1s = 0, e_t1k = 0, e_t1_done = 0;
        int lay_ev[5][13]{};
        int e_fhc = 0, e_hr = 0, e_hl = 0, e_hs = 0, e_hk = 0, e_gp = 0, e_end = 0;

        auto emit_stages = [&](bool record_ev) {
            ei = 0;
            auto M = [&]() -> int { return record_ev ? mark() : 0; };
            e_start = M();

            // 0) Verify taps -> DMTP KV
            e_taps0 = e_taps1 = e_taps2 = e_start;
            if (d_taps_verify != nullptr && T_taps > 0) {
                e_taps0 = M();
                dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(T_taps), static_cast<unsigned>(dmtp_n_taps)), 256, 0, stream>>>(
                    d_taps_verify, d_dmtp_feat_, T_taps, T_taps, dmtp_n_taps, H);
                run_linear_(d_dmtp_feat_, dmtp_fc_, d_dmtp_ctx_, T_taps, stream, LinearScratchSlot::Main);
                dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                    d_dmtp_ctx_, dmtp_hidden_norm_, d_dmtp_ctx_n_, T_taps, H, rms_norm_eps, stream);
                e_taps1 = M();
                for (int l = 0; l < dmtp_num_layers; ++l) {
                    const bool ring = (l + 1 < dmtp_num_layers);
                    run_linear_(d_dmtp_ctx_n_, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, T_taps, stream, LinearScratchSlot::Main);
                    dmtp::launch_dmtp_ctx_kv_write(
                        d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm,
                        d_pos0_dev, d_valid_taps, T_taps, 0, 0,
                        ring ? (dmtp::kDmtpRing - 1) : 0x7fffffff,
                        d_dmtp_k_[l], d_dmtp_v_[l], stream,
                        ring ? nullptr : (dmtp_full_fp8 ? d_dmtp_full_scales_ : nullptr));
                }
                e_taps2 = M();
            }

            // 1) MTP-T1 (batched or single-row)
            e_m0 = M();
            const bool batched_mtp = (d_pending_x_all_8x4H != nullptr && d_mtp_toks_8 != nullptr &&
                                      d_mtp_pos_8 != nullptr && d_valid_mtp != nullptr);
            const int32_t T_bat  = batched_mtp ? dmtp_block_size : 1;
            const int32_t T_prev = T_bat - 1;
            const __nv_bfloat16* x_fe = batched_mtp ? d_pending_x_all_8x4H : d_x_pre_mixer_4H;
            const int32_t* tok_fe = batched_mtp ? d_mtp_toks_8 : d_anchor_tok;
            const int32_t* pos_fe = batched_mtp ? d_mtp_pos_8 : d_pos_mtp;

            if (target_embed_ != nullptr) {
                dmtp::dmtp_embed_gather_kernel<<<static_cast<unsigned>(T_bat), 256, 0, stream>>>(
                    target_embed_, tok_fe, d_mtp_emb_, T_bat, H);
            } else if (target_vb1_embed_.valid()) {
                kernels::vocab_block::launch_vb1_embed_to_bf16(tok_fe, target_vb1_embed_, d_mtp_emb_, T_bat, stream);
            }
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_mtp_emb_, mtp_.pre_fc_norm_embedding, d_mtp_emb_n_, T_bat, H, rms_norm_eps, stream);
            run_linear_(d_mtp_emb_n_, mtp_.fc_embedding, d_mtp_e_, T_bat, stream, LinearScratchSlot::Main);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                x_fe, mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, T_bat, 4 * H, rms_norm_eps, stream);
            run_linear_(d_mtp_hid_n_, mtp_.fc_hidden, d_mtp_h_, T_bat * 4, stream, LinearScratchSlot::Main,
                        batched_mtp ? d_valid_mtp : nullptr);
            dmtp::launch_mtp_merge_streams<__nv_bfloat16>(d_mtp_h_, d_mtp_e_, d_mtp_X_, T_bat, H, stream);
            run_hc_readout_<false>(d_mtp_X_, nullptr, nullptr, mtp_.attn_hc, d_mtp_inj_, d_mtp_mix_, T_bat, stream);
            e_m1 = M();

            run_linear_(d_mtp_mix_, mtp_.qsa_q_gate, d_mtp_qkv_, 1, stream, LinearScratchSlot::Main);
            run_linear_(d_mtp_mix_, mtp_.qsa_kv, d_mtp_kv_raw_, T_bat, stream, LinearScratchSlot::Main);
            kernels::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<
                dim3(1u, static_cast<unsigned>(mtp_qsa_q_heads + mtp_qsa_kv_heads)), 256, 0, stream>>>(
                d_mtp_qkv_, d_mtp_kv_raw_, d_mtp_q_, mtp_.qsa_q_norm, mtp_.qsa_k_norm,
                nullptr, nullptr, d_mtp_kv_k8v8_, d_mtp_kv_sc_, d_mtp_page_table_, pos_fe,
                1, mtp_qsa_q_heads, mtp_qsa_kv_heads, rope_theta, rms_norm_eps, nullptr);
            if (batched_mtp && T_prev > 0) {
                dmtp::dmtp_mtp_kv_only_scatter_k8v8_kernel<256, 64><<<
                    dim3(static_cast<unsigned>(T_prev), static_cast<unsigned>(mtp_qsa_kv_heads)), 256, 0, stream>>>(
                    d_mtp_kv_raw_ + 2 * C_kv, mtp_.qsa_k_norm, d_mtp_kv_k8v8_, d_mtp_kv_sc_,
                    d_mtp_page_table_, pos_fe + 1, T_prev, mtp_qsa_kv_heads, rope_theta, rms_norm_eps, d_valid_mtp);
            }
            if (mtp_.qsa_idx_qk != nullptr) {
                const int N_qk = (mtp_idx_n_heads + 1) * mtp_idx_head_dim;
                run_mtp_idx_qk_proj_(d_mtp_mix_, mtp_.qsa_idx_qk, d_mtp_idx_qk_, T_bat, mtp_idx_n_heads, mtp_idx_head_dim, stream);
                kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<
                    dim3(1u, static_cast<unsigned>(mtp_idx_n_heads + 1)), 128, 0, stream>>>(
                    d_mtp_idx_qk_, mtp_.qsa_idx_qn, pos_fe, d_mtp_idx_qi8_, d_mtp_idx_qsc_,
                    d_mtp_idx_k_raw_, 1, mtp_idx_n_heads, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
                if (batched_mtp && T_prev > 0) {
                    dmtp::dmtp_mtp_idx_k_store_kernel<128><<<static_cast<unsigned>(T_prev), 128, 0, stream>>>(
                        d_mtp_idx_qk_ + N_qk, pos_fe + 1, d_mtp_idx_k_raw_, T_prev,
                        N_qk, mtp_idx_n_heads * mtp_idx_head_dim, mtp_raw_ring_mask, d_valid_mtp);
                    const unsigned kMaxBlks = static_cast<unsigned>((T_bat + 7) / 4);
                    dmtp::dmtp_mtp_idx_pack_blocks_step_kernel<128, 64><<<kMaxBlks, 128, 0, stream>>>(
                        d_mtp_idx_k_raw_, mtp_.qsa_idx_kn, pos_fe, d_valid_mtp,
                        d_mtp_idx_k_i8_, d_mtp_idx_k_sc_, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
                } else {
                    kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<2u, 128, 0, stream>>>(
                        d_mtp_idx_k_raw_, mtp_.qsa_idx_kn, pos_fe, d_mtp_idx_k_i8_, d_mtp_idx_k_sc_,
                        1, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
                }
            }
            e_m2 = M();

            const int B_budget = mtp_idx_budget / 4;
            const int32_t* sparse_ptr = nullptr;
            if (mtp_.qsa_idx_qk != nullptr && max_blocks > B_budget) {
                kernels::launch_qsa_rows_int8_fp16(
                    d_mtp_idx_qi8_, d_mtp_idx_qsc_, d_mtp_idx_k_i8_, d_mtp_idx_k_sc_,
                    d_mtp_idx_sc_, 1, max_blocks, mtp_idx_head_dim, stream, pos_fe);
                kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                    d_mtp_idx_sc_, pos_fe, d_mtp_sparse_, 1, max_blocks, B_budget, stream, /*sort=*/false);
                sparse_ptr = d_mtp_sparse_;
            }
            kernels::launch_qsa_flash_decode_k8v8(
                d_mtp_q_, reinterpret_cast<const uint32_t*>(d_mtp_kv_k8v8_), d_mtp_kv_sc_,
                d_mtp_page_table_, pos_fe, sparse_ptr, B_budget,
                d_mtp_qkv_ + C_q, d_mtp_pm_, d_mtp_pl_, d_mtp_po_,
                d_mtp_attn_, 1, mtp_qsa_q_heads, mtp_qsa_kv_heads, /*fuse_h64_rot=*/false, stream, 2 * C_q, nullptr);
            run_linear_(d_mtp_attn_, mtp_.qsa_o_proj, d_mtp_y_, 1, stream);
            e_m3 = M();

            run_hc_readout_<true>(d_mtp_X_, d_mtp_y_, d_mtp_inj_, mtp_.mlp_hc, d_mtp_inj_alt_, d_mtp_mix_, 1, stream);
            e_m4 = M();

            run_linear_(d_mtp_mix_, mtp_.shared_gate_up, d_mtp_sh_gu_, 1, stream, LinearScratchSlot::Main);
            dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((mtp_shared_inter + 255) / 256), 256, 0, stream>>>(
                d_mtp_sh_gu_, d_mtp_sh_sw_, 1, mtp_shared_inter);
            run_linear_(d_mtp_sh_sw_, mtp_.shared_down, d_mtp_sh_y_, 1, stream, LinearScratchSlot::Main);
            kernels::launch_router_topk_sort_fast_t1(
                d_mtp_mix_, mtp_.moe.w_gate, d_mtp_rlogits_, d_mtp_raw_exp_, d_mtp_raw_w_,
                d_mtp_u_active_, d_mtp_act_exp_, d_mtp_tok_off_, d_mtp_tok_ids_, d_mtp_tok_wts_, d_mtp_slot_map_,
                1, H, mtp_n_experts, mtp_top_k, stream);
            kernels::launch_moe_nvfp4_fused_shared_hc_t1(
                d_mtp_mix_,
                mtp_.moe.wg_q4, mtp_.moe.wg_s1, mtp_.moe.wg_s2,
                mtp_.moe.wu_q4, mtp_.moe.wu_s1, mtp_.moe.wu_s2,
                mtp_.moe.wd_q4, mtp_.moe.wd_s1, mtp_.moe.wd_s2,
                d_mtp_act_exp_, d_mtp_tok_off_, d_mtp_tok_ids_, d_mtp_tok_wts_,
                d_mtp_moe_mid_, d_mtp_sh_y_, mtp_.shared_expert_gate, d_mtp_inj_alt_, d_mtp_X_,
                mtp_top_k, H, mtp_moe_inter, stream, d_mtp_u_active_);
            e_m5 = M();

            run_hc_readout_<false>(d_mtp_X_, nullptr, nullptr, mtp_.final_hc, nullptr, d_h_mtp_, 1, stream);
            e_m6 = M();

            // T1 head breakdown (uses exact active propose_topk16_ sub-stages!)
            e_t1r = e_t1l = e_t1s = e_t1k = e_m6;
            const bool use_w2_head = dmtp::dmtp_draft_w2_enabled() &&
                                     has_draft_head && draft_vocab_size > 0 && !draft_head_.is_bf16() &&
                                     (H == dmtp::kHidden) && (((draft_vocab_size + 63) / 64) <= dmtp::kDmtpMaxTopkTiles);
            if (use_w2_head) {
                e_t1r = M(); // Inline WHT64 -> 0 us separate rotate!
                const int32_t n_tiles = std::min<int32_t>(512, std::max<int32_t>(1, (draft_vocab_size + 7) / 8));
                dmtp::dmtp_h64_int6_head_t1_topk16_w2_kernel<<<static_cast<unsigned>(n_tiles), 256, 0, stream>>>(
                    d_h_mtp_, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                    d_topk_ws_, draft_vocab_size);
                e_t1l = M();
                const float* supp_l = nullptr; const int32_t* supp_i = nullptr; const int32_t* supp_c = nullptr;
                if (target_lm_head_.qlo != nullptr) {
                    run_draft_head_supp_(d_h_mtp_, 1, stream);
                    supp_l = d_supp_logits_; supp_i = d_supp_ids_; supp_c = d_supp_count_;
                }
                e_t1s = M();
                dmtp::launch_dflash_topk16_stage2_nblk(
                    d_topk_ws_, 1, n_tiles, d_draft_vocab_ids_,
                    d_topk_vals_, d_topk_ids_, stream, supp_l, supp_i, supp_c);
                e_t1k = M();
            } else if (has_draft_head && draft_vocab_size > 0 && !draft_head_.is_bf16()) {
                dmtp::dmtp_h64_rotate_bf16_to_fp16_kernel<<<1u, 256, 0, stream>>>(d_h_mtp_, d_head_xrot_, 1, H);
                e_t1r = M();
                run_draft_head_logits_(d_head_xrot_, 1, stream);
                e_t1l = M();
                const float* supp_l = nullptr; const int32_t* supp_i = nullptr; const int32_t* supp_c = nullptr;
                if (target_lm_head_.qlo != nullptr) {
                    run_draft_head_supp_(d_h_mtp_, 1, stream);
                    supp_l = d_supp_logits_; supp_i = d_supp_ids_; supp_c = d_supp_count_;
                }
                e_t1s = M();
                dmtp::launch_dflash_topk16(
                    d_head_logits_, 1, draft_vocab_size, d_draft_vocab_ids_,
                    d_topk_ws_, d_topk_vals_, d_topk_ids_, stream, supp_l, supp_i, supp_c);
                e_t1k = M();
            } else {
                propose_topk16_(d_h_mtp_, 1, d_topk_vals_, d_topk_ids_, stream);
                e_t1r = e_t1l = e_t1s = e_t1k = M();
            }

            dmtp::launch_dmtp_t1_select(
                d_topk_vals_, d_topk_ids_, d_sampling_cfg, d_pos0_dev, d_add_count_dev, d_seq_dev,
                d_frontier_, d_drafts_out, d_dists_out, stream, nullptr);
            dmtp::launch_mtp_prefix_conditioner(
                d_h_mtp_, dmtp_cond_.norm, dmtp_cond_.down, dmtp_cond_.proj,
                d_cond_norm_, d_cond_r_, d_cond_delta_, H, dmtp_cond_rank, rms_norm_eps, stream);
            const bool w2_prenorm_hc = can_use_w2_prenorm_hc_(B_br);
            __half* w2_xh16 = w2_prenorm_hc ? reinterpret_cast<__half*>(d_hc_xnorm_) : nullptr;
            float*  w2_xsc  = w2_prenorm_hc ? reinterpret_cast<float*>(d_hc_mdown_)  : nullptr;
            float*  w2_ir   = w2_prenorm_hc ? (w2_xsc + 512)                         : nullptr;
            if (target_embed_ != nullptr) {
                dmtp::launch_dmtp_embed_block<__nv_bfloat16>(
                    target_embed_, d_anchor_tok, d_drafts_out, d_cond_delta_,
                    d_dmtp_S_, B_br, H, dmtp_mask_base, stream, B_br, nullptr,
                    w2_prenorm_hc ? dmtp_layers_[0].attn_hc.gamma : nullptr, w2_xh16, w2_xsc, w2_ir, rms_norm_eps);
            } else if (target_vb1_embed_.valid()) {
                const int vb_t = (target_vb1_embed_.n_chunks <= 32) ? 32 : 64;
                kernels::vocab_block::vb1_dmtp_embed_block_kernel<__nv_bfloat16><<<static_cast<unsigned>(B_br), vb_t, 0, stream>>>(
                    target_vb1_embed_, d_anchor_tok, d_drafts_out, d_cond_delta_,
                    d_dmtp_S_, dmtp_mask_base, B_br, nullptr);
            }
            e_t1_done = M();

            // 2) 5L DMTP per-op breakdown
            for (int l = 0; l < dmtp_num_layers; ++l) {
                const auto& L = dmtp_layers_[static_cast<size_t>(l)];
                const bool full = (l + 1 == dmtp_num_layers);
                const float* next_gamma = w2_prenorm_hc
                    ? ((l + 1 < dmtp_num_layers) ? dmtp_layers_[static_cast<size_t>(l + 1)].attn_hc.gamma : dmtp_hc_mixer_.gamma)
                    : nullptr;
                lay_ev[l][0] = M();
                if (w2_prenorm_hc) {
                    dmtp::launch_dmtp_hc_readout_prenorm_w2(
                        d_dmtp_S_, L.attn_hc.gamma, w2_xh16, w2_xsc, w2_ir,
                        L.attn_hc.w_down.q8, L.attn_hc.w_down.sc,
                        L.attn_hc.w_up.q8, L.attn_hc.w_up.sc, L.attn_hc.w_inj, d_dmtp_inj_, d_dmtp_m_,
                        d_hc_ws_, d_hc_sk_done_, B_br, H, hc_lowrank, stream);
                } else {
                    run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, L.attn_hc, d_dmtp_inj_, d_dmtp_m_, B_br, stream);
                }
                lay_ev[l][1] = M();
                run_linear_(d_dmtp_m_, L.attention_conv.kernel_projection, d_dmtp_cproj_, B_br, stream);
                dmtp::launch_dflash_conv_prepare(d_dmtp_m_, d_dmtp_cproj_, L.attention_conv.base_kernel, d_dmtp_cin_, B_br, H, stream, B_br);
                lay_ev[l][2] = M();
                run_linear_(d_dmtp_cin_, L.qkvg, d_dmtp_qkvg_, B_br, stream);
                lay_ev[l][3] = M();
                dmtp::launch_dmtp_qk_norm_rope(d_dmtp_qkvg_, L.q_norm, L.k_norm, d_frontier_, B_br, d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_, stream, B_br);
                lay_ev[l][4] = M();
                const int32_t l4_qsa_blks = (full && mtp_.qsa_idx_qk != nullptr && max_blocks > (mtp_idx_budget / 4))
                    ? (mtp_idx_budget / 4) : 0;
                dmtp::launch_dmtp_attention(
                    d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_,
                    d_dmtp_k_[static_cast<size_t>(l)], d_dmtp_v_[static_cast<size_t>(l)],
                    d_frontier_, B_br,
                    full ? -1 : dmtp::kDmtpRing,
                    full ? 0x7fffffff : (dmtp::kDmtpRing - 1),
                    full ? dmtp::kDmtpFullSplits : dmtp::kDmtpSwaSplits,
                    d_dmtp_qkvg_, d_dmtp_attn_, d_dmtp_attn_ws_, stream,
                    (full && dmtp_full_fp8) ? d_dmtp_full_scales_ : nullptr, B_br,
                    l4_qsa_blks > 0 ? d_mtp_sparse_ : nullptr, l4_qsa_blks);
                lay_ev[l][5] = M();
                run_linear_(d_dmtp_attn_, L.o_proj, d_dmtp_sub_, B_br, stream);
                lay_ev[l][6] = M();
                dmtp::launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
                    d_dmtp_sub_, d_dmtp_cproj_, L.attention_conv.base_kernel,
                    d_dmtp_inj_, dmtp_clip_attn, d_dmtp_S_, B_br, H, stream, B_br,
                    w2_prenorm_hc ? L.mlp_hc.gamma : nullptr, w2_xh16, w2_xsc, w2_ir, rms_norm_eps);
                lay_ev[l][7] = M();
                if (w2_prenorm_hc) {
                    dmtp::launch_dmtp_hc_readout_prenorm_w2(
                        d_dmtp_S_, L.mlp_hc.gamma, w2_xh16, w2_xsc, w2_ir,
                        L.mlp_hc.w_down.q8, L.mlp_hc.w_down.sc,
                        L.mlp_hc.w_up.q8, L.mlp_hc.w_up.sc, L.mlp_hc.w_inj, d_dmtp_inj_, d_dmtp_m_,
                        d_hc_ws_, d_hc_sk_done_, B_br, H, hc_lowrank, stream);
                } else {
                    run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, L.mlp_hc, d_dmtp_inj_, d_dmtp_m_, B_br, stream);
                }
                lay_ev[l][8] = M();
                run_linear_(d_dmtp_m_, L.mlp_conv.kernel_projection, d_dmtp_cproj_, B_br, stream);
                dmtp::launch_dflash_conv_prepare(d_dmtp_m_, d_dmtp_cproj_, L.mlp_conv.base_kernel, d_dmtp_cin_, B_br, H, stream, B_br);
                lay_ev[l][9] = M();
                run_linear_(d_dmtp_cin_, L.gate_up, d_dmtp_mlp_gu_, B_br, stream);
                dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((B_br * dmtp::kDmtpInter + 255) / 256), 256, 0, stream>>>(
                    d_dmtp_mlp_gu_, d_dmtp_mlp_h_, B_br, dmtp::kDmtpInter);
                run_linear_(d_dmtp_mlp_h_, L.down_proj, d_dmtp_sub_, B_br, stream);
                lay_ev[l][10] = M();
                dmtp::launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
                    d_dmtp_sub_, d_dmtp_cproj_, L.mlp_conv.base_kernel,
                    d_dmtp_inj_, dmtp_clip_mlp, d_dmtp_S_, B_br, H, stream, B_br,
                    next_gamma, w2_xh16, w2_xsc, w2_ir, rms_norm_eps);
                lay_ev[l][11] = M();
            }
            if (w2_prenorm_hc) {
                dmtp::launch_dmtp_hc_readout_prenorm_w2(
                    d_dmtp_S_, dmtp_hc_mixer_.gamma, w2_xh16, w2_xsc, w2_ir,
                    dmtp_hc_mixer_.w_down.q8, dmtp_hc_mixer_.w_down.sc,
                    dmtp_hc_mixer_.w_up.q8, dmtp_hc_mixer_.w_up.sc, nullptr, nullptr, d_dmtp_out_,
                    d_hc_ws_, d_hc_sk_done_, B_br, H, hc_lowrank, stream);
            } else {
                run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, dmtp_hc_mixer_, nullptr, d_dmtp_out_, B_br, stream);
            }
            e_fhc = M();

            // 3) DMTP LM-Head + Selector
            const __nv_bfloat16* scored_rows = d_dmtp_out_ + static_cast<size_t>(H);
            const int R = eff_scored_slots;
            e_hr = e_hl = e_hs = e_hk = e_fhc;
            if (use_w2_head && R >= 7 && R <= 16) {
                dmtp::dmtp_h64_rotate_bf16_to_fp16_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
                    scored_rows, d_head_xrot_, R, H);
                e_hr = M();
                const int32_t n_tiles = (draft_vocab_size + 127) / 128;
                if (R <= 8) {
                    dmtp::dmtp_h64_int6_head_topk16_tc_w2_kernel<8><<<static_cast<unsigned>(n_tiles), 256, 0, stream>>>(
                        d_head_xrot_, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                        d_topk_ws_, draft_vocab_size, H, R);
                } else {
                    dmtp::dmtp_h64_int6_head_topk16_tc_w2_kernel<16><<<static_cast<unsigned>(n_tiles), 256, 0, stream>>>(
                        d_head_xrot_, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                        d_topk_ws_, draft_vocab_size, H, R);
                }
                e_hl = M();
                const float* supp_l = nullptr; const int32_t* supp_i = nullptr; const int32_t* supp_c = nullptr;
                if (target_lm_head_.qlo != nullptr) {
                    run_draft_head_supp_(scored_rows, R, stream);
                    supp_l = d_supp_logits_; supp_i = d_supp_ids_; supp_c = d_supp_count_;
                }
                e_hs = M();
                dmtp::launch_dflash_topk16_stage2_nblk(
                    d_topk_ws_, R, n_tiles, d_draft_vocab_ids_,
                    d_topk_vals_ + 16, d_topk_ids_ + 16, stream, supp_l, supp_i, supp_c);
                e_hk = M();
            } else if (has_draft_head && draft_vocab_size > 0 && !draft_head_.is_bf16()) {
                dmtp::dmtp_h64_rotate_bf16_to_fp16_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
                    scored_rows, d_head_xrot_, R, H);
                e_hr = M();
                run_draft_head_logits_(d_head_xrot_, R, stream);
                e_hl = M();
                const float* supp_l = nullptr; const int32_t* supp_i = nullptr; const int32_t* supp_c = nullptr;
                if (target_lm_head_.qlo != nullptr) {
                    run_draft_head_supp_(scored_rows, R, stream);
                    supp_l = d_supp_logits_; supp_i = d_supp_ids_; supp_c = d_supp_count_;
                }
                e_hs = M();
                dmtp::launch_dflash_topk16(
                    d_head_logits_, R, draft_vocab_size, d_draft_vocab_ids_,
                    d_topk_ws_, d_topk_vals_ + 16, d_topk_ids_ + 16, stream, supp_l, supp_i, supp_c);
                e_hk = M();
            } else {
                propose_topk16_(scored_rows, R, d_topk_vals_ + 16, d_topk_ids_ + 16, stream);
                e_hr = e_hl = e_hs = e_hk = M();
            }

            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, R, dmtp_sel_rank, H, stream);
            e_gp = M();

            dmtp::launch_dflash_select_candidates(
                d_topk_vals_ + 16, d_topk_ids_ + 16, d_g_proj_,
                dmtp_sel_.predecessor_codebook, dmtp_sel_.successor_codebook,
                d_drafts_out, d_frontier_, d_seq_dev, d_sampling_cfg, eff_scored_slots,
                d_drafts_out + 1,
                d_dists_out ? (d_dists_out + 1) : nullptr,
                stream, /*slot_base=*/1,
                d_tree_extras_out ? d_topk_vals_ : nullptr,
                d_tree_extras_out ? d_topk_ids_  : nullptr,
                d_tree_extras_out,
                d_sel_scores_, d_sel_done_);
            e_end = M();
        };

        // Prime once outside capture
        emit_stages(false);
        OPTC_CK(cudaStreamSynchronize(stream));

        // Capture full staged sequence WITH GPU-side event nodes inside ONE CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_stages(true);
        OPTC_CK(cudaStreamEndCapture(stream, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));

        for (int i = 0; i < warmup; ++i) {
            flush_cb(stream);
            OPTC_CK(cudaGraphLaunch(exec, stream));
        }
        OPTC_CK(cudaStreamSynchronize(stream));

        std::vector<dmtp::DmtpStageVsm> runs;
        runs.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            flush_cb(stream);
            OPTC_CK(cudaGraphLaunch(exec, stream));
            OPTC_CK(cudaStreamSynchronize(stream));
            dmtp::DmtpStageVsm r{};
            if (d_taps_verify != nullptr && T_taps > 0) {
                r.taps_repack_fc_norm_us = elapsed_us(e_taps0, e_taps1);
                r.taps_5l_kv_write_us    = elapsed_us(e_taps1, e_taps2);
            }
            r.mtp_frontend_us        = elapsed_us(e_m0, e_m1);
            r.mtp_qsa_proj_idx_us    = elapsed_us(e_m1, e_m2);
            r.mtp_qsa_attn_o_us      = elapsed_us(e_m2, e_m3);
            r.mtp_mlp_hc_us          = elapsed_us(e_m3, e_m4);
            r.mtp_moe_shared_us      = elapsed_us(e_m4, e_m5);
            r.mtp_final_hc_us        = elapsed_us(e_m5, e_m6);
            r.mtp_t1_head_rot_us     = elapsed_us(e_m6, e_t1r);
            r.mtp_t1_head_logits_us  = elapsed_us(e_t1r, e_t1l);
            r.mtp_t1_head_supp_us    = elapsed_us(e_t1l, e_t1s);
            r.mtp_t1_head_topk_us    = elapsed_us(e_t1s, e_t1k);
            r.mtp_t1_sel_cond_emb_us = elapsed_us(e_t1k, e_t1_done);

            for (int l = 0; l < dmtp_num_layers; ++l) {
                r.dmtp_attn_hc_us        += elapsed_us(lay_ev[l][0], lay_ev[l][1]);
                r.dmtp_attn_conv_prep_us += elapsed_us(lay_ev[l][1], lay_ev[l][2]);
                r.dmtp_qkvg_us           += elapsed_us(lay_ev[l][2], lay_ev[l][3]);
                r.dmtp_qk_norm_rope_us   += elapsed_us(lay_ev[l][3], lay_ev[l][4]);
                if (l + 1 < dmtp_num_layers) {
                    r.dmtp_attn_swa_us   += elapsed_us(lay_ev[l][4], lay_ev[l][5]);
                } else {
                    r.dmtp_attn_full_us  += elapsed_us(lay_ev[l][4], lay_ev[l][5]);
                }
                r.dmtp_o_proj_us         += elapsed_us(lay_ev[l][5], lay_ev[l][6]);
                r.dmtp_attn_conv_fin_us  += elapsed_us(lay_ev[l][6], lay_ev[l][7]);
                r.dmtp_mlp_hc_us         += elapsed_us(lay_ev[l][7], lay_ev[l][8]);
                r.dmtp_mlp_conv_prep_us  += elapsed_us(lay_ev[l][8], lay_ev[l][9]);
                r.dmtp_mlp_gu_sw_dn_us   += elapsed_us(lay_ev[l][9], lay_ev[l][10]);
                r.dmtp_mlp_conv_fin_us   += elapsed_us(lay_ev[l][10], lay_ev[l][11]);
            }
            r.dmtp_final_hc_mixer_us = elapsed_us(lay_ev[dmtp_num_layers - 1][11], e_fhc);
            r.dmtp_head_rot_us       = elapsed_us(e_fhc, e_hr);
            r.dmtp_head_logits_us    = elapsed_us(e_hr, e_hl);
            r.dmtp_head_supp_us      = elapsed_us(e_hl, e_hs);
            r.dmtp_head_topk_us      = elapsed_us(e_hs, e_hk);
            r.dmtp_sel_gproj_us      = elapsed_us(e_hk, e_gp);
            r.dmtp_select_cand_us    = elapsed_us(e_gp, e_end);
            r.total_seq_us           = elapsed_us(e_start, e_end);
            runs.push_back(r);
        }

        auto med = [&](auto getter) -> double {
            std::vector<double> vals;
            vals.reserve(runs.size());
            for (const auto& x : runs) vals.push_back(getter(x));
            std::sort(vals.begin(), vals.end());
            const size_t n = vals.size();
            return (n & 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
        };
        out_vsm.taps_repack_fc_norm_us = med([](const dmtp::DmtpStageVsm& x) { return x.taps_repack_fc_norm_us; });
        out_vsm.taps_5l_kv_write_us    = med([](const dmtp::DmtpStageVsm& x) { return x.taps_5l_kv_write_us; });
        out_vsm.mtp_frontend_us        = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_frontend_us; });
        out_vsm.mtp_qsa_proj_idx_us    = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_qsa_proj_idx_us; });
        out_vsm.mtp_qsa_attn_o_us      = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_qsa_attn_o_us; });
        out_vsm.mtp_mlp_hc_us          = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_mlp_hc_us; });
        out_vsm.mtp_moe_shared_us      = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_moe_shared_us; });
        out_vsm.mtp_final_hc_us        = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_final_hc_us; });
        out_vsm.mtp_t1_head_rot_us     = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_t1_head_rot_us; });
        out_vsm.mtp_t1_head_logits_us  = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_t1_head_logits_us; });
        out_vsm.mtp_t1_head_supp_us    = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_t1_head_supp_us; });
        out_vsm.mtp_t1_head_topk_us    = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_t1_head_topk_us; });
        out_vsm.mtp_t1_sel_cond_emb_us = med([](const dmtp::DmtpStageVsm& x) { return x.mtp_t1_sel_cond_emb_us; });
        out_vsm.dmtp_attn_hc_us        = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_attn_hc_us; });
        out_vsm.dmtp_attn_conv_prep_us = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_attn_conv_prep_us; });
        out_vsm.dmtp_qkvg_us           = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_qkvg_us; });
        out_vsm.dmtp_qk_norm_rope_us   = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_qk_norm_rope_us; });
        out_vsm.dmtp_attn_swa_us       = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_attn_swa_us; });
        out_vsm.dmtp_attn_full_us      = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_attn_full_us; });
        out_vsm.dmtp_o_proj_us         = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_o_proj_us; });
        out_vsm.dmtp_attn_conv_fin_us  = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_attn_conv_fin_us; });
        out_vsm.dmtp_mlp_hc_us         = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_mlp_hc_us; });
        out_vsm.dmtp_mlp_conv_prep_us  = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_mlp_conv_prep_us; });
        out_vsm.dmtp_mlp_gu_sw_dn_us   = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_mlp_gu_sw_dn_us; });
        out_vsm.dmtp_mlp_conv_fin_us   = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_mlp_conv_fin_us; });
        out_vsm.dmtp_final_hc_mixer_us = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_final_hc_mixer_us; });
        out_vsm.dmtp_head_rot_us       = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_head_rot_us; });
        out_vsm.dmtp_head_logits_us    = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_head_logits_us; });
        out_vsm.dmtp_head_supp_us      = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_head_supp_us; });
        out_vsm.dmtp_head_topk_us      = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_head_topk_us; });
        out_vsm.dmtp_sel_gproj_us      = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_sel_gproj_us; });
        out_vsm.dmtp_select_cand_us    = med([](const dmtp::DmtpStageVsm& x) { return x.dmtp_select_cand_us; });
        out_vsm.total_seq_us           = med([](const dmtp::DmtpStageVsm& x) { return x.total_seq_us; });

        OPTC_CK(cudaGraphExecDestroy(exec));
        for (int i = 0; i < kMaxEv; ++i) OPTC_CK(cudaEventDestroy(ev[i]));
    }

    // ------------------------------------------------------------------------
    // Opt-In Architecture A (Zero-Training Probe): Variant 1 Pass 2
    // Prefix-Embedded Block at EXACT `pos = frontier`:
    //   slots[0..k1]     = [anchor, d_1 (+delta), d_2, ..., d_{k1}]
    //   slots[k1+1..B-1] = MASK tokens (position-aligned or prefix-relative)
    // Scores rows `k1 .. B_pass2 - 2` -> writes `d_drafts_inout[k1 .. B_pass2 - 2]`.
    // ------------------------------------------------------------------------
    void draft_step_chain2_v1_pass2(
        const int32_t*                  d_anchor_tok,
        int32_t*                        d_drafts_inout, // [15]: reads [0..k1-1], writes [k1..B_pass2-2]
        dmtp::DmtpDraftDist*            d_dists_inout,  // nullable [15]: writes [k1..B_pass2-2]
        const uint32_t*                 d_seq_dev,
        const dmtp::DmtpSamplingConfig* d_sampling_cfg,
        int32_t                         k1,
        int32_t                         B_pass2,
        bool                            shift_masks = false,
        bool                            apply_delta_s1 = true,
        cudaStream_t                    stream = nullptr
    ) {
        if (!chain2_enabled || target_embed_ == nullptr) return;
        const int32_t eff_B = std::max(4, std::min(B_pass2, dmtp::kDmtpMaxBlock));
        const int32_t n_pass2 = eff_B - 1 - k1;
        if (k1 < 1 || n_pass2 <= 0) return;

        dmtp::dmtp_embed_prefix_block_kernel<__nv_bfloat16><<<static_cast<unsigned>(eff_B), 256, 0, stream>>>(
            target_embed_, d_anchor_tok, d_drafts_inout,
            apply_delta_s1 ? d_cond_delta_ : nullptr,
            d_dmtp_S_, H, vocab_size, dmtp_mask_base, eff_B,
            k1, /*shifted_start=*/-1, apply_delta_s1 ? 1 : 0, shift_masks ? 1 : 0);

        for (int l = 0; l < dmtp_num_layers; ++l) {
            run_dmtp_block_layer_(l, stream, 1, eff_B, false);
        }
        run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, dmtp_hc_mixer_, nullptr, d_dmtp_out_, eff_B, stream);

        const __nv_bfloat16* scored_rows = d_dmtp_out_ + static_cast<size_t>(k1) * H;
        const bool use_aux = aux_overlap_enabled && (st_aux_ != nullptr);
        if (use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, n_pass2, dmtp_sel_rank, H, st_aux_);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
            propose_topk16_(scored_rows, n_pass2, d_topk_vals_ + 16, d_topk_ids_ + 16, stream);
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else {
            propose_topk16_(scored_rows, n_pass2, d_topk_vals_ + 16, d_topk_ids_ + 16, stream);
            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, n_pass2, dmtp_sel_rank, H, stream);
        }
        dmtp::launch_dflash_select_candidates(
            d_topk_vals_ + 16, d_topk_ids_ + 16, d_g_proj_,
            dmtp_sel_.predecessor_codebook, dmtp_sel_.successor_codebook,
            d_drafts_inout + (k1 - 1), d_frontier_, d_seq_dev, d_sampling_cfg, n_pass2,
            d_drafts_inout + k1,
            d_dists_inout ? (d_dists_inout + k1) : nullptr,
            stream, /*slot_base=*/k1,
            nullptr, nullptr, nullptr,
            d_sel_scores_, d_sel_done_);
    }

    // ------------------------------------------------------------------------
    // Opt-In Architecture A (Zero-Training Probe): Variant 2 Pass 2
    // Shifted Block at `pos = frontier + k1 - 1`:
    //   slots[0..1]   = [d_{k1-1}, d_{k1}] (no delta)
    //   slots[2..B-1] = MASK_1..MASK_{B-2}
    // Scores rows `1 .. B_pass2 - 2` -> writes `d_drafts_inout[k1 .. k1 + B_pass2 - 3]`.
    // ------------------------------------------------------------------------
    void draft_step_chain2_v2_pass2(
        const int32_t*                  d_anchor_tok,
        int32_t*                        d_drafts_inout, // [15]: reads [k1-2, k1-1], writes [k1..k1+B_pass2-3]
        dmtp::DmtpDraftDist*            d_dists_inout,  // nullable [15]
        const uint32_t*                 d_seq_dev,
        const dmtp::DmtpSamplingConfig* d_sampling_cfg,
        int32_t                         k1,
        int32_t                         B_pass2,
        Chain2KvMode                    kv_mode = Chain2KvMode::GapSkip,
        bool                            use_tc_attn_direct_kv = false,
        cudaStream_t                    stream = nullptr
    ) {
        if (!chain2_enabled || d_chain2_frontier_ == nullptr || target_embed_ == nullptr) return;
        const int32_t eff_B   = std::max(4, std::min(B_pass2, dmtp::kDmtpMaxBlock));
        const int32_t n_pass2 = eff_B - dmtp::kDmtpKnownPrefix;
        const int32_t gap     = k1 - 1;
        if (k1 < 2 || n_pass2 <= 0 || k1 + n_pass2 > dmtp::kDmtpMaxTotalDrafts) return;

        // 1) Set Pass 2 block start position = frontier + (k1 - 1)
        dmtp::dmtp_chain2_set_frontier_kernel<<<1, 32, 0, stream>>>(d_frontier_, d_chain2_frontier_, gap);

        // 2) Prepare bridge KV for [frontier .. frontier + gap - 1] if requested
        if (kv_mode == Chain2KvMode::Pass1OutHidden && gap > 0) {
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_dmtp_out_, dmtp_hidden_norm_, d_dmtp_ctx_n_, gap, H, rms_norm_eps, stream);
            for (int l = 0; l < dmtp_num_layers; ++l) {
                run_linear_(d_dmtp_ctx_n_, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, gap, stream);
                dmtp::dmtp_chain2_fill_bridge_from_kv_raw_kernel<<<dim3(static_cast<unsigned>(gap), 2 * dmtp::kDmtpKvHeads), 128, 0, stream>>>(
                    d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm, d_frontier_, gap,
                    d_chain2_bridge_k_[static_cast<size_t>(l)], d_chain2_bridge_v_[static_cast<size_t>(l)]);
            }
        } else if (kv_mode == Chain2KvMode::AnchorTapRepeat && gap > 0 && d_chain2_last_ctx_n_ != nullptr) {
            dmtp::dmtp_chain2_repeat_row_kernel<<<static_cast<unsigned>(gap), 256, 0, stream>>>(
                d_chain2_last_ctx_n_, d_dmtp_ctx_n_, gap, H);
            for (int l = 0; l < dmtp_num_layers; ++l) {
                run_linear_(d_dmtp_ctx_n_, dmtp_layers_[static_cast<size_t>(l)].kv_slice, d_dmtp_ctx_kv_, gap, stream);
                dmtp::dmtp_chain2_fill_bridge_from_kv_raw_kernel<<<dim3(static_cast<unsigned>(gap), 2 * dmtp::kDmtpKvHeads), 128, 0, stream>>>(
                    d_dmtp_ctx_kv_, dmtp_layers_[static_cast<size_t>(l)].k_norm, d_frontier_, gap,
                    d_chain2_bridge_k_[static_cast<size_t>(l)], d_chain2_bridge_v_[static_cast<size_t>(l)]);
            }
        }

        // Optional: scatter bridge KV straight into ctx_kv to benchmark exact Blackwell TC attention speed!
        const bool direct_tc = use_tc_attn_direct_kv && (kv_mode != Chain2KvMode::GapSkip) && (gap > 0);
        if (direct_tc) {
            for (int l = 0; l < dmtp_num_layers; ++l) {
                const bool ring = (l + 1 < dmtp_num_layers);
                dmtp::dmtp_chain2_scatter_bridge_to_ctx_kernel<<<dim3(static_cast<unsigned>(gap), 2 * dmtp::kDmtpKvHeads), 128, 0, stream>>>(
                    d_chain2_bridge_k_[static_cast<size_t>(l)], d_chain2_bridge_v_[static_cast<size_t>(l)],
                    d_frontier_, gap, ring ? (dmtp::kDmtpRing - 1) : 0x7fffffff,
                    d_dmtp_k_[static_cast<size_t>(l)], d_dmtp_v_[static_cast<size_t>(l)],
                    ring ? nullptr : (dmtp_full_fp8 ? d_dmtp_full_scales_ : nullptr));
            }
        }

        // 3) Embed shifted block [d_{k1-1}, d_{k1}, MASK_1..MASK_{eff_B-2}]
        dmtp::dmtp_embed_prefix_block_kernel<__nv_bfloat16><<<static_cast<unsigned>(eff_B), 256, 0, stream>>>(
            target_embed_, d_anchor_tok, d_drafts_inout, nullptr,
            d_dmtp_S_, H, vocab_size, dmtp_mask_base, eff_B,
            /*n_known_drafts=*/1, /*shifted_start=*/k1 - 2, /*apply_delta_s1=*/0, /*shift_masks=*/0);

        // 4) Run 5 DMTP layers at shifted position `d_chain2_frontier_`
        for (int l = 0; l < dmtp_num_layers; ++l) {
            const auto& L   = dmtp_layers_[static_cast<size_t>(l)];
            const bool full = (l + 1 == dmtp_num_layers);

            run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, L.attn_hc, d_dmtp_inj_, d_dmtp_m_, eff_B, stream);
            run_linear_(d_dmtp_m_, L.attention_conv.kernel_projection, d_dmtp_cproj_, eff_B, stream);
            dmtp::launch_dflash_conv_prepare(d_dmtp_m_, d_dmtp_cproj_, L.attention_conv.base_kernel, d_dmtp_cin_, eff_B, H, stream, eff_B);
            run_linear_(d_dmtp_cin_, L.qkvg, d_dmtp_qkvg_, eff_B, stream);
            dmtp::launch_dmtp_qk_norm_rope(d_dmtp_qkvg_, L.q_norm, L.k_norm, d_chain2_frontier_, eff_B, d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_, stream, eff_B);

            if (direct_tc) {
                // Keep shifted chain2 Pass-2 on dense L4 (d_mtp_sparse_ corresponds to Pass-1 frontier, not d_chain2_frontier_!)
                dmtp::launch_dmtp_attention(
                    d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_,
                    d_dmtp_k_[static_cast<size_t>(l)], d_dmtp_v_[static_cast<size_t>(l)],
                    d_chain2_frontier_, eff_B,
                    full ? -1 : dmtp::kDmtpRing,
                    full ? 0x7fffffff : (dmtp::kDmtpRing - 1),
                    full ? dmtp::kDmtpFullSplits : dmtp::kDmtpSwaSplits,
                    d_dmtp_qkvg_, d_dmtp_attn_, d_dmtp_attn_ws_, stream,
                    (full && dmtp_full_fp8) ? d_dmtp_full_scales_ : nullptr, eff_B);
            } else {
                const bool use_br = (kv_mode != Chain2KvMode::GapSkip) && (gap > 0);
                dmtp::launch_dmtp_attention_bridge(
                    d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_,
                    d_dmtp_k_[static_cast<size_t>(l)], d_dmtp_v_[static_cast<size_t>(l)],
                    use_br ? d_chain2_bridge_k_[static_cast<size_t>(l)] : nullptr,
                    use_br ? d_chain2_bridge_v_[static_cast<size_t>(l)] : nullptr,
                    d_frontier_, d_chain2_frontier_, eff_B,
                    full ? -1 : dmtp::kDmtpRing,
                    full ? 0x7fffffff : (dmtp::kDmtpRing - 1),
                    full ? dmtp::kDmtpFullSplits : dmtp::kDmtpSwaSplits,
                    d_dmtp_qkvg_, d_dmtp_attn_, d_dmtp_attn_ws_, stream,
                    (full && dmtp_full_fp8) ? d_dmtp_full_scales_ : nullptr);
            }

            run_linear_(d_dmtp_attn_, L.o_proj, d_dmtp_sub_, eff_B, stream);
            dmtp::launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
                d_dmtp_sub_, d_dmtp_cproj_, L.attention_conv.base_kernel,
                d_dmtp_inj_, dmtp_clip_attn, d_dmtp_S_, eff_B, H, stream, eff_B);

            run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, L.mlp_hc, d_dmtp_inj_, d_dmtp_m_, eff_B, stream);
            run_linear_(d_dmtp_m_, L.mlp_conv.kernel_projection, d_dmtp_cproj_, eff_B, stream);
            dmtp::launch_dflash_conv_prepare(d_dmtp_m_, d_dmtp_cproj_, L.mlp_conv.base_kernel, d_dmtp_cin_, eff_B, H, stream, eff_B);
            run_linear_(d_dmtp_cin_, L.gate_up, d_dmtp_mlp_gu_, eff_B, stream);
            dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((eff_B * dmtp::kDmtpInter + 255) / 256), 256, 0, stream>>>(
                d_dmtp_mlp_gu_, d_dmtp_mlp_h_, eff_B, dmtp::kDmtpInter);
            run_linear_(d_dmtp_mlp_h_, L.down_proj, d_dmtp_sub_, eff_B, stream);
            dmtp::launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
                d_dmtp_sub_, d_dmtp_cproj_, L.mlp_conv.base_kernel,
                d_dmtp_inj_, dmtp_clip_mlp, d_dmtp_S_, eff_B, H, stream, eff_B);
        }

        // 5) Final hc_mixer + score rows [1 .. eff_B - 2]
        run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, dmtp_hc_mixer_, nullptr, d_dmtp_out_, eff_B, stream);
        const __nv_bfloat16* scored_rows = d_dmtp_out_ + static_cast<size_t>(H);
        const bool use_aux = aux_overlap_enabled && (st_aux_ != nullptr);
        if (use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, n_pass2, dmtp_sel_rank, H, st_aux_);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
            propose_topk16_(scored_rows, n_pass2, d_topk_vals_ + 16, d_topk_ids_ + 16, stream);
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else {
            propose_topk16_(scored_rows, n_pass2, d_topk_vals_ + 16, d_topk_ids_ + 16, stream);
            dmtp::launch_dmtp_bf16_gemv<true>(
                scored_rows, dmtp_sel_.hidden_projection, d_g_proj_, n_pass2, dmtp_sel_rank, H, stream);
        }
        dmtp::launch_dflash_select_candidates(
            d_topk_vals_ + 16, d_topk_ids_ + 16, d_g_proj_,
            dmtp_sel_.predecessor_codebook, dmtp_sel_.successor_codebook,
            d_drafts_inout + (k1 - 1), d_chain2_frontier_, d_seq_dev, d_sampling_cfg, n_pass2,
            d_drafts_inout + k1,
            d_dists_inout ? (d_dists_inout + k1) : nullptr,
            stream, /*slot_base=*/1,
            nullptr, nullptr, nullptr,
            d_sel_scores_, d_sel_done_);
    }

private:
    // Owned VRAM arena & external frozen target pointers
    std::unique_ptr<StaticVramArena> arena_;
    size_t external_weight_bytes_ = 0;
    bool   oov_initialized_       = false;
    const __nv_bfloat16* target_embed_ = nullptr;
    kernels::vocab_block::VocabBlockV1View target_vb1_embed_{};
    LmHeadInt6View target_lm_head_{};

    // MTP-T1 & DMTP weight views
    dmtp::MtpWeightsView mtp_{};
    dmtp::DmtpLinearView dmtp_fc_{};
    const float*         dmtp_hidden_norm_ = nullptr;
    dmtp::DmtpHcWeights  dmtp_hc_mixer_{};
    std::array<dmtp::DmtpLayerWeights, dmtp::kDmtpLayers> dmtp_layers_{};
    dmtp::DmtpConditionerWeights dmtp_cond_{};
    dmtp::DmtpSelectorWeights    dmtp_sel_{};
    const int32_t*       d_draft_vocab_ids_ = nullptr;
    dmtp::DmtpLinearView draft_head_{};

    // Dedicated MTP-T1 QSA K8V8 + Indexer KV cache
    int32_t* d_mtp_page_table_ = nullptr; // [max_pages]
    uint8_t* d_mtp_kv_k8v8_    = nullptr; // [max_pages, Hkv, 128, 2048]
    float*   d_mtp_kv_sc_      = nullptr; // [max_pages, Hkv, 128, 8]
    float*   d_mtp_idx_k_raw_  = nullptr; // [mtp_raw_ring_cap, D_idx]
    int32_t* d_mtp_idx_k_i8_   = nullptr; // [max_blocks, D_idx/4]
    float*   d_mtp_idx_k_sc_   = nullptr; // [max_blocks]

    // Dedicated DMTP 5L KV caches (`L0..3` SWA-2048 BF16 rings, `L4` full FP8-E4M3 or BF16)
    std::array<__nv_bfloat16*, dmtp::kDmtpLayers> d_dmtp_k_{};
    std::array<__nv_bfloat16*, dmtp::kDmtpLayers> d_dmtp_v_{};
    float* d_dmtp_full_scales_ = nullptr; // [max_ctx, 4] when dmtp_full_fp8

    // Session OOV supplement table (Wave Q3: L1-resident flat bitset)
    dmtp::DmtpOovBitsetFilter oov_filter_;
    int32_t* h_supp_ids_    = nullptr; // pinned [512]
    int32_t* h_supp_count_  = nullptr; // pinned [1]
    int32_t* d_supp_ids_    = nullptr; // [512]
    int32_t* d_supp_count_  = nullptr; // [1]
    float*   d_supp_logits_ = nullptr; // [7, 512]

    // Internal non-blocking aux streams & events for CUDA-Graph-safe concurrent overlap
    cudaStream_t st_aux_           = nullptr;
    cudaEvent_t  ev_fork_          = nullptr;
    cudaEvent_t  ev_join_          = nullptr;
    cudaStream_t st_taps_          = nullptr;
    cudaEvent_t  ev_taps_fork_     = nullptr;
    cudaEvent_t  ev_taps_done_     = nullptr;
    // Wave Z8-S1: Dedicated non-blocking async snapshot save/restore stream & events
    cudaStream_t st_ckpt_          = nullptr;
    cudaEvent_t  ev_ckpt_fork_     = nullptr;
    cudaEvent_t  ev_ckpt_mtp_done_ = nullptr;
    cudaEvent_t  ev_ckpt_done_     = nullptr;
    mutable bool ckpt_mtp_in_flight_  = false;
    mutable bool ckpt_full_in_flight_ = false;

    // Wave Z8-D1 (Rank 4a): Optional split `dmtp.fc` views + scratch (allocated ONLY when OPTC_QWEN4_L35_AUX_OVERLAP=1!)
    dmtp::DmtpLinearView dmtp_fc_early4_{};
    dmtp::DmtpLinearView dmtp_fc_tap4_{};
    void*          d_early4_w_buf_ = nullptr;
    __nv_bfloat16* d_early4_feat_  = nullptr;
    __nv_bfloat16* d_early4_out_   = nullptr;
    bool           early_tap4_ready_ = false;

    void release_early_tap4_() noexcept {
        early_tap4_ready_ = false;
        dmtp_fc_early4_   = dmtp::DmtpLinearView{};
        dmtp_fc_tap4_     = dmtp::DmtpLinearView{};
        d_early4_feat_    = nullptr;
        d_early4_out_     = nullptr;
        if (d_early4_w_buf_) {
            (void)cudaFree(d_early4_w_buf_);
            d_early4_w_buf_ = nullptr;
        }
    }

    void release_host_and_streams_() noexcept {
        if (st_ckpt_)          { (void)cudaStreamSynchronize(st_ckpt_); }
        ckpt_mtp_in_flight_  = false;
        ckpt_full_in_flight_ = false;
        if (ev_ckpt_done_)     { cudaEventDestroy(ev_ckpt_done_);     ev_ckpt_done_     = nullptr; }
        if (ev_ckpt_mtp_done_) { cudaEventDestroy(ev_ckpt_mtp_done_); ev_ckpt_mtp_done_ = nullptr; }
        if (ev_ckpt_fork_)     { cudaEventDestroy(ev_ckpt_fork_);     ev_ckpt_fork_     = nullptr; }
        if (st_ckpt_)          { cudaStreamDestroy(st_ckpt_);         st_ckpt_          = nullptr; }
        if (ev_taps_done_) { cudaEventDestroy(ev_taps_done_); ev_taps_done_ = nullptr; }
        if (ev_taps_fork_) { cudaEventDestroy(ev_taps_fork_); ev_taps_fork_ = nullptr; }
        if (st_taps_)      { cudaStreamDestroy(st_taps_);     st_taps_ = nullptr; }
        if (ev_join_)      { cudaEventDestroy(ev_join_);      ev_join_ = nullptr; }
        if (ev_fork_)      { cudaEventDestroy(ev_fork_);      ev_fork_ = nullptr; }
        if (st_aux_)       { cudaStreamDestroy(st_aux_);      st_aux_ = nullptr; }
        if (h_supp_ids_)   { cudaFreeHost(h_supp_ids_);       h_supp_ids_ = nullptr; }
        if (h_supp_count_) { cudaFreeHost(h_supp_count_);     h_supp_count_ = nullptr; }
    }

    // Scratch workspaces (zero runtime allocations!)
    static constexpr int kMaxChunkT_ = 256;
    __nv_bfloat16* d_mtp_emb_       = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_mtp_emb_n_     = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_mtp_e_         = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_mtp_hid_n_     = nullptr; // [kMaxChunkT, 4*H]
    __nv_bfloat16* d_mtp_h_         = nullptr; // [kMaxChunkT, 4*H]
    __nv_bfloat16* d_mtp_X_         = nullptr; // [kMaxChunkT, 4*H]
    __nv_bfloat16* d_mtp_mix_       = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_mtp_qkv_       = nullptr; // [kMaxChunkT, 2*C_q]
    __nv_bfloat16* d_mtp_kv_raw_    = nullptr; // [kMaxChunkT, 2*C_kv]
    __nv_bfloat16* d_mtp_q_         = nullptr; // [kMaxChunkT, C_q]
    __nv_bfloat16* d_mtp_attn_      = nullptr; // [kMaxChunkT, C_q]
    __nv_bfloat16* d_mtp_y_         = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_mtp_idx_qk_    = nullptr; // [kMaxChunkT, (H_idx+1)*D_idx]
    int32_t*       d_mtp_idx_qi8_   = nullptr; // [kMaxChunkT, H_idx, D_idx/4]
    float*         d_mtp_idx_qsc_   = nullptr; // [kMaxChunkT, H_idx]
    __half*        d_mtp_idx_sc_    = nullptr; // [max_blocks]
    int32_t*       d_mtp_sparse_    = nullptr; // [512]
    float*         d_mtp_pm_        = nullptr; // [16 * 32]
    float*         d_mtp_pl_        = nullptr; // [16 * 32]
    float*         d_mtp_po_        = nullptr; // [16 * 32 * 256]
    float*         d_mtp_inj_       = nullptr; // [kMaxChunkT, 4]
    float*         d_mtp_inj_alt_   = nullptr; // [kMaxChunkT, 4] non-aliasing ping-pong for DO_WB HC!
    __nv_bfloat16* d_mtp_sh_gu_     = nullptr; // [2 * Is]
    __nv_bfloat16* d_mtp_sh_sw_     = nullptr; // [Is]
    __nv_bfloat16* d_mtp_sh_y_      = nullptr; // [H]
    float*         d_mtp_rlogits_   = nullptr; // [256]
    int32_t*       d_mtp_raw_exp_   = nullptr; // [8]
    float*         d_mtp_raw_w_     = nullptr; // [8]
    int32_t*       d_mtp_u_active_  = nullptr; // [1]
    int32_t*       d_mtp_act_exp_   = nullptr; // [8]
    int32_t*       d_mtp_tok_off_   = nullptr; // [9]
    int32_t*       d_mtp_tok_ids_   = nullptr; // [8]
    float*         d_mtp_tok_wts_   = nullptr; // [8]
    int32_t*       d_mtp_slot_map_  = nullptr; // [8]
    __nv_bfloat16* d_mtp_moe_mid_   = nullptr; // [8 * I_moe]
    __nv_bfloat16* d_h_mtp_         = nullptr; // [H]

    // DMTP scratch
    __nv_bfloat16* d_dmtp_feat_     = nullptr; // [kMaxChunkT, 5*H]
    __nv_bfloat16* d_dmtp_ctx_      = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_dmtp_ctx_n_    = nullptr; // [kMaxChunkT, H]
    __nv_bfloat16* d_dmtp_ctx_kv_   = nullptr; // [kMaxChunkT, 2*512]
    // Wave Y3 (Goal 1a): Fixed-address read-only speculative tail scratch (written on target `st_aux` behind LM_HEAD+SAMPLE)
    static constexpr int kTailSpecMaxT_ = 32;
    __nv_bfloat16* d_dmtp_ctx_n_spec_ = nullptr; // [kTailSpecMaxT_, H]
    __nv_bfloat16* d_mtp_fc_hid_spec_ = nullptr; // [kTailSpecMaxT_, 4*H]
    __nv_bfloat16* d_cond_norm_     = nullptr; // [H]
    __nv_bfloat16* d_cond_r_        = nullptr; // [256]
    __nv_bfloat16* d_cond_delta_    = nullptr; // [H]
    __nv_bfloat16* d_dmtp_S_        = nullptr; // [8, 4, H]
    __nv_bfloat16* d_dmtp_m_        = nullptr; // [8, H]
    __nv_bfloat16* d_dmtp_cproj_    = nullptr; // [8, 512]
    __nv_bfloat16* d_dmtp_cin_      = nullptr; // [8, H]
    __nv_bfloat16* d_dmtp_qkvg_     = nullptr; // [8, 9216]
    __nv_bfloat16* d_dmtp_q_        = nullptr; // [8, 4096]
    __nv_bfloat16* d_dmtp_kb_       = nullptr; // [8, 512]
    __nv_bfloat16* d_dmtp_vb_       = nullptr; // [8, 512]
    __nv_bfloat16* d_dmtp_attn_     = nullptr; // [8, 4096]
    __nv_bfloat16* d_dmtp_sub_      = nullptr; // [8, H]
    __nv_bfloat16* d_dmtp_mlp_gu_   = nullptr; // [8, 1024]
    __nv_bfloat16* d_dmtp_mlp_h_    = nullptr; // [8, 512]
    __nv_bfloat16* d_dmtp_out_      = nullptr; // [8, H]
    float*         d_dmtp_inj_      = nullptr; // [8, 4]
    float*         d_dmtp_attn_ws_  = nullptr; // [8, 16, 64, 260]
    float*         d_g_proj_        = nullptr; // [6 or 12, 256]
    int32_t*       d_frontier_      = nullptr; // [1]
    int32_t*       d_t1_alt_        = nullptr; // [1] Wave I3 Branch 1 root token
    __half*        d_head_xrot_     = nullptr; // [8 or 16, H]
    float*         d_head_logits_   = nullptr; // [6 or 12, max(V_draft, V_full)]
    uint64_t*      d_topk_ws_       = nullptr; // [7 or 12, 64, 16]
    float*         d_topk_vals_     = nullptr; // [7 or 13, 16]
    int32_t*       d_topk_ids_      = nullptr; // [7 or 13, 16]
    float*         d_sel_scores_    = nullptr; // [14, 16, 16] Wave S2 Multi-CTA selector L2 scratch (14 KB)
    uint32_t*      d_sel_done_      = nullptr; // [1] Wave S2 Multi-CTA selector self-resetting turnstile

    // Opt-in Architecture A (OPTC_DMTP_CHAIN2=1) scratch (nullptr when OFF -> 0B overhead!)
    std::array<__nv_bfloat16*, dmtp::kDmtpLayers> d_chain2_bridge_k_{};
    std::array<__nv_bfloat16*, dmtp::kDmtpLayers> d_chain2_bridge_v_{};
    __nv_bfloat16* d_chain2_last_ctx_n_ = nullptr;
    int32_t*       d_chain2_frontier_   = nullptr;

    // Shared dense / HC scratch (Main + dedicated non-aliasing Aux & Taps scratch for concurrent streams!)
    static constexpr int kMaxTapsScratchT_ = 32;
    enum class LinearScratchSlot { Main = 0, Aux = 1, Taps = 2 };

    __nv_bfloat16* d_x_rot_         = nullptr; // [kMaxChunkT * 4, max_K_dense]
    uint32_t*      d_mxf4_xq4_      = nullptr;
    uint8_t*       d_mxf4_xs1_      = nullptr;
    float*         d_mxf4_splitk_   = nullptr;
    uint32_t*      d_mxf4_done_     = nullptr;

    __nv_bfloat16* d_x_rot_aux_     = nullptr; // [kMaxChunkT * 4, H]
    uint32_t*      d_mxf4_xq4_aux_  = nullptr;
    uint8_t*       d_mxf4_xs1_aux_  = nullptr;
    float*         d_mxf4_splitk_aux_ = nullptr;
    uint32_t*      d_mxf4_done_aux_ = nullptr;

    __nv_bfloat16* d_x_rot_taps_    = nullptr; // [kMaxTapsScratchT_, 5*H]
    uint32_t*      d_mxf4_xq4_taps_ = nullptr;
    uint8_t*       d_mxf4_xs1_taps_ = nullptr;
    float*         d_mxf4_splitk_taps_ = nullptr;
    uint32_t*      d_mxf4_done_taps_ = nullptr;

    void*          d_hc_ws_         = nullptr;
    uint32_t*      d_hc_sk_done_    = nullptr;
    __nv_bfloat16* d_hc_xnorm_      = nullptr; // [kMaxChunkT, 4*H]
    __nv_bfloat16* d_hc_mdown_      = nullptr; // [kMaxChunkT, R]

    void init_host_and_streams_() {
        release_host_and_streams_();
        OPTC_CK(cudaStreamCreateWithFlags(&st_aux_, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
        OPTC_CK(cudaStreamCreateWithFlags(&st_taps_, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_taps_fork_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_taps_done_, cudaEventDisableTiming));
        OPTC_CK(cudaStreamCreateWithFlags(&st_ckpt_, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ckpt_fork_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ckpt_mtp_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ckpt_done_, cudaEventDisableTiming));
        OPTC_CK(cudaHostAlloc(&h_supp_ids_, static_cast<size_t>(dmtp::kDmtpMaxSupp) * sizeof(int32_t), cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_supp_count_, sizeof(int32_t), cudaHostAllocDefault));
        *h_supp_count_ = 0;
    }

    size_t parse_metadata_and_budget_(
        const OptcReader& rd,
        int max_ctx_tokens,
        const __nv_bfloat16* target_embed_ptr,
        const LmHeadInt6View& target_lm_head_view,
        bool use_full_layer_fp8
    ) {
        const std::string& meta = rd.metadata_json();
        std::string arch;
        if (!dmtp::json_get_string(meta, "arch", arch) || arch != "optc_dmtp_v1") {
            throw std::runtime_error("OptcDmtpDrafter::load: expected arch=\"optc_dmtp_v1\", got \"" + arch + "\"");
        }

        dmtp::json_get_int(meta, "hidden_size", H);
        dmtp::json_get_int(meta, "vocab_size", vocab_size);
        dmtp::json_get_int(meta, "hc_lowrank", hc_lowrank);
        dmtp::json_get_float(meta, "rms_norm_eps", rms_norm_eps);
        dmtp::json_get_float(meta, "rope_theta", rope_theta);

        dmtp::json_get_int(meta, "mtp_n_experts", mtp_n_experts);
        dmtp::json_get_int(meta, "mtp_top_k", mtp_top_k);
        dmtp::json_get_int(meta, "mtp_moe_intermediate", mtp_moe_inter);
        dmtp::json_get_int(meta, "mtp_shared_intermediate", mtp_shared_inter);
        dmtp::json_get_int(meta, "mtp_qsa_q_heads", mtp_qsa_q_heads);
        dmtp::json_get_int(meta, "mtp_qsa_kv_heads", mtp_qsa_kv_heads);
        dmtp::json_get_int(meta, "mtp_qsa_head_dim", mtp_qsa_head_dim);
        dmtp::json_get_int(meta, "mtp_idx_n_heads", mtp_idx_n_heads);
        dmtp::json_get_int(meta, "mtp_idx_head_dim", mtp_idx_head_dim);
        dmtp::json_get_int(meta, "mtp_idx_budget", mtp_idx_budget);

        dmtp::json_get_int(meta, "dmtp_num_layers", dmtp_num_layers);
        dmtp::json_get_int(meta, "dmtp_n_taps", dmtp_n_taps);
        dmtp::json_get_int(meta, "dmtp_block_size", dmtp_block_size);
        if (dmtp_block_size < 4 || dmtp_block_size > dmtp::kDmtpMaxBlock || (dmtp_block_size & 1) != 0) {
            throw std::runtime_error(
                "OptcDmtpDrafter::load: unsupported dmtp_block_size=" + std::to_string(dmtp_block_size) +
                " (must be even and in [4, " + std::to_string(dmtp::kDmtpMaxBlock) + "])");
        }
        dmtp_scored_slots = dmtp_block_size - dmtp::kDmtpKnownPrefix;
        dmtp_total_drafts = dmtp_block_size - 1;
        has_target_layer_ids = dmtp::json_get_int_array<dmtp::kDmtpTaps>(meta, "target_layer_ids", target_layer_ids);
        if (!has_target_layer_ids) {
            target_layer_ids = {0, 10, 20, 30, 39};
        }
        dmtp::json_get_int(meta, "dmtp_mask_token_id", dmtp_mask_base);
        dmtp::json_get_int(meta, "dmtp_conditioner_rank", dmtp_cond_rank);
        dmtp::json_get_int(meta, "dmtp_selector_rank", dmtp_sel_rank);
        dmtp::json_get_float(meta, "dmtp_clip_attn_output", dmtp_clip_attn);
        dmtp::json_get_float(meta, "dmtp_clip_mlp_output", dmtp_clip_mlp);
        int has_dh_i = 0;
        dmtp::json_get_int(meta, "has_draft_head", has_dh_i);
        dmtp::json_get_int(meta, "draft_vocab_size", draft_vocab_size);
        has_draft_head = (has_dh_i != 0) && rd.has("dmtp.draft_vocab_ids");

        target_embed_   = target_embed_ptr;
        target_lm_head_ = target_lm_head_view;
        dmtp_full_fp8   = use_full_layer_fp8;

        int eff_ctx_tokens = max_ctx_tokens;
        const int env_max_kv = dmtp::dmtp_max_kv_env();
        if (env_max_kv > 0) {
            eff_ctx_tokens = std::min(eff_ctx_tokens, env_max_kv);
        } else {
            const int w_tail = dmtp::dmtp_prefill_tail_window();
            if (w_tail > 0) {
                const int auto_cap = std::max(32768, w_tail + 8192);
                eff_ctx_tokens = std::min(eff_ctx_tokens, auto_cap);
            }
        }
        max_ctx    = std::max(512, ((eff_ctx_tokens + 511) / 512) * 512);
        max_pages  = max_ctx / 512;
        max_blocks = max_ctx / 4;

        aux_overlap_enabled = dmtp::dmtp_aux_overlap_enabled();
        dual_root_enabled   = (dmtp_block_size <= dmtp::kDmtpBlock) && dmtp::dmtp_tree_dual_root_enabled();
        chain2_enabled      = dmtp::dmtp_chain2_enabled();

        const size_t mtp_kv_bytes =
            static_cast<size_t>(max_pages) * mtp_qsa_kv_heads * 128ULL * 2048ULL +
            static_cast<size_t>(max_pages) * mtp_qsa_kv_heads * 128ULL * 8ULL * sizeof(float) +
            static_cast<size_t>(mtp_raw_ring_cap) * mtp_idx_head_dim * sizeof(float) +
            static_cast<size_t>(max_blocks) * (mtp_idx_head_dim / 4) * sizeof(int32_t) +
            static_cast<size_t>(max_blocks) * sizeof(float);
        const size_t dmtp_swa_bytes =
            4ULL * 2ULL * static_cast<size_t>(dmtp::kDmtpRing) * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16);
        const size_t dmtp_full_bytes = dmtp_full_fp8
            ? (2ULL * static_cast<size_t>(max_ctx) * dmtp::kDmtpKvDim * sizeof(uint8_t) +
               static_cast<size_t>(max_ctx) * 4ULL * sizeof(float))
            : (2ULL * static_cast<size_t>(max_ctx) * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16));
        const size_t base_ws_mib = (dual_root_enabled ? 144ULL : 128ULL)
                                 + ((dmtp_block_size > dmtp::kDmtpBlock || chain2_enabled) ? 32ULL : 0ULL);
        const size_t ws_bytes = base_ws_mib * 1024ULL * 1024ULL;
        return mtp_kv_bytes + dmtp_swa_bytes + dmtp_full_bytes + ws_bytes;
    }

    void init_oov_from_reader_(const OptcReader& rd) {
        if (!has_draft_head || draft_vocab_size <= 0 || oov_initialized_) return;
        auto raw_v = rd.read_tensor("dmtp.draft_vocab_ids", false);
        if (raw_v.size() < static_cast<size_t>(draft_vocab_size) * sizeof(int32_t)) {
            throw std::runtime_error("OptcDmtpDrafter: dmtp.draft_vocab_ids truncated");
        }
        const auto* vp = reinterpret_cast<const int32_t*>(raw_v.data());
        oov_filter_.init(vocab_size, vp, draft_vocab_size);
        oov_initialized_ = true;
    }

    template <typename ResolveFn>
    void bind_all_weights_(const OptcReader& rd, ResolveFn&& resolve_bytes) {
        mtp_               = dmtp::MtpWeightsView{};
        dmtp_fc_           = dmtp::DmtpLinearView{};
        dmtp_hidden_norm_  = nullptr;
        dmtp_hc_mixer_     = dmtp::DmtpHcWeights{};
        dmtp_layers_       = {};
        dmtp_cond_         = dmtp::DmtpConditionerWeights{};
        dmtp_sel_          = dmtp::DmtpSelectorWeights{};
        d_draft_vocab_ids_ = nullptr;
        draft_head_        = dmtp::DmtpLinearView{};

        auto upload      = [&](const std::string& n) -> const uint8_t* { return resolve_bytes(n); };
        auto upload_f32  = [&](const std::string& n) { return reinterpret_cast<const float*>(upload(n)); };
        auto upload_bf16 = [&](const std::string& n) { return reinterpret_cast<const __nv_bfloat16*>(upload(n)); };
        auto upload_i32  = [&](const std::string& n) { return reinterpret_cast<const int32_t*>(upload(n)); };

        auto load_linear = [&](const std::string& pfx, int N, int K) -> dmtp::DmtpLinearView {
            dmtp::DmtpLinearView v;
            v.N = N; v.K = K;
            v.h64.N = N; v.h64.K = K;
            if (rd.has(pfx + ".q4")) {
                v.h64.q4 = reinterpret_cast<const uint64_t*>(upload(pfx + ".q4"));
                v.h64.s1 = upload(pfx + ".s1");
                v.h64.s2 = upload_f32(pfx + ".s2");
            } else if (rd.has(pfx + ".q8")) {
                v.h64.q8 = reinterpret_cast<const int8_t*>(upload(pfx + ".q8"));
                v.h64.sc = reinterpret_cast<const __half*>(upload(pfx + ".sc"));
            } else if (rd.has(pfx + ".qlo")) {
                v.h64.qlo = reinterpret_cast<const uint32_t*>(upload(pfx + ".qlo"));
                v.h64.qhi = reinterpret_cast<const uint16_t*>(upload(pfx + ".qhi"));
                v.h64.sc  = reinterpret_cast<const __half*>(upload(pfx + ".sc"));
            } else {
                v.bf16 = upload_bf16(pfx + ".weight");
            }
            return v;
        };

        auto load_hc_mat = [&](const std::string& pfx) -> HcMatrixView {
            HcMatrixView m;
            if (rd.has(pfx + ".q4")) {
                m.q4 = reinterpret_cast<const uint32_t*>(upload(pfx + ".q4"));
                m.s1 = upload(pfx + ".s1");
                m.s2 = upload_f32(pfx + ".s2");
            } else if (rd.has(pfx + ".q8")) {
                m.q8 = reinterpret_cast<const int8_t*>(upload(pfx + ".q8"));
                m.sc = upload_f32(pfx + ".sc");
            } else {
                m.bf16 = upload_bf16(pfx);
            }
            return m;
        };

        auto load_hc = [&](const std::string& pfx, bool has_inj) -> dmtp::DmtpHcWeights {
            dmtp::DmtpHcWeights hc;
            hc.gamma  = upload_f32(pfx + ".gamma");
            hc.w_down = load_hc_mat(pfx + ".w_down");
            hc.w_up   = load_hc_mat(pfx + ".w_up");
            if (has_inj) hc.w_inj = upload_bf16(pfx + ".w_inj");
            return hc;
        };

        // 1) Bind MTP-T1 weights
        mtp_.pre_fc_norm_embedding = upload_f32("mtp.pre_fc_norm_embedding.weight");
        mtp_.pre_fc_norm_hidden    = upload_f32("mtp.pre_fc_norm_hidden.weight");
        mtp_.fc_embedding          = load_linear("mtp.fc_embedding", H, H);
        mtp_.fc_hidden             = load_linear("mtp.fc_hidden", H, H);
        mtp_.attn_hc               = load_hc("mtp.attn_hc", true);
        mtp_.mlp_hc                = load_hc("mtp.mlp_hc", true);
        mtp_.final_hc              = load_hc("mtp.final_hc", false);

        const int C_q  = mtp_qsa_q_heads * mtp_qsa_head_dim;
        const int C_kv = mtp_qsa_kv_heads * mtp_qsa_head_dim;
        mtp_.qsa_q_gate = load_linear("mtp.qsa.q_gate", 2 * C_q, H);
        mtp_.qsa_kv     = load_linear("mtp.qsa.kv", 2 * C_kv, H);
        mtp_.qsa_o_proj = load_linear("mtp.qsa.o_proj", H, C_q);
        mtp_.qsa_q_norm = upload_f32("mtp.qsa.q_norm");
        mtp_.qsa_k_norm = upload_f32("mtp.qsa.k_norm");
        if (rd.has("mtp.qsa.indexer.index_qk_proj.weight")) {
            mtp_.qsa_idx_qk = upload_bf16("mtp.qsa.indexer.index_qk_proj.weight");
            mtp_.qsa_idx_qn = upload_f32("mtp.qsa.indexer.q_layernorm.weight");
            mtp_.qsa_idx_kn = upload_f32("mtp.qsa.indexer.k_layernorm.weight");
        }
        mtp_.moe.w_gate = upload_bf16("mtp.mlp.gate.weight");
        mtp_.moe.wg_q4  = reinterpret_cast<const uint64_t*>(upload("mtp.mlp.experts.w_gate.q4"));
        mtp_.moe.wg_s1  = upload("mtp.mlp.experts.w_gate.s1");
        mtp_.moe.wg_s2  = upload_f32("mtp.mlp.experts.w_gate.s2");
        mtp_.moe.wu_q4  = reinterpret_cast<const uint64_t*>(upload("mtp.mlp.experts.w_up.q4"));
        mtp_.moe.wu_s1  = upload("mtp.mlp.experts.w_up.s1");
        mtp_.moe.wu_s2  = upload_f32("mtp.mlp.experts.w_up.s2");
        mtp_.moe.wd_q4  = reinterpret_cast<const uint64_t*>(upload("mtp.mlp.experts.w_down.q4"));
        mtp_.moe.wd_s1  = upload("mtp.mlp.experts.w_down.s1");
        mtp_.moe.wd_s2  = upload_f32("mtp.mlp.experts.w_down.s2");
        mtp_.shared_gate_up = load_linear("mtp.mlp.shared_gate_up", 2 * mtp_shared_inter, H);
        mtp_.shared_down    = load_linear("mtp.mlp.shared_down", H, mtp_shared_inter);
        if (rd.has("mtp.mlp.shared_expert_gate.weight")) {
            mtp_.shared_expert_gate = upload_bf16("mtp.mlp.shared_expert_gate.weight");
        }

        // 2) Bind DMTP 5-Layer weights
        dmtp_fc_          = load_linear("dmtp.fc", H, dmtp_n_taps * H);
        dmtp_hidden_norm_ = upload_f32("dmtp.hidden_norm.weight");
        dmtp_hc_mixer_    = load_hc("dmtp.hc_mixer", false);

        const int conv_proj_rows = 4 * (H / dmtp::kDmtpConvGroupSz);
        for (int l = 0; l < dmtp_num_layers; ++l) {
            auto& L = dmtp_layers_[static_cast<size_t>(l)];
            const std::string p = "dmtp.layers." + std::to_string(l);
            L.attn_hc = load_hc(p + ".attn_hc", true);
            L.mlp_hc  = load_hc(p + ".mlp_hc", true);

            L.attention_conv.base_kernel       = upload_bf16(p + ".attention_conv.base_kernel");
            L.attention_conv.kernel_projection = load_linear(p + ".attention_conv.kernel_projection", conv_proj_rows, H);
            L.mlp_conv.base_kernel             = upload_bf16(p + ".mlp_conv.base_kernel");
            L.mlp_conv.kernel_projection       = load_linear(p + ".mlp_conv.kernel_projection", conv_proj_rows, H);

            L.qkvg   = load_linear(p + ".self_attn.qkvg", dmtp::kDmtpQkvgRows, H);
            // Zero-copy KV slice view of qkvg rows [8192 .. 9215]!
            L.kv_slice       = L.qkvg;
            L.kv_slice.N     = 2 * dmtp::kDmtpKvDim;
            L.kv_slice.h64.N = 2 * dmtp::kDmtpKvDim;
            const size_t kv_row0 = static_cast<size_t>(2 * dmtp::kDmtpQDim);
            if (L.kv_slice.is_nvfp4()) {
                L.kv_slice.h64.q4 = L.qkvg.h64.q4 + kv_row0 * static_cast<size_t>(H / 16);
                L.kv_slice.h64.s1 = L.qkvg.h64.s1 + kv_row0 * static_cast<size_t>(H / 16);
            } else if (L.kv_slice.is_int8()) {
                L.kv_slice.h64.q8 = L.qkvg.h64.q8 + kv_row0 * static_cast<size_t>(H);
                L.kv_slice.h64.sc = L.qkvg.h64.sc + kv_row0 * static_cast<size_t>(H / 64);
            } else if (L.kv_slice.h64.qlo != nullptr) {
                L.kv_slice.h64.qlo = L.qkvg.h64.qlo + kv_row0 * static_cast<size_t>(H / 8);
                L.kv_slice.h64.qhi = L.qkvg.h64.qhi + kv_row0 * static_cast<size_t>(H / 8);
                L.kv_slice.h64.sc  = L.qkvg.h64.sc  + kv_row0 * static_cast<size_t>(H / 64);
            } else if (L.kv_slice.bf16 != nullptr) {
                L.kv_slice.bf16 = L.qkvg.bf16 + kv_row0 * static_cast<size_t>(H);
            }

            L.q_norm    = upload_f32(p + ".self_attn.q_norm");
            L.k_norm    = upload_f32(p + ".self_attn.k_norm");
            L.o_proj    = load_linear(p + ".self_attn.o_proj", H, dmtp::kDmtpQDim);
            L.gate_up   = load_linear(p + ".mlp.gate_up", 2 * dmtp::kDmtpInter, H);
            L.down_proj = load_linear(p + ".mlp.down_proj", H, dmtp::kDmtpInter);
        }

        // Conditioner (PLAIN norm.weight!) & Candidate Selector
        dmtp_cond_.norm = upload_f32("dmtp.conditioner.norm.weight");
        dmtp_cond_.down = upload_bf16("dmtp.conditioner.down_proj.weight");
        dmtp_cond_.proj = upload_bf16("dmtp.conditioner.proj.weight");

        dmtp_sel_.hidden_projection    = upload_bf16("dmtp.selector.hidden_projection.weight");
        dmtp_sel_.predecessor_codebook = upload_bf16("dmtp.selector.predecessor_codebook");
        dmtp_sel_.successor_codebook   = upload_bf16("dmtp.selector.successor_codebook");

        if (has_draft_head) {
            d_draft_vocab_ids_ = upload_i32("dmtp.draft_vocab_ids");
            draft_head_        = load_linear("dmtp.draft_head", draft_vocab_size, H);
        }
    }

    void bind_all_weights_contiguous_(
        const OptcReader& rd,
        const uint8_t* d_base,
        size_t base_bytes,
        uint64_t base_file_offset
    ) {
        auto resolve_contig = [&](const std::string& name) -> const uint8_t* {
            const auto& e = rd.entry(name);
            if (e.data_offset < base_file_offset) {
                throw std::runtime_error(
                    "OptcDmtpDrafter: tensor '" + name + "' precedes base_file_offset");
            }
            const uint64_t rel = e.data_offset - base_file_offset;
            if (rel + e.nbytes > static_cast<uint64_t>(base_bytes)) {
                throw std::runtime_error(
                    "OptcDmtpDrafter: tensor '" + name + "' exceeds contiguous base_bytes");
            }
            return d_base + static_cast<size_t>(rel);
        };
        bind_all_weights_(rd, resolve_contig);
    }

    void allocate_caches_and_scratch_(cudaStream_t stream) {
        auto& a = *arena_;
        const int C_q  = mtp_qsa_q_heads * mtp_qsa_head_dim;
        const int C_kv = mtp_qsa_kv_heads * mtp_qsa_head_dim;

        // MTP-T1 QSA K8V8 + Indexer KV cache (GPU-side iota init: 0 host alloc, 0 pageable H2D!)
        d_mtp_page_table_ = a.alloc_typed<int32_t>(static_cast<size_t>(max_pages));
        dmtp::launch_dmtp_iota_i32(d_mtp_page_table_, 0, max_pages, stream);

        d_mtp_kv_k8v8_   = a.alloc_typed<uint8_t>(static_cast<size_t>(max_pages) * mtp_qsa_kv_heads * 128ULL * 2048ULL);
        d_mtp_kv_sc_     = a.alloc_typed<float>(static_cast<size_t>(max_pages) * mtp_qsa_kv_heads * 128ULL * 8ULL);
        d_mtp_idx_k_raw_ = a.alloc_typed<float>(static_cast<size_t>(mtp_raw_ring_cap) * mtp_idx_head_dim);
        d_mtp_idx_k_i8_  = a.alloc_typed<int32_t>(static_cast<size_t>(max_blocks) * (mtp_idx_head_dim / 4));
        d_mtp_idx_k_sc_  = a.alloc_typed<float>(static_cast<size_t>(max_blocks));

        // DMTP 5-Layer KV caches
        for (int l = 0; l < dmtp_num_layers; ++l) {
            if (l + 1 < dmtp_num_layers) {
                d_dmtp_k_[static_cast<size_t>(l)] = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(dmtp::kDmtpRing) * dmtp::kDmtpKvDim);
                d_dmtp_v_[static_cast<size_t>(l)] = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(dmtp::kDmtpRing) * dmtp::kDmtpKvDim);
            } else if (dmtp_full_fp8) {
                d_dmtp_k_[static_cast<size_t>(l)] = reinterpret_cast<__nv_bfloat16*>(
                    a.alloc_typed<uint8_t>(static_cast<size_t>(max_ctx) * dmtp::kDmtpKvDim));
                d_dmtp_v_[static_cast<size_t>(l)] = reinterpret_cast<__nv_bfloat16*>(
                    a.alloc_typed<uint8_t>(static_cast<size_t>(max_ctx) * dmtp::kDmtpKvDim));
                d_dmtp_full_scales_ = a.alloc_typed<float>(static_cast<size_t>(max_ctx) * 4ULL);
            } else {
                d_dmtp_k_[static_cast<size_t>(l)] = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_ctx) * dmtp::kDmtpKvDim);
                d_dmtp_v_[static_cast<size_t>(l)] = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_ctx) * dmtp::kDmtpKvDim);
            }
        }

        // OOV supplement
        const int max_branches_alloc = (dual_root_enabled && dmtp_block_size <= dmtp::kDmtpBlock) ? dmtp::kDmtpMaxBranches : 1;
        const int max_block_alloc    = std::max(max_branches_alloc * dmtp_block_size, chain2_enabled ? dmtp::kDmtpMaxBlock : 0);
        const int max_scored_alloc   = std::max(
            (max_branches_alloc > 1) ? std::max(max_branches_alloc * dmtp_scored_slots, dmtp::kDmtpDualScored) : dmtp_scored_slots,
            chain2_enabled ? dmtp::kDmtpMaxScoredSlots : 0);
        const int max_total_alloc    = 1 + max_scored_alloc;
        d_supp_ids_    = a.alloc_typed<int32_t>(dmtp::kDmtpMaxSupp);
        d_supp_count_  = a.alloc_typed<int32_t>(1);
        d_supp_logits_ = a.alloc_typed<float>(static_cast<size_t>(std::max(dmtp_total_drafts, max_scored_alloc)) * dmtp::kDmtpMaxSupp);

        // MTP scratch
        d_mtp_emb_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_mtp_emb_n_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_mtp_e_        = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_mtp_hid_n_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 4 * H);
        d_mtp_h_        = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 4 * H);
        d_mtp_X_        = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 4 * H);
        d_mtp_mix_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_mtp_qkv_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 2 * C_q);
        d_mtp_kv_raw_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 2 * C_kv);
        d_mtp_q_        = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * C_q);
        d_mtp_attn_     = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * C_q);
        d_mtp_y_        = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_mtp_idx_qk_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * (mtp_idx_n_heads + 1) * mtp_idx_head_dim);
        d_mtp_idx_qi8_  = a.alloc_typed<int32_t>(static_cast<size_t>(kMaxChunkT_) * mtp_idx_n_heads * (mtp_idx_head_dim / 4));
        d_mtp_idx_qsc_  = a.alloc_typed<float>(static_cast<size_t>(kMaxChunkT_) * mtp_idx_n_heads);
        d_mtp_idx_sc_   = a.alloc_typed<__half>(static_cast<size_t>(max_blocks));
        d_mtp_sparse_   = a.alloc_typed<int32_t>(static_cast<size_t>(std::max(1, mtp_idx_budget / 4)));
        OPTC_CK(cudaMemsetAsync(d_mtp_sparse_, 0xFF, static_cast<size_t>(std::max(1, mtp_idx_budget / 4)) * sizeof(int32_t), stream));
        d_mtp_pm_       = a.alloc_typed<float>(static_cast<size_t>(mtp_qsa_q_heads) * kernels::kQsaFlashSplits);
        d_mtp_pl_       = a.alloc_typed<float>(static_cast<size_t>(mtp_qsa_q_heads) * kernels::kQsaFlashSplits);
        d_mtp_po_       = a.alloc_typed<float>(static_cast<size_t>(mtp_qsa_q_heads) * kernels::kQsaFlashSplits * mtp_qsa_head_dim);
        d_mtp_inj_      = a.alloc_typed<float>(static_cast<size_t>(kMaxChunkT_) * 4);
        d_mtp_inj_alt_  = a.alloc_typed<float>(static_cast<size_t>(kMaxChunkT_) * 4);
        d_mtp_sh_gu_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * mtp_shared_inter));
        d_mtp_sh_sw_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(mtp_shared_inter));
        d_mtp_sh_y_     = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(H));
        d_mtp_rlogits_  = a.alloc_typed<float>(static_cast<size_t>(mtp_n_experts));
        d_mtp_raw_exp_  = a.alloc_typed<int32_t>(static_cast<size_t>(mtp_top_k));
        d_mtp_raw_w_    = a.alloc_typed<float>(static_cast<size_t>(mtp_top_k));
        d_mtp_u_active_ = a.alloc_typed<int32_t>(1);
        d_mtp_act_exp_  = a.alloc_typed<int32_t>(static_cast<size_t>(mtp_top_k));
        d_mtp_tok_off_  = a.alloc_typed<int32_t>(static_cast<size_t>(mtp_top_k + 1));
        d_mtp_tok_ids_  = a.alloc_typed<int32_t>(static_cast<size_t>(mtp_top_k));
        d_mtp_tok_wts_  = a.alloc_typed<float>(static_cast<size_t>(mtp_top_k));
        d_mtp_slot_map_ = a.alloc_typed<int32_t>(static_cast<size_t>(mtp_top_k));
        d_mtp_moe_mid_  = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(mtp_top_k) * mtp_moe_inter);
        d_h_mtp_        = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(H));

        // DMTP scratch
        d_dmtp_feat_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * dmtp_n_taps * H);
        d_dmtp_ctx_     = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_dmtp_ctx_n_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * H);
        d_dmtp_ctx_kv_  = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 2 * dmtp::kDmtpKvDim);
        d_dmtp_ctx_n_spec_ = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kTailSpecMaxT_) * H);
        d_mtp_fc_hid_spec_ = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kTailSpecMaxT_) * 4 * H);
        OPTC_CK(cudaMemsetAsync(d_dmtp_ctx_n_spec_, 0, static_cast<size_t>(kTailSpecMaxT_) * H * sizeof(__nv_bfloat16), stream));
        OPTC_CK(cudaMemsetAsync(d_mtp_fc_hid_spec_, 0, static_cast<size_t>(kTailSpecMaxT_) * 4 * H * sizeof(__nv_bfloat16), stream));
        d_cond_norm_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(H));
        d_cond_r_       = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(dmtp_cond_rank));
        d_cond_delta_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(H));
        d_dmtp_S_       = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * 4 * H);
        d_dmtp_m_       = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * H);
        d_dmtp_cproj_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * 4 * (H / dmtp::kDmtpConvGroupSz));
        d_dmtp_cin_     = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * H);
        d_dmtp_qkvg_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * dmtp::kDmtpQkvgRows);
        d_dmtp_q_       = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * dmtp::kDmtpQDim);
        d_dmtp_kb_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * dmtp::kDmtpKvDim);
        d_dmtp_vb_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * dmtp::kDmtpKvDim);
        d_dmtp_attn_    = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * dmtp::kDmtpQDim);
        d_dmtp_sub_     = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * H);
        d_dmtp_mlp_gu_  = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * 2 * dmtp::kDmtpInter);
        d_dmtp_mlp_h_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * dmtp::kDmtpInter);
        d_dmtp_out_     = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_block_alloc) * H);
        d_dmtp_inj_     = a.alloc_typed<float>(static_cast<size_t>(max_block_alloc) * 4);
        d_dmtp_attn_ws_ = a.alloc_typed<float>(
            static_cast<size_t>(max_block_alloc) * dmtp::kDmtpQHeads * dmtp::kDmtpFullSplits * dmtp::kDmtpSplitStride);
        d_g_proj_       = a.alloc_typed<float>(static_cast<size_t>(max_scored_alloc) * dmtp_sel_rank);
        d_frontier_     = a.alloc_typed<int32_t>(1);
        d_t1_alt_       = dual_root_enabled ? a.alloc_typed<int32_t>(1) : nullptr;
        d_head_xrot_    = a.alloc_typed<__half>(static_cast<size_t>(max_block_alloc) * H);
        const int max_head_v = has_draft_head ? std::max(draft_vocab_size, 32768) : vocab_size;
        d_head_logits_  = a.alloc_typed<float>(static_cast<size_t>(max_scored_alloc) * max_head_v);
        d_topk_ws_      = a.alloc_typed<uint64_t>(static_cast<size_t>(std::max(dmtp_total_drafts, max_scored_alloc)) * dmtp::kDmtpMaxTopkTiles * dmtp::kDmtpSelectorTopK);
        d_topk_vals_    = a.alloc_typed<float>(static_cast<size_t>(max_total_alloc) * dmtp::kDmtpSelectorTopK);
        d_topk_ids_     = a.alloc_typed<int32_t>(static_cast<size_t>(max_total_alloc) * dmtp::kDmtpSelectorTopK);
        d_sel_scores_   = a.alloc_typed<float>(static_cast<size_t>(dmtp::kDmtpMaxScoredSlots) * dmtp::kDmtpSelectorTopK * dmtp::kDmtpSelectorTopK);
        d_sel_done_     = a.alloc_typed<uint32_t>(1);
        OPTC_CK(cudaMemsetAsync(d_sel_done_, 0, sizeof(uint32_t), stream));

        if (chain2_enabled) {
            for (int l = 0; l < dmtp_num_layers; ++l) {
                d_chain2_bridge_k_[static_cast<size_t>(l)] = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(dmtp::kDmtpMaxBlock) * dmtp::kDmtpKvDim);
                d_chain2_bridge_v_[static_cast<size_t>(l)] = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(dmtp::kDmtpMaxBlock) * dmtp::kDmtpKvDim);
            }
            d_chain2_last_ctx_n_ = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(H));
            d_chain2_frontier_   = a.alloc_typed<int32_t>(1);
        } else {
            d_chain2_bridge_k_.fill(nullptr);
            d_chain2_bridge_v_.fill(nullptr);
            d_chain2_last_ctx_n_ = nullptr;
            d_chain2_frontier_   = nullptr;
        }

        // Shared dense MXF4 / H64 / HC workspaces
        const int max_K_dense = std::max({dmtp_n_taps * H, dmtp::kDmtpQDim, 2 * C_q});
        const int max_N_dense = std::max({dmtp::kDmtpQkvgRows, 2 * C_q, H});
        const int max_T_dense = kMaxChunkT_ * 4;
        d_x_rot_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_T_dense) * max_K_dense);
        d_mxf4_xq4_   = a.alloc_typed<uint32_t>(static_cast<size_t>(max_T_dense) * (max_K_dense / 8));
        d_mxf4_xs1_   = a.alloc_typed<uint8_t>(static_cast<size_t>(max_T_dense) * (max_K_dense / 16));
        const int max_tiles = (max_N_dense + 63) / 64;
        const size_t sk_floats = std::max(
            kernels::mxf4_dense_splitk_scratch_floats(32, max_N_dense, max_K_dense),
            static_cast<size_t>(std::max(1024, max_tiles)) * 32ULL * 64ULL);
        d_mxf4_splitk_ = a.alloc_typed<float>(sk_floats);
        d_mxf4_done_   = a.alloc_typed<uint32_t>(static_cast<size_t>(std::max(64, max_tiles)));
        OPTC_CK(cudaMemsetAsync(d_mxf4_done_, 0, static_cast<size_t>(std::max(64, max_tiles)) * sizeof(uint32_t), stream));

        // Non-aliasing `st_aux_` dense scratch (fc_hidden, shared_expert)
        const int max_N_aux = std::max(H, 2 * mtp_shared_inter);
        const int max_K_aux = H;
        const int max_tiles_aux = (max_N_aux + 63) / 64;
        d_x_rot_aux_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_T_dense) * max_K_aux);
        d_mxf4_xq4_aux_   = a.alloc_typed<uint32_t>(static_cast<size_t>(max_T_dense) * (max_K_aux / 8));
        d_mxf4_xs1_aux_   = a.alloc_typed<uint8_t>(static_cast<size_t>(max_T_dense) * (max_K_aux / 16));
        const size_t sk_floats_aux = std::max(
            kernels::mxf4_dense_splitk_scratch_floats(32, max_N_aux, max_K_aux),
            static_cast<size_t>(std::max(512, max_tiles_aux * 16)) * 32ULL * 64ULL);
        d_mxf4_splitk_aux_ = a.alloc_typed<float>(sk_floats_aux);
        d_mxf4_done_aux_   = a.alloc_typed<uint32_t>(static_cast<size_t>(std::max(64, max_tiles_aux)));
        OPTC_CK(cudaMemsetAsync(d_mxf4_done_aux_, 0, static_cast<size_t>(std::max(64, max_tiles_aux)) * sizeof(uint32_t), stream));

        // Non-aliasing `st_taps_` dense scratch (d_taps_verify fc + 5L kv_slice, T <= kMaxTapsScratchT_)
        const int max_N_taps = std::max(H, 2 * dmtp::kDmtpKvDim);
        const int max_K_taps = dmtp_n_taps * H;
        const int max_tiles_taps = (max_N_taps + 63) / 64;
        d_x_rot_taps_      = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxTapsScratchT_) * max_K_taps);
        d_mxf4_xq4_taps_   = a.alloc_typed<uint32_t>(static_cast<size_t>(kMaxTapsScratchT_) * (max_K_taps / 8));
        d_mxf4_xs1_taps_   = a.alloc_typed<uint8_t>(static_cast<size_t>(kMaxTapsScratchT_) * (max_K_taps / 16));
        const size_t sk_floats_taps = std::max(
            kernels::mxf4_dense_splitk_scratch_floats(kMaxTapsScratchT_, max_N_taps, max_K_taps),
            static_cast<size_t>(std::max(512, max_tiles_taps * 16)) * static_cast<size_t>(kMaxTapsScratchT_) * 64ULL);
        d_mxf4_splitk_taps_ = a.alloc_typed<float>(sk_floats_taps);
        d_mxf4_done_taps_   = a.alloc_typed<uint32_t>(static_cast<size_t>(std::max(64, max_tiles_taps)));
        OPTC_CK(cudaMemsetAsync(d_mxf4_done_taps_, 0, static_cast<size_t>(std::max(64, max_tiles_taps)) * sizeof(uint32_t), stream));

        const size_t hc_ws_bytes = std::max(
            kernels::hc_dyn_sram_fused_workspace_bytes(kMaxChunkT_, H, hc_lowrank),
            kernels::hc_dyn_nvfp4_workspace_bytes(kMaxChunkT_, H, hc_lowrank));
        d_hc_ws_      = a.alloc_typed<uint8_t>(hc_ws_bytes);
        d_hc_sk_done_ = a.alloc_typed<uint32_t>(128);
        OPTC_CK(cudaMemsetAsync(d_hc_ws_, 0, hc_ws_bytes, stream));
        OPTC_CK(cudaMemsetAsync(d_hc_sk_done_, 0, 128 * sizeof(uint32_t), stream));
        d_hc_xnorm_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * 4 * H);
        d_hc_mdown_   = a.alloc_typed<__nv_bfloat16>(static_cast<size_t>(kMaxChunkT_) * hc_lowrank);
    }

    // Wave Y1a (SG-4): Fast MTP-T1 Indexer QK Projection (`regdir_q2` for T<=32, falling back to `tiled` for T>32)
    void run_mtp_idx_qk_proj_(
        const __nv_bfloat16* X, const __nv_bfloat16* W_qk, __nv_bfloat16* QK_out,
        int32_t T, int32_t H_idx, int32_t D_idx, cudaStream_t stream
    ) const {
        const int32_t N_out = (H_idx + 1) * D_idx;
        if (dmtp::mtp_fast_dispatch_y1_enabled() && T >= 1 && T <= 32 &&
            kernels::launch_qsa_indexer_qk_proj_tc(X, W_qk, QK_out, nullptr, 0, T, H_idx, D_idx, H, stream)) {
            return;
        }
        kernels::launch_qsa_indexer_qk_proj_tiled(X, W_qk, QK_out, T, N_out, H, stream);
    }

    // Unified linear dispatcher (NVFP4 1-Term MXF4 -> H64-INT6/INT8 -> BF16) with per-stream scratch slot!
    void run_linear_(
        const __nv_bfloat16* X, const dmtp::DmtpLinearView& w, __nv_bfloat16* Y, int32_t T,
        cudaStream_t stream, LinearScratchSlot slot = LinearScratchSlot::Main,
        const int32_t* valid_mtp_dev = nullptr
    ) {
        __nv_bfloat16* x_rot = (slot == LinearScratchSlot::Aux) ? d_x_rot_aux_
                             : (slot == LinearScratchSlot::Taps ? d_x_rot_taps_ : d_x_rot_);
        uint32_t* xq4        = (slot == LinearScratchSlot::Aux) ? d_mxf4_xq4_aux_
                             : (slot == LinearScratchSlot::Taps ? d_mxf4_xq4_taps_ : d_mxf4_xq4_);
        uint8_t* xs1         = (slot == LinearScratchSlot::Aux) ? d_mxf4_xs1_aux_
                             : (slot == LinearScratchSlot::Taps ? d_mxf4_xs1_taps_ : d_mxf4_xs1_);
        float* splitk        = (slot == LinearScratchSlot::Aux) ? d_mxf4_splitk_aux_
                             : (slot == LinearScratchSlot::Taps ? d_mxf4_splitk_taps_ : d_mxf4_splitk_);
        uint32_t* done       = (slot == LinearScratchSlot::Aux) ? d_mxf4_done_aux_
                             : (slot == LinearScratchSlot::Taps ? d_mxf4_done_taps_ : d_mxf4_done_);
        if (w.is_nvfp4()) {
            // Wave Y1a (SG-4): Single-launch 2D-grid Wave V3 (`BM_W=32, BK=256, T_TILE=16`, L2-cached W) for
            // `16 < T <= 64` (e.g. MTP-T1 `fc_hidden` T=32/64) — replaces 128-CTA `bf16act_tc_batched<16>` (~23-27.5 us)!
            if (dmtp::mtp_fast_dispatch_y1_enabled() && T > 16 && T <= 64 &&
                (w.K >= 256) && ((w.K % 256) == 0) &&
                kernels::optc_use_mxf4_dense_bf16_act() && kernels::optc_use_mxf4_dense_v3()) {
                dmtp::launch_dmtp_mxf4_v3_batched(
                    X, w.h64.q4, w.h64.s1, w.h64.s2, Y, T, w.N, w.K, stream, valid_mtp_dev);
                return;
            }
            // Wave H2B: When T > 16 and batched BF16-act TC is enabled, dispatch full T in ONE 2D-grid launch
            // (eliminates WDDM inter-kernel gaps during DMTP/MTP prefill with 0-ULP parity; passing nullptr for
            // 1-Term MXF4 scratch guarantees `decode_two_term=true` NEVER falls into lossy 1-Term E2M1 prefill!).
            if (T > 16 && (w.K % 128 == 0) &&
                kernels::optc_use_mxf4_bf16act_batched() && kernels::optc_use_mxf4_dense_bf16_act()) {
                kernels::launch_mxf4_dense_linear(
                    X, w.h64.q4, w.h64.s1, w.h64.s2,
                    Y, T, w.N, w.K, stream,
                    /*scratch_x_q4=*/nullptr, /*scratch_x_s1=*/nullptr, /*x_already_mxf4=*/false,
                    splitk, done, /*decode_two_term=*/true);
            } else {
                // Chunk T > 64 at 64 so BOTH prefill KV ingest and B=8 decode use exact BF16-act x NVFP4 TC (`decode_two_term=true`)
                // rather than lossy 1-Term E2M1 activation quantization on an un-QAT'd BF16 drafter!
                for (int32_t off = 0; off < T; off += 64) {
                    const int32_t tc = std::min<int32_t>(64, T - off);
                    kernels::launch_mxf4_dense_linear(
                        X + static_cast<size_t>(off) * w.K, w.h64.q4, w.h64.s1, w.h64.s2,
                        Y + static_cast<size_t>(off) * w.N, tc, w.N, w.K, stream,
                        xq4, xs1, /*x_already_mxf4=*/false,
                        splitk, done, /*decode_two_term=*/true);
                }
            }
        } else if (w.is_bf16()) {
            dmtp::launch_dmtp_bf16_gemv<false>(X, w.bf16, Y, T, w.N, w.K, stream);
        } else {
            launch_h64_linear_v3(X, x_rot, w.h64, Y, T, stream);
        }
    }

    // Unified Dynamic HC Readout dispatcher reusing `optc`'s `hc_fused_bf16.cuh` & `qwen4_exact_ops.cuh`!
    template <bool DO_WB>
    void run_hc_readout_(
        __nv_bfloat16* X, const __nv_bfloat16* block_out, const float* prev_inj,
        const dmtp::DmtpHcWeights& hc, float* inj_out, __nv_bfloat16* Y_out,
        int32_t T, cudaStream_t stream
    ) {
        if (hc.w_down.is_int8() && hc.w_up.is_int8()) {
            if constexpr (!DO_WB) {
                if (H == dmtp::kHidden && hc_lowrank == 256 && T >= 2 && T <= 16) {
                    dmtp::launch_dmtp_hc_readout_fast(
                        X, hc.gamma, hc.w_down.q8, hc.w_down.sc, hc.w_up.q8, hc.w_up.sc,
                        hc.w_inj, inj_out, Y_out, d_hc_ws_, d_hc_sk_done_, T, H, hc_lowrank, rms_norm_eps, stream);
                    return;
                }
            }
            kernels::launch_hc_dynamic_sram_fused<DO_WB, false, false>(
                X, block_out, prev_inj, hc.gamma,
                hc.w_down.q8, hc.w_down.sc, hc.w_up.q8, hc.w_up.sc,
                hc.w_inj, inj_out, Y_out, nullptr, nullptr, nullptr,
                d_hc_ws_, d_hc_sk_done_, T, H, hc_lowrank, stream, 4096, 0, rms_norm_eps);
        } else {
            kernels::launch_hc_dynamic_readout_fused<DO_WB>(
                X, block_out, prev_inj, hc.gamma, hc.w_down, hc.w_up, hc.w_inj,
                d_hc_xnorm_, d_hc_mdown_, inj_out, Y_out, nullptr, T, H, hc_lowrank, stream);
        }
    }

    // MTP-T1 Front-End + QSA KV + Indexer Append (shared between prefill and single-token decode)
    // Wave G2a: When `kv_only == true` (prefill!), skips the discarded 9.44 MB `qsa_q_gate`, 16 QSA Q-heads,
    // and 4 indexer Q-heads (5x smaller indexer proj), producing 100% bit-exact KV & indexer caches!
    void run_mtp_kv_prep_(
        const __nv_bfloat16* d_x_pre_mixer, const int32_t* d_tokens, const int32_t* d_positions,
        int32_t T, cudaStream_t stream, bool kv_only = false, bool precomputed_fc_hid = false
    ) {
        const bool use_aux = aux_overlap_enabled && (st_aux_ != nullptr);

        // 1) Front-end norms & projections: overlap `fc_embedding` (`stream`) || `fc_hidden` (`st_aux_`)
        //    Wave Y3: When `precomputed_fc_hid == true`, `d_x_pre_mixer` already holds `fc_hidden(pre_fc_norm_hidden(dX))`!
        if (!precomputed_fc_hid && use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_x_pre_mixer, mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, T, 4 * H, rms_norm_eps, st_aux_);
            run_linear_(d_mtp_hid_n_, mtp_.fc_hidden, d_mtp_h_, T * 4, st_aux_, LinearScratchSlot::Aux);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
        }

        if (target_embed_ != nullptr) {
            dmtp::dmtp_embed_gather_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
                target_embed_, d_tokens, d_mtp_emb_, T, H);
        } else if (target_vb1_embed_.valid()) {
            kernels::vocab_block::launch_vb1_embed_to_bf16(d_tokens, target_vb1_embed_, d_mtp_emb_, T, stream);
        }
        dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
            d_mtp_emb_, mtp_.pre_fc_norm_embedding, d_mtp_emb_n_, T, H, rms_norm_eps, stream);
        run_linear_(d_mtp_emb_n_, mtp_.fc_embedding, d_mtp_e_, T, stream, LinearScratchSlot::Main);

        const __nv_bfloat16* h_ptr = d_mtp_h_;
        if (precomputed_fc_hid) {
            h_ptr = d_x_pre_mixer;
        } else if (use_aux) {
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else {
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_x_pre_mixer, mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, T, 4 * H, rms_norm_eps, stream);
            run_linear_(d_mtp_hid_n_, mtp_.fc_hidden, d_mtp_h_, T * 4, stream, LinearScratchSlot::Main);
        }

        // Broadcast merge: `X_mtp[t, s, d] = bf16(h[t, s, d] + e[t, d])`
        dmtp::launch_mtp_merge_streams<__nv_bfloat16>(h_ptr, d_mtp_e_, d_mtp_X_, T, H, stream);

        // 2) Attn HC readout -> overlap (`qsa_q_gate + kv + scatter` on `stream`) || (`idx_qk + norm_rope + pack` on `st_aux_`)
        run_hc_readout_<false>(d_mtp_X_, nullptr, nullptr, mtp_.attn_hc, d_mtp_inj_, d_mtp_mix_, T, stream);

        auto launch_idx_prep = [&](cudaStream_t ist) {
            if (kv_only) {
                const __nv_bfloat16* W_idx_k = mtp_.qsa_idx_qk + static_cast<size_t>(mtp_idx_n_heads) * mtp_idx_head_dim * H;
                run_mtp_idx_qk_proj_(d_mtp_mix_, W_idx_k, d_mtp_idx_qk_, T, 0, mtp_idx_head_dim, ist);
                dmtp::dmtp_mtp_idx_k_store_kernel<128><<<static_cast<unsigned>(T), 128, 0, ist>>>(
                    d_mtp_idx_qk_, d_positions, d_mtp_idx_k_raw_, T, mtp_idx_head_dim, 0, mtp_raw_ring_mask, nullptr);
            } else {
                run_mtp_idx_qk_proj_(d_mtp_mix_, mtp_.qsa_idx_qk, d_mtp_idx_qk_, T, mtp_idx_n_heads, mtp_idx_head_dim, ist);
                kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<
                    dim3(static_cast<unsigned>(T), static_cast<unsigned>(mtp_idx_n_heads + 1)), 128, 0, ist>>>(
                    d_mtp_idx_qk_, mtp_.qsa_idx_qn, d_positions, d_mtp_idx_qi8_, d_mtp_idx_qsc_,
                    d_mtp_idx_k_raw_, T, mtp_idx_n_heads, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
            }
            const int max_touched_blks = (T + 7) / 4;
            kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<static_cast<unsigned>(max_touched_blks), 128, 0, ist>>>(
                d_mtp_idx_k_raw_, mtp_.qsa_idx_kn, d_positions, d_mtp_idx_k_i8_, d_mtp_idx_k_sc_,
                T, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
        };

        const bool overlap_idx = use_aux && (mtp_.qsa_idx_qk != nullptr);
        if (overlap_idx) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            launch_idx_prep(st_aux_);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
        }

        if (kv_only) {
            run_linear_(d_mtp_mix_, mtp_.qsa_kv, d_mtp_kv_raw_, T, stream, LinearScratchSlot::Main);
            dmtp::dmtp_mtp_kv_only_scatter_k8v8_kernel<256, 64><<<
                dim3(static_cast<unsigned>(T), static_cast<unsigned>(mtp_qsa_kv_heads)), 256, 0, stream>>>(
                d_mtp_kv_raw_, mtp_.qsa_k_norm, d_mtp_kv_k8v8_, d_mtp_kv_sc_, d_mtp_page_table_, d_positions,
                T, mtp_qsa_kv_heads, rope_theta, rms_norm_eps, nullptr);
        } else {
            run_linear_(d_mtp_mix_, mtp_.qsa_q_gate, d_mtp_qkv_, T, stream, LinearScratchSlot::Main);
            run_linear_(d_mtp_mix_, mtp_.qsa_kv, d_mtp_kv_raw_, T, stream, LinearScratchSlot::Main);
            kernels::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<
                dim3(static_cast<unsigned>(T), static_cast<unsigned>(mtp_qsa_q_heads + mtp_qsa_kv_heads)), 256, 0, stream>>>(
                d_mtp_qkv_, d_mtp_kv_raw_, d_mtp_q_, mtp_.qsa_q_norm, mtp_.qsa_k_norm,
                nullptr, nullptr, d_mtp_kv_k8v8_, d_mtp_kv_sc_, d_mtp_page_table_, d_positions,
                T, mtp_qsa_q_heads, mtp_qsa_kv_heads, rope_theta, rms_norm_eps, nullptr);
        }

        if (overlap_idx) {
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else if (mtp_.qsa_idx_qk != nullptr) {
            launch_idx_prep(stream);
        }
    }

    // Wave G2b: Batched In-Graph MTP-T1 Step (`T=8` shared-weight front-end + KV scatter for row-0 anchor +
    // up to 7 device-masked pending intermediate rows, followed by exact row-0 FlashDecode + MoE -> `d_h_mtp_`).
    void run_mtp_single_step_batched_(
        const __nv_bfloat16* d_x_all_8x4H, const int32_t* d_toks_8, const int32_t* d_pos_8,
        const int32_t* d_valid_mtp, cudaStream_t stream, bool precomputed_fc_hid = false
    ) {
        const int32_t T_bat  = dmtp_block_size; // 8 for B=8, 16 for B=16: row 0 = anchor, rows 1..T_bat-1 = pending intermediate
        const int32_t T_prev = T_bat - 1;       // 7 for B=8, 15 for B=16
        const bool use_aux = aux_overlap_enabled && (st_aux_ != nullptr);
        const int C_kv = mtp_qsa_kv_heads * mtp_qsa_head_dim;

        // 1) Shared-weight front-end for all 8/16 rows (100% weight HBM reuse across anchor + pending MTP rows!)
        //    Wave Y3: When `precomputed_fc_hid == true`, `d_x_all_8x4H` already holds `fc_hidden` from target `st_aux`!
        if (!precomputed_fc_hid && use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_x_all_8x4H, mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, T_bat, 4 * H, rms_norm_eps, st_aux_);
            run_linear_(d_mtp_hid_n_, mtp_.fc_hidden, d_mtp_h_, T_bat * 4, st_aux_, LinearScratchSlot::Aux, d_valid_mtp);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
        }

        if (target_embed_ != nullptr) {
            dmtp::dmtp_embed_gather_kernel<<<static_cast<unsigned>(T_bat), 256, 0, stream>>>(
                target_embed_, d_toks_8, d_mtp_emb_, T_bat, H);
        } else if (target_vb1_embed_.valid()) {
            kernels::vocab_block::launch_vb1_embed_to_bf16(d_toks_8, target_vb1_embed_, d_mtp_emb_, T_bat, stream);
        }
        dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
            d_mtp_emb_, mtp_.pre_fc_norm_embedding, d_mtp_emb_n_, T_bat, H, rms_norm_eps, stream);
        run_linear_(d_mtp_emb_n_, mtp_.fc_embedding, d_mtp_e_, T_bat, stream, LinearScratchSlot::Main);

        const __nv_bfloat16* h_ptr = d_mtp_h_;
        if (precomputed_fc_hid) {
            h_ptr = d_x_all_8x4H;
        } else if (use_aux) {
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else {
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                d_x_all_8x4H, mtp_.pre_fc_norm_hidden, d_mtp_hid_n_, T_bat, 4 * H, rms_norm_eps, stream);
            run_linear_(d_mtp_hid_n_, mtp_.fc_hidden, d_mtp_h_, T_bat * 4, stream, LinearScratchSlot::Main, d_valid_mtp);
        }

        dmtp::launch_mtp_merge_streams<__nv_bfloat16>(h_ptr, d_mtp_e_, d_mtp_X_, T_bat, H, stream);
        run_hc_readout_<false>(d_mtp_X_, nullptr, nullptr, mtp_.attn_hc, d_mtp_inj_, d_mtp_mix_, T_bat, stream);

        // 2) Indexer QK (`T=8/16` shared-weight proj on `st_aux_`): row-0 Q+K + masked rows 1..T_prev K + contiguous block pack
        auto launch_idx_batched = [&](cudaStream_t ist) {
            const int N_qk = (mtp_idx_n_heads + 1) * mtp_idx_head_dim;
            run_mtp_idx_qk_proj_(d_mtp_mix_, mtp_.qsa_idx_qk, d_mtp_idx_qk_, T_bat, mtp_idx_n_heads, mtp_idx_head_dim, ist);
            kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<
                dim3(1u, static_cast<unsigned>(mtp_idx_n_heads + 1)), 128, 0, ist>>>(
                d_mtp_idx_qk_, mtp_.qsa_idx_qn, d_pos_8, d_mtp_idx_qi8_, d_mtp_idx_qsc_,
                d_mtp_idx_k_raw_, 1, mtp_idx_n_heads, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
            dmtp::dmtp_mtp_idx_k_store_kernel<128><<<static_cast<unsigned>(T_prev), 128, 0, ist>>>(
                d_mtp_idx_qk_ + N_qk, d_pos_8 + 1, d_mtp_idx_k_raw_, T_prev,
                N_qk, mtp_idx_n_heads * mtp_idx_head_dim, mtp_raw_ring_mask, d_valid_mtp);
            const unsigned kMaxBlks = static_cast<unsigned>((T_bat + 7) / 4); // 3 blocks max for B=8, 5 blocks max for B=16
            dmtp::dmtp_mtp_idx_pack_blocks_step_kernel<128, 64><<<kMaxBlks, 128, 0, ist>>>(
                d_mtp_idx_k_raw_, mtp_.qsa_idx_kn, d_pos_8, d_valid_mtp,
                d_mtp_idx_k_i8_, d_mtp_idx_k_sc_, rope_theta, rms_norm_eps, mtp_raw_ring_mask);
        };

        const bool overlap_idx = use_aux && (mtp_.qsa_idx_qk != nullptr);
        if (overlap_idx) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            launch_idx_batched(st_aux_);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
        }

        // Q_gate for row 0 ONLY (skips 7x wasted Q_gate compute!), KV for all 8 rows (shared weights!)
        run_linear_(d_mtp_mix_, mtp_.qsa_q_gate, d_mtp_qkv_, 1, stream, LinearScratchSlot::Main);
        run_linear_(d_mtp_mix_, mtp_.qsa_kv, d_mtp_kv_raw_, T_bat, stream, LinearScratchSlot::Main);

        // Scatter row 0 (Q + K/V) + device-masked rows 1..7 (KV-only)
        kernels::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<
            dim3(1u, static_cast<unsigned>(mtp_qsa_q_heads + mtp_qsa_kv_heads)), 256, 0, stream>>>(
            d_mtp_qkv_, d_mtp_kv_raw_, d_mtp_q_, mtp_.qsa_q_norm, mtp_.qsa_k_norm,
            nullptr, nullptr, d_mtp_kv_k8v8_, d_mtp_kv_sc_, d_mtp_page_table_, d_pos_8,
            1, mtp_qsa_q_heads, mtp_qsa_kv_heads, rope_theta, rms_norm_eps, nullptr);
        dmtp::dmtp_mtp_kv_only_scatter_k8v8_kernel<256, 64><<<
            dim3(static_cast<unsigned>(T_prev), static_cast<unsigned>(mtp_qsa_kv_heads)), 256, 0, stream>>>(
            d_mtp_kv_raw_ + 2 * C_kv, mtp_.qsa_k_norm, d_mtp_kv_k8v8_, d_mtp_kv_sc_,
            d_mtp_page_table_, d_pos_8 + 1, T_prev, mtp_qsa_kv_heads, rope_theta, rms_norm_eps, d_valid_mtp);

        if (overlap_idx) {
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else if (mtp_.qsa_idx_qk != nullptr) {
            launch_idx_batched(stream);
        }

        run_mtp_single_step_tail_(d_pos_8, stream);
    }

    // MTP-T1 Single-Token Full Forward -> `d_h_mtp_` [1, H]
    void run_mtp_single_step_(
        const __nv_bfloat16* d_x_pre_mixer_4H, const int32_t* d_anchor_tok, const int32_t* d_pos_mtp,
        cudaStream_t stream, bool precomputed_fc_hid = false
    ) {
        run_mtp_kv_prep_(d_x_pre_mixer_4H, d_anchor_tok, d_pos_mtp, 1, stream, /*kv_only=*/false, precomputed_fc_hid);
        run_mtp_single_step_tail_(d_pos_mtp, stream);
    }

    void run_mtp_single_step_tail_(const int32_t* d_pos_mtp, cudaStream_t stream) {

        const int C_q = mtp_qsa_q_heads * mtp_qsa_head_dim;
        const int B_budget = mtp_idx_budget / 4;
        const int32_t* sparse_ptr = nullptr;
        if (mtp_.qsa_idx_qk != nullptr && max_blocks > B_budget) {
            kernels::launch_qsa_rows_int8_fp16(
                d_mtp_idx_qi8_, d_mtp_idx_qsc_, d_mtp_idx_k_i8_, d_mtp_idx_k_sc_,
                d_mtp_idx_sc_, 1, max_blocks, mtp_idx_head_dim, stream, d_pos_mtp);
            kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                d_mtp_idx_sc_, d_pos_mtp, d_mtp_sparse_, 1, max_blocks, B_budget, stream, /*sort=*/false);
            sparse_ptr = d_mtp_sparse_;
        }

        // QSA FlashDecode K8V8 + O_proj
        kernels::launch_qsa_flash_decode_k8v8(
            d_mtp_q_, reinterpret_cast<const uint32_t*>(d_mtp_kv_k8v8_), d_mtp_kv_sc_,
            d_mtp_page_table_, d_pos_mtp, sparse_ptr, B_budget,
            d_mtp_qkv_ + C_q, d_mtp_pm_, d_mtp_pl_, d_mtp_po_,
            d_mtp_attn_, 1, mtp_qsa_q_heads, mtp_qsa_kv_heads, /*fuse_h64_rot=*/false, stream, 2 * C_q, nullptr);
        run_linear_(d_mtp_attn_, mtp_.qsa_o_proj, d_mtp_y_, 1, stream);

        // Attn HC writeback + MLP HC readout (strictly non-aliasing prev_inj=d_mtp_inj_ vs inj_out=d_mtp_inj_alt_!)
        run_hc_readout_<true>(d_mtp_X_, d_mtp_y_, d_mtp_inj_, mtp_.mlp_hc, d_mtp_inj_alt_, d_mtp_mix_, 1, stream);

        // Shared Expert (st_aux_) || Routed MoE router (stream), joining right BEFORE fused MoE+shared+HC!
        const bool use_aux = aux_overlap_enabled && (st_aux_ != nullptr);
        if (use_aux) {
            OPTC_CK(cudaEventRecord(ev_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_fork_, 0));
            run_linear_(d_mtp_mix_, mtp_.shared_gate_up, d_mtp_sh_gu_, 1, st_aux_, LinearScratchSlot::Aux);
            dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((mtp_shared_inter + 255) / 256), 256, 0, st_aux_>>>(
                d_mtp_sh_gu_, d_mtp_sh_sw_, 1, mtp_shared_inter);
            run_linear_(d_mtp_sh_sw_, mtp_.shared_down, d_mtp_sh_y_, 1, st_aux_, LinearScratchSlot::Aux);
            OPTC_CK(cudaEventRecord(ev_join_, st_aux_));
        } else {
            run_linear_(d_mtp_mix_, mtp_.shared_gate_up, d_mtp_sh_gu_, 1, stream, LinearScratchSlot::Main);
            dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((mtp_shared_inter + 255) / 256), 256, 0, stream>>>(
                d_mtp_sh_gu_, d_mtp_sh_sw_, 1, mtp_shared_inter);
            run_linear_(d_mtp_sh_sw_, mtp_.shared_down, d_mtp_sh_y_, 1, stream, LinearScratchSlot::Main);
        }

        // Routed MoE (`router_topk_sort_fast_t1` -> `launch_moe_nvfp4_fused_shared_hc_t1` -> updates `d_mtp_X_` in-place!)
        kernels::launch_router_topk_sort_fast_t1(
            d_mtp_mix_, mtp_.moe.w_gate, d_mtp_rlogits_, d_mtp_raw_exp_, d_mtp_raw_w_,
            d_mtp_u_active_, d_mtp_act_exp_, d_mtp_tok_off_, d_mtp_tok_ids_, d_mtp_tok_wts_, d_mtp_slot_map_,
            1, H, mtp_n_experts, mtp_top_k, stream);
        if (use_aux) {
            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
        }
        kernels::launch_moe_nvfp4_fused_shared_hc_t1(
            d_mtp_mix_,
            mtp_.moe.wg_q4, mtp_.moe.wg_s1, mtp_.moe.wg_s2,
            mtp_.moe.wu_q4, mtp_.moe.wu_s1, mtp_.moe.wu_s2,
            mtp_.moe.wd_q4, mtp_.moe.wd_s1, mtp_.moe.wd_s2,
            d_mtp_act_exp_, d_mtp_tok_off_, d_mtp_tok_ids_, d_mtp_tok_wts_,
            d_mtp_moe_mid_, d_mtp_sh_y_, mtp_.shared_expert_gate, d_mtp_inj_alt_, d_mtp_X_,
            mtp_top_k, H, mtp_moe_inter, stream, d_mtp_u_active_);

        // Final MTP `hyper_connection_mixer` -> `d_h_mtp_` [1, H]
        run_hc_readout_<false>(d_mtp_X_, nullptr, nullptr, mtp_.final_hc, nullptr, d_h_mtp_, 1, stream);
    }

    bool can_use_w2_prenorm_hc_(int32_t B_tot) const {
        if (target_embed_ == nullptr) return false;
        if (!dmtp::dmtp_draft_w2_enabled()) return false;
        if (H != dmtp::kHidden || hc_lowrank != 256 || B_tot < 2 || B_tot > 16) return false;
        if (!dmtp_hc_mixer_.w_down.is_int8() || !dmtp_hc_mixer_.w_up.is_int8()) return false;
        for (int l = 0; l < dmtp_num_layers; ++l) {
            const auto& L = dmtp_layers_[static_cast<size_t>(l)];
            if (!L.attn_hc.w_down.is_int8() || !L.attn_hc.w_up.is_int8()) return false;
            if (!L.mlp_hc.w_down.is_int8()  || !L.mlp_hc.w_up.is_int8())  return false;
        }
        return true;
    }

    // One DMTP B=8 (or Dual-Root 2xB=8 = 16, or B=16) Hyper-Connection Layer (Attn + MLP with DFlash2 conv & clip!)
    void run_dmtp_block_layer_(
        int l, cudaStream_t stream, int n_branches = 1, int block_size_override = 0,
        bool capture_chain2_bridge = false, bool w2_prenorm_hc = false, const float* next_hc_gamma = nullptr
    ) {
        const auto& L  = dmtp_layers_[static_cast<size_t>(l)];
        const int B_br = (block_size_override > 0) ? block_size_override : dmtp_block_size;
        const int B    = n_branches * B_br;
        const bool full = (l + 1 == dmtp_num_layers);
        __half* w2_xh16 = w2_prenorm_hc ? reinterpret_cast<__half*>(d_hc_xnorm_) : nullptr;
        float*  w2_xsc  = w2_prenorm_hc ? reinterpret_cast<float*>(d_hc_mdown_)  : nullptr;
        float*  w2_ir   = w2_prenorm_hc ? (w2_xsc + 512)                         : nullptr;

        // 1) Attention sub-block
        if (w2_prenorm_hc) {
            dmtp::launch_dmtp_hc_readout_prenorm_w2(
                d_dmtp_S_, L.attn_hc.gamma, w2_xh16, w2_xsc, w2_ir,
                L.attn_hc.w_down.q8, L.attn_hc.w_down.sc,
                L.attn_hc.w_up.q8, L.attn_hc.w_up.sc, L.attn_hc.w_inj, d_dmtp_inj_, d_dmtp_m_,
                d_hc_ws_, d_hc_sk_done_, B, H, hc_lowrank, stream);
        } else {
            run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, L.attn_hc, d_dmtp_inj_, d_dmtp_m_, B, stream);
        }
        run_linear_(d_dmtp_m_, L.attention_conv.kernel_projection, d_dmtp_cproj_, B, stream);
        dmtp::launch_dflash_conv_prepare(d_dmtp_m_, d_dmtp_cproj_, L.attention_conv.base_kernel, d_dmtp_cin_, B, H, stream, B_br);
        run_linear_(d_dmtp_cin_, L.qkvg, d_dmtp_qkvg_, B, stream);
        dmtp::launch_dmtp_qk_norm_rope(d_dmtp_qkvg_, L.q_norm, L.k_norm, d_frontier_, B, d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_, stream, B_br);
        if (capture_chain2_bridge && d_chain2_bridge_k_[static_cast<size_t>(l)] != nullptr) {
            dmtp::dmtp_chain2_copy_kv_rows_kernel<<<static_cast<unsigned>(B_br), 256, 0, stream>>>(
                d_dmtp_kb_, d_dmtp_vb_,
                d_chain2_bridge_k_[static_cast<size_t>(l)], d_chain2_bridge_v_[static_cast<size_t>(l)],
                B_br);
        }
        const int32_t l4_qsa_blks = (full && mtp_.qsa_idx_qk != nullptr && max_blocks > (mtp_idx_budget / 4))
            ? (mtp_idx_budget / 4) : 0;
        dmtp::launch_dmtp_attention(
            d_dmtp_q_, d_dmtp_kb_, d_dmtp_vb_,
            d_dmtp_k_[static_cast<size_t>(l)], d_dmtp_v_[static_cast<size_t>(l)],
            d_frontier_, B,
            full ? -1 : dmtp::kDmtpRing,
            full ? 0x7fffffff : (dmtp::kDmtpRing - 1),
            full ? dmtp::kDmtpFullSplits : dmtp::kDmtpSwaSplits,
            d_dmtp_qkvg_, d_dmtp_attn_, d_dmtp_attn_ws_, stream,
            (full && dmtp_full_fp8) ? d_dmtp_full_scales_ : nullptr, B_br,
            l4_qsa_blks > 0 ? d_mtp_sparse_ : nullptr, l4_qsa_blks);
        run_linear_(d_dmtp_attn_, L.o_proj, d_dmtp_sub_, B, stream);
        // `optc` HC emits pre-sigmoid `d_dmtp_inj_` -> INJ_PRESIGMOID = true!
        dmtp::launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
            d_dmtp_sub_, d_dmtp_cproj_, L.attention_conv.base_kernel,
            d_dmtp_inj_, dmtp_clip_attn, d_dmtp_S_, B, H, stream, B_br,
            w2_prenorm_hc ? L.mlp_hc.gamma : nullptr, w2_xh16, w2_xsc, w2_ir, rms_norm_eps);

        // 2) MLP sub-block (`clip = 1000.0f`)
        if (w2_prenorm_hc) {
            dmtp::launch_dmtp_hc_readout_prenorm_w2(
                d_dmtp_S_, L.mlp_hc.gamma, w2_xh16, w2_xsc, w2_ir,
                L.mlp_hc.w_down.q8, L.mlp_hc.w_down.sc,
                L.mlp_hc.w_up.q8, L.mlp_hc.w_up.sc, L.mlp_hc.w_inj, d_dmtp_inj_, d_dmtp_m_,
                d_hc_ws_, d_hc_sk_done_, B, H, hc_lowrank, stream);
        } else {
            run_hc_readout_<false>(d_dmtp_S_, nullptr, nullptr, L.mlp_hc, d_dmtp_inj_, d_dmtp_m_, B, stream);
        }
        run_linear_(d_dmtp_m_, L.mlp_conv.kernel_projection, d_dmtp_cproj_, B, stream);
        dmtp::launch_dflash_conv_prepare(d_dmtp_m_, d_dmtp_cproj_, L.mlp_conv.base_kernel, d_dmtp_cin_, B, H, stream, B_br);
        run_linear_(d_dmtp_cin_, L.gate_up, d_dmtp_mlp_gu_, B, stream);
        dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((B * dmtp::kDmtpInter + 255) / 256), 256, 0, stream>>>(
            d_dmtp_mlp_gu_, d_dmtp_mlp_h_, B, dmtp::kDmtpInter);
        run_linear_(d_dmtp_mlp_h_, L.down_proj, d_dmtp_sub_, B, stream);
        dmtp::launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
            d_dmtp_sub_, d_dmtp_cproj_, L.mlp_conv.base_kernel,
            d_dmtp_inj_, dmtp_clip_mlp, d_dmtp_S_, B, H, stream, B_br,
            next_hc_gamma, w2_xh16, w2_xsc, w2_ir, rms_norm_eps);
    }

    void run_draft_head_logits_(const __half* x_rot, int32_t rows, cudaStream_t stream) {
        const unsigned grid_v = static_cast<unsigned>((draft_vocab_size + 3) / 4);
        if (rows <= 1) {
            dmtp::dmtp_h64_int6_head_logits_kernel<1><<<grid_v, 128, 0, stream>>>(
                x_rot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                d_head_logits_, rows, draft_vocab_size, H);
        } else if (dmtp::dmtp_head_tc_enabled() && rows <= 8 && (H % 256 == 0)) {
            dmtp::launch_dmtp_h64_int6_head_logits_tc(
                x_rot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                d_head_logits_, rows, draft_vocab_size, H, stream);
        } else if (rows <= 6) {
            if (dmtp::dmtp_draft_w2_enabled()) {
                dmtp::dmtp_h64_int6_head_logits_w2_kernel<6><<<grid_v, 128, 0, stream>>>(
                    x_rot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                    d_head_logits_, rows, draft_vocab_size, H);
            } else {
                dmtp::dmtp_h64_int6_head_logits_kernel<6><<<grid_v, 128, 0, stream>>>(
                    x_rot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                    d_head_logits_, rows, draft_vocab_size, H);
            }
        } else if (rows <= 12) {
            dmtp::dmtp_h64_int6_head_logits_kernel<12><<<grid_v, 128, 0, stream>>>(
                x_rot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                d_head_logits_, rows, draft_vocab_size, H);
        } else {
            dmtp::dmtp_h64_int6_head_logits_kernel<dmtp::kDmtpMaxScoredSlots><<<grid_v, 128, 0, stream>>>(
                x_rot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                d_head_logits_, rows, draft_vocab_size, H);
        }
    }

    void run_draft_head_supp_(const __nv_bfloat16* x, int32_t rows, cudaStream_t stream) {
        constexpr unsigned kSuppBlocks = static_cast<unsigned>(dmtp::kDmtpMaxSupp / 4);
        if (dmtp::dmtp_draft_w2_enabled() && (H % 256 == 0)) {
            if (rows <= 1) {
                dmtp::dmtp_score_supplement_int6_g32_w2_kernel<1><<<kSuppBlocks, 128, 0, stream>>>(
                    x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                    d_supp_ids_, d_supp_count_, d_supp_logits_, H);
            } else if (rows <= 6) {
                dmtp::dmtp_score_supplement_int6_g32_w2_kernel<6><<<kSuppBlocks, 128, 0, stream>>>(
                    x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                    d_supp_ids_, d_supp_count_, d_supp_logits_, H);
            } else if (rows <= 12) {
                dmtp::dmtp_score_supplement_int6_g32_w2_kernel<12><<<kSuppBlocks, 128, 0, stream>>>(
                    x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                    d_supp_ids_, d_supp_count_, d_supp_logits_, H);
            } else {
                dmtp::dmtp_score_supplement_int6_g32_w2_kernel<dmtp::kDmtpMaxScoredSlots><<<kSuppBlocks, 128, 0, stream>>>(
                    x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                    d_supp_ids_, d_supp_count_, d_supp_logits_, H);
            }
            return;
        }
        if (rows <= 1) {
            dmtp::dmtp_score_supplement_int6_g32_kernel<1><<<kSuppBlocks, 128, 0, stream>>>(
                x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                d_supp_ids_, d_supp_count_, d_supp_logits_, H);
        } else if (rows <= 6) {
            dmtp::dmtp_score_supplement_int6_g32_kernel<6><<<kSuppBlocks, 128, 0, stream>>>(
                x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                d_supp_ids_, d_supp_count_, d_supp_logits_, H);
        } else if (rows <= 12) {
            dmtp::dmtp_score_supplement_int6_g32_kernel<12><<<kSuppBlocks, 128, 0, stream>>>(
                x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                d_supp_ids_, d_supp_count_, d_supp_logits_, H);
        } else {
            dmtp::dmtp_score_supplement_int6_g32_kernel<dmtp::kDmtpMaxScoredSlots><<<kSuppBlocks, 128, 0, stream>>>(
                x, rows, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                d_supp_ids_, d_supp_count_, d_supp_logits_, H);
        }
    }

    // 32K H64-INT6 Draft Head + 512 OOV Supplement (`INT6-g32`) + Exact Top-16 (supports rows in {1, 6, 12, 14}!)
    void propose_topk16_(
        const __nv_bfloat16* x, int32_t rows, float* out_vals, int32_t* out_ids, cudaStream_t stream,
        bool supp_already_on_aux = false, cudaEvent_t ev_supp_ready = nullptr
    ) {
        if (has_draft_head && draft_vocab_size > 0) {
            const bool use_w2_fused = dmtp::dmtp_draft_w2_enabled() && !draft_head_.is_bf16() &&
                                      (H == dmtp::kHidden) && ((rows == 1) || (rows >= 7 && rows <= 16)) &&
                                      (((draft_vocab_size + 63) / 64) <= dmtp::kDmtpMaxTopkTiles);
            if (use_w2_fused) {
                int32_t n_tiles = 0;
                if (rows == 1) {
                    n_tiles = std::min<int32_t>(512, std::max<int32_t>(1, (draft_vocab_size + 7) / 8));
                    dmtp::dmtp_h64_int6_head_t1_topk16_w2_kernel<<<static_cast<unsigned>(n_tiles), 256, 0, stream>>>(
                        x, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                        d_topk_ws_, draft_vocab_size);
                } else {
                    dmtp::dmtp_h64_rotate_bf16_to_fp16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                        x, d_head_xrot_, rows, H);
                    n_tiles = (draft_vocab_size + 127) / 128;
                    if (rows <= 8) {
                        dmtp::dmtp_h64_int6_head_topk16_tc_w2_kernel<8><<<static_cast<unsigned>(n_tiles), 256, 0, stream>>>(
                            d_head_xrot_, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                            d_topk_ws_, draft_vocab_size, H, rows);
                    } else {
                        dmtp::dmtp_h64_int6_head_topk16_tc_w2_kernel<16><<<static_cast<unsigned>(n_tiles), 256, 0, stream>>>(
                            d_head_xrot_, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                            d_topk_ws_, draft_vocab_size, H, rows);
                    }
                }
                const float*   supp_l = nullptr;
                const int32_t* supp_i = nullptr;
                const int32_t* supp_c = nullptr;
                if (target_lm_head_.qlo != nullptr) {
                    if (supp_already_on_aux && ev_supp_ready != nullptr) {
                        OPTC_CK(cudaStreamWaitEvent(stream, ev_supp_ready, 0));
                    } else {
                        run_draft_head_supp_(x, rows, stream);
                    }
                    supp_l = d_supp_logits_;
                    supp_i = d_supp_ids_;
                    supp_c = d_supp_count_;
                }
                dmtp::launch_dflash_topk16_stage2_nblk(
                    d_topk_ws_, rows, n_tiles, d_draft_vocab_ids_,
                    out_vals, out_ids, stream, supp_l, supp_i, supp_c);
                return;
            }
            if (draft_head_.is_bf16()) {
                dmtp::launch_dmtp_bf16_gemv<true>(x, draft_head_.bf16, d_head_logits_, rows, draft_vocab_size, H, stream);
            } else {
                dmtp::dmtp_h64_rotate_bf16_to_fp16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                    x, d_head_xrot_, rows, H);
                run_draft_head_logits_(d_head_xrot_, rows, stream);
            }

            const float*   supp_l = nullptr;
            const int32_t* supp_i = nullptr;
            const int32_t* supp_c = nullptr;
            if (target_lm_head_.qlo != nullptr) {
                if (supp_already_on_aux && ev_supp_ready != nullptr) {
                    OPTC_CK(cudaStreamWaitEvent(stream, ev_supp_ready, 0));
                } else {
                    run_draft_head_supp_(x, rows, stream);
                }
                supp_l = d_supp_logits_;
                supp_i = d_supp_ids_;
                supp_c = d_supp_count_;
            }
            dmtp::launch_dflash_topk16(
                d_head_logits_, rows, draft_vocab_size, d_draft_vocab_ids_,
                d_topk_ws_, out_vals, out_ids, stream, supp_l, supp_i, supp_c);
        } else if (target_lm_head_.qlo != nullptr) {
            // Full 248K fallback using target INT6-g32 LM Head
            kernels::launch_lm_head_int6_g32(
                x, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                d_head_logits_, rows, vocab_size, H, stream);
            dmtp::launch_dflash_topk16(
                d_head_logits_, rows, vocab_size, nullptr, d_topk_ws_, out_vals, out_ids, stream);
        }
    }

    // ========================================================================
    // PR #39 Batched Speculation (`c = 2..8`): Lazy Scratch (`0 B` Idle!),
    // Batched Tap/MTP Ingest, and Batched MTP-T1 + 5L DMTP Drafting
    // ========================================================================
    struct LazyDmtpBatchScratch {
        bool   allocated = false;
        size_t total_bytes = 0;

        // Per-slot saved post-Layer-39 4-stream anchor hidden state [8, 4*H]
        __nv_bfloat16* d_slot_anchor_x = nullptr;

        // Batched MTP-T1 (`T_mtp <= 32`, `n_spec <= 8`)
        __nv_bfloat16* d_mtp_x_in      = nullptr; // [32, 4*H]
        __nv_bfloat16* d_mtp_emb       = nullptr; // [32, H]
        __nv_bfloat16* d_mtp_emb_n     = nullptr; // [32, H]
        __nv_bfloat16* d_mtp_e         = nullptr; // [32, H]
        __nv_bfloat16* d_mtp_hid_n     = nullptr; // [32, 4*H]
        __nv_bfloat16* d_mtp_h         = nullptr; // [32, 4*H]
        __nv_bfloat16* d_mtp_X         = nullptr; // [32, 4*H]
        __nv_bfloat16* d_mtp_mix       = nullptr; // [32, H]
        float*         d_mtp_inj       = nullptr; // [32, 4]
        float*         d_mtp_inj_alt   = nullptr; // [32, 4]
        __nv_bfloat16* d_mtp_qkv       = nullptr; // [8, 2*C_q]
        __nv_bfloat16* d_mtp_kv_raw    = nullptr; // [32, 2*C_kv]
        __nv_bfloat16* d_mtp_q         = nullptr; // [8, C_q]
        __nv_bfloat16* d_mtp_attn      = nullptr; // [8, C_q]
        __nv_bfloat16* d_mtp_y         = nullptr; // [8, H]
        __nv_bfloat16* d_mtp_sh_gu     = nullptr; // [8, 2*Is]
        __nv_bfloat16* d_mtp_sh_sw     = nullptr; // [8, Is]
        __nv_bfloat16* d_mtp_sh_y      = nullptr; // [8, H]
        float*         d_mtp_rlogits   = nullptr; // [8, E]
        int32_t*       d_mtp_raw_exp   = nullptr; // [8 * K]
        float*         d_mtp_raw_w     = nullptr; // [8 * K]
        int32_t*       d_mtp_u_active  = nullptr; // [1]
        int32_t*       d_mtp_act_exp   = nullptr; // [max_U]
        int32_t*       d_mtp_tok_off   = nullptr; // [max_U + 1]
        int32_t*       d_mtp_tok_ids   = nullptr; // [8 * K]
        float*         d_mtp_tok_wts   = nullptr; // [8 * K]
        int32_t*       d_mtp_slot_map  = nullptr; // [8 * K]
        __nv_bfloat16* d_mtp_moe_mid   = nullptr; // [8 * K, I_moe]
        __nv_bfloat16* d_mtp_moe_out   = nullptr; // [8 * K, H]
        __nv_bfloat16* d_mtp_moe_y     = nullptr; // [8, H]
        __nv_bfloat16* d_h_mtp         = nullptr; // [8, H]
        __nv_bfloat16* d_cond_norm     = nullptr; // [8, H]
        __nv_bfloat16* d_cond_r        = nullptr; // [8, R_cond]
        __nv_bfloat16* d_cond_delta    = nullptr; // [8, H]

        // Batched 5L DMTP (`T_draft <= 32`, `S_SPLITS = 16`)
        __nv_bfloat16* d_dmtp_feat     = nullptr; // [32, 5*H]
        __nv_bfloat16* d_dmtp_ctx      = nullptr; // [32, H]
        __nv_bfloat16* d_dmtp_ctx_n    = nullptr; // [32, H]
        __nv_bfloat16* d_dmtp_ctx_kv   = nullptr; // [32, 2*512]
        __nv_bfloat16* d_dmtp_S        = nullptr; // [32, 4*H]
        __nv_bfloat16* d_dmtp_m        = nullptr; // [32, H]
        __nv_bfloat16* d_dmtp_cproj    = nullptr; // [32, 4*(H/16)]
        __nv_bfloat16* d_dmtp_cin      = nullptr; // [32, H]
        __nv_bfloat16* d_dmtp_qkvg     = nullptr; // [32, 9216]
        __nv_bfloat16* d_dmtp_q        = nullptr; // [32, 4096]
        __nv_bfloat16* d_dmtp_kb       = nullptr; // [32, 512]
        __nv_bfloat16* d_dmtp_vb       = nullptr; // [32, 512]
        __nv_bfloat16* d_dmtp_attn     = nullptr; // [32, 4096]
        __nv_bfloat16* d_dmtp_sub      = nullptr; // [32, H]
        __nv_bfloat16* d_dmtp_mlp_gu   = nullptr; // [32, 1024]
        __nv_bfloat16* d_dmtp_mlp_h    = nullptr; // [32, 512]
        __nv_bfloat16* d_dmtp_out      = nullptr; // [32, H]
        float*         d_dmtp_inj      = nullptr; // [32, 4]
        float*         d_dmtp_attn_ws  = nullptr; // [32, 16, 16, 260] = 8.13 MiB
        __nv_bfloat16* d_scored_rows   = nullptr; // [32, H]
        float*         d_g_proj        = nullptr; // [32, R_sel]
        __half*        d_head_xrot     = nullptr; // [8, H]
        float*         d_head_logits   = nullptr; // [8, head_v] (<= 7.58 MiB even without draft_head!)
        uint64_t*      d_topk_ws       = nullptr; // [8, 64, 16]
        float*         d_topk_vals     = nullptr; // [32, 16]
        int32_t*       d_topk_ids      = nullptr; // [32, 16]
        float*         d_t1_topk_vals  = nullptr; // [8, 16]
        int32_t*       d_t1_topk_ids   = nullptr; // [8, 16]
        int32_t*       d_t1_out        = nullptr; // [8]
        int32_t*       d_drafts_out    = nullptr; // [8, 8]

        // Device & pinned host metadata
        dmtp::DmtpBatchIngestMetaDevice* d_ing_meta = nullptr;
        dmtp::DmtpBatchIngestMetaDevice* h_ing_meta = nullptr;
        dmtp::DmtpBatchDraftMetaDevice*  d_drf_meta = nullptr;
        dmtp::DmtpBatchDraftMetaDevice*  h_drf_meta = nullptr;
        int32_t*                         h_drafts_out = nullptr; // pinned [64]

        // Backing single contiguous GPU allocation (1 cudaMalloc / 1 cudaFree!)
        void* d_arena_base = nullptr;
    };

    LazyDmtpBatchScratch batch_sc_{};

    void propose_topk16_batched_(
        const __nv_bfloat16* x, int32_t rows, float* out_vals, int32_t* out_ids, cudaStream_t stream
    ) {
        if (rows <= 0) return;
        // Chunk in slices of <= 8 rows so d_head_logits stays <= 1.5 MiB (with draft_head) / <= 7.58 MiB (fallback),
        // AND OOV supplement is disabled (d_supp_count = nullptr) per PR #39 P0-2!
        for (int32_t off = 0; off < rows; off += dmtp::kDmtpBatchHeadChunk) {
            const int32_t rc = std::min<int32_t>(dmtp::kDmtpBatchHeadChunk, rows - off);
            const __nv_bfloat16* x_sub = x + static_cast<size_t>(off) * H;
            float*   v_sub = out_vals + static_cast<size_t>(off) * dmtp::kDmtpSelectorTopK;
            int32_t* i_sub = out_ids  + static_cast<size_t>(off) * dmtp::kDmtpSelectorTopK;

            if (has_draft_head && draft_vocab_size > 0) {
                if (draft_head_.is_bf16()) {
                    dmtp::launch_dmtp_bf16_gemv<true>(
                        x_sub, draft_head_.bf16, batch_sc_.d_head_logits, rc, draft_vocab_size, H, stream);
                } else {
                    dmtp::dmtp_h64_rotate_bf16_to_fp16_kernel<<<static_cast<unsigned>(rc), 256, 0, stream>>>(
                        x_sub, batch_sc_.d_head_xrot, rc, H);
                    if (dmtp::dmtp_head_tc_enabled() && rc >= 2 && rc <= 8 && (H % 256 == 0)) {
                        dmtp::launch_dmtp_h64_int6_head_logits_tc(
                            batch_sc_.d_head_xrot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                            batch_sc_.d_head_logits, rc, draft_vocab_size, H, stream);
                    } else {
                        const unsigned grid_v = static_cast<unsigned>((draft_vocab_size + 3) / 4);
                        dmtp::dmtp_h64_int6_head_logits_kernel<8><<<grid_v, 128, 0, stream>>>(
                            batch_sc_.d_head_xrot, draft_head_.h64.qlo, draft_head_.h64.qhi, draft_head_.h64.sc,
                            batch_sc_.d_head_logits, rc, draft_vocab_size, H);
                    }
                }
                dmtp::launch_dflash_topk16(
                    batch_sc_.d_head_logits, rc, draft_vocab_size, d_draft_vocab_ids_,
                    batch_sc_.d_topk_ws, v_sub, i_sub, stream,
                    /*supp_logits=*/nullptr, /*supp_ids=*/nullptr, /*supp_count=*/nullptr);
            } else if (target_lm_head_.qlo != nullptr) {
                kernels::launch_lm_head_int6_g32(
                    x_sub, target_lm_head_.qlo, target_lm_head_.qhi, target_lm_head_.sc,
                    batch_sc_.d_head_logits, rc, vocab_size, H, stream);
                dmtp::launch_dflash_topk16(
                    batch_sc_.d_head_logits, rc, vocab_size, nullptr,
                    batch_sc_.d_topk_ws, v_sub, i_sub, stream,
                    /*supp_logits=*/nullptr, /*supp_ids=*/nullptr, /*supp_count=*/nullptr);
            }
        }
    }

public:
    size_t batch_scratch_bytes() const noexcept {
        return batch_sc_.allocated ? batch_sc_.total_bytes : 0ULL;
    }

    size_t estimate_batch_scratch_bytes() const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const int C_q  = mtp_qsa_q_heads * mtp_qsa_head_dim;
        const int C_kv = mtp_qsa_kv_heads * mtp_qsa_head_dim;
        const int max_slots = dmtp::kDmtpBatchMaxSlots * mtp_top_k;
        const int max_u     = std::min(max_slots, mtp_n_experts);
        const int head_v    = (has_draft_head && draft_vocab_size > 0) ? draft_vocab_size : vocab_size;
        constexpr int kT    = dmtp::kDmtpBatchMaxDraftT; // 32
        constexpr int kS    = dmtp::kDmtpBatchMaxSlots;  // 8

        size_t tot = 0ULL;
        auto add = [&](size_t bytes) { tot += align256(bytes); };
        add(static_cast<size_t>(kS) * 4 * H * sizeof(__nv_bfloat16)); // d_slot_anchor_x
        add(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)); // d_mtp_x_in
        add(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16) * 4); // emb, emb_n, e, mix
        add(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16) * 3); // hid_n, h, X
        add(static_cast<size_t>(kT) * 4 * sizeof(float) * 2); // inj, inj_alt
        add(static_cast<size_t>(kS) * 2 * C_q * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * 2 * C_kv * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kS) * C_q * sizeof(__nv_bfloat16) * 2); // q, attn
        add(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16) * 6); // y, sh_y, moe_y, h_mtp, cond_norm, cond_delta
        add(static_cast<size_t>(kS) * 3 * mtp_shared_inter * sizeof(__nv_bfloat16)); // sh_gu, sh_sw
        add(static_cast<size_t>(kS) * mtp_n_experts * sizeof(float));
        add(static_cast<size_t>(max_slots) * sizeof(int32_t) * 3 + static_cast<size_t>(max_slots) * sizeof(float) * 2);
        add(static_cast<size_t>(max_u + 2) * sizeof(int32_t) * 2);
        add(static_cast<size_t>(max_slots) * (mtp_moe_inter + H) * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kS) * dmtp_cond_rank * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * dmtp_n_taps * H * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16) * 7); // ctx, ctx_n, m, cin, sub, out, scored_rows
        add(static_cast<size_t>(kT) * 2 * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)); // d_dmtp_S
        add(static_cast<size_t>(kT) * 4 * (H / dmtp::kDmtpConvGroupSz) * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * dmtp::kDmtpQkvgRows * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * (2 * dmtp::kDmtpQDim + 2 * dmtp::kDmtpKvDim) * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * 3 * dmtp::kDmtpInter * sizeof(__nv_bfloat16));
        add(static_cast<size_t>(kT) * 4 * sizeof(float));
        add(static_cast<size_t>(kT) * dmtp::kDmtpQHeads * dmtp::kDmtpBatchSwaSplits * dmtp::kDmtpSplitStride * sizeof(float));
        add(static_cast<size_t>(kT) * dmtp_sel_rank * sizeof(float));
        add(static_cast<size_t>(dmtp::kDmtpBatchHeadChunk) * H * sizeof(__half));
        add(static_cast<size_t>(dmtp::kDmtpBatchHeadChunk) * head_v * sizeof(float));
        add(static_cast<size_t>(dmtp::kDmtpBatchHeadChunk) * dmtp::kDmtpTopkTiles * dmtp::kDmtpSelectorTopK * sizeof(uint64_t));
        add(static_cast<size_t>(kT + kS) * dmtp::kDmtpSelectorTopK * (sizeof(float) + sizeof(int32_t)));
        add(sizeof(dmtp::DmtpBatchIngestMetaDevice) + sizeof(dmtp::DmtpBatchDraftMetaDevice) + 1024ULL);
        return tot;
    }

    // Wave Z6-5b (`OPTC_QWEN4_BATCH_DRAFT_GRAPH`): CUDA Graph cache for `draft_step_batched` (`c=2..8`)!
    // Eliminates ~115 ungraphed WDDM launches/round (~0.8-1.0 ms/round) with +0 B idle VRAM.
    std::unordered_map<uint32_t, cudaGraphExec_t> batch_draft_graphs_;
    dmtp::DmtpBatchKvSlabDesc batch_draft_graph_slab_desc_{};

    void destroy_batch_draft_graphs() noexcept {
        for (auto& kv : batch_draft_graphs_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        batch_draft_graphs_.clear();
        batch_draft_graph_slab_desc_ = dmtp::DmtpBatchKvSlabDesc{};
    }

    static bool batch_draft_graph_enabled_() noexcept {
        static const bool en = []() -> bool {
            const char* e = std::getenv("OPTC_QWEN4_BATCH_DRAFT_GRAPH");
            if (!e || !*e) return true;
            return std::atoi(e) != 0;
        }();
        return en;
    }

    void free_batch_scratch() noexcept {
        destroy_batch_draft_graphs();
        if (batch_sc_.d_arena_base) { cudaFree(batch_sc_.d_arena_base);     batch_sc_.d_arena_base = nullptr; }
        if (batch_sc_.h_ing_meta)   { cudaFreeHost(batch_sc_.h_ing_meta);   batch_sc_.h_ing_meta   = nullptr; }
        if (batch_sc_.h_drf_meta)   { cudaFreeHost(batch_sc_.h_drf_meta);   batch_sc_.h_drf_meta   = nullptr; }
        if (batch_sc_.h_drafts_out) { cudaFreeHost(batch_sc_.h_drafts_out); batch_sc_.h_drafts_out = nullptr; }
        batch_sc_ = LazyDmtpBatchScratch{};
    }

    void ensure_batch_scratch(cudaStream_t stream = nullptr) {
        if (batch_sc_.allocated) return;
        const int C_q       = mtp_qsa_q_heads * mtp_qsa_head_dim;
        const int C_kv      = mtp_qsa_kv_heads * mtp_qsa_head_dim;
        const int max_slots = dmtp::kDmtpBatchMaxSlots * mtp_top_k;
        const int max_u     = std::min(max_slots, mtp_n_experts);
        const int head_v    = (has_draft_head && draft_vocab_size > 0) ? draft_vocab_size : vocab_size;
        constexpr int kT    = dmtp::kDmtpBatchMaxDraftT; // 32
        constexpr int kS    = dmtp::kDmtpBatchMaxSlots;  // 8
        constexpr int kHC   = dmtp::kDmtpBatchHeadChunk; // 8

        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t total_b = estimate_batch_scratch_bytes() + 4096ULL;
        void* base = nullptr;
        OPTC_CK(cudaMalloc(&base, total_b));
        OPTC_CK(cudaMemsetAsync(base, 0, total_b, stream));

        uintptr_t bump_cur = reinterpret_cast<uintptr_t>(base);
        auto carve_bytes = [&](size_t bytes) noexcept -> void* {
            bump_cur = (bump_cur + 255ULL) & ~255ULL;
            void* p = reinterpret_cast<void*>(bump_cur);
            bump_cur += bytes;
            return p;
        };

        batch_sc_.d_arena_base    = base;
        batch_sc_.total_bytes     = total_b;
        batch_sc_.d_slot_anchor_x = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * 4 * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_x_in      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_emb       = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_emb_n     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_e         = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_hid_n     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_h         = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_X         = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_mix       = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_inj       = static_cast<float*>(carve_bytes(static_cast<size_t>(kT) * 4 * sizeof(float)));
        batch_sc_.d_mtp_inj_alt   = static_cast<float*>(carve_bytes(static_cast<size_t>(kT) * 4 * sizeof(float)));
        batch_sc_.d_mtp_qkv       = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * 2 * C_q * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_kv_raw    = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 2 * C_kv * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_q         = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * C_q * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_attn      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * C_q * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_y         = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_sh_gu     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * 2 * mtp_shared_inter * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_sh_sw     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * mtp_shared_inter * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_sh_y      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_rlogits   = static_cast<float*>(carve_bytes(static_cast<size_t>(kS) * mtp_n_experts * sizeof(float)));
        batch_sc_.d_mtp_raw_exp   = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(max_slots) * sizeof(int32_t)));
        batch_sc_.d_mtp_raw_w     = static_cast<float*>(carve_bytes(static_cast<size_t>(max_slots) * sizeof(float)));
        batch_sc_.d_mtp_u_active  = static_cast<int32_t*>(carve_bytes(sizeof(int32_t)));
        batch_sc_.d_mtp_act_exp   = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(max_u) * sizeof(int32_t)));
        batch_sc_.d_mtp_tok_off   = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(max_u + 1) * sizeof(int32_t)));
        batch_sc_.d_mtp_tok_ids   = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(max_slots) * sizeof(int32_t)));
        batch_sc_.d_mtp_tok_wts   = static_cast<float*>(carve_bytes(static_cast<size_t>(max_slots) * sizeof(float)));
        batch_sc_.d_mtp_slot_map  = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(max_slots) * sizeof(int32_t)));
        batch_sc_.d_mtp_moe_mid   = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(max_slots) * mtp_moe_inter * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_moe_out   = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(max_slots) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_mtp_moe_y     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_h_mtp         = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_cond_norm     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_cond_r        = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * dmtp_cond_rank * sizeof(__nv_bfloat16)));
        batch_sc_.d_cond_delta    = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kS) * H * sizeof(__nv_bfloat16)));

        batch_sc_.d_dmtp_feat     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp_n_taps * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_ctx      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_ctx_n    = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_ctx_kv   = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 2 * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_S        = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 4 * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_m        = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_cproj    = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 4 * (H / dmtp::kDmtpConvGroupSz) * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_cin      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_qkvg     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpQkvgRows * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_q        = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpQDim * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_kb       = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_vb       = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpKvDim * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_attn     = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpQDim * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_sub      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_mlp_gu   = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * 2 * dmtp::kDmtpInter * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_mlp_h    = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpInter * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_out      = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_dmtp_inj      = static_cast<float*>(carve_bytes(static_cast<size_t>(kT) * 4 * sizeof(float)));
        batch_sc_.d_dmtp_attn_ws  = static_cast<float*>(carve_bytes(
            static_cast<size_t>(kT) * dmtp::kDmtpQHeads * dmtp::kDmtpBatchSwaSplits * dmtp::kDmtpSplitStride * sizeof(float)));
        batch_sc_.d_scored_rows   = static_cast<__nv_bfloat16*>(carve_bytes(static_cast<size_t>(kT) * H * sizeof(__nv_bfloat16)));
        batch_sc_.d_g_proj        = static_cast<float*>(carve_bytes(static_cast<size_t>(kT) * dmtp_sel_rank * sizeof(float)));
        batch_sc_.d_head_xrot     = static_cast<__half*>(carve_bytes(static_cast<size_t>(kHC) * H * sizeof(__half)));
        batch_sc_.d_head_logits   = static_cast<float*>(carve_bytes(static_cast<size_t>(kHC) * head_v * sizeof(float)));
        batch_sc_.d_topk_ws       = static_cast<uint64_t*>(carve_bytes(static_cast<size_t>(kHC) * dmtp::kDmtpTopkTiles * dmtp::kDmtpSelectorTopK * sizeof(uint64_t)));
        batch_sc_.d_topk_vals     = static_cast<float*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpSelectorTopK * sizeof(float)));
        batch_sc_.d_topk_ids      = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(kT) * dmtp::kDmtpSelectorTopK * sizeof(int32_t)));
        batch_sc_.d_t1_topk_vals  = static_cast<float*>(carve_bytes(static_cast<size_t>(kS) * dmtp::kDmtpSelectorTopK * sizeof(float)));
        batch_sc_.d_t1_topk_ids   = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(kS) * dmtp::kDmtpSelectorTopK * sizeof(int32_t)));
        batch_sc_.d_t1_out        = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(kS) * sizeof(int32_t)));
        batch_sc_.d_drafts_out    = static_cast<int32_t*>(carve_bytes(static_cast<size_t>(kS) * 8 * sizeof(int32_t)));
        batch_sc_.d_ing_meta      = static_cast<dmtp::DmtpBatchIngestMetaDevice*>(carve_bytes(sizeof(dmtp::DmtpBatchIngestMetaDevice)));
        batch_sc_.d_drf_meta      = static_cast<dmtp::DmtpBatchDraftMetaDevice*>(carve_bytes(sizeof(dmtp::DmtpBatchDraftMetaDevice)));

        OPTC_CK(cudaHostAlloc(&batch_sc_.h_ing_meta,   sizeof(dmtp::DmtpBatchIngestMetaDevice), cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&batch_sc_.h_drf_meta,   sizeof(dmtp::DmtpBatchDraftMetaDevice),  cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&batch_sc_.h_drafts_out, static_cast<size_t>(kS) * 8 * sizeof(int32_t), cudaHostAllocDefault));
        std::memset(batch_sc_.h_ing_meta,   0, sizeof(dmtp::DmtpBatchIngestMetaDevice));
        std::memset(batch_sc_.h_drf_meta,   0, sizeof(dmtp::DmtpBatchDraftMetaDevice));
        std::memset(batch_sc_.h_drafts_out, 0, static_cast<size_t>(kS) * 8 * sizeof(int32_t));
        batch_sc_.allocated = true;
    }

    // Batched post-verify ingest: writes accepted taps into 5L DMTP ring KV, writes intermediate MTP KV rows,
    // and saves each slot's last accepted post-Layer-39 `dX` into `d_slot_anchor_x[kv_slot]`.
    void ingest_taps_and_mtp_batched(
        const __nv_bfloat16*            d_taps_5xTxH,
        const __nv_bfloat16*            d_x_Tx4H,
        int32_t                         T_verify,
        const dmtp::DmtpBatchKvSlabDesc& kv_slab,
        const dmtp::DmtpBatchIngestSeq* seqs,
        int32_t                         n_seqs,
        cudaStream_t                    stream = nullptr
    ) {
        if (n_seqs <= 0 || T_verify <= 0 || seqs == nullptr) return;
        ensure_batch_scratch(stream);

        auto& hm = *batch_sc_.h_ing_meta;
        std::memset(&hm, 0, sizeof(hm));
        int32_t n_taps = 0;
        int32_t n_mtp  = 0;
        int32_t n_anc  = 0;

        for (int32_t i = 0; i < n_seqs && i < dmtp::kDmtpBatchMaxSlots; ++i) {
            const auto& sq = seqs[i];
            if (sq.kv_slot < 0 || sq.kv_slot >= kv_slab.max_slots || sq.n_commit <= 0) continue;
            for (int32_t j = 0; j < sq.n_commit && n_taps < dmtp::kDmtpBatchMaxDraftT; ++j) {
                hm.tap_src_row[n_taps] = sq.row_start + j;
                hm.tap_kv_slot[n_taps] = sq.kv_slot;
                hm.tap_pos[n_taps]     = sq.start_pos + j;
                ++n_taps;
            }
            for (int32_t j = 0; j + 1 < sq.n_commit && n_mtp < dmtp::kDmtpBatchMaxDraftT; ++j) {
                int32_t tk = sq.emitted_toks[j];
                if (tk < 0 || tk >= vocab_size) tk = 0;
                hm.mtp_src_row[n_mtp] = sq.row_start + j;
                hm.mtp_kv_slot[n_mtp] = sq.kv_slot;
                hm.mtp_tok[n_mtp]     = tk;
                hm.mtp_pos[n_mtp]     = sq.start_pos + j;
                ++n_mtp;
            }
            if (n_anc < dmtp::kDmtpBatchMaxSlots) {
                hm.anchor_src_row[n_anc] = sq.row_start + sq.n_commit - 1;
                hm.anchor_kv_slot[n_anc] = sq.kv_slot;
                ++n_anc;
            }
        }
        hm.n_taps    = n_taps;
        hm.n_mtp     = n_mtp;
        hm.n_anchors = n_anc;
        if (n_taps <= 0 && n_mtp <= 0 && n_anc <= 0) return;

        OPTC_CK(cudaMemcpyAsync(batch_sc_.d_ing_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream));

        // 1) Save each slot's last committed dX row -> `d_slot_anchor_x[kv_slot]`
        if (n_anc > 0 && d_x_Tx4H != nullptr) {
            dmtp::dmtp_batch_gather_x4h_kernel<<<static_cast<unsigned>(n_anc), 256, 0, stream>>>(
                d_x_Tx4H, batch_sc_.d_ing_meta->anchor_src_row, batch_sc_.d_ing_meta->anchor_kv_slot,
                batch_sc_.d_slot_anchor_x, n_anc, 4 * H);
        }

        // 2) Materialize 5L DMTP context KV for all accepted rows in ONE batched pass
        if (n_taps > 0 && d_taps_5xTxH != nullptr) {
            dmtp::dmtp_batch_gather_taps_kernel<<<dim3(static_cast<unsigned>(n_taps), static_cast<unsigned>(dmtp_n_taps)), 256, 0, stream>>>(
                d_taps_5xTxH, batch_sc_.d_ing_meta->tap_src_row, batch_sc_.d_dmtp_feat,
                n_taps, T_verify, dmtp_n_taps, H);
            run_linear_(batch_sc_.d_dmtp_feat, dmtp_fc_, batch_sc_.d_dmtp_ctx, n_taps, stream);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                batch_sc_.d_dmtp_ctx, dmtp_hidden_norm_, batch_sc_.d_dmtp_ctx_n, n_taps, H, rms_norm_eps, stream);
            for (int l = 0; l < dmtp_num_layers; ++l) {
                run_linear_(batch_sc_.d_dmtp_ctx_n, dmtp_layers_[static_cast<size_t>(l)].kv_slice,
                            batch_sc_.d_dmtp_ctx_kv, n_taps, stream);
                dmtp::dmtp_batch_ctx_kv_write_kernel<<<dim3(static_cast<unsigned>(n_taps), 2 * dmtp::kDmtpKvHeads), 128, 0, stream>>>(
                    batch_sc_.d_dmtp_ctx_kv, dmtp_layers_[static_cast<size_t>(l)].k_norm,
                    batch_sc_.d_ing_meta->tap_kv_slot, batch_sc_.d_ing_meta->tap_pos,
                    kv_slab, l, n_taps);
            }
        }

        // 3) Scatter intermediate MTP-T1 KV rows (KV-only, skips Q_gate & MoE!)
        if (n_mtp > 0 && d_x_Tx4H != nullptr) {
            dmtp::dmtp_batch_gather_x4h_kernel<<<static_cast<unsigned>(n_mtp), 256, 0, stream>>>(
                d_x_Tx4H, batch_sc_.d_ing_meta->mtp_src_row, nullptr,
                batch_sc_.d_mtp_x_in, n_mtp, 4 * H);
            dmtp::dmtp_embed_gather_kernel<<<static_cast<unsigned>(n_mtp), 256, 0, stream>>>(
                target_embed_, batch_sc_.d_ing_meta->mtp_tok, batch_sc_.d_mtp_emb, n_mtp, H);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                batch_sc_.d_mtp_emb, mtp_.pre_fc_norm_embedding, batch_sc_.d_mtp_emb_n, n_mtp, H, rms_norm_eps, stream);
            run_linear_(batch_sc_.d_mtp_emb_n, mtp_.fc_embedding, batch_sc_.d_mtp_e, n_mtp, stream);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                batch_sc_.d_mtp_x_in, mtp_.pre_fc_norm_hidden, batch_sc_.d_mtp_hid_n, n_mtp, 4 * H, rms_norm_eps, stream);
            run_linear_(batch_sc_.d_mtp_hid_n, mtp_.fc_hidden, batch_sc_.d_mtp_h, n_mtp * 4, stream);
            dmtp::launch_mtp_merge_streams<__nv_bfloat16>(batch_sc_.d_mtp_h, batch_sc_.d_mtp_e, batch_sc_.d_mtp_X, n_mtp, H, stream);
            run_hc_readout_<false>(batch_sc_.d_mtp_X, nullptr, nullptr, mtp_.attn_hc, batch_sc_.d_mtp_inj, batch_sc_.d_mtp_mix, n_mtp, stream);
            run_linear_(batch_sc_.d_mtp_mix, mtp_.qsa_kv, batch_sc_.d_mtp_kv_raw, n_mtp, stream);
            dmtp::dmtp_batch_mtp_kv_scatter_kernel<true><<<
                dim3(static_cast<unsigned>(n_mtp), static_cast<unsigned>(2 * mtp_qsa_kv_heads)), 128, 0, stream>>>(
                nullptr, batch_sc_.d_mtp_kv_raw, mtp_.qsa_q_norm, mtp_.qsa_k_norm,
                batch_sc_.d_ing_meta->mtp_kv_slot, batch_sc_.d_ing_meta->mtp_pos,
                kv_slab, nullptr, n_mtp, mtp_qsa_q_heads, mtp_qsa_kv_heads, rope_theta, rms_norm_eps);
        }
    }

    // Batched MTP-T1 (`n_seqs <= 8`) + 5L DMTP (`T_draft <= 32, S_SPLITS = 16`) drafting!
    // Writes greedy draft tokens into `h_out_drafts_8x8[i * 8 + 0..seqs[i].k_draft-1]` (syncs stream).
    void draft_step_batched(
        const dmtp::DmtpBatchKvSlabDesc& kv_slab,
        const dmtp::DmtpBatchDraftSeq*   seqs,
        int32_t                          n_seqs,
        int32_t*                         h_out_drafts_8x8,
        cudaStream_t                     stream = nullptr
    ) {
        if (n_seqs <= 0 || seqs == nullptr || h_out_drafts_8x8 == nullptr) return;
        ensure_batch_scratch(stream);

        auto& hm = *batch_sc_.h_drf_meta;
        std::memset(&hm, 0, sizeof(hm));
        const int32_t eff_n = std::min<int32_t>(n_seqs, dmtp::kDmtpBatchMaxSlots);
        int32_t row_cur    = 0;
        int32_t scored_cur = 0;

        for (int32_t i = 0; i < eff_n; ++i) {
            const auto& sq = seqs[i];
            int32_t anc = sq.anchor_tok;
            if (anc < 0 || anc >= vocab_size) anc = 0;
            const int32_t k_d = std::max<int32_t>(1, std::min<int32_t>(sq.k_draft, dmtp_total_drafts));
            hm.seq_kv_slot[i]       = sq.kv_slot;
            hm.seq_anchor_tok[i]    = anc;
            hm.seq_frontier[i]      = sq.frontier;
            hm.seq_dmtp_pos_base[i] = sq.dmtp_pos_base;
            hm.seq_mtp_pos_base[i]  = sq.mtp_pos_base;
            hm.seq_mtp_pos[i]       = std::max<int32_t>(0, sq.frontier - 1);
            hm.seq_k_draft[i]       = k_d;
            hm.seq_row_start[i]     = row_cur;
            hm.scored_seq_off[i]    = scored_cur;

            if (k_d >= 2) {
                const int32_t b_len = k_d + 1; // [anchor, T1+delta, mask_1 .. mask_{k_d-1}]
                if (row_cur + b_len <= dmtp::kDmtpBatchMaxDraftT) {
                    for (int32_t s = 0; s < b_len; ++s) {
                        hm.row_to_seq[row_cur + s]    = i;
                        hm.row_local_idx[row_cur + s] = s;
                    }
                    // Rows [row_cur + 1 .. row_cur + k_d - 1] predict drafts[1 .. k_d - 1]
                    for (int32_t s = 1; s < k_d; ++s) {
                        hm.scored_row_src[scored_cur++] = row_cur + s;
                    }
                    row_cur += b_len;
                }
            }
        }
        hm.seq_row_start[eff_n]  = row_cur;
        hm.scored_seq_off[eff_n] = scored_cur;
        hm.n_seqs        = eff_n;
        hm.n_dmtp_rows   = row_cur;
        hm.n_scored_rows = scored_cur;

        OPTC_CK(cudaMemcpyAsync(batch_sc_.d_drf_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream));

        auto enqueue_draft_body = [&]() {
            // 1) Batched MTP-T1 Forward (`eff_n <= 8`) -> `d_h_mtp[eff_n, H]` + `d_t1_out[eff_n]` + `d_cond_delta[eff_n, H]`
            dmtp::dmtp_batch_gather_x4h_kernel<<<static_cast<unsigned>(eff_n), 256, 0, stream>>>(
                batch_sc_.d_slot_anchor_x, batch_sc_.d_drf_meta->seq_kv_slot, nullptr,
                batch_sc_.d_mtp_x_in, eff_n, 4 * H);
            dmtp::dmtp_embed_gather_kernel<<<static_cast<unsigned>(eff_n), 256, 0, stream>>>(
                target_embed_, batch_sc_.d_drf_meta->seq_anchor_tok, batch_sc_.d_mtp_emb, eff_n, H);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                batch_sc_.d_mtp_emb, mtp_.pre_fc_norm_embedding, batch_sc_.d_mtp_emb_n, eff_n, H, rms_norm_eps, stream);
            run_linear_(batch_sc_.d_mtp_emb_n, mtp_.fc_embedding, batch_sc_.d_mtp_e, eff_n, stream);
            dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(
                batch_sc_.d_mtp_x_in, mtp_.pre_fc_norm_hidden, batch_sc_.d_mtp_hid_n, eff_n, 4 * H, rms_norm_eps, stream);
            run_linear_(batch_sc_.d_mtp_hid_n, mtp_.fc_hidden, batch_sc_.d_mtp_h, eff_n * 4, stream);
            dmtp::launch_mtp_merge_streams<__nv_bfloat16>(batch_sc_.d_mtp_h, batch_sc_.d_mtp_e, batch_sc_.d_mtp_X, eff_n, H, stream);

            run_hc_readout_<false>(batch_sc_.d_mtp_X, nullptr, nullptr, mtp_.attn_hc, batch_sc_.d_mtp_inj, batch_sc_.d_mtp_mix, eff_n, stream);
            run_linear_(batch_sc_.d_mtp_mix, mtp_.qsa_q_gate, batch_sc_.d_mtp_qkv, eff_n, stream);
            run_linear_(batch_sc_.d_mtp_mix, mtp_.qsa_kv, batch_sc_.d_mtp_kv_raw, eff_n, stream);
            dmtp::dmtp_batch_mtp_kv_scatter_kernel<false><<<
                dim3(static_cast<unsigned>(eff_n), static_cast<unsigned>(mtp_qsa_q_heads + 2 * mtp_qsa_kv_heads)), 128, 0, stream>>>(
                batch_sc_.d_mtp_qkv, batch_sc_.d_mtp_kv_raw, mtp_.qsa_q_norm, mtp_.qsa_k_norm,
                batch_sc_.d_drf_meta->seq_kv_slot, batch_sc_.d_drf_meta->seq_mtp_pos,
                kv_slab, batch_sc_.d_mtp_q, eff_n, mtp_qsa_q_heads, mtp_qsa_kv_heads, rope_theta, rms_norm_eps);
            dmtp::dmtp_batch_mtp_attn_kernel<<<
                dim3(static_cast<unsigned>(mtp_qsa_q_heads), static_cast<unsigned>(eff_n)), 32, 0, stream>>>(
                batch_sc_.d_mtp_q, batch_sc_.d_mtp_qkv,
                batch_sc_.d_drf_meta->seq_kv_slot, batch_sc_.d_drf_meta->seq_mtp_pos, batch_sc_.d_drf_meta->seq_mtp_pos_base,
                kv_slab, batch_sc_.d_mtp_attn, eff_n, mtp_qsa_q_heads, mtp_qsa_kv_heads);
            run_linear_(batch_sc_.d_mtp_attn, mtp_.qsa_o_proj, batch_sc_.d_mtp_y, eff_n, stream);

            run_hc_readout_<true>(batch_sc_.d_mtp_X, batch_sc_.d_mtp_y, batch_sc_.d_mtp_inj, mtp_.mlp_hc,
                                  batch_sc_.d_mtp_inj_alt, batch_sc_.d_mtp_mix, eff_n, stream);

            // Shared expert + Routed MoE (`eff_n <= 8`)
            run_linear_(batch_sc_.d_mtp_mix, mtp_.shared_gate_up, batch_sc_.d_mtp_sh_gu, eff_n, stream);
            dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((eff_n * mtp_shared_inter + 255) / 256), 256, 0, stream>>>(
                batch_sc_.d_mtp_sh_gu, batch_sc_.d_mtp_sh_sw, eff_n, mtp_shared_inter);
            run_linear_(batch_sc_.d_mtp_sh_sw, mtp_.shared_down, batch_sc_.d_mtp_sh_y, eff_n, stream);

            kernels::launch_router_topk_sort(
                batch_sc_.d_mtp_mix, mtp_.moe.w_gate, batch_sc_.d_mtp_rlogits,
                batch_sc_.d_mtp_raw_exp, batch_sc_.d_mtp_raw_w,
                batch_sc_.d_mtp_u_active, batch_sc_.d_mtp_act_exp, batch_sc_.d_mtp_tok_off,
                batch_sc_.d_mtp_tok_ids, batch_sc_.d_mtp_tok_wts, batch_sc_.d_mtp_slot_map,
                eff_n, H, mtp_n_experts, mtp_top_k, stream);
            const int u_grid = std::min(eff_n * mtp_top_k, mtp_n_experts);
            kernels::launch_moe_nvfp4_grouped(
                batch_sc_.d_mtp_mix,
                mtp_.moe.wg_q4, mtp_.moe.wg_s1, mtp_.moe.wg_s2,
                mtp_.moe.wu_q4, mtp_.moe.wu_s1, mtp_.moe.wu_s2,
                mtp_.moe.wd_q4, mtp_.moe.wd_s1, mtp_.moe.wd_s2,
                batch_sc_.d_mtp_act_exp, batch_sc_.d_mtp_tok_off, batch_sc_.d_mtp_tok_ids,
                batch_sc_.d_mtp_tok_wts, batch_sc_.d_mtp_slot_map,
                batch_sc_.d_mtp_moe_mid, batch_sc_.d_mtp_moe_out, batch_sc_.d_mtp_moe_y,
                eff_n, mtp_top_k, u_grid, H, mtp_moe_inter, stream, batch_sc_.d_mtp_u_active);
            dmtp::dmtp_batch_mtp_moe_epilogue_kernel<<<static_cast<unsigned>(eff_n), 256, 0, stream>>>(
                batch_sc_.d_mtp_mix, batch_sc_.d_mtp_moe_y, batch_sc_.d_mtp_sh_y,
                mtp_.shared_expert_gate, batch_sc_.d_mtp_inj_alt, batch_sc_.d_mtp_X, eff_n, H);

            run_hc_readout_<false>(batch_sc_.d_mtp_X, nullptr, nullptr, mtp_.final_hc, nullptr, batch_sc_.d_h_mtp, eff_n, stream);

            propose_topk16_batched_(batch_sc_.d_h_mtp, eff_n, batch_sc_.d_t1_topk_vals, batch_sc_.d_t1_topk_ids, stream);
            dmtp::dmtp_batch_t1_greedy_kernel<<<1, 32, 0, stream>>>(
                batch_sc_.d_t1_topk_ids, batch_sc_.d_t1_out, batch_sc_.d_drafts_out, eff_n, vocab_size);

            // 2) Batched 5L DMTP Block Diffusion (`row_cur <= 32, S_SPLITS = 16`) if any slot requested `k_draft >= 2`
            if (row_cur > 0 && scored_cur > 0) {
                dmtp::launch_mtp_prefix_conditioner_batched(
                    batch_sc_.d_h_mtp, dmtp_cond_.norm, dmtp_cond_.down, dmtp_cond_.proj,
                    batch_sc_.d_cond_norm, batch_sc_.d_cond_r, batch_sc_.d_cond_delta,
                    eff_n, H, dmtp_cond_rank, rms_norm_eps, stream);

                dmtp::dmtp_batch_embed_block_kernel<<<static_cast<unsigned>(row_cur), 256, 0, stream>>>(
                    target_embed_,
                    batch_sc_.d_drf_meta->row_to_seq, batch_sc_.d_drf_meta->row_local_idx,
                    batch_sc_.d_drf_meta->seq_anchor_tok, batch_sc_.d_t1_out, batch_sc_.d_cond_delta,
                    batch_sc_.d_dmtp_S, row_cur, H, vocab_size, dmtp_mask_base);

                for (int l = 0; l < dmtp_num_layers; ++l) {
                    const auto& L = dmtp_layers_[static_cast<size_t>(l)];
                    // Attn sub-block
                    run_hc_readout_<false>(batch_sc_.d_dmtp_S, nullptr, nullptr, L.attn_hc,
                                           batch_sc_.d_dmtp_inj, batch_sc_.d_dmtp_m, row_cur, stream);
                    run_linear_(batch_sc_.d_dmtp_m, L.attention_conv.kernel_projection, batch_sc_.d_dmtp_cproj, row_cur, stream);
                    dmtp::dmtp_batch_conv_prepare_kernel<<<static_cast<unsigned>(row_cur), 256, 0, stream>>>(
                        batch_sc_.d_dmtp_m, batch_sc_.d_dmtp_cproj, L.attention_conv.base_kernel,
                        batch_sc_.d_drf_meta->row_local_idx, batch_sc_.d_dmtp_cin, row_cur, H);
                    run_linear_(batch_sc_.d_dmtp_cin, L.qkvg, batch_sc_.d_dmtp_qkvg, row_cur, stream);
                    dmtp::dmtp_batch_qk_norm_rope_kernel<<<
                        dim3(static_cast<unsigned>(row_cur), dmtp::kDmtpQHeads + 2 * dmtp::kDmtpKvHeads), 128, 0, stream>>>(
                        batch_sc_.d_dmtp_qkvg, L.q_norm, L.k_norm,
                        batch_sc_.d_drf_meta->row_to_seq, batch_sc_.d_drf_meta->row_local_idx,
                        batch_sc_.d_drf_meta->seq_frontier,
                        batch_sc_.d_dmtp_q, batch_sc_.d_dmtp_kb, batch_sc_.d_dmtp_vb, row_cur);
                    dmtp::dmtp_batch_attn_split_kernel<<<
                        dim3(dmtp::kDmtpBatchSwaSplits, dmtp::kDmtpKvHeads, static_cast<unsigned>(row_cur)), 256, 0, stream>>>(
                        batch_sc_.d_dmtp_q, batch_sc_.d_dmtp_kb, batch_sc_.d_dmtp_vb,
                        kv_slab, l,
                        batch_sc_.d_drf_meta->row_to_seq, batch_sc_.d_drf_meta->row_local_idx,
                        batch_sc_.d_drf_meta->seq_kv_slot, batch_sc_.d_drf_meta->seq_row_start,
                        batch_sc_.d_drf_meta->seq_frontier, batch_sc_.d_drf_meta->seq_dmtp_pos_base,
                        row_cur, dmtp::kDmtpBatchSwaSplits, batch_sc_.d_dmtp_attn_ws);
                    dmtp::dmtp_attn_merge_kernel<<<dim3(dmtp::kDmtpQHeads, static_cast<unsigned>(row_cur)), dmtp::kDmtpHeadDim, 0, stream>>>(
                        batch_sc_.d_dmtp_attn_ws, dmtp::kDmtpBatchSwaSplits, batch_sc_.d_dmtp_qkvg, batch_sc_.d_dmtp_attn);
                    run_linear_(batch_sc_.d_dmtp_attn, L.o_proj, batch_sc_.d_dmtp_sub, row_cur, stream);
                    dmtp::dmtp_batch_conv_finish_combine_kernel<<<static_cast<unsigned>(row_cur), 256, 0, stream>>>(
                        batch_sc_.d_dmtp_sub, batch_sc_.d_dmtp_cproj, L.attention_conv.base_kernel,
                        batch_sc_.d_dmtp_inj, batch_sc_.d_drf_meta->row_local_idx, dmtp_clip_attn,
                        batch_sc_.d_dmtp_S, row_cur, H);

                    // MLP sub-block
                    run_hc_readout_<false>(batch_sc_.d_dmtp_S, nullptr, nullptr, L.mlp_hc,
                                           batch_sc_.d_dmtp_inj, batch_sc_.d_dmtp_m, row_cur, stream);
                    run_linear_(batch_sc_.d_dmtp_m, L.mlp_conv.kernel_projection, batch_sc_.d_dmtp_cproj, row_cur, stream);
                    dmtp::dmtp_batch_conv_prepare_kernel<<<static_cast<unsigned>(row_cur), 256, 0, stream>>>(
                        batch_sc_.d_dmtp_m, batch_sc_.d_dmtp_cproj, L.mlp_conv.base_kernel,
                        batch_sc_.d_drf_meta->row_local_idx, batch_sc_.d_dmtp_cin, row_cur, H);
                    run_linear_(batch_sc_.d_dmtp_cin, L.gate_up, batch_sc_.d_dmtp_mlp_gu, row_cur, stream);
                    dmtp::dmtp_swiglu_split_kernel<<<static_cast<unsigned>((row_cur * dmtp::kDmtpInter + 255) / 256), 256, 0, stream>>>(
                        batch_sc_.d_dmtp_mlp_gu, batch_sc_.d_dmtp_mlp_h, row_cur, dmtp::kDmtpInter);
                    run_linear_(batch_sc_.d_dmtp_mlp_h, L.down_proj, batch_sc_.d_dmtp_sub, row_cur, stream);
                    dmtp::dmtp_batch_conv_finish_combine_kernel<<<static_cast<unsigned>(row_cur), 256, 0, stream>>>(
                        batch_sc_.d_dmtp_sub, batch_sc_.d_dmtp_cproj, L.mlp_conv.base_kernel,
                        batch_sc_.d_dmtp_inj, batch_sc_.d_drf_meta->row_local_idx, dmtp_clip_mlp,
                        batch_sc_.d_dmtp_S, row_cur, H);
                }

                // Final HC mixer -> gather scored rows -> chunked topk16 + g_proj -> batched candidate selector!
                run_hc_readout_<false>(batch_sc_.d_dmtp_S, nullptr, nullptr, dmtp_hc_mixer_,
                                       nullptr, batch_sc_.d_dmtp_out, row_cur, stream);
                dmtp::dmtp_batch_gather_scored_rows_kernel<<<static_cast<unsigned>(scored_cur), 256, 0, stream>>>(
                    batch_sc_.d_dmtp_out, batch_sc_.d_drf_meta->scored_row_src, batch_sc_.d_scored_rows, scored_cur, H);
                propose_topk16_batched_(batch_sc_.d_scored_rows, scored_cur, batch_sc_.d_topk_vals, batch_sc_.d_topk_ids, stream);
                dmtp::launch_dmtp_bf16_gemv<true>(
                    batch_sc_.d_scored_rows, dmtp_sel_.hidden_projection, batch_sc_.d_g_proj,
                    scored_cur, dmtp_sel_rank, H, stream);
                dmtp::dmtp_batch_select_candidates_kernel<<<static_cast<unsigned>(eff_n), 256, 0, stream>>>(
                    batch_sc_.d_topk_vals, batch_sc_.d_topk_ids, batch_sc_.d_g_proj,
                    dmtp_sel_.predecessor_codebook, dmtp_sel_.successor_codebook,
                    batch_sc_.d_t1_out, batch_sc_.d_drf_meta->scored_seq_off,
                    batch_sc_.d_drafts_out, eff_n, vocab_size);
            }

            OPTC_CK(cudaMemcpyAsync(batch_sc_.h_drafts_out, batch_sc_.d_drafts_out,
                                    static_cast<size_t>(eff_n) * 8 * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
        };

        static_assert(dmtp::kDmtpBatchMaxSlots <= 255);
        static_assert(dmtp::kDmtpBatchMaxDraftT <= 255);
        const bool use_graph = batch_draft_graph_enabled_() && (stream != nullptr);
        if (use_graph) {
            if (batch_draft_graph_slab_desc_.d_slot_ptrs != kv_slab.d_slot_ptrs ||
                batch_draft_graph_slab_desc_.off_dmtp_kv != kv_slab.off_dmtp_kv ||
                batch_draft_graph_slab_desc_.off_mtp_kv  != kv_slab.off_mtp_kv ||
                batch_draft_graph_slab_desc_.rcap_dmtp   != kv_slab.rcap_dmtp ||
                batch_draft_graph_slab_desc_.rcap_mtp    != kv_slab.rcap_mtp ||
                batch_draft_graph_slab_desc_.w_dmtp      != kv_slab.w_dmtp ||
                batch_draft_graph_slab_desc_.w_mtp       != kv_slab.w_mtp ||
                batch_draft_graph_slab_desc_.mtp_kv_dim  != kv_slab.mtp_kv_dim ||
                batch_draft_graph_slab_desc_.max_slots   != kv_slab.max_slots) {
                destroy_batch_draft_graphs();
                batch_draft_graph_slab_desc_ = kv_slab;
            }
            const uint32_t gkey = (static_cast<uint32_t>(eff_n) << 16)
                                | (static_cast<uint32_t>(row_cur) << 8)
                                | static_cast<uint32_t>(scored_cur);
            auto it = batch_draft_graphs_.find(gkey);
            cudaGraphExec_t exec = (it != batch_draft_graphs_.end()) ? it->second : nullptr;
            if (exec == nullptr && batch_draft_graphs_.size() < 64) {
                OPTC_CK(cudaStreamSynchronize(stream));
                cudaGraph_t graph = nullptr;
                struct CaptureGuard {
                    cudaStream_t st;
                    bool active = false;
                    ~CaptureGuard() {
                        if (active) {
                            cudaGraph_t g_abort = nullptr;
                            (void)cudaStreamEndCapture(st, &g_abort);
                            if (g_abort) (void)cudaGraphDestroy(g_abort);
                        }
                    }
                } cap_guard{stream, false};
                OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                cap_guard.active = true;
                enqueue_draft_body();
                OPTC_CK(cudaStreamEndCapture(stream, &graph));
                cap_guard.active = false;
                OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                OPTC_CK(cudaGraphDestroy(graph));
                batch_draft_graphs_[gkey] = exec;
            }
            if (exec != nullptr) {
                OPTC_CK(cudaGraphLaunch(exec, stream));
            } else {
                enqueue_draft_body();
            }
        } else {
            enqueue_draft_body();
        }
        OPTC_CK(cudaStreamSynchronize(stream));
        std::memcpy(h_out_drafts_8x8, batch_sc_.h_drafts_out, static_cast<size_t>(eff_n) * 8 * sizeof(int32_t));
    }
};

} // namespace optc
