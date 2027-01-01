#pragma once
// Pure-C++20 Backend Facade for Qwen4-Exp Runner (`src/runners/qwen4_backend.hpp`)
// ZERO `kernels/*.cuh`, ZERO `engine.hpp`, ZERO `drafter*.hpp`, ZERO `solospec_m3.hpp`!
// Allows `src/runners/qwen4_runner.cpp` to compile in ~4s via host `cl.exe`, while
// `src/runners/qwen4_backend.cu` compiles all Qwen4 kernels + engine/drafter headers in a
// single sm_120a `-rdc=false` TU (zero LNK2005, 100% identical PTXAS/SASS!).

#include "optc/container.hpp"
#include "optc/loop_policy.hpp"
#include "optc/model_shape.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/session_sam.hpp"
#include "optc/tree_verify_plan.hpp"
#include "qwen4_batch_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace optc {

class OptcEngine;
struct Stage3Drafter;
class RollingKvArDrafterV3;
class OptcDmtpDrafter;
class SoloSpecM3Adapter;
class HostPleStore;

#ifndef OPTC_GPU_TOKEN_LOGPROB_POD_DEFINED
#define OPTC_GPU_TOKEN_LOGPROB_POD_DEFINED
struct alignas(16) GpuTokenLogprobPod {
    int32_t chosen_id      = -1;
    float   chosen_logprob = -100.0f;
    int32_t top_k          = 0;
    int32_t _pad           = 0;
    int32_t top_ids[20]      = {};
    float   top_logprobs[20] = {};
};
#endif

namespace dmtp {
struct DmtpStateSnapshot;
}

namespace q4 {

// ============================================================================
// Constants & POD Mirrors (ABI-checked via static_assert in qwen4_backend.cu)
// ============================================================================
static constexpr int kMaxGumbelTopK          = 20;
static constexpr int kSamplerMaxTopK         = 64;
static constexpr int kSoloSpecMaxTopK        = 20;
static constexpr int kMaxFastChainDepth      = 16;
static constexpr int kV3TopKOut              = 8;
static constexpr int kV3MaxGraphedIngest     = 16;
static constexpr int kDmtpLayers             = 5;
static constexpr int kDmtpTaps               = 5;
static constexpr int kDmtpBlock              = 8;
static constexpr int kDmtpMaxBlock           = 16;
static constexpr int kDmtpTotalDrafts        = 7;
static constexpr int kDmtpMaxTotalDrafts     = kDmtpMaxBlock - 1;
static constexpr int kDmtpMaxScoredSlots     = 14;
static constexpr int kDmtpSelectorTopK       = 16;
static constexpr int kDmtpRing               = 2048;
static constexpr int kDmtpKvDim              = 512;
static constexpr int kDmtpBatchMaxSlots      = 8;
static constexpr int kDmtpBatchMaxDraftT     = 32;
static constexpr int kDmtpBatchWindow        = 2048;
static constexpr int kDmtpBatchRingCap       = 2112;
static constexpr int kDmtpBatchMtpWindow     = 512;
static constexpr int kDmtpBatchMtpRingCap    = 528;
static constexpr int kMaxSampledSpecRows     = 64;
static constexpr int kDmtpSpecWhileMaxRounds = 32;
static constexpr int32_t kQwen4EosToken      = 248044;

struct DmtpBatchKvSlabDesc {
    void* const* d_slot_ptrs   = nullptr;
    size_t       off_dmtp_kv   = 0;
    size_t       off_mtp_kv    = 0;
    int32_t      rcap_dmtp     = kDmtpBatchRingCap;
    int32_t      w_dmtp        = kDmtpBatchWindow;
    int32_t      rcap_mtp      = kDmtpBatchMtpRingCap;
    int32_t      w_mtp         = kDmtpBatchMtpWindow;
    int32_t      n_dmtp_layers = kDmtpLayers;
    int32_t      mtp_kv_dim    = kDmtpKvDim;
    int32_t      max_slots     = kDmtpBatchMaxSlots;
};

struct DmtpBatchIngestSeq {
    int32_t kv_slot         = -1;
    int32_t row_start       = 0;
    int32_t n_commit        = 0;
    int32_t start_pos       = 0;
    int32_t emitted_toks[8] = {};
};

struct DmtpBatchDraftSeq {
    int32_t kv_slot       = -1;
    int32_t anchor_tok    = 0;
    int32_t frontier      = 0;
    int32_t dmtp_pos_base = 0;
    int32_t mtp_pos_base  = 0;
    int32_t k_draft       = 0;
};

void compute_dmtp_batch_kv_slab_layout(
    int32_t n_dmtp_layers, int32_t mtp_kv_dim,
    size_t& out_off_mtp_kv, size_t& out_total_bytes) noexcept;

struct PleNgramHistory {
    int32_t prev1 = kQwen4EosToken;
    int32_t prev2 = kQwen4EosToken;
    bool operator==(const PleNgramHistory& o) const noexcept { return prev1 == o.prev1 && prev2 == o.prev2; }
    bool operator!=(const PleNgramHistory& o) const noexcept { return !(*this == o); }
    static PleNgramHistory start(int32_t eos = kQwen4EosToken) noexcept { return PleNgramHistory{eos, eos}; }
    PleNgramHistory advanced(const int32_t* tokens, int n, int32_t eos = kQwen4EosToken) const noexcept {
        if (n <= 0) return *this;
        if (n == 1) return PleNgramHistory{tokens[0], prev1 == eos ? eos : prev1};
        return PleNgramHistory{tokens[n - 1], tokens[n - 2]};
    }
};

struct PleParamsView {
    float   weight_scale = 1.0f;
    int32_t eos          = kQwen4EosToken;
};

struct PleVramCacheView {
    size_t vram_bytes_val  = 0;
    size_t total_slots_val = 0;
    size_t num_sets_val    = 0;
    size_t vram_bytes() const noexcept { return vram_bytes_val; }
    size_t total_slots() const noexcept { return total_slots_val; }
    size_t num_sets() const noexcept { return num_sets_val; }
};

struct HostPleStoreBox {
    HostPleStore* raw = nullptr;
    bool owns = true;
    HostPleStoreBox();
    explicit HostPleStoreBox(HostPleStore* r, bool take_ownership = false) noexcept : raw(r), owns(take_ownership) {}
    ~HostPleStoreBox();
    HostPleStoreBox(const HostPleStoreBox&) = delete;
    HostPleStoreBox& operator=(const HostPleStoreBox&) = delete;
    HostPleStoreBox(HostPleStoreBox&& o) noexcept : raw(o.raw), owns(o.owns) { o.raw = nullptr; o.owns = false; }
    HostPleStoreBox& operator=(HostPleStoreBox&& o) noexcept;

    void load_df11(const std::string& df11_path);
    bool is_loaded() const noexcept;
    bool is_int4() const noexcept;
    bool is_df11_mmap() const noexcept;
    size_t df11_resident_bytes() const noexcept;
    PleParamsView params() const noexcept;
    bool has_vram_cache() const noexcept;
    PleVramCacheView vram_cache() const noexcept;
    void start_background_df11_warm();
    void load_zipf_hot_tier(const std::string& hot_path);
    bool has_zipf_hot_tier() const noexcept;
    size_t zipf_hot_allocated_bytes() const noexcept;
    size_t zipf_hot_rows() const noexcept;
    double zipf_hot_load_ms() const noexcept;
    double zipf_hot_hit_rate() const noexcept;
    uint64_t zipf_hot_hits() const noexcept;
    uint64_t zipf_hot_misses() const noexcept;
    void enable_host_zipf_cache(size_t budget_bytes, bool try_mlock = true);
    bool has_host_zipf_cache() const noexcept;
    size_t host_zipf_allocated_bytes() const noexcept;
    size_t host_zipf_capacity_rows() const noexcept;
    bool host_zipf_mlocked() const noexcept;
    void start_background_warm_host_zipf_vocab(
        std::vector<int32_t> hot_tokens,
        std::vector<int32_t> hot_prev_tokens,
        bool pin_rows = true,
        size_t max_rows = 0);
    size_t prewarm_vram_zipf_vocab(
        const int32_t* hot_tokens,
        size_t n_tokens,
        const int32_t* hot_prev_tokens,
        size_t n_prev,
        size_t max_rows = 0);
    void gather_tokens(const int32_t* tok_ids, int n_tokens, const PleNgramHistory& hist, uint8_t* dst_bytes) const;
};

uint64_t detect_host_total_ram_bytes() noexcept;

struct EngineHostPleRef {
    OptcEngine* eng_raw = nullptr;
    explicit operator bool() const noexcept;
    const HostPleStoreBox* operator->() const noexcept;
    HostPleStoreBox* operator->() noexcept;
    mutable HostPleStoreBox view_{nullptr, false};
};

struct SampleParamsDevice {
    int32_t  top_k              = 0;
    float    temperature        = 0.0f;
    float    top_p              = 0.0f;
    uint64_t seed               = 0ULL;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    int32_t  apply_batch_pen    = 0;
    float    min_p              = 0.0f;
    float    repetition_penalty = 1.0f;
};

struct TargetTopKDist {
    int32_t count;
    int32_t tok_ids[kMaxGumbelTopK];
    float   probs[kMaxGumbelTopK];
};

struct LmHeadInt6View {
    const uint32_t* qlo = nullptr;
    const uint16_t* qhi = nullptr;
    const __half*   sc  = nullptr;
    int V = 0;
    int H = 0;
};

enum class DrafterWeightFmt : uint8_t {
    BF16 = 0,
    H64_INT6 = 1,
    H64_INT8 = 2,
    NVFP4 = 3
};

inline const char* drafter_weight_fmt_name(DrafterWeightFmt fmt) noexcept {
    switch (fmt) {
        case DrafterWeightFmt::BF16:     return "BF16";
        case DrafterWeightFmt::H64_INT6: return "H64_INT6";
        case DrafterWeightFmt::H64_INT8: return "H64_INT8";
        case DrafterWeightFmt::NVFP4:    return "NVFP4";
        default:                         return "UNKNOWN";
    }
}

enum class V3LinearFmt : uint8_t {
    BF16     = 0,
    H64_INT6 = 1,
    NVFP4    = 2,
};

inline const char* v3_linear_fmt_name(V3LinearFmt f) noexcept {
    switch (f) {
        case V3LinearFmt::BF16:     return "BF16";
        case V3LinearFmt::H64_INT6: return "H64_INT6";
        case V3LinearFmt::NVFP4:    return "NVFP4";
        default:                    return "UNKNOWN";
    }
}

enum class InplacePrefixMatch { NONE = 0, EXACT = 1, PREFIX_EXT = 2 };

enum class ChainStepAction : uint8_t {
    CONTINUE    = 0,
    STOP_NOW    = 1,
    PROMOTE_NOW = 2,
};

struct DecodeChainResult {
    int32_t next_tok          = -1;
    bool    hit_eos           = false;
    bool    stopped_by_cb     = false;
    bool    cb_ingested_extra = false;
    bool    promoted          = false;
};

struct SoloRecurrentSlabInfo {
    uint8_t* base_ptr              = nullptr;
    size_t   total_bytes           = 0;
    size_t   off_gdn_S             = 0;
    size_t   gdn_s_layer_bytes     = 0;
    size_t   off_gdn_conv          = 0;
    size_t   gdn_conv_layer_bytes  = 0;
    size_t   off_ple_conv          = 0;
    size_t   off_idx_k_raw         = 0;
    size_t   idx_k_raw_layer_bytes = 0;
    int32_t  n_gdn_layers          = 0;
    int32_t  n_qsa_layers          = 0;
    bool     any_qsa_idx           = false;
};

struct SpeculativeStats {
    int total_generated = 0;
    int total_rounds = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int total_rollbacks = 0;
    int neural_rounds = 0;
    int neural_drafted = 0;
    int neural_accepted = 0;
    int sam_queries = 0;
    int sam_hits = 0;
    int sam_prefix_rounds = 0;
    int sam_tail_rounds = 0;
    int sam_drafted = 0;
    int sam_accepted = 0;
    double sam_query_us_total = 0.0;

    double mean_accept_len() const { return total_rounds > 0 ? double(total_accepted) / double(total_rounds) : 0.0; }
    double mean_tokens_per_round() const { return total_rounds > 0 ? double(total_generated) / double(total_rounds) : 0.0; }
    double sam_hit_rate() const { return sam_queries > 0 ? double(sam_hits) / double(sam_queries) : 0.0; }
    double sam_accept_rate() const { return sam_drafted > 0 ? double(sam_accepted) / double(sam_drafted) : 0.0; }
    double neural_accept_rate() const { return neural_drafted > 0 ? double(neural_accepted) / double(neural_drafted) : 0.0; }
    double mean_sam_query_us() const { return sam_queries > 0 ? (sam_query_us_total / double(sam_queries)) : 0.0; }
};

struct DraftTree16Config {
    int32_t max_nodes             = 16;
    int32_t max_depth             = 7;
    int32_t beam_width            = 4;
    int32_t topk_per_node         = 4;
    float   conf_thresh           = 0.0f;
    int32_t min_k                 = 2;
    float   branch_ratio          = 0.0f;
    bool    preserve_greedy_spine = true;
    bool    pack_bucket_4         = false;
};

struct FastChainResult {
    int32_t completed_steps = 0;
    bool    stochastic_top8 = false;
    std::array<int32_t, kMaxFastChainDepth> tokens{};
    std::array<float,   kMaxFastChainDepth> cum_logp{};
    std::array<std::array<int32_t, kV3TopKOut>, kMaxFastChainDepth> top8_tids{};
    std::array<std::array<float,   kV3TopKOut>, kMaxFastChainDepth> top8_logp{};
    std::array<std::array<float,   kV3TopKOut>, kMaxFastChainDepth> top8_logits{};
    std::array<std::array<float,   kV3TopKOut>, kMaxFastChainDepth> top8_probs{};
};

struct FastChainVerifyResult {
    int     n_accept    = 0;
    int32_t bonus_token = 0;
};

struct DmtpSamplingConfig {
    float    temperature = 0.0f;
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
    int32_t n = 0;
    int32_t ids[kDmtpSelectorTopK]{};
    float   probs[kDmtpSelectorTopK]{};
};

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

struct DmtpBranchContinuations {
    int32_t parent_tok = -1;
    int32_t count = 0;
    int32_t ids[4]{};
    float   probs[4]{};
};

struct DmtpTreeExtras {
    int32_t slot_ids[kDmtpMaxTotalDrafts][kDmtpSelectorTopK]{};
    float   slot_probs[kDmtpMaxTotalDrafts][kDmtpSelectorTopK]{};
    DmtpBranchContinuations t1_alt_d2[2]{};
    DmtpBranchContinuations t1_alt1_d3{};
    DmtpBranchContinuations t2_alt1_d3{};
    int32_t       dual_root_active = 0;
    int32_t       branch1_t1 = -1;
    float         t1_top0_prob = 1.0f;
    float         branch1_t1_prob = 0.0f;
    int32_t       branch2_t1 = -1;
    float         branch2_t1_prob = 0.0f;
    int32_t       branch1_drafts[kDmtpMaxScoredSlots]{};
    float         branch1_probs[kDmtpMaxScoredSlots]{};
    DmtpDraftDist branch1_dists[kDmtpMaxScoredSlots]{};
};

struct DmtpWinNodes16 {
    int32_t nodes[kDmtpMaxBlock]{};
};

struct DmtpTreePlan {
    TreeVerifyPlan plan{};
    std::array<int32_t, kTreeVerifyMaxNodes> primary_child{};
    std::array<DmtpDraftDist, kTreeVerifyMaxNodes> node_q1{};
    int32_t k_spine = 0;
    bool is_tree = false;
    float expected_branch_gain = 0.0f;
    float spine_prod_conf = 1.0f;
    DmtpTreePlan() { primary_child.fill(-1); }
};

struct ContiguousWeightSlice {
    uint8_t* d_base           = nullptr;
    size_t   payload_bytes    = 0;
    uint64_t base_file_offset = 0;
};

struct alignas(16) SoloSpecGpuTreeOut {
    int32_t bonus_a;
    int32_t size;
    int32_t bonus_slot;
    int32_t pad0;
    int32_t token_ids[kTreeVerifyMaxNodes];
    int32_t parent_idx[kTreeVerifyMaxNodes];
    int32_t depth[kTreeVerifyMaxNodes];
};

struct alignas(16) SoloSpecGpuGreedyVerifyOut {
    int32_t n_accept;
    int32_t n_commit;
    int32_t bonus_token;
    int32_t live_rows;
    int32_t win_path[kTreeVerifyMaxNodes];
    int32_t emitted_tokens[kTreeVerifyMaxNodes];
};

struct DmtpStepInPacked {
    int32_t mtp_toks[kDmtpMaxBlock]{};
    int32_t mtp_pos[kDmtpMaxBlock]{};
    int32_t pos0 = 0;
    int32_t valid_taps = 0;
    int32_t valid_mtp = 0;
    uint32_t seq = 0;
    DmtpSamplingConfig cfg{};
};

struct alignas(64) DmtpSpecWhileRoundRec {
    int32_t committed_toks[kDmtpMaxBlock];
    int32_t input_toks[kDmtpMaxBlock];
    int32_t n_acc;
    int32_t n_commit;
    int32_t next_anchor;
    int32_t next_pos;
    int32_t hit_eos;
    int32_t n_commit_ready;
};

struct alignas(64) DmtpSpecWhileMappedIO {
    alignas(64) uint64_t ple_req_seq;
    alignas(64) int32_t  ple_req_toks[kDmtpMaxBlock];
    alignas(64) int32_t  ple_req_round_idx;
    alignas(64) uint64_t ple_ready_seq;
    alignas(64) int32_t  host_cancel;
    alignas(64) uint32_t rounds_executed;
    alignas(64) int32_t  final_cur_pos;
    alignas(64) int32_t  final_rel_pos0;
    alignas(64) int32_t  final_anchor;
    alignas(64) uint32_t final_dmtp_rng_seq;
    alignas(64) uint64_t final_spec_rng_counter;
    alignas(64) DmtpSpecWhileRoundRec rounds[kDmtpSpecWhileMaxRounds];
};

struct alignas(64) DmtpSpecWhileCtrlDevice {
    int32_t  cur_pos;
    int32_t  rel_pos0;
    int32_t  anchor;
    int32_t  rem_tokens;
    int32_t  max_rounds;
    int32_t  round_idx;
    int32_t  max_seq_cap;
    int32_t  dmtp_max_ctx;
    int32_t  eos0;
    int32_t  eos1;
    int32_t  V;
    int32_t  n_commit;
    int32_t  commit_pos_end;
    int32_t  commit_valid_len;
    uint64_t ple_target_seq;
    uint64_t spec_rng_seed;
    uint64_t spec_rng_stream_id;
    uint64_t spec_rng_counter;
};

struct SampledSpecRng {
    uint64_t seed = 0;
    uint64_t stream_id = 0;
    uint64_t counter = 0;

    SampledSpecRng(uint64_t s, uint64_t sid = 0x576176653642ULL) : seed(s), stream_id(sid), counter(0) {}

    double next_uniform() noexcept {
        uint32_t c0 = static_cast<uint32_t>(counter);
        uint32_t c1 = static_cast<uint32_t>(counter >> 32);
        uint32_t c2 = static_cast<uint32_t>(stream_id);
        uint32_t c3 = static_cast<uint32_t>(stream_id >> 32);
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        ++counter;
        for (int r = 0; r < 10; ++r) {
            uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
            uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
            uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            uint32_t lo0 = static_cast<uint32_t>(p0);
            uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint64_t bits53 = (static_cast<uint64_t>(c0) << 21) | (static_cast<uint64_t>(c1) >> 11);
        return static_cast<double>(bits53) * (1.0 / 9007199254740992.0);
    }
};

// Opaque RAII box for `dmtp::DmtpStateSnapshot`
struct DmtpStateSnapshotBox {
    dmtp::DmtpStateSnapshot* ptr = nullptr;
    DmtpStateSnapshotBox();
    ~DmtpStateSnapshotBox();
    DmtpStateSnapshotBox(const DmtpStateSnapshotBox& o);
    DmtpStateSnapshotBox& operator=(const DmtpStateSnapshotBox& o);
    DmtpStateSnapshotBox(DmtpStateSnapshotBox&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    DmtpStateSnapshotBox& operator=(DmtpStateSnapshotBox&& o) noexcept;
    bool has_pinned_pending_x(size_t bytes) const noexcept;
};

// Opaque RAII box for Win32 `fast_boot::OverlappedJaneBootLoader`
struct FastBootLoaderBox {
    struct Impl;
    Impl* impl = nullptr;
    FastBootLoaderBox();
    ~FastBootLoaderBox();
    FastBootLoaderBox(const FastBootLoaderBox&) = delete;
    FastBootLoaderBox& operator=(const FastBootLoaderBox&) = delete;
    void start_preread(std::vector<fast_boot::FastLoadSegment> segs);
    void start_streaming_async(const std::vector<uint8_t*>& d_dsts);
    fast_boot::FastBootStats wait_streaming(bool defer_cleanup_async = false);
    void join_async_cleanup() noexcept;
};

// ============================================================================
// Forward Proxy Declarations
// ============================================================================
struct EngineProxy;
struct Stage3DrafterProxy;
struct DrafterV3Proxy;
struct DmtpDrafterProxy;
struct SoloSpecProxy;

struct LoopAdapterSummary {
    bool enabled = false;
    int core_start = 0;
    int core_end = 0;
    double weight_vram_bytes = 0.0;
    double scratch_vram_bytes = 0.0;
    std::string resolved_dir;
    bool gate_enabled = false;
    std::string gate_policy = "off";
    std::string gate_mode = "hybrid";
    float gate_tau = 0.55f;
    float gate_tau3 = 0.52f;
    float gate_target = -1.0f;
    float gate_target3 = -1.0f;
};

using LoopGateStatsProxy = optc::LoopGateStats;

struct MoeRouterPruneConfigProxy {
    float   topp      = 1.0f;
    float   min_rel_w = 0.0f;
    int32_t min_k     = 0;
    int32_t min_t     = 2;
};

struct StickyRouterTelemetrySummary {
    bool     enabled            = false;
    uint64_t sample_count       = 0;
    uint64_t sum_tokens         = 0;
    uint64_t sum_unique_experts = 0;
    uint64_t sum_active_slots   = 0;
    uint64_t sum_nominal_slots  = 0;
    double   sum_jaccard        = 0.0;
    double   sum_hbm_ratio      = 0.0;
    int32_t  nominal_top_k      = 8;

    double mean_t() const noexcept {
        return (sample_count > 0ULL) ? (static_cast<double>(sum_tokens) / static_cast<double>(sample_count)) : 0.0;
    }
    double mean_u() const noexcept {
        return (sample_count > 0ULL) ? (static_cast<double>(sum_unique_experts) / static_cast<double>(sample_count)) : 0.0;
    }
    double k_eff() const noexcept {
        return (sum_tokens > 0ULL) ? (static_cast<double>(sum_active_slots) / static_cast<double>(sum_tokens)) : 0.0;
    }
    double pruned_pct() const noexcept {
        if (sum_nominal_slots == 0ULL) return 0.0;
        const double kept = static_cast<double>(sum_active_slots) / static_cast<double>(sum_nominal_slots);
        return (kept < 1.0) ? ((1.0 - kept) * 100.0) : 0.0;
    }
    double mean_jaccard() const noexcept {
        return (sample_count > 0ULL) ? (sum_jaccard / static_cast<double>(sample_count)) : 0.0;
    }
    double mean_hbm_ratio() const noexcept {
        return (sample_count > 0ULL) ? (sum_hbm_ratio / static_cast<double>(sample_count)) : 0.0;
    }
};

struct EngineProxy {
    OptcEngine* raw = nullptr;

    struct ArenaView {
        OptcEngine* eng_raw = nullptr;
        size_t used_bytes() const noexcept;
        size_t capacity_bytes() const noexcept;
    };
    struct ScratchView {
        float*&   logits;
        int32_t*& out_tokens;
        float*&   argmax_blk_val;
        int32_t*& argmax_blk_idx;
    };
    struct RtView {
        ModelShape& shape;
        ArenaView   arena;
        ScratchView scratch;
    };
    struct PleView {
        bool& enabled;
        const __nv_bfloat16*& embed_table;
    };

    RtView rt;
    const __nv_bfloat16*& embed_tokens;
    PleView ple;
    int& loop_depth;
    float*& gdn_S_all;
    int& spec_T_cap;
    bool& use_defect_kidx_z2;
    int& max_seq_cap;
    int& max_batch_cap;
    int& cur_pos;
    cudaStream_t& st_main;
    cudaStream_t& st_aux;
    cudaStream_t& st_commit;
    __nv_bfloat16*& dY;
    uint8_t*& h_ple_raw_pinned;
    EngineHostPleRef host_ple;
    PleNgramHistory& ple_history;
    bool& use_ple_anchor_prefetch;
    __nv_bfloat16*& dTapBuf;
    int& tap_buf_cap;
    int& last_tap_T;
    std::array<int, 5>& tap_layers;
    bool& tap_capture_all_prefill;
    int& tap_capture_tail_n;
    int& gdn_tc_max_T;
    int& gdn_tc_ws_max_T;
    int32_t*& dPosIds;
    int32_t*& dTokenCounts;
    SampleParamsDevice*& dSampleParams;
    int32_t*& h_out_mapped;
    bool& last_out_was_mapped;
    cudaGraphExec_t& decode_graph_while;
    bool& decode_graph_chain_uses_ple_wait;
    uint8_t*& d_io_packed_mapped;
    bool& canonical_prefix_invariant;
    bool& force_serial_gdn;
    bool& fixed_origin_gdn;
    int& prefill_idx_group;
    bool& hc_nvfp4_two_term;
    uint64_t& hc_nvfp4_2t_mask;
    bool& hc_nvfp4_2t_decode_only;
    bool& mxf4_dense_decode_2t;
    bool& use_prefill_skip_head;
    bool& use_short_ttft_z1;
    bool& k8v8_only_kv;
    bool& k4v4_only_kv;
    bool& defect_only_kv;
    bool& nvfp4_only_kv;
    bool& k6v4_only_kv;
    bool& vocab_block_embed;
    uint64_t& defect_kv_cb_hash;
    bool& use_lsa_indexer;
    bool& cold_kv_enabled;
    int& cold_kv_hot_blocks;
    bool& cold_kv_prefetch;
    int& kv_retrieve_stride;
    std::string& cold_kv_spill_dir;
    double& cold_kv_ram_gb;
    double& cold_kv_nvme_gb;
    size_t& prefix_ram_mb;
    int& sample_top_k;
    float& sample_temperature;
    float& sample_top_p;
    uint64_t& sample_seed;
    float& sample_presence_penalty;
    float& sample_frequency_penalty;
    float& sample_min_p;
    float& sample_repetition_penalty;
    bool& tidar_verifier_reuse;
    int& tidar_draft_shared_topk;
    OptcReader*& preopened_optc_reader;
    std::function<void()>& on_load_weights_planned;
    std::function<void(uint8_t*, size_t, uint64_t)>& on_contiguous_weights_ready;

    static std::unique_ptr<EngineProxy> create(const ModelShape& shape, size_t arena_bytes);
    ~EngineProxy();
    EngineProxy(const EngineProxy&) = delete;
    EngineProxy& operator=(const EngineProxy&) = delete;

    // Convenience wrappers for STL/opaque members
    void set_solospec_adapter(SoloSpecProxy* sp) noexcept;
    bool has_spec_verify_graph(int tb) const noexcept;
    size_t spec_verify_graph_count() const noexcept;
    bool has_tree_verify_graph(int tb) const noexcept;
    size_t gdn_s_count() const noexcept;
    size_t qsa_k_pages_count() const noexcept;
    size_t leaked_bf16_snapshot_bytes() const noexcept;
    LoopAdapterSummary loop_adapter_summary() const;

    // Forwarding methods
    bool has_causal_ema_router() const noexcept;
    bool loop_enabled() const noexcept;
    void load_loop_adapter(const std::string& loop_dir, int depth = 2);
    void set_loop_kv_collapse_mode(const std::string& mode_str);
    bool loop_kv_collapse_active() const noexcept;
    const char* loop_kv_collapse_mode_name() const noexcept;
    size_t qsa_full_donor_count() const noexcept;
    void set_loop_gate_config(const std::string& policy, const std::string& mode, float tau, float target_rate,
                              float tau3 = 0.52f, bool tau3_explicit = false, float target_rate3 = -1.0f);
    bool loop_gate_enabled() const noexcept;
    LoopGateStatsProxy loop_gate_stats() const;
    void reset_loop_gate_stats();
    void set_loop_gate_draft_p1_from_dists(const float* probs_base, int stride_floats, int dist_k, int n_drafts, int T_verify, cudaStream_t st = nullptr);
    void clear_loop_gate_draft_p1(int T, cudaStream_t st = nullptr);
    bool loop_self_draft_supported() const noexcept;
    bool can_run_loop_self_draft_greedy() const noexcept;
    void run_loop_self_draft_round_greedy(int32_t anchor_tok, int K, std::vector<int32_t>& out_emitted, int& out_n_acc,
                                          const int32_t* eos_ids = nullptr, int n_eos = 0);
    void set_moe_prune_config(const MoeRouterPruneConfigProxy& cfg);
    MoeRouterPruneConfigProxy moe_prune_config() const noexcept;
    bool sticky_router_telemetry_active() const noexcept;
    bool sticky_router_telemetry_per_req() const noexcept;
    void reset_router_telemetry();
    StickyRouterTelemetrySummary read_router_telemetry() const;
    void set_defect_kidx_codebook(const std::string& path);
    bool cold_kv_blocks_graph() const noexcept;
    bool cold_kv_v2_active() const noexcept;
    void set_batch_cold_kv_pool_pages(int total_pages) noexcept;
    void reset_batch_cold_kv_slot(int32_t slot_id);
    void set_defect_kv_codebook(const std::string& path);
    void wait_pending_commit_on(cudaStream_t target_st = nullptr);
    void record_commit_fork_on(cudaStream_t src_st = nullptr);
    void note_kv_high_water(int end_pos) noexcept;
    uint64_t inplace_prefix_generation() const noexcept;
    void clear_prefix_cache();
    void invalidate_anchor_ple_prefetch() noexcept;
    bool use_ple_vram_cache_for(int T) const noexcept;
    bool can_run_decode_chain_t1() const noexcept;
    bool should_draft_first(int n_commit) const noexcept;
    void attach_host_ple(const std::string& ple_safetensors_path, bool use_int4 = false);
    static uint64_t hash_prefix(const std::vector<int32_t>& ids, uint64_t steering_salt = 0ULL);

    // Zero-Tax Inline Rank-1 Thinkingless Steering + All-Layer Custom Tap Extraction
    bool     load_thinkingless_adapter(const std::string& path, float default_scale, const std::string& effort_gate_str, std::string& err_out);
    bool     thinkingless_loaded() const noexcept;
    uint64_t thinkingless_fingerprint() const noexcept;
    float    solo_thinkingless_scale() const noexcept;
    uint64_t active_steering_salt() const noexcept;
    float    resolve_thinkingless_request_scale(
        bool has_req_scale, float req_scale, bool enable_thinking,
        const std::string& req_effort, const std::string& server_effort) const noexcept;
    void     set_solo_thinkingless_state(float scale, uint64_t steering_salt);
    void     upload_batch_thinkingless_scales(const float* host_row_scales, int n_rows);
    bool     extract_custom_taps_bf16(
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& anchor_positions,
        const std::vector<int>& tap_layers_vec,
        const std::string& tap_mode,
        std::vector<uint16_t>& out_taps_bf16,
        std::vector<uint16_t>& out_hidden_bf16,
        std::string& err_out);
    bool     mid_edit_supported() const noexcept;
    size_t   mid_edit_ckpt_bytes() const noexcept;
    void     mid_edit_clear() noexcept;
    void     mid_edit_erase_range(int32_t gt_pos, int32_t le_pos) noexcept;
    bool     mid_edit_capture_ckpt(size_t max_ram_mb, int32_t pinned_pos = -1);
    void     mid_edit_commit_session(const std::vector<int32_t>& tokens, uint64_t steering_salt);
    bool     mid_edit_query_bank(
        uint64_t steering_salt,
        std::vector<int32_t>& out_old_tokens,
        std::vector<int32_t>& out_ckpt_positions) const;
    bool     mid_edit_restore_ckpt(int32_t ckpt_pos);
    static void store_release_u64_host(uint64_t* p, uint64_t v) noexcept;
    void invalidate_inplace_prefix() noexcept;
    void abort_pending_prefix_checkpoint_z1() noexcept;
    void attach_preloaded_host_ple_df11(std::unique_ptr<HostPleStoreBox> store, size_t vram_cache_mb = 0, bool start_bg_warm = true);
    void enable_ple_vram_cache(size_t cache_mb);
    void prefetch_anchor_ple_async(int32_t anchor_tok);
    void load_optc(const std::string& path, int max_seq_tokens = 4096, int max_batch_T = 12, bool verify = true, int max_tc_prefill_T = 0, bool force_k8v8_kv = false, bool k8v8_only = false, bool k4v4_only = false, bool defect_only = false, bool nvfp4_only = false, bool k6v4_only = false);
    const __nv_bfloat16* last_layer_dX() const noexcept;
    const __nv_bfloat16* embed_weight_device() const noexcept;
    LmHeadInt6View lm_head_int6_view() const noexcept;
    const __nv_bfloat16* tap_buffer_device() const noexcept;
    void set_tail_draft_hook(std::function<void(const __nv_bfloat16*, const __nv_bfloat16*, int, cudaStream_t)> hook, int max_T = 0, bool recapture_existing = false);
    void configure_taps(std::array<int, 5> layers_cfg, bool capture_post_next_hc_mix, int max_tap_T = 0);
    void enable_drafter_taps(int max_tap_T = 0);
    void set_tap_config(std::array<int, 5> layers_cfg, bool attn_gr);
    void reset_state();
    void reset_kv();
    void reset_token_counts();
    void record_generated_tokens(const int32_t* toks, int n);
    void fill_sample_params_struct(SampleParamsDevice& dst, bool apply_batch_pen) const noexcept;
    void wait_prefix_archive_done();
    void wait_prefix_d2h_host();
    void wait_prefix_d2h_host_nothrow() noexcept;
    void note_prefill_stream_synced() noexcept;
    bool begin_prefix_checkpoint_z1(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1, bool save_l2 = false, bool defer_argmax_and_archive = false);
    void finalize_prefix_checkpoint_z1(int logits_row = 0);
    bool save_prefix_checkpoint_z1(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1, bool save_l2 = false);
    void save_prefix_snapshot(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1);
    bool try_restore_prefix(const std::vector<int32_t>& ids);
    int try_restore_longest_prefix(const std::vector<int32_t>& ids, bool* out_is_exact = nullptr);
    void configure_disk_kv_cache(const std::string& cache_dir, size_t max_gb, const std::string& model_fingerprint, const std::string& kv_mode);
    size_t flush_prefix_cache_to_disk();
    size_t warm_prefix_cache_from_disk();
    bool vmm_kv_active() const noexcept;
    size_t vmm_kv_committed_bytes() const noexcept;
    size_t vmm_kv_reserved_bytes() const noexcept;
    bool ensure_vmm_kv_committed(int seq_len) noexcept;
    InplacePrefixMatch match_inplace_prefix_primary(const std::vector<int32_t>& ids, bool allow_extension = true) const noexcept;
    InplacePrefixMatch match_prethink_prefix(const std::vector<int32_t>& ids) const noexcept;
    InplacePrefixMatch match_inplace_prefix(const std::vector<int32_t>& ids, bool allow_extension = true) const noexcept;
    bool save_prethink_prefix_checkpoint(const std::vector<int32_t>& ids, int tap_T = -1);
    void prealloc_prethink_pinned_slab() noexcept;
    bool save_inplace_prefix_checkpoint(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1);
    int try_restore_prethink_prefix(const std::vector<int32_t>& ids, bool sync = true);
    int try_restore_inplace_prefix(const std::vector<int32_t>& ids, bool allow_extension = false, bool* out_is_exact = nullptr, bool sync = true);
    int save_spec_state_gpu();
    void restore_spec_state_gpu(int saved_pos);
    void capture_spec_verify_graph(int T_g);
    void capture_decode_graph(int T_g);
    void sync_pending_prefill_ple_io();
    std::vector<int32_t> forward_tokens_spec_verify(const std::vector<int32_t>& tokens, bool need_logits = false);
    const TargetTopKDist* forward_tokens_spec_verify_sampled(const std::vector<int32_t>& tokens);
    void enqueue_spec_verify_logits_only(const std::vector<int32_t>& tokens);
    std::vector<int32_t> finish_spec_verify_masked_greedy(int T_active, const uint32_t* d_masks, const uint8_t* d_active, size_t mask_stride);
    const TargetTopKDist* finish_spec_verify_masked_sampled(int T_active, const uint32_t* d_masks, const uint8_t* d_active, size_t mask_stride);
    void commit_spec_state_prefix(int n_commit, int T_verify, const int32_t* batch_tokens, cudaStream_t commit_st = nullptr, bool fork_already_recorded = false);
    void capture_tree_verify_graph(int T_g);
    std::vector<int32_t> forward_tokens_spec_verify_tree(const TreeVerifyPlan& plan, bool force_eager = false, std::vector<float>* out_logits = nullptr, bool need_logits = false);
    const TargetTopKDist* forward_tokens_spec_verify_tree_sampled(const TreeVerifyPlan& plan, bool force_eager = false);
    void gather_winning_path_taps(const int32_t* win_nodes, int n_commit, __nv_bfloat16* dst_flat_taps, cudaStream_t stream = nullptr, int n_taps = 5);
    void commit_spec_state_tree(const TreeVerifyPlan& plan, const std::vector<int32_t>& win_nodes, cudaStream_t commit_st = nullptr, bool fork_already_recorded = false);
    void capture_tidar_graph(int T_ver, int T_msk, bool sparse_mode);
    SoloSpecGpuTreeOut forward_solospec_pass_a_to_tree16_fused(int32_t anchor, int B_d, bool use_litetree, int K_top, bool graphed = true, bool commit_anchor = true, int tree_size = 16, int mask_id_filter = -1);
    void capture_solospec_duallane_tree_graph(int T_ver, int B_d, bool sparse_mode, int draft_ver_attn_mode = 0);
    std::vector<int32_t> forward_tokens_solospec_duallane_tree(
        const TreeVerifyPlan& plan, int B_d, int draft_ver_attn_mode = 0, bool graphed = true,
        std::vector<float>* out_logits = nullptr, std::vector<__nv_bfloat16>* out_draft_hidden = nullptr,
        const int32_t* carry_ids = nullptr, const float* carry_probs = nullptr, int carry_k = 0,
        bool force_write_logits = true, int in_graph_tree16_mode = 0);
    int32_t prefill_tokens(const std::vector<int32_t>& tokens, bool skip_head = false, const int32_t* next_tokens = nullptr, int next_T = 0, bool defer_sync = false);
    bool should_use_layer_prefill(int seq_len) const noexcept;
    int32_t prefill_tokens_chunked(const std::vector<int32_t>& tokens, int chunk_size = 0, bool skip_final_head = false);
    std::vector<int32_t> forward_tokens_all_argmax(const std::vector<int32_t>& tokens, bool need_logits = false);
    void extract_top_logprobs(
        const int32_t* h_row_indices,
        const int32_t* h_chosen_ids,
        const int32_t* h_top_ks,
        int n_rows,
        int uniform_top_k,
        GpuTokenLogprobPod* h_out,
        const float* d_logits_override = nullptr,
        const int32_t* d_chosen_ids_override = nullptr);
    void set_solo_token_bitmask(const uint32_t* d_mask) noexcept;
    void apply_token_bitmask_on_logits(const uint32_t* d_mask);
    int32_t apply_token_bitmask_and_argmax_current_logits(const uint32_t* d_mask);
    DecodeChainResult run_decode_chain_t1(int32_t first_anchor_tok, int max_steps, int32_t eos0, int32_t eos1, const std::function<ChainStepAction(int32_t)>& on_token, const std::atomic<bool>* promote_flag = nullptr);

    // Phase 3: Continuous Batching & c=1 -> c=2 Promotion Seam
    SoloRecurrentSlabInfo solo_recurrent_slab_info() const noexcept;
    q4_batch::Qwen4BatchKvMode kv_mode_for_batch() const noexcept;
    void init_batch_engine_scratch();
    void destroy_batch_graphs() noexcept;
    size_t trim_solo_vmm_kv_to_zero() noexcept;
    size_t yield_solo_vmm_kv(size_t target_reclaim_bytes) noexcept;
    void set_vmm_growth_guard(std::function<bool(size_t)> guard);
    void signal_chain_promote_cancel() noexcept;
    void clear_chain_promote_cancel() noexcept;
    void run_batched_decode_step(
        int B,
        const int32_t* flat_toks,
        const q4_batch::Qwen4BatchStepMetaDevice& meta,
        const q4_batch::Qwen4BatchSampleParamsDevice* sp_rows,
        const q4_batch::Qwen4SparsePenaltyEntry* pen_entries,
        size_t n_pen_entries,
        const int32_t* pen_row_offsets,
        const int32_t* pen_use_pen,
        const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
        const q4_batch::Qwen4BatchStateSlabDesc& slab,
        q4_batch::Qwen4BatchKvMode kv_mode,
        PleNgramHistory* slot_ple_histories,
        int32_t* out_tokens,
        const int32_t* lp_top_ks = nullptr,
        GpuTokenLogprobPod* lp_out = nullptr,
        const uint32_t* d_fsm_masks = nullptr,
        size_t fsm_mask_stride = 0,
        const uint8_t* d_fsm_active = nullptr);
    int batch_varlen_max_T() const noexcept;
    void run_batched_varlen_step(
        int n_rows,
        int n_seqs,
        int n_emit,
        int max_pos_in_step,
        const int32_t* flat_toks,
        const q4_batch::Qwen4BatchStepMetaDevice& meta,
        const q4_batch::Qwen4BatchSampleParamsDevice* sp_rows,
        const q4_batch::Qwen4SparsePenaltyEntry* pen_entries,
        size_t n_pen_entries,
        const int32_t* pen_row_offsets,
        const int32_t* pen_use_pen,
        const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
        const q4_batch::Qwen4BatchStateSlabDesc& slab,
        q4_batch::Qwen4BatchKvMode kv_mode,
        PleNgramHistory* slot_ple_histories,
        int32_t* out_tokens,
        void* single_seq_slot_ptr = nullptr,
        const int32_t* lp_top_ks = nullptr,
        GpuTokenLogprobPod* lp_out = nullptr,
        const uint32_t* d_fsm_masks = nullptr,
        size_t fsm_mask_stride = 0,
        const uint8_t* d_fsm_active = nullptr);
    void migrate_solo_qsa_kv_to_slot0(
        const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
        const q4_batch::Qwen4BatchStateSlabDesc& slab,
        q4_batch::Qwen4BatchKvMode kv_mode,
        int32_t committed_pos);

    // PR #39 Batched Speculation (`c=2..8`) read-only verify + selective state commit
    size_t batch_spec_scratch_bytes() const noexcept;
    void free_batch_spec_scratch() noexcept;
    void run_batched_spec_verify_step(
        int n_rows,
        int n_seqs,
        int max_pos_in_step,
        const int32_t* flat_toks,
        const q4_batch::Qwen4BatchStepMetaDevice& meta,
        const q4_batch::Qwen4BatchSampleParamsDevice* sp_rows,
        const q4_batch::Qwen4SparsePenaltyEntry* pen_entries,
        size_t n_pen_entries,
        const int32_t* pen_row_offsets,
        const int32_t* pen_use_pen,
        const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
        const q4_batch::Qwen4BatchStateSlabDesc& slab,
        q4_batch::Qwen4BatchKvMode kv_mode,
        const PleNgramHistory* slot_ple_histories,
        bool capture_taps,
        int32_t* out_tokens);
    void commit_batched_spec_state(
        int n_seqs,
        const int32_t* h_seq_n_commit,
        const q4_batch::Qwen4BatchStepMetaDevice& meta,
        const int32_t* flat_toks,
        const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
        const q4_batch::Qwen4BatchStateSlabDesc& slab,
        PleNgramHistory* slot_ple_histories);

private:
    explicit EngineProxy(OptcEngine* raw_);
};

struct Stage3DrafterProxy {
    Stage3Drafter* raw = nullptr;
    std::string& arch;
    DrafterWeightFmt& weight_fmt;
    int& n_taps;
    int& n_layers;
    int& inter;
    int& n_q;
    int& n_kv;
    int& head_dim;
    int& k_draft;

    static std::unique_ptr<Stage3DrafterProxy> create();
    ~Stage3DrafterProxy();
    Stage3DrafterProxy(const Stage3DrafterProxy&) = delete;
    Stage3DrafterProxy& operator=(const Stage3DrafterProxy&) = delete;

    void load_optc(EngineProxy& eng, const std::string& path, bool verify = true);
    void capture_draft_graph(EngineProxy& eng, int active_k = -1) const;
    std::vector<int32_t> draft_k(EngineProxy& eng, int32_t anchor_tok, int last_T, int active_k = -1) const;

private:
    explicit Stage3DrafterProxy(Stage3Drafter* raw_);
};

struct DrafterV3Proxy {
    RollingKvArDrafterV3* raw = nullptr;
    std::string& arch;
    int& version;
    V3LinearFmt& weight_fmt;
    int& H;
    int& n_taps;
    std::array<int, 5>& tap_layers;
    std::string& tap_mode;
    int& n_layers;
    int& inter_size;
    int& n_q;
    int& n_kv;
    int& swa_window;
    int& draft_vocab_size;
    int& use_copy_head;
    int& copy_rank;
    int& cur_pos;
    __nv_bfloat16*& dIngestTapFlat;
    bool& use_gpu_tree;

    static std::unique_ptr<DrafterV3Proxy> create();
    ~DrafterV3Proxy();
    DrafterV3Proxy(const DrafterV3Proxy&) = delete;
    DrafterV3Proxy& operator=(const DrafterV3Proxy&) = delete;

    bool copy_head_enabled() const noexcept;
    void load_optc(EngineProxy& eng, const std::string& path, bool verify = true, int max_evict_windows = 1024);
    void reset(int min_pos_ = 0);
    void observe_tokens(const int32_t* token_ids, int count, cudaStream_t stream);
    void capture_ingest_body_graph(int tc, cudaStream_t stream) const;
    void ingest_taps(const __nv_bfloat16* d_taps, int T, cudaStream_t stream);
    void gather_engine_taps_flat(const __nv_bfloat16* dTapBuf, int tap_T, int n_take, cudaStream_t stream, int row_offset = 0) const;
    void ingest_taps_from_engine(const __nv_bfloat16* dTapBuf, int tap_T, int n_take, cudaStream_t stream);
    bool can_use_archb_fast(int B) const;
    bool can_use_archb_head() const;
    void capture_step_graphs(const __nv_bfloat16* d_embed_table, cudaStream_t stream, const __nv_bfloat16* d_ext_h_prev = nullptr) const;
    bool can_use_fast_chain() const;
    void capture_fast_chain_graph(int depth, const __nv_bfloat16* d_embed_table, cudaStream_t stream, bool has_oov = false, const __nv_bfloat16* d_ext_h_prev = nullptr) const;
    FastChainResult draft_chain_fast(int32_t anchor_id, int depth, cudaStream_t stream, const __nv_bfloat16* d_embed_table = nullptr, const __nv_bfloat16* d_anchor_h_tap = nullptr, float conf_thresh = 0.0f, int min_k = 2, bool stochastic_top8 = false, float draft_temp = 1.0f, uint64_t rng_seed = 0ULL) const;
    bool can_use_gpu_tree() const;
    void capture_gpu_tree_graph(int max_depth, int beam_w, const __nv_bfloat16* d_embed_table, cudaStream_t stream, const __nv_bfloat16* d_ext_h_prev = nullptr, int oov_mode = -1) const;
    void draft_tree_16_gpu_async(int32_t anchor_id, const __nv_bfloat16* d_anchor_h_tap, const DraftTree16Config& tcfg, cudaStream_t stream, const __nv_bfloat16* d_embed_table = nullptr) const;
    TreeVerifyPlan sync_and_read_gpu_tree_plan(cudaStream_t stream, int* out_stopped_depth = nullptr) const;
    TreeVerifyPlan draft_tree_16(int32_t anchor_id, const __nv_bfloat16* d_anchor_h_tap, const DraftTree16Config& tcfg, cudaStream_t stream, const __nv_bfloat16* d_embed_table = nullptr, int* out_stopped_depth = nullptr) const;

private:
    explicit DrafterV3Proxy(RollingKvArDrafterV3* raw_);
};

struct DmtpDrafterProxy {
    OptcDmtpDrafter* raw = nullptr;
    int& H;
    int& vocab_size;
    int& mtp_qsa_kv_heads;
    int& mtp_qsa_head_dim;
    int& dmtp_num_layers;
    int& dmtp_n_taps;
    int& dmtp_block_size;
    int& dmtp_total_drafts;
    std::array<int, kDmtpTaps>& target_layer_ids;
    bool& has_target_layer_ids;
    bool& has_draft_head;
    int& draft_vocab_size;
    bool& dmtp_full_fp8;
    int& max_ctx;
    bool& aux_overlap_enabled;

    static std::unique_ptr<DmtpDrafterProxy> create();
    ~DmtpDrafterProxy();
    DmtpDrafterProxy(const DmtpDrafterProxy&) = delete;
    DmtpDrafterProxy& operator=(const DmtpDrafterProxy&) = delete;

    size_t vram_bytes() const noexcept;
    ContiguousWeightSlice prepare_contiguous_load(const OptcReader& rd, int max_ctx_tokens, const __nv_bfloat16* target_embed_ptr, const LmHeadInt6View& target_lm_head_view, cudaStream_t stream = nullptr, bool use_full_layer_fp8 = true, bool init_oov_from_reader = false);
    void finalize_preloaded_oov(cudaStream_t stream = nullptr, const int32_t* host_draft_vocab_ids = nullptr);
    void load(const std::string& path, int max_ctx_tokens, const __nv_bfloat16* target_embed_ptr, const LmHeadInt6View& target_lm_head_view, cudaStream_t stream = nullptr, bool use_full_layer_fp8 = true, bool verify_checksum = true);
    void bind_target_vb1_embed(const EngineProxy& eng) noexcept;
    void reset_state(cudaStream_t stream = nullptr);
    void observe_session_tokens(const int32_t* tokens, int count, cudaStream_t stream = nullptr);
    void observe_session_tokens_async_ckpt(const int32_t* tokens, int count, cudaStream_t fallback_st);
    void fence_ckpt_mtp_on(cudaStream_t st) const;
    void fence_ckpt_full_on(cudaStream_t st) const;
    void fence_ckpt_for_draft_step(cudaStream_t st, bool writes_dmtp_swa) const;
    void sync_ckpt_host() const;
    void sync_ckpt_host_nothrow() const noexcept;
    void save_snapshot(DmtpStateSnapshotBox& snap, cudaStream_t stream = nullptr) const;
    void save_snapshot_inplace_prefix(DmtpStateSnapshotBox& snap, cudaStream_t stream = nullptr, bool sync = true, const __nv_bfloat16* d_pending_x = nullptr, size_t pending_x_bytes = 0, bool use_async_ckpt_stream = false) const;
    void restore_snapshot_inplace_prefix(const DmtpStateSnapshotBox& snap, cudaStream_t stream = nullptr, __nv_bfloat16* d_pending_x_out = nullptr, size_t pending_x_bytes = 0, bool use_async_ckpt_stream = false);
    void restore_snapshot(const DmtpStateSnapshotBox& snap, cudaStream_t stream = nullptr);
    void ingest_prefill_chunk(const __nv_bfloat16* d_taps_5xTxH, const __nv_bfloat16* d_x_pre_mixer_Tx4H, const int32_t* d_next_tokens, const int32_t* d_positions, int32_t T, int32_t pos0_host, cudaStream_t stream = nullptr, bool skip_swa = false, int32_t tap_T = -1, bool precomputed_fc_hid = false);
    static int tail_spec_max_T() noexcept;
    void tail_spec_precompute(const __nv_bfloat16* d_taps_5xTxH, const __nv_bfloat16* d_x_Tx4H, int32_t T, cudaStream_t stream);
    const __nv_bfloat16* spec_dmtp_ctx_n_device() const noexcept;
    const __nv_bfloat16* spec_mtp_fc_hid_device() const noexcept;
    void precompute_dmtp_ctx_n(const __nv_bfloat16* d_taps_5xTxH, __nv_bfloat16* dst_ctx_n_TxH, int32_t T, int32_t tap_T, cudaStream_t stream);
    void precompute_mtp_fc_hidden(const __nv_bfloat16* src_x_Tx4H, __nv_bfloat16* dst_fc_hid_Tx4H, int32_t T, cudaStream_t stream);
    void ingest_precomputed_dmtp_ctx_n(const __nv_bfloat16* d_ctx_n_TxH, int32_t T, int32_t pos0_host, cudaStream_t stream, bool skip_swa = false);
    void draft_step(
        const __nv_bfloat16* d_x_pre_mixer_4H, const int32_t* d_anchor_tok, const int32_t* d_pos_mtp,
        const int32_t* d_pos0_dev, const int32_t* d_add_count_dev, const uint32_t* d_seq_dev,
        const DmtpSamplingConfig* d_sampling_cfg, int32_t* d_drafts_out_7, DmtpDraftDist* d_dists_out_7 = nullptr,
        cudaStream_t stream = nullptr, const __nv_bfloat16* d_taps_verify = nullptr, int32_t T_taps = 0,
        const int32_t* d_valid_taps = nullptr, const __nv_bfloat16* d_pending_x_all_8x4H = nullptr,
        const int32_t* d_mtp_toks_8 = nullptr, const int32_t* d_mtp_pos_8 = nullptr, const int32_t* d_valid_mtp = nullptr,
        DmtpTreeExtras* d_tree_extras_out = nullptr, int32_t block_size_override = 0,
        bool capture_chain2_bridge = false, bool precomputed_tail_spec = false);

    // PR #39 Batched Speculation (`c=2..8`) lazy scratch, ingest & draft
    size_t batch_scratch_bytes() const noexcept;
    size_t estimate_batch_scratch_bytes() const noexcept;
    void ensure_batch_scratch(cudaStream_t stream = nullptr);
    void free_batch_scratch() noexcept;
    void ingest_taps_and_mtp_batched(
        const __nv_bfloat16* d_taps_5xTxH,
        const __nv_bfloat16* d_x_Tx4H,
        int32_t T_verify,
        const DmtpBatchKvSlabDesc& kv_slab,
        const DmtpBatchIngestSeq* seqs,
        int32_t n_seqs,
        cudaStream_t stream = nullptr);
    void draft_step_batched(
        const DmtpBatchKvSlabDesc& kv_slab,
        const DmtpBatchDraftSeq* seqs,
        int32_t n_seqs,
        int32_t* h_out_drafts_8x8,
        cudaStream_t stream = nullptr);

private:
    explicit DmtpDrafterProxy(OptcDmtpDrafter* raw_);
};

struct SoloSpecProxy {
    SoloSpecM3Adapter* raw = nullptr;
    int& lora_rank;
    float& lora_alpha;
    float& lora_scale;
    int& block_size;
    int& mask_token_id;
    int& exit_layer;
    int& bridge_mlp_dim;
    int& num_loaded_projs;
    int32_t*& d_topk_ids;
    float*& d_topk_lp;
    float*& d_topk_none_lp;
    int32_t*& h_topk_ids_pinned;
    float*& h_topk_lp_pinned;
    bool& precomputed_tree16_valid;
    bool& precomputed_tree16_use_lt;
    int& precomputed_tree16_bd;
    int& precomputed_tree16_k;

    static std::unique_ptr<SoloSpecProxy> create();
    ~SoloSpecProxy();
    SoloSpecProxy(const SoloSpecProxy&) = delete;
    SoloSpecProxy& operator=(const SoloSpecProxy&) = delete;

    size_t vram_bytes() const;
    void fused_layer_counts(int& n_gdn_f, int& n_qsa_f) const;
    bool litetree_loaded() const noexcept;
    bool litetree_gpu_loaded() const noexcept;
    int litetree_gpu_top_k() const noexcept;
    void litetree_gpu_score_async(const int32_t* d_ids, const float* d_lp, const float* d_none_lp, const __nv_bfloat16* d_draft_hidden, const __nv_bfloat16* d_embed_tokens, int live_rows, int32_t root_tok, int vocab_size, cudaStream_t stream, int row_offset = 0, int src_rows = -1) const;
    void load_optc_lora(const std::string& path, const ModelShape& shape);
    void clear_precomputed_tree16() const;
    SoloSpecGpuTreeOut read_precomputed_tree16() const;
    SoloSpecGpuGreedyVerifyOut read_precomputed_greedy_verify() const;
    void clear_precomputed_topk() const;
    void extract_draft_topk_gpu_async(const float* d_draft_logits, int B_d, int V, int K, cudaStream_t stream, int mask_id = -1) const;
    void build_tree16_gpu_async(int live_rows, int K, bool after_bonus_mode, bool use_litetree, const int32_t* d_bonus_tok, int32_t root_tok_arg, cudaStream_t stream, int row_offset = 0, int tree_size = 16) const;
    SoloSpecGpuTreeOut sync_and_read_tree16(cudaStream_t stream) const;
    static TreeVerifyPlan tree_plan_from_gpu_out(const SoloSpecGpuTreeOut& out);
    static void build_shifted_soft_carry(
        const std::vector<int32_t>& topk_ids, const std::vector<float>& topk_lp,
        int B_d, int K, int shift, int carry_k,
        std::vector<int32_t>& out_carry_ids, std::vector<float>& out_carry_probs);
    SoloSpecGpuTreeOut run_post_commit_tree16_graphed(const __nv_bfloat16* d_draft_hidden, const __nv_bfloat16* d_embed_tokens, int live_rows, int row_offset, int src_rows, int32_t root_tok, int V, int K, bool use_litetree, int tree_size, cudaStream_t stream) const;

private:
    explicit SoloSpecProxy(SoloSpecM3Adapter* raw_);
};

// ============================================================================
// Free Launcher / Kernel / Env Wrappers (`qwen4_backend.cu`)
// ============================================================================
bool optc_env_bool(const char* name, bool default_val);
int  optc_env_int(const char* name, int default_val);
int  optc_gdn_prefill_tsub() noexcept;
bool optc_gdn_st2_dv16_2cta() noexcept;
bool optc_gdn_st1_fp16_accum() noexcept;
bool optc_use_mxf4_dense_bf16_act() noexcept;
bool optc_use_w8c2_lora() noexcept;
bool optc_use_w8c2_tail() noexcept;
bool optc_use_w9c_litetree() noexcept;
bool dmtp_ingraph_mtp_ingest_enabled() noexcept;
bool dmtp_kv_only_prefill_enabled() noexcept;
int  dmtp_max_kv_env() noexcept;
int  dmtp_prefill_tail_window() noexcept;
bool mtp_fast_dispatch_y1_enabled() noexcept;
bool tail_draft_overlap_y2_enabled() noexcept;
bool z8_async_snap_enabled() noexcept;

void launch_dmtp_copy_u32(const uint32_t* src, uint32_t* dst, int32_t n_words, cudaStream_t stream);
void launch_dmtp_publish_step_out(const int32_t* d_drafts, int32_t* d_drafts_mapped, int32_t n_drafts, const DmtpDraftDist* d_dists, DmtpDraftDist* d_dists_mapped, int32_t n_dists, const DmtpTreeExtras* d_tree, DmtpTreeExtras* d_tree_mapped, cudaStream_t stream);
void launch_dmtp_write_tok_pos(int32_t* d_toks, int32_t* d_pos, const int32_t* h_toks, int32_t pos0, int32_t count, cudaStream_t stream);
void launch_dmtp_iota_i32(int32_t* dst, int32_t base, int32_t count, cudaStream_t stream);
void launch_dmtp_copy_taps_and_x_for_mtp(const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps, const __nv_bfloat16* src_dX, __nv_bfloat16* dst_x_all, int32_t n_commit, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H, bool copy_all_x, cudaStream_t stream);
void launch_dmtp_copy_spec_ctx_and_h(const __nv_bfloat16* src_ctx_n, __nv_bfloat16* dst_ctx_n, const __nv_bfloat16* src_fc_hid, __nv_bfloat16* dst_mtp_h, int32_t n_commit, int32_t H, bool copy_all_h, cudaStream_t stream);
void launch_dmtp_gather_tree_spec_ctx_and_h(const __nv_bfloat16* src_ctx_n, __nv_bfloat16* dst_ctx_n, const __nv_bfloat16* src_fc_hid, __nv_bfloat16* dst_mtp_h, const DmtpWinNodes16& win, int32_t n_commit, int32_t H, bool copy_all_h, cudaStream_t stream);
void launch_dmtp_gather_tree_taps(const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps, const DmtpWinNodes16& win, int32_t n_copy, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H, cudaStream_t stream);
void launch_dmtp_gather_tree_x_for_mtp(const __nv_bfloat16* src_dX, __nv_bfloat16* dst_x_all, const DmtpWinNodes16& win, int32_t n_commit, int32_t H4, cudaStream_t stream);

void launch_sample_radix_topk64(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, float min_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts, const int32_t* batch_toks,
    float presence_penalty, float frequency_penalty, int apply_batch_pen, float repetition_penalty);

void launch_sample_top20_gumbel_248k(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts, const int32_t* batch_toks,
    float presence_penalty, float frequency_penalty, int apply_batch_pen, float min_p, float repetition_penalty);

DmtpTreePlan build_dmtp_tree_plan(
    int32_t anchor, const int32_t* drafts_7, const DmtpDraftDist* q_dists_7,
    const DmtpTreeExtras& extras, int k_spine, int max_tree_size, float min_uncert,
    int eff_rem, bool is_sampled, int vocab_size, int total_drafts = kDmtpTotalDrafts);

bool dmtp_exact_dedc_enabled() noexcept;
double dmtp_dedc_margin() noexcept;
int choose_dmtp_spec_width_dedc_calibrated(
    const int32_t* drafts, const DmtpDraftDist* dists, int eff_rem, bool is_sampled,
    int kmin, int total_drafts, double c0_us, double slope_us,
    const double* calibrated_probs = nullptr, int n_calibrated = 0,
    double margin_eps = -1.0) noexcept;

int choose_dmtp_spec_width(
    const int32_t* drafts, const DmtpDraftDist* dists, int eff_rem, bool is_sampled,
    float tau, int kmin, float gamma = 2.0f, int total_drafts = kDmtpTotalDrafts, int greedy_mode = -1) noexcept;

TreeVerifyResult verify_dmtp_tree_sampled(
    const DmtpTreePlan& dtree, const TargetTopKDist* target_dists, SampledSpecRng& rng) noexcept;

TreeVerifyPlan fuse_supertree16_v3_and_solospec(
    int32_t anchor, const TreeVerifyPlan& v3_plan, const TreeVerifyPlan* ss_plan,
    const int32_t* ss_topk_ids, const float* ss_topk_lp, int ss_B_d, int ss_K, int committed,
    float alpha_v3_d1 = 0.70f, float alpha_v3_d2 = 0.55f, float alpha_v3_d3 = 0.40f,
    int max_nodes = 16, int max_depth = 10, int32_t fallback_pad_tok = 248063);

FastChainVerifyResult verify_fast_chain_leviathan_top8(
    const TargetTopKDist* dists, const FastChainResult& chain, int K,
    const std::function<double()>& next_uniform_fn) noexcept;

std::vector<int32_t> run_lossless_speculative_decode(
    EngineProxy& eng, int32_t first_tok, int last_prefill_T, int max_new_tokens, int k_draft,
    const std::function<std::vector<int32_t>(int32_t, int, int)>& propose_drafts,
    SpeculativeStats* out_stats = nullptr, SessionSam* sam = nullptr,
    int sam_min_match = 3, int sam_max_ext = 8, bool sam_prefix_first = false,
    int sam_prefix_min_match = 4, int sam_prefix_k = 8,
    std::function<bool(int32_t)> is_eos_fn = nullptr,
    std::function<bool(const std::vector<int32_t>&)> early_stop_fn = nullptr);

std::vector<int32_t> run_lossless_sam_decode(
    EngineProxy& eng, int32_t first_tok, int max_new_tokens, SessionSam& sam,
    int sam_k = 8, int sam_min_match = 3, SpeculativeStats* out_stats = nullptr,
    std::function<bool(int32_t)> is_eos_fn = nullptr,
    std::function<bool(const std::vector<int32_t>&)> early_stop_fn = nullptr);

void launch_extract_target_topk_probs_stage2(
    const float* blk_val, const int32_t* blk_idx, TargetTopKDist* out_dists,
    int T, int V, int K_top, float temperature, float top_p, float min_p, cudaStream_t stream);

void launch_dmtp_spec_while_init(
    DmtpSpecWhileCtrlDevice* ctrl, SampleParamsDevice* d_sp,
    DmtpStepInPacked* d_step_in, const DmtpStepInPacked* d_step_in_mapped,
    DmtpSpecWhileCtrlDevice init_ctrl, SampleParamsDevice init_sp, cudaStream_t stream);

// Backend-owned DmtpSpecWhileState graph capture (needs OptcEngine internals)
struct DmtpSpecWhileGraphArgs {
    DmtpSpecWhileMappedIO*   d_io = nullptr;
    DmtpSpecWhileCtrlDevice* d_ctrl = nullptr;
    __nv_bfloat16*           d_pending_x_all = nullptr;
    __nv_bfloat16*           d_pending_x_4H = nullptr;
    __nv_bfloat16*           d_prev_taps = nullptr;
    DmtpStepInPacked*        d_step_in = nullptr;
    int32_t*                 d_drafts_out = nullptr;
    DmtpDraftDist*           d_dists_out = nullptr;
};

cudaGraphExec_t build_dmtp_spec_while_graph(
    EngineProxy& eng, DmtpDrafterProxy& drafter, const DmtpSpecWhileGraphArgs& args,
    int T_while, bool is_sampled);

// Track D1b Wide Batched Speculation (`c=2..64`, `T_verify <= 512`)
int    engine_batch_spec_max_T(const EngineProxy& eng) noexcept;
size_t engine_estimate_batch_spec_scratch_bytes(const EngineProxy& eng, int need_T) noexcept;
void   engine_destroy_batch_spec_graphs(EngineProxy& eng) noexcept;
size_t dmtp_wide_batch_scratch_bytes(const DmtpDrafterProxy& d) noexcept;
size_t dmtp_wide_batch_estimate_bytes(const DmtpDrafterProxy& d, int max_slots) noexcept;
void   dmtp_wide_batch_free(DmtpDrafterProxy& d) noexcept;
void   dmtp_wide_destroy_graphs(DmtpDrafterProxy& d) noexcept;
bool   dmtp_wide_ingest_batched(
    DmtpDrafterProxy& d, const __nv_bfloat16* d_taps_5xTxH,
    const __nv_bfloat16* d_x_Tx4H, int32_t T_verify,
    const DmtpBatchKvSlabDesc& kv_slab,
    const DmtpBatchIngestSeq* seqs, int32_t n_seqs, cudaStream_t stream);
bool   dmtp_wide_draft_batched(
    DmtpDrafterProxy& d, const DmtpBatchKvSlabDesc& kv_slab,
    const DmtpBatchDraftSeq* seqs, int32_t n_seqs,
    int32_t* h_out_drafts_nx8, cudaStream_t stream);

} // namespace q4
} // namespace optc
