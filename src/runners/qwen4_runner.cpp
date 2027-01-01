// Qwen4-Exp Blackwell CUDA Runner (`qwen4_runner.cpp`, thin host TU; kernels & engine backend in `qwen4_backend.cu`)
// Houses OptcEngine, DMTP/V3-AR/SoloSpec/Stage3 drafters, SessionSam, W-1v2 WHILE decode chain,
// W-6 host pipeline, deferred graph warmup, and all CUDA runtime calls behind `IModelRunner`.

#include "qwen4_backend.hpp"
#include "optc/arena.hpp"
#include "optc/bayesian_spec_controller.hpp"
#include "optc/chat_template.hpp"
#include "optc/disk_kv_cache.hpp"
#include "optc/json_mini.hpp"
#include "optc/lastkv_adapter.hpp"
#include "optc/loop_policy.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/paged_kv_pool.hpp"
#include "optc/runner_factory.hpp"
#include "optc/session_sam.hpp"
#include "optc/thinkingless.hpp"
#include "optc/mid_edit_heal.hpp"
#include "optc/tokenizer.hpp"
#include "optc/fsm_gpu_runtime.hpp"
#include "optc/l2_persist_window.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/sysinfo.h>
#endif

#ifndef OPTC_CPU_PAUSE
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define OPTC_CPU_PAUSE() _mm_pause()
#else
#define OPTC_CPU_PAUSE() ((void)0)
#endif
#endif

namespace optc {
namespace {

using namespace ::optc::q4;
using OptcEngine           = q4::EngineProxy;
using Stage3Drafter        = q4::Stage3DrafterProxy;
using RollingKvArDrafterV3 = q4::DrafterV3Proxy;
using OptcDmtpDrafter      = q4::DmtpDrafterProxy;
using SoloSpecM3Adapter    = q4::SoloSpecProxy;
using HostPleStore         = q4::HostPleStoreBox;

namespace dmtp {
using namespace ::optc::q4;
using DmtpStateSnapshot = q4::DmtpStateSnapshotBox;
}
namespace v3 {
static constexpr int kMaxFastChainDepth = q4::kMaxFastChainDepth;
static constexpr int kMaxGraphedIngest  = q4::kV3MaxGraphedIngest;
inline const char* linear_fmt_name(q4::V3LinearFmt f) noexcept { return q4::v3_linear_fmt_name(f); }
}
namespace kernels {
using namespace ::optc::q4;
}

// Phase 3 ABI Parity Checks: `PagedKvDeviceView` <-> `q4_batch::Qwen4BatchQsaKvDesc`
static_assert(std::is_trivially_copyable_v<PagedKvDeviceView>,
              "PagedKvDeviceView must be trivially copyable");
static_assert(std::is_trivially_copyable_v<q4_batch::Qwen4BatchQsaKvDesc>,
              "Qwen4BatchQsaKvDesc must be trivially copyable");
static_assert(sizeof(PagedKvDeviceView) == sizeof(q4_batch::Qwen4BatchQsaKvDesc),
              "PagedKvDeviceView and Qwen4BatchQsaKvDesc size mismatch");
static_assert(alignof(PagedKvDeviceView) == alignof(q4_batch::Qwen4BatchQsaKvDesc),
              "PagedKvDeviceView and Qwen4BatchQsaKvDesc alignment mismatch");
static_assert(offsetof(PagedKvDeviceView, pool_base) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, pool_base));
static_assert(offsetof(PagedKvDeviceView, d_block_tables) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, d_block_tables));
static_assert(offsetof(PagedKvDeviceView, bt_stride) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, bt_stride));
static_assert(offsetof(PagedKvDeviceView, max_slots) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, max_slots));
static_assert(offsetof(PagedKvDeviceView, num_layers) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, num_layers));
static_assert(offsetof(PagedKvDeviceView, page_tokens) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, page_tokens));
static_assert(offsetof(PagedKvDeviceView, num_sub_tensors) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, num_sub_tensors));
static_assert(offsetof(PagedKvDeviceView, page_stride_bytes) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, page_stride_bytes));
static_assert(offsetof(PagedKvDeviceView, layer_stride_bytes) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, layer_stride_bytes));
static_assert(offsetof(PagedKvDeviceView, sub_offsets) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, sub_offsets));
static_assert(offsetof(PagedKvDeviceView, sub_bytes) == offsetof(q4_batch::Qwen4BatchQsaKvDesc, sub_bytes));
static_assert(kNumBatchGraphBuckets == q4_batch::kQwen4BatchNumBuckets,
              "kNumBatchGraphBuckets must match kQwen4BatchNumBuckets");
static_assert(kMaxBatchSlots == q4_batch::kQwen4BatchMaxSlots,
              "kMaxBatchSlots must match kQwen4BatchMaxSlots");
static_assert(kKvPageTokens == q4_batch::kQwen4BatchKvPageTokens,
              "kKvPageTokens must match kQwen4BatchKvPageTokens");

inline q4_batch::Qwen4BatchQsaKvDesc to_qwen4_kv_desc(const PagedKvDeviceView& v) noexcept {
    q4_batch::Qwen4BatchQsaKvDesc d{};
    std::memcpy(&d, &v, sizeof(d));
    return d;
}

inline size_t probe_host_avail_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        const uint64_t avail = (ms.ullAvailPhys > 0ULL) ? ms.ullAvailPhys : ms.ullTotalPhys;
        return static_cast<size_t>(avail);
    }
    return 0ULL;
#else
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        const uint64_t avail_units = (si.freeram > 0UL) ? static_cast<uint64_t>(si.freeram)
                                                        : static_cast<uint64_t>(si.totalram);
        return static_cast<size_t>(avail_units * static_cast<uint64_t>(si.mem_unit));
    }
    return 0ULL;
#endif
}

inline size_t optc_qwen4_cow_gdn_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const size_t avail_ram = probe_host_avail_ram_bytes();
        const size_t ram_cap   = (avail_ram > 0ULL) ? (avail_ram / 4ULL) : (2ULL << 30);
        const char* v = std::getenv("OPTC_QWEN4_COW_GDN_MAX_MB");
        if (v && *v) {
            const long long mb = std::strtoll(v, nullptr, 10);
            if (mb <= 0) return 0ULL;
            const size_t req_bytes = static_cast<size_t>(std::min<long long>(mb, 65536LL)) << 20;
            return std::min(req_bytes, ram_cap);
        }
        constexpr size_t kDefaultBytes = 2048ULL << 20; // 2048 MiB default, clamped <= 25% avail RAM
        return std::min(kDefaultBytes, ram_cap);
    }();
    return val;
}

struct PinnedHostBuffer {
    uint8_t* ptr   = nullptr;
    size_t   bytes = 0;

    PinnedHostBuffer() = default;
    ~PinnedHostBuffer() { reset(); }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr(other.ptr), bytes(other.bytes)
    {
        other.ptr   = nullptr;
        other.bytes = 0;
    }
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr         = other.ptr;
            bytes       = other.bytes;
            other.ptr   = nullptr;
            other.bytes = 0;
        }
        return *this;
    }

    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        void* p = nullptr;
        if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        ptr   = static_cast<uint8_t*>(p);
        bytes = n;
        return true;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }
};

struct Qwen4BatchSlotState {
    bool                                  active             = false;
    int32_t                               slot_id            = -1;
    uint64_t                              req_id             = 0;
    int32_t                               prompt_n           = 0;
    int32_t                               cur_pos            = 0;
    int32_t                               num_qsa_pages      = 0;
    uint64_t                              lease_id           = 0;
    int32_t                               lease_reserved     = 0;
    int32_t                               lease_materialized = 0;
    int32_t                               hashed_blocks      = 0;
    int32_t                               registered_blocks  = 0;
    uint64_t                              last_block_hash    = 0;
    float                                 tl_scale           = 0.0f;
    uint64_t                              steering_salt      = 0ULL;
    q4_batch::Qwen4BatchSampleParamsDevice sample_params{};
    bool                                  use_pen            = false;
    std::vector<int32_t>                  prompt_tokens;
    std::map<int32_t, int32_t>            pen_counts;

    // Per-slot `<think>` answer-room reserve & thinking-loop wrap state (parity with solo `generate()`)
    bool                                  use_think_wrap     = false;
    bool                                  in_think           = false;
    bool                                  wrap_triggered     = false;
    int32_t                               max_gen            = 0;
    int32_t                               gen_n              = 0;
    int32_t                               think_budget       = 0;
    std::string                           think_tail_text;
    std::vector<int32_t>                  think_gen_ids;
    std::vector<int32_t>                  pending_wrap_ids;
    size_t                                pending_wrap_pos   = 0;

    // PR #39 Batched DMTP Speculation (`c=2..8`) per-slot drafter KV state
    bool                                  draft_kv_valid     = false;
    int32_t                               dmtp_kv_slot       = -1;
    int32_t                               draft_kv_pos_base  = 0;
    int32_t                               draft_kv_len       = 0;
    int32_t                               mtp_kv_pos_base    = 0;
    int32_t                               mtp_kv_len         = 0;

    // Track D5 TVD=0 JSON Schema FSM (nullptr when response_format == Text -> 0% overhead)
    std::unique_ptr<JsonSchemaFsm>        fsm;

    void reset() {
        fsm.reset();
        active             = false;
        slot_id            = -1;
        req_id             = 0;
        prompt_n           = 0;
        cur_pos            = 0;
        num_qsa_pages      = 0;
        lease_id           = 0;
        lease_reserved     = 0;
        lease_materialized = 0;
        hashed_blocks      = 0;
        registered_blocks  = 0;
        last_block_hash    = 0;
        tl_scale           = 0.0f;
        steering_salt      = 0ULL;
        sample_params      = q4_batch::Qwen4BatchSampleParamsDevice{};
        use_pen            = false;
        prompt_tokens.clear();
        pen_counts.clear();
        use_think_wrap     = false;
        in_think           = false;
        wrap_triggered     = false;
        max_gen            = 0;
        gen_n              = 0;
        think_budget       = 0;
        think_tail_text.clear();
        think_gen_ids.clear();
        pending_wrap_ids.clear();
        pending_wrap_pos   = 0;
        draft_kv_valid     = false;
        dmtp_kv_slot       = -1;
        draft_kv_pos_base  = 0;
        draft_kv_len       = 0;
        mtp_kv_pos_base    = 0;
        mtp_kv_len         = 0;
    }
};

struct BatchCowGdnEntry {
    uint64_t         block_hash = 0;
    int32_t          seq_len    = 0;
    uint64_t         lru_tick   = 0;
    uint32_t         hit_count  = 0;
    PleNgramHistory  ple_history{};
    PinnedHostBuffer slab_buf;
};


struct StopStringFilter {
    const std::vector<std::string>* stops = nullptr;
    size_t max_stop_len = 0;
    std::string pending;
    bool matched = false;

    void init(const std::vector<std::string>& s) {
        stops = &s;
        max_stop_len = 0;
        pending.clear();
        matched = false;
        for (const auto& item : s) {
            if (item.size() > max_stop_len) max_stop_len = item.size();
        }
    }

    bool active() const noexcept { return max_stop_len > 0; }

    bool push(const std::string& piece, const TokenCallback& cb, bool stream_mode, std::string& non_stream_acc, bool& client_ok) {
        if (matched) return true;
        if (!active()) {
            if (piece.empty()) return false;
            if (stream_mode) {
                if (!cb(piece)) client_ok = false;
            } else {
                non_stream_acc += piece;
            }
            return false;
        }
        pending += piece;
        size_t best_pos = std::string::npos;
        for (const auto& stp : *stops) {
            if (stp.empty()) continue;
            const size_t p = pending.find(stp);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0) {
                const std::string safe = pending.substr(0, best_pos);
                if (stream_mode) {
                    if (!cb(safe)) client_ok = false;
                } else {
                    non_stream_acc += safe;
                }
            }
            pending.clear();
            matched = true;
            return true;
        }
        const size_t keep = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
        if (pending.size() > keep) {
            const size_t emit_n = pending.size() - keep;
            const std::string safe = pending.substr(0, emit_n);
            pending.erase(0, emit_n);
            if (stream_mode) {
                if (!cb(safe)) client_ok = false;
            } else {
                non_stream_acc += safe;
            }
        }
        return false;
    }

    void flush(const TokenCallback& cb, bool stream_mode, std::string& non_stream_acc, bool& client_ok) {
        if (!matched && !pending.empty()) {
            if (stream_mode) {
                if (client_ok && !cb(pending)) client_ok = false;
            } else {
                non_stream_acc += pending;
            }
            pending.clear();
        }
    }
};

struct V3SpecStats {
    int rounds = 0;
    int drafted = 0;
    int accepted = 0;
    int emitted = 0;
    int tree_rounds = 0;
    int tree_nodes_sum = 0;
    int non_spine_wins = 0;
    int chain_rounds = 0;
    int stoch_chain_rounds = 0;
    int neural_drafted = 0;
    int neural_accepted = 0;
    int sam_queries = 0;
    int sam_hits = 0;
    int sam_prefix_rounds = 0;
    int sam_tail_rounds = 0;
    int sam_drafted = 0;
    int sam_accepted = 0;
    double sam_query_us_total = 0.0;

    double mean_tokens_per_round() const {
        return (rounds > 0) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
    }
    double mean_sam_query_us() const {
        return (sam_queries > 0) ? (sam_query_us_total / static_cast<double>(sam_queries)) : 0.0;
    }
};

struct SoloSpecStats {
    int rounds = 0;
    int drafted = 0;
    int accepted = 0;
    int emitted = 0;
    int neural_rounds = 0;
    int sam_queries = 0;
    int sam_hits = 0;
    int sam_rounds = 0;
    int sam_drafted = 0;
    int sam_accepted = 0;
    int t1_tail_rounds = 0;
    double sam_query_us_total = 0.0;

    double mean_tokens_per_round() const {
        return (rounds > 0) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
    }
    double mean_sam_query_us() const {
        return (sam_queries > 0) ? (sam_query_us_total / static_cast<double>(sam_queries)) : 0.0;
    }
};

struct DmtpSpecStats {
    int rounds = 0;
    int dmtp_rounds = 0;
    int sam_rounds = 0;
    int sam_short_rounds = 0;
    int t1_tail_rounds = 0;
    int drafted = 0;
    int accepted = 0;
    int emitted = 0;
    int dmtp_drafted = 0;
    int dmtp_accepted = 0;
    int dmtp_verify_T_sum = 0;
    int dmtp_tree_rounds = 0;
    int dmtp_tree_nodes_sum = 0;
    int dmtp_tree_branch_wins = 0;
    int sam_queries = 0;
    int sam_hits = 0;
    int sam_drafted = 0;
    int sam_accepted = 0;
    int sam_tail_ext_hits = 0;
    int sam_tail_ext_drafted = 0;
    int sam_tail_ext_accepted = 0;
    double sam_query_us_total = 0.0;

    double mean_tokens_per_round() const {
        return (rounds > 0) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
    }
    double avg_accept() const {
        return (rounds > 0) ? (static_cast<double>(accepted) / static_cast<double>(rounds)) : 0.0;
    }
    double avg_verify_T() const {
        return (dmtp_rounds > 0) ? (static_cast<double>(dmtp_verify_T_sum) / static_cast<double>(dmtp_rounds)) : 0.0;
    }
    double mean_sam_query_us() const {
        return (sam_queries > 0) ? (sam_query_us_total / static_cast<double>(sam_queries)) : 0.0;
    }
};

// Wave C + Wave S2 env switches (all gated for clean CTL-CAND-CTL A/B!)
// Wave S2: Auto-default tau=0.45 for B=16 drafters (909.5 med / 1,064.6 math / +11.8% acc/r),
// while preserving 0.22 for B=8 drafters and honoring any explicit OPTC_DMTP_SPEC_CONF_TAU override!
static inline float dmtp_spec_conf_tau(int dmtp_block_size = dmtp::kDmtpBlock) noexcept {
    static const char* const e = std::getenv("OPTC_DMTP_SPEC_CONF_TAU");
    if (e && *e) return std::max(0.0f, static_cast<float>(std::atof(e)));
    return (dmtp_block_size > dmtp::kDmtpBlock) ? 0.45f : 0.22f;
}

// Wave S2: Adaptive B=8 / B=16 Dual-Graph Dispatch on B=16 drafters (zero extra VRAM!).
// Live verified on drafter_v3_dmtp_b16_onpolicy.optc: 96.4% slot-0..6 agreement, 99.1% emit/r parity,
// and -198.9 us/r draft graph savings -> default ON (1) for B=16 drafters; set OPTC_DMTP_ADAPTIVE_B=0 to disable.
static inline bool dmtp_adaptive_b_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_ADAPTIVE_B");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline float dmtp_adaptive_b_hi() noexcept {
    static const float val = [] {
        const char* e = std::getenv("OPTC_DMTP_ADAPTIVE_B_HI");
        if (!e || !*e) return 3.8f;
        return std::max(1.0f, static_cast<float>(std::atof(e)));
    }();
    return val;
}

static inline float dmtp_adaptive_b_lo() noexcept {
    static const float val = [] {
        const char* e = std::getenv("OPTC_DMTP_ADAPTIVE_B_LO");
        if (!e || !*e) return 3.3f;
        return std::max(1.0f, static_cast<float>(std::atof(e)));
    }();
    return val;
}

static inline float dmtp_adaptive_b_alpha() noexcept {
    static const float val = [] {
        const char* e = std::getenv("OPTC_DMTP_ADAPTIVE_B_ALPHA");
        if (!e || !*e) return 0.25f;
        return std::max(0.05f, std::min(1.0f, static_cast<float>(std::atof(e))));
    }();
    return val;
}

static inline int dmtp_spec_conf_kmin() noexcept {
    static const int val = [] {
        const char* e = std::getenv("OPTC_DMTP_SPEC_CONF_KMIN");
        if (!e || !*e) return 2;
        return std::max(1, std::min(dmtp::kDmtpMaxTotalDrafts, std::atoi(e)));
    }();
    return val;
}

static inline float dmtp_spec_conf_gamma() noexcept {
    static const float val = [] {
        const char* e = std::getenv("OPTC_DMTP_SPEC_CONF_GAMMA");
        if (!e || !*e) return 1.5f;
        return std::max(1.0f, std::min(4.0f, static_cast<float>(std::atof(e))));
    }();
    return val;
}

static inline bool v3_fresh_kv_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_V3_FRESH_KV");
        if (!e || !*e) return false;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline bool qwen4_prethink_prefix_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_QWEN4_PRETHINK_PREFIX");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline bool qwen4_async_boot_cleanup_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_QWEN4_ASYNC_BOOT_CLEANUP");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline bool dmtp_sam_tail_ext_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_SAM_TAIL_EXT");
        if (!e || !*e) return false;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline float dmtp_sam_tail_tau() noexcept {
    static const float val = [] {
        const char* e = std::getenv("OPTC_DMTP_SAM_TAIL_TAU");
        if (!e || !*e) return 0.20f;
        return std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(e))));
    }();
    return val;
}

static inline bool verify_single_sync_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_VERIFY_SINGLE_SYNC");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline std::array<float, dmtp::kDmtpMaxBlock> parse_dmtp_slot_ramp(
    const char* ramp_env, const char* scalar_env, float default_val, float lo, float hi
) noexcept {
    std::array<float, dmtp::kDmtpMaxBlock> out;
    out.fill(default_val);
    if (const char* r = std::getenv(ramp_env); r && *r) {
        int idx = 0;
        float last_v = default_val;
        const char* p = r;
        while (*p && idx < dmtp::kDmtpMaxBlock) {
            char* endp = nullptr;
            float v = std::strtof(p, &endp);
            if (endp == p) {
                ++p;
                continue;
            }
            v = std::max(lo, std::min(hi, v));
            out[static_cast<size_t>(idx++)] = v;
            last_v = v;
            p = endp;
            while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        }
        for (int i = idx; i < dmtp::kDmtpMaxBlock; ++i) out[static_cast<size_t>(i)] = last_v;
        return out;
    }
    if (const char* s = std::getenv(scalar_env); s && *s) {
        const float v = std::max(lo, std::min(hi, static_cast<float>(std::atof(s))));
        out.fill(v);
    }
    return out;
}

static inline const std::array<float, dmtp::kDmtpMaxBlock>& dmtp_draft_temp_ramp() noexcept {
    static const std::array<float, dmtp::kDmtpMaxBlock> vals = [] {
        const char* r = std::getenv("OPTC_DMTP_DRAFT_TEMP_RAMP");
        const char* s = std::getenv("OPTC_DMTP_DRAFT_TEMP_SCALE");
        if ((r && *r) || (s && *s)) {
            return parse_dmtp_slot_ramp(
                "OPTC_DMTP_DRAFT_TEMP_RAMP", "OPTC_DMTP_DRAFT_TEMP_SCALE", 0.6f, 0.05f, 4.0f);
        }
        return std::array<float, dmtp::kDmtpMaxBlock>{
            0.80f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f,
            1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f
        };
    }();
    return vals;
}

static inline const std::array<float, dmtp::kDmtpMaxBlock>& dmtp_draft_cut_ramp() noexcept {
    static const std::array<float, dmtp::kDmtpMaxBlock> vals = parse_dmtp_slot_ramp(
        "OPTC_DMTP_DRAFT_CUT_RAMP", "OPTC_DMTP_DRAFT_CUT", 0.9f, 0.05f, 1.0f);
    return vals;
}

static inline bool dmtp_overlap_commit_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_OVERLAP_COMMIT");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

static inline bool dmtp_async_commit_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_ASYNC_COMMIT");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave Y1a (SG-2): Eagerly launch next round's DMTP draft graph right after async commit + OOV observe,
// strictly BEFORE UTF-8 decode / HTTP SSE socket flush + anchor PLE prefetch, so `st_commit || draft_graph`
// truly overlap on GPU with zero CPU-induced GPU-idle gap! (default ON = 1, TVD=0 lossless)
static inline bool dmtp_eager_draft_launch_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_EAGER_DRAFT_LAUNCH");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave G4 env switches: Zero-Training DMTP Multi-Branch Tree-12/16 (default OFF until CTL-CAND-CTL verifies win!)
static inline bool dmtp_tree_mode_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_TREE_MODE");
        if (e && *e && std::atoi(e) != 0) return true;
        const char* s = std::getenv("OPTC_DMTP_TREE_SAME_T");
        return (s && *s && std::atoi(s) != 0);
    }();
    return enabled;
}

static inline int dmtp_tree_size() noexcept {
    static const int val = [] {
        const char* e = std::getenv("OPTC_DMTP_TREE_SIZE");
        if (!e || !*e) return 16;
        return std::max(8, std::min(16, std::atoi(e)));
    }();
    return val;
}

static inline float dmtp_tree_min_uncert() noexcept {
    static const float val = [] {
        const char* e = std::getenv("OPTC_DMTP_TREE_MIN_UNCERT");
        if (!e || !*e) return 0.15f;
        return std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(e))));
    }();
    return val;
}

// Wave Q3 env switch: greedy t=0.0 causal confidence truncation (100% exact greedy equivalent!).
// -1 = auto (ON when max_k > 7 i.e. B=16, OFF when max_k <= 7 i.e. B=8), 0 = OFF, 1 = ON.
static inline int dmtp_spec_conf_greedy_mode() noexcept {
    static const int mode = [] {
        const char* e = std::getenv("OPTC_DMTP_SPEC_CONF_GREEDY");
        if (!e || !*e) return -1;
        return (std::atoi(e) != 0) ? 1 : 0;
    }();
    return mode;
}

static inline bool dmtp_spec_conf_greedy_active_for(int total_drafts) noexcept {
    const int mode = dmtp_spec_conf_greedy_mode();
    return (mode < 0) ? (total_drafts > 7) : (mode != 0);
}

// Wave Q3 env switch: zero-copy mapped pinned I/O for DMTP step_in / drafts_out / dists_out (default ON = 1)
static inline bool dmtp_mapped_io_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_DMTP_MAPPED_IO");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave Z1c (`SG-Y4-3`) env switch: async pinned prefix checkpoint + background L2 LRU archive + zero-copy DMTP snapshot share (default ON = 1; 0 restores Wave Y4 baseline)
static inline bool short_ttft_z1_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("OPTC_SHORT_TTFT_Z1");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave Z5 (VSM #2/#8): Optional default min_p filter for stochastic decode (`OPTC_QWEN4_MIN_P` or `OPTC_MIN_P`)
static inline float optc_qwen4_min_p_default() noexcept {
    const char* v = std::getenv("OPTC_QWEN4_MIN_P");
    if (!v || !*v) v = std::getenv("OPTC_MIN_P");
    if (!v || !*v) return 0.0f;
    const float f = std::strtof(v, nullptr);
    return (f > 0.0f && f < 1.0f) ? f : 0.0f;
}

// Wave Z5 (VSM #3): In-Graph `dmtp_spec_while_graph` (opt-in default 0 per Step 5b: adaptive T=4..16 + Commit||Draft + L0 PLE wins 4.29 vs 5.14-5.47 ms/r!)
static inline BayesianSpecConfig make_qwen4_bayesian_cfg(
    int dmtp_sam_min_match = 8,
    bool sam_min_match_explicit = false
) {
    BayesianSpecConfig cfg = BayesianSpecConfig::from_env();
    cfg.drafter_widths               = {4, 7, 15};
    cfg.default_static_drafter_width = 7;
    cfg.base_verify_ms               = 2.62;  // Wave Y4 measured T=1 base verify
    cfg.verify_per_tok_ms            = 0.142; // OA-3: measured Qwen4 MoE verify slope (142 us/tok)
    cfg.drafter_fixed_ms             = 0.69;  // Wave Y4 measured DMTP fixed draft overhead
    cfg.drafter_per_tok_ms           = 0.03;
    cfg.sam_strong_match_len         = 10;
    cfg.sam_burst_min_match_len      = sam_min_match_explicit
        ? std::max(1, dmtp_sam_min_match)
        : std::max(dmtp_sam_min_match, 8);
    cfg.sam_short_min_match_len      = sam_min_match_explicit
        ? std::max(1, std::min(dmtp_sam_min_match, 4))
        : cfg.sam_strong_match_len;
    return cfg;
}

// Strictly causal pre-draw distributional summary from DMTP top-K probabilities (ZERO token ID inspection -> TVD=0!).
static inline int extract_dmtp_pre_draw_features(
    const dmtp::DmtpDraftDist* dists,
    int k,
    PreDrawSlotFeature* out,
    int max_out
) noexcept {
    if (!dists || !out || k <= 0 || max_out <= 0) return 0;
    const int n_slots = std::min(k, max_out);
    for (int j = 0; j < n_slots; ++j) {
        const auto& d = dists[j];
        PreDrawSlotFeature f{};
        if (d.n > 0) {
            const int lim = std::min<int>(d.n, dmtp::kDmtpSelectorTopK);
            float top1 = 0.0f;
            float top2 = 0.0f;
            float sum_sq = 0.0f;
            for (int i = 0; i < lim; ++i) {
                const float p = std::max(0.0f, d.probs[i]);
                if (p >= top1) { top2 = top1; top1 = p; }
                else if (p > top2) { top2 = p; }
                sum_sq += p * p;
            }
            f.top1_prob = top1;
            f.sum_p_sq  = std::max(1e-4f, sum_sq);
            f.p_draft   = top1;
            f.margin_12 = std::max(0.0f, top1 - top2);
            f.valid     = (top1 > 0.0f);
        }
        out[j] = f;
    }
    return n_slots;
}

static inline bool qwen4_dmtp_spec_while_enabled() noexcept {
    const char* e = std::getenv("OPTC_QWEN4_DMTP_SPEC_WHILE");
    if (!e || !*e) return false;
    return std::atoi(e) != 0;
}

static inline int qwen4_dmtp_spec_while_rounds() noexcept {
    const char* e = std::getenv("OPTC_QWEN4_DMTP_SPEC_WHILE_ROUNDS");
    if (!e || !*e) return 16;
    return std::max(1, std::min(32, std::atoi(e)));
}

static inline int qwen4_dmtp_spec_while_T_override() noexcept {
    const char* e = std::getenv("OPTC_QWEN4_DMTP_SPEC_WHILE_T");
    if (!e || !*e) return 0;
    const int v = std::atoi(e);
    return (v == 8 || v == 16) ? v : 0;
}

// Exact lossless causal confidence spec width (delegates to shared single-source backend helpers in `dmtp_tree.hpp`;
// when `OPTC_DMTP_EXACT_DEDC=1` and `spec_ctrl` is supplied, uses Track B B2.3 online latency + calibrated margin dE/dC!)
static inline int choose_dmtp_spec_width_local(
    const int32_t* drafts,
    const dmtp::DmtpDraftDist* dists,
    int eff_rem,
    bool is_sampled,
    float tau,
    int kmin,
    float gamma = 2.0f,
    int total_drafts = dmtp::kDmtpTotalDrafts,
    const BayesianSpecController* spec_ctrl = nullptr
) noexcept {
    if (optc::q4::dmtp_exact_dedc_enabled() && spec_ctrl != nullptr && spec_ctrl->config().bayesian_enabled) {
        const double c0_us = std::max(500.0, (spec_ctrl->est_base_verify_ms() + spec_ctrl->est_drafter_fixed_ms()) * 1000.0);
        const double sl_us = std::max(25.0,  (spec_ctrl->est_verify_per_tok_ms() + spec_ctrl->est_drafter_per_tok_ms()) * 1000.0);
        double cal_probs[dmtp::kDmtpMaxTotalDrafts];
        PreDrawSlotFeature feats[dmtp::kDmtpMaxTotalDrafts];
        const int n_slots = std::min(std::max(1, total_drafts), dmtp::kDmtpMaxTotalDrafts);
        const int n_f = (dists != nullptr) ? extract_dmtp_pre_draw_features(dists, n_slots, feats, n_slots) : 0;
        for (int j = 0; j < n_slots; ++j) {
            const PreDrawSlotFeature* fp = (j < n_f && feats[j].valid) ? &feats[j] : nullptr;
            cal_probs[j] = spec_ctrl->calibrated_drafter_slot_prob(j, is_sampled, fp);
        }
        return optc::q4::choose_dmtp_spec_width_dedc_calibrated(
            drafts, dists, eff_rem, is_sampled, kmin, total_drafts,
            c0_us, sl_us, cal_probs, n_slots, optc::q4::dmtp_dedc_margin());
    }
    return optc::q4::choose_dmtp_spec_width(
        drafts, dists, eff_rem, is_sampled, tau, kmin, gamma, total_drafts,
        dmtp_spec_conf_greedy_mode());
}


struct DmtpPrefixEntry {
    std::vector<int32_t> token_ids;
    dmtp::DmtpStateSnapshot snap;
    std::vector<__nv_bfloat16> pending_x_4H;
    int dmtp_kv_len = 0;
    int mtp_kv_len = 0;
    int dmtp_pos_base = 0;
};

struct InplaceDmtpPrefixEntry {
    bool valid = false;
    uint64_t kv_generation = 0;
    std::shared_ptr<DmtpPrefixEntry> entry;
};


struct DmtpStepIo {
    int H = 0;
    int max_chunk_T = 0;
    int block_size = dmtp::kDmtpBlock;
    int total_drafts = dmtp::kDmtpTotalDrafts;
    bool overlap_commit_captured = false;
    bool ingraph_mtp_captured = false;
    bool tree_extras_captured = false;
    bool mapped_io_captured = false;
    bool adaptive_b8_captured = false;
    bool tail_overlap_captured = false;
    bool use_mapped_io = false;
    __nv_bfloat16* d_pending_x_all = nullptr; // [B, 4*H] row 0 = anchor (d_pending_x_4H), rows 1..B-1 = pending MTP!
    __nv_bfloat16* d_pending_x_4H = nullptr;  // alias to row 0 of d_pending_x_all!
    __nv_bfloat16* d_prev_taps = nullptr;     // [5, B, H] fixed-address buffer for in-graph tap materialization
    __nv_bfloat16* d_prev_ctx_n = nullptr;    // [B, H] Wave Y3 fixed-address precomputed DMTP ctx_n buffer (64 KB @ B=16)
    __nv_bfloat16* d_prev_mtp_h = nullptr;    // [B, 4*H] Wave Y3 fixed-address precomputed MTP fc_hidden buffer (256 KB @ B=16)
    DmtpStepInPacked* d_step_in = nullptr;
    DmtpStepInPacked* h_step_in = nullptr;        // pinned (mapped when use_mapped_io)
    DmtpStepInPacked* d_step_in_mapped = nullptr; // device alias of h_step_in
    int32_t* d_drafts_out = nullptr;              // [K]
    int32_t* h_drafts_out = nullptr;              // pinned (mapped when use_mapped_io) [K]
    int32_t* d_drafts_out_mapped = nullptr;       // device alias of h_drafts_out
    dmtp::DmtpDraftDist* d_dists_out = nullptr;        // [K]
    dmtp::DmtpDraftDist* h_dists_out = nullptr;        // pinned (mapped when use_mapped_io) [K]
    dmtp::DmtpDraftDist* d_dists_out_mapped = nullptr; // device alias of h_dists_out
    dmtp::DmtpTreeExtras* d_tree_extras = nullptr;
    dmtp::DmtpTreeExtras* h_tree_extras = nullptr;        // pinned (mapped when use_mapped_io)
    dmtp::DmtpTreeExtras* d_tree_extras_mapped = nullptr; // device alias of h_tree_extras
    int32_t* d_next_tokens = nullptr;        // [max_chunk_T + B]
    int32_t* d_positions = nullptr;          // [max_chunk_T + B]
    int32_t* h_next_tokens = nullptr;        // pinned [max_chunk_T + B]
    int32_t* h_positions = nullptr;          // pinned [max_chunk_T + B]
    cudaGraphExec_t draft_graph = nullptr;
    cudaGraphExec_t draft_graph_b8 = nullptr; // Wave S2: zero-extra-VRAM M=8 draft graph for B=16 drafters!

    void init(int hidden_size, int chunk_cap, int dmtp_B = dmtp::kDmtpBlock) {
        static_assert(sizeof(DmtpStepInPacked) % 4 == 0, "DmtpStepInPacked must be 4-byte aligned");
        static_assert(sizeof(dmtp::DmtpDraftDist) % 4 == 0, "DmtpDraftDist must be 4-byte aligned");
        static_assert(sizeof(dmtp::DmtpTreeExtras) % 4 == 0, "DmtpTreeExtras must be 4-byte aligned");
        release();
        H = hidden_size;
        max_chunk_T = std::max(64, chunk_cap);
        block_size = std::max(4, std::min(dmtp_B, dmtp::kDmtpMaxBlock));
        total_drafts = block_size - 1;
        int dev = 0, can_map = 0;
        if (dmtp_mapped_io_enabled() &&
            cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) == cudaSuccess &&
            can_map != 0) {
            use_mapped_io = true;
        }
        const unsigned alloc_flags = use_mapped_io ? cudaHostAllocMapped : cudaHostAllocDefault;
        const size_t tok_buf_cap = static_cast<size_t>(max_chunk_T) + static_cast<size_t>(block_size);
        const size_t x_all_bytes = static_cast<size_t>(block_size) * 4 * H * sizeof(__nv_bfloat16);
        OPTC_CK(cudaMalloc(&d_pending_x_all, x_all_bytes));
        OPTC_CK(cudaMemset(d_pending_x_all, 0, x_all_bytes));
        d_pending_x_4H = d_pending_x_all;
        OPTC_CK(cudaMalloc(&d_prev_taps, static_cast<size_t>(dmtp::kDmtpTaps) * block_size * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_prev_taps, 0, static_cast<size_t>(dmtp::kDmtpTaps) * block_size * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMalloc(&d_prev_ctx_n, static_cast<size_t>(block_size) * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_prev_ctx_n, 0, static_cast<size_t>(block_size) * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMalloc(&d_prev_mtp_h, x_all_bytes));
        OPTC_CK(cudaMemset(d_prev_mtp_h, 0, x_all_bytes));
        OPTC_CK(cudaMalloc(&d_step_in, sizeof(DmtpStepInPacked)));
        OPTC_CK(cudaHostAlloc(&h_step_in, sizeof(DmtpStepInPacked), alloc_flags));
        std::memset(h_step_in, 0, sizeof(DmtpStepInPacked));
        OPTC_CK(cudaMemcpy(d_step_in, h_step_in, sizeof(DmtpStepInPacked), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMalloc(&d_drafts_out, static_cast<size_t>(total_drafts) * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(&h_drafts_out, static_cast<size_t>(total_drafts) * sizeof(int32_t), alloc_flags));
        OPTC_CK(cudaMalloc(&d_dists_out, static_cast<size_t>(total_drafts) * sizeof(dmtp::DmtpDraftDist)));
        OPTC_CK(cudaHostAlloc(&h_dists_out, static_cast<size_t>(total_drafts) * sizeof(dmtp::DmtpDraftDist), alloc_flags));
        OPTC_CK(cudaMalloc(&d_tree_extras, sizeof(dmtp::DmtpTreeExtras)));
        OPTC_CK(cudaMemset(d_tree_extras, 0, sizeof(dmtp::DmtpTreeExtras)));
        OPTC_CK(cudaHostAlloc(&h_tree_extras, sizeof(dmtp::DmtpTreeExtras), alloc_flags));
        std::memset(h_tree_extras, 0, sizeof(dmtp::DmtpTreeExtras));
        if (use_mapped_io) {
            OPTC_CK(cudaHostGetDevicePointer(&d_step_in_mapped, h_step_in, 0));
            OPTC_CK(cudaHostGetDevicePointer(&d_drafts_out_mapped, h_drafts_out, 0));
            OPTC_CK(cudaHostGetDevicePointer(&d_dists_out_mapped, h_dists_out, 0));
            OPTC_CK(cudaHostGetDevicePointer(&d_tree_extras_mapped, h_tree_extras, 0));
        }
        OPTC_CK(cudaMalloc(&d_next_tokens, tok_buf_cap * sizeof(int32_t)));
        OPTC_CK(cudaMalloc(&d_positions, tok_buf_cap * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(&h_next_tokens, tok_buf_cap * sizeof(int32_t), cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_positions, tok_buf_cap * sizeof(int32_t), cudaHostAllocDefault));
    }

    void capture_draft_graph(OptcDmtpDrafter& drafter, cudaStream_t stream, bool overlap_commit, bool ingraph_mtp = false, bool capture_tree_extras = false, bool tail_overlap = false) {
        if (draft_graph) {
            cudaGraphExecDestroy(draft_graph);
            draft_graph = nullptr;
        }
        if (draft_graph_b8) {
            cudaGraphExecDestroy(draft_graph_b8);
            draft_graph_b8 = nullptr;
        }
        overlap_commit_captured = overlap_commit;
        ingraph_mtp_captured    = overlap_commit && ingraph_mtp;
        tree_extras_captured    = capture_tree_extras;
        mapped_io_captured      = use_mapped_io && (d_step_in_mapped != nullptr);
        tail_overlap_captured   = overlap_commit && tail_overlap;
        adaptive_b8_captured    = false;

        auto capture_one = [&](int block_override, int pub_drafts, cudaGraphExec_t& out_exec) {
            OPTC_CK(cudaStreamSynchronize(stream));
            cudaGraph_t graph = nullptr;
            OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            if (mapped_io_captured) {
                // Wave Q3: Node 0 reads pinned mapped h_step_in -> VRAM d_step_in on Compute Engine (ZERO H2D DMA switch!)
                dmtp::launch_dmtp_copy_u32(
                    reinterpret_cast<const uint32_t*>(d_step_in_mapped),
                    reinterpret_cast<uint32_t*>(d_step_in),
                    static_cast<int32_t>(sizeof(DmtpStepInPacked) >> 2),
                    stream);
            }
            if (overlap_commit) {
                drafter.draft_step(
                    tail_overlap_captured ? d_prev_mtp_h : d_pending_x_4H,
                    &d_step_in->mtp_toks[0],
                    &d_step_in->mtp_pos[0],
                    &d_step_in->pos0,
                    &d_step_in->valid_taps,
                    &d_step_in->seq,
                    &d_step_in->cfg,
                    d_drafts_out,
                    d_dists_out,
                    stream,
                    tail_overlap_captured ? d_prev_ctx_n : d_prev_taps,
                    drafter.dmtp_block_size,
                    &d_step_in->valid_taps,
                    ingraph_mtp_captured ? (tail_overlap_captured ? d_prev_mtp_h : d_pending_x_all) : nullptr,
                    ingraph_mtp_captured ? d_step_in->mtp_toks : nullptr,
                    ingraph_mtp_captured ? d_step_in->mtp_pos : nullptr,
                    ingraph_mtp_captured ? &d_step_in->valid_mtp : nullptr,
                    tree_extras_captured ? d_tree_extras : nullptr,
                    block_override,
                    /*capture_chain2_bridge=*/false,
                    /*precomputed_tail_spec=*/tail_overlap_captured);
            } else {
                drafter.draft_step(
                    d_pending_x_4H,
                    &d_step_in->mtp_toks[0],
                    &d_step_in->mtp_pos[0],
                    &d_step_in->pos0,
                    /*d_add_count_dev=*/nullptr,
                    &d_step_in->seq,
                    &d_step_in->cfg,
                    d_drafts_out,
                    d_dists_out,
                    stream,
                    nullptr, 0, nullptr,
                    nullptr, nullptr, nullptr, nullptr,
                    tree_extras_captured ? d_tree_extras : nullptr,
                    block_override);
            }
            if (mapped_io_captured) {
                // Wave Q3: Epilogue publishes drafts + dists (+ optional tree_extras) straight to mapped host RAM (ZERO D2H DMA!)
                dmtp::launch_dmtp_publish_step_out(
                    d_drafts_out, d_drafts_out_mapped, pub_drafts,
                    d_dists_out,  d_dists_out_mapped,  pub_drafts,
                    tree_extras_captured ? d_tree_extras : nullptr,
                    tree_extras_captured ? d_tree_extras_mapped : nullptr,
                    stream);
            }
            OPTC_CK(cudaStreamEndCapture(stream, &graph));
            OPTC_CK(cudaGraphInstantiate(&out_exec, graph, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph));
            OPTC_CK(cudaStreamSynchronize(stream));
        };

        capture_one(/*block_override=*/0, total_drafts, draft_graph);
        if (drafter.dmtp_block_size > dmtp::kDmtpBlock) {
            capture_one(/*block_override=*/dmtp::kDmtpBlock, dmtp::kDmtpTotalDrafts, draft_graph_b8);
            adaptive_b8_captured = (draft_graph_b8 != nullptr);
        }
    }

    void release() {
        if (draft_graph)     { cudaGraphExecDestroy(draft_graph); draft_graph = nullptr; }
        if (draft_graph_b8)  { cudaGraphExecDestroy(draft_graph_b8); draft_graph_b8 = nullptr; }
        adaptive_b8_captured = false;
        tail_overlap_captured = false;
        if (d_pending_x_all) { cudaFree(d_pending_x_all); d_pending_x_all = nullptr; d_pending_x_4H = nullptr; }
        if (d_prev_taps)     { cudaFree(d_prev_taps); d_prev_taps = nullptr; }
        if (d_prev_ctx_n)    { cudaFree(d_prev_ctx_n); d_prev_ctx_n = nullptr; }
        if (d_prev_mtp_h)    { cudaFree(d_prev_mtp_h); d_prev_mtp_h = nullptr; }
        if (d_step_in)       { cudaFree(d_step_in); d_step_in = nullptr; }
        if (h_step_in)       { cudaFreeHost(h_step_in); h_step_in = nullptr; }
        d_step_in_mapped = nullptr;
        if (d_drafts_out)    { cudaFree(d_drafts_out); d_drafts_out = nullptr; }
        if (h_drafts_out)    { cudaFreeHost(h_drafts_out); h_drafts_out = nullptr; }
        d_drafts_out_mapped = nullptr;
        if (d_dists_out)     { cudaFree(d_dists_out); d_dists_out = nullptr; }
        if (h_dists_out)     { cudaFreeHost(h_dists_out); h_dists_out = nullptr; }
        d_dists_out_mapped = nullptr;
        if (d_tree_extras)   { cudaFree(d_tree_extras); d_tree_extras = nullptr; }
        if (h_tree_extras)   { cudaFreeHost(h_tree_extras); h_tree_extras = nullptr; }
        d_tree_extras_mapped = nullptr;
        if (d_next_tokens)   { cudaFree(d_next_tokens); d_next_tokens = nullptr; }
        if (d_positions)     { cudaFree(d_positions); d_positions = nullptr; }
        if (h_next_tokens)   { cudaFreeHost(h_next_tokens); h_next_tokens = nullptr; }
        if (h_positions)     { cudaFreeHost(h_positions); h_positions = nullptr; }
        use_mapped_io = false;
        mapped_io_captured = false;
    }

    ~DmtpStepIo() { release(); }
};

static inline int pick_sam_verify_bucket(int T_raw, int max_bucket) noexcept {
    static constexpr int kBuckets[] = {4, 8, 16, 20, 32, 48, 64};
    for (int b : kBuckets) {
        if (b >= T_raw && b <= max_bucket) return b;
    }
    return T_raw;
}

static const char* solospec_attn_mode_name(int mode) {
    if (mode == 1) return "all_ver";
    if (mode == 2) return "causal_pos";
    return "row0_only";
}

// 16-node reset/bootstrap TreeVerifyPlan rooted at `root_tok` (nodes 1..15 are MASK children of root 0)
static TreeVerifyPlan build_solospec_reset_tree16(int32_t root_tok, int32_t mask_id) {
    std::vector<int32_t> t(16, mask_id);
    std::vector<int32_t> p(16, 0);
    t[0] = root_tok;
    p[0] = -1;
    return TreeVerifyPlan::from_topology(t, p);
}


struct MappedTopKDistBuf {
    TargetTopKDist* h_mapped = nullptr;
    TargetTopKDist* d_mapped = nullptr;
    TargetTopKDist* d_fallback = nullptr;
    std::vector<TargetTopKDist> h_fallback;

    void init() {
        release();
        const size_t bytes = static_cast<size_t>(kMaxSampledSpecRows) * sizeof(TargetTopKDist);
        if (cudaHostAlloc(&h_mapped, bytes, cudaHostAllocMapped) == cudaSuccess) {
            if (cudaHostGetDevicePointer(&d_mapped, h_mapped, 0) == cudaSuccess) {
                std::memset(h_mapped, 0, bytes);
                return;
            }
            cudaFreeHost(h_mapped);
            h_mapped = nullptr;
            d_mapped = nullptr;
        }
        OPTC_CK(cudaMalloc(&d_fallback, bytes));
        h_fallback.resize(kMaxSampledSpecRows);
    }

    void release() {
        if (h_mapped) { cudaFreeHost(h_mapped); h_mapped = nullptr; d_mapped = nullptr; }
        if (d_fallback) { cudaFree(d_fallback); d_fallback = nullptr; }
        h_fallback.clear();
    }

    ~MappedTopKDistBuf() { release(); }

    const TargetTopKDist* extract(OptcEngine& eng, int T, float temperature, float top_p, float min_p = -1.0f) {
        if (T <= 0 || T > kMaxSampledSpecRows) {
            throw std::invalid_argument("MappedTopKDistBuf::extract: T out of range [1, 64]");
        }
        const int V = eng.rt.shape.vocab_size;
        const int K_top = std::max(1, std::min(eng.sample_top_k, kernels::kMaxGumbelTopK));
        const float eff_mp = (min_p >= 0.0f) ? min_p : eng.sample_min_p;
        TargetTopKDist* dst_dev = (d_mapped != nullptr) ? d_mapped : d_fallback;
        q4::launch_extract_target_topk_probs_stage2(
            eng.rt.scratch.argmax_blk_val,
            eng.rt.scratch.argmax_blk_idx,
            dst_dev, T, V, K_top, temperature, top_p, eff_mp, eng.st_main);
        if (d_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(eng.st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            return h_mapped;
        }
        OPTC_CK(cudaMemcpyAsync(h_fallback.data(), d_fallback,
                                static_cast<size_t>(T) * sizeof(TargetTopKDist),
                                cudaMemcpyDeviceToHost, eng.st_main));
        OPTC_CK(cudaStreamSynchronize(eng.st_main));
        return h_fallback.data();
    }
};


static inline int32_t sample_categorical_topk(const TargetTopKDist& dist, SampledSpecRng& rng) noexcept {
    if (dist.count <= 1) return dist.tok_ids[0];
    double sum = 0.0;
    for (int k = 0; k < dist.count; ++k) sum += static_cast<double>(dist.probs[k]);
    if (sum <= 0.0) return dist.tok_ids[0];
    const double u = rng.next_uniform() * sum;
    double acc = 0.0;
    for (int k = 0; k < dist.count; ++k) {
        acc += static_cast<double>(dist.probs[k]);
        if (u < acc) return dist.tok_ids[k];
    }
    return dist.tok_ids[dist.count - 1];
}

struct FlatSampledVerifyResult {
    int n_accept = 0;
    int32_t bonus_token = 0;
};

// Exact lossless Leviathan rejection sampling for flat deterministic SessionSam chains (q(x_i) = 1).
// `dists[0..K]` are the exact filtered target distributions for [anchor, draft_0, ..., draft_{K-1}].
static inline FlatSampledVerifyResult verify_flat_chain_sampled(
    const TargetTopKDist* dists,
    const int32_t* drafts,
    int K,
    SampledSpecRng& rng
) noexcept {
    FlatSampledVerifyResult res;
    int n_acc = 0;
    for (int i = 0; i < K; ++i) {
        const TargetTopKDist& dist = dists[i];
        const int32_t x = drafts[i];
        int match_idx = -1;
        double p_x = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            if (dist.tok_ids[k] == x) {
                match_idx = k;
                p_x = static_cast<double>(dist.probs[k]);
                break;
            }
        }
        const double u = rng.next_uniform();
        if (p_x > 0.0 && (u < p_x || (1.0 - p_x) < 1e-7)) {
            ++n_acc;
            continue;
        }
        // Reject at i: sample replacement from exact normalized residual P'_i(v) = P_i(v) / (1 - P_i(x)) for v != x
        double rem_sum = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            if (k != match_idx) rem_sum += static_cast<double>(dist.probs[k]);
        }
        if (rem_sum <= 1e-12) {
            ++n_acc;
            continue;
        }
        const double u_rep = rng.next_uniform() * rem_sum;
        double acc = 0.0;
        int32_t chosen = -1;
        int32_t last_valid = -1;
        for (int k = 0; k < dist.count; ++k) {
            if (k == match_idx) continue;
            last_valid = dist.tok_ids[k];
            acc += static_cast<double>(dist.probs[k]);
            if (u_rep < acc) {
                chosen = dist.tok_ids[k];
                break;
            }
        }
        if (chosen < 0) chosen = (last_valid >= 0) ? last_valid : dist.tok_ids[0];
        res.n_accept = n_acc;
        res.bonus_token = chosen;
        return res;
    }
    res.n_accept = K;
    res.bonus_token = sample_categorical_topk(dists[K], rng);
    return res;
}

// Exact lossless Leviathan speculative rejection sampling for stochastic DMTP proposals (`q_dists[0..K-1]`).
// Accepts draft x_i with probability min(1, P_i(x_i) / Q_i(x_i)); on first rejection resamples from exact
// normalized residual norm(max(0, P_i - Q_i)) over target Top-K/Top-P support (TVD = 0!).
static inline FlatSampledVerifyResult verify_dmtp_chain_sampled(
    const TargetTopKDist* dists,
    const int32_t* drafts,
    const dmtp::DmtpDraftDist* q_dists,
    int K,
    SampledSpecRng& rng
) noexcept {
    FlatSampledVerifyResult res;
    int n_acc = 0;
    for (int i = 0; i < K; ++i) {
        const TargetTopKDist& dist = dists[i];
        const int32_t x = drafts[i];
        double p_x = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            if (dist.tok_ids[k] == x) {
                p_x = static_cast<double>(dist.probs[k]);
                break;
            }
        }
        const bool has_q = (q_dists != nullptr && q_dists[i].n > 0);
        double q_x = 0.0;
        if (!has_q) {
            q_x = 1.0;
        } else {
            for (int c = 0; c < q_dists[i].n; ++c) {
                if (q_dists[i].ids[c] == x) q_x += static_cast<double>(q_dists[i].probs[c]);
            }
        }
        const double alpha = (q_x > 0.0) ? std::min(1.0, p_x / q_x) : ((p_x > 0.0) ? 1.0 : 0.0);
        const double u = rng.next_uniform();
        if (alpha >= 1.0 - 1e-7 || (alpha > 0.0 && u < alpha)) {
            ++n_acc;
            continue;
        }
        // Reject at i: sample exact residual norm(max(0, P_i(v) - Q_i(v)))
        double res_w[kernels::kMaxGumbelTopK];
        double res_sum = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            const int32_t tok = dist.tok_ids[k];
            const double pv = static_cast<double>(dist.probs[k]);
            double qv = 0.0;
            if (!has_q) {
                qv = (tok == x) ? 1.0 : 0.0;
            } else {
                for (int c = 0; c < q_dists[i].n; ++c) {
                    if (q_dists[i].ids[c] == tok) qv += static_cast<double>(q_dists[i].probs[c]);
                }
            }
            const double diff = (pv > qv) ? (pv - qv) : 0.0;
            res_w[k] = diff;
            res_sum += diff;
        }
        int32_t chosen = -1;
        if (res_sum <= 1e-12) {
            chosen = sample_categorical_topk(dist, rng);
        } else {
            const double u_rep = rng.next_uniform() * res_sum;
            double acc = 0.0;
            int32_t last_valid = dist.tok_ids[0];
            for (int k = 0; k < dist.count; ++k) {
                if (!(res_w[k] > 0.0)) continue;
                last_valid = dist.tok_ids[k];
                acc += res_w[k];
                if (u_rep < acc) {
                    chosen = dist.tok_ids[k];
                    break;
                }
            }
            if (chosen < 0) chosen = last_valid;
        }
        res.n_accept = n_acc;
        res.bonus_token = chosen;
        return res;
    }
    res.n_accept = K;
    res.bonus_token = sample_categorical_topk(dists[K], rng);
    return res;
}

// Exact lossless sequential residual tree verification for deterministic V3-AR Tree-16 (+ SAM tail) drafts.
// Because draft_tree_16 constructs child tokens {t_1, ..., t_m} deterministically from history, each child's
// true proposal distribution is Q_j = delta_{t_j}. Sequential residual verification accepts child c_j with
// probability p_rem(t_j), zeroing and renormalizing p_rem on reject, achieving exact marginal P_u (TVD = 0)
// and the proven information-theoretic maximum acceptance rate sum_{j=1}^m P_u(t_j)!
static inline TreeVerifyResult verify_tree_sampled_deterministic(
    const TreeVerifyPlan& plan,
    const TargetTopKDist* dists,
    SampledSpecRng& rng
) noexcept {
    TreeVerifyResult res;
    if (plan.size <= 0 || dists == nullptr) {
        res.n_accept = 0;
        res.n_commit = 0;
        return res;
    }

    int32_t cur = 0;
    res.win_path[0] = 0;
    res.n_accept = 0;

    while (true) {
        const TargetTopKDist& dist = dists[cur];
        int32_t children[kTreeVerifyMaxNodes];
        int n_ch = 0;
        for (int32_t c = cur + 1; c < plan.size; ++c) {
            if (plan.parent_idx[static_cast<size_t>(c)] == cur) {
                children[n_ch++] = c;
            }
        }

        double p_rem[kernels::kMaxGumbelTopK];
        double rem_mass = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            p_rem[k] = static_cast<double>(dist.probs[k]);
            rem_mass += p_rem[k];
        }
        if (rem_mass > 0.0) {
            const double inv = 1.0 / rem_mass;
            for (int k = 0; k < dist.count; ++k) p_rem[k] *= inv;
        }

        int32_t accepted_child = -1;
        for (int j = 0; j < n_ch; ++j) {
            const int32_t c = children[j];
            const int32_t tok_c = plan.token_ids[static_cast<size_t>(c)];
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
            break;
        }

        const int32_t tok_acc = plan.token_ids[static_cast<size_t>(accepted_child)];
        res.emitted_tokens[static_cast<size_t>(res.n_accept)] = tok_acc;
        res.n_accept += 1;
        res.win_path[static_cast<size_t>(res.n_accept)] = accepted_child;
        cur = accepted_child;
    }

    res.n_commit = res.n_accept + 1;
    return res;
}



struct DmtpSpecWhileState {
    DmtpSpecWhileMappedIO*   h_io = nullptr;
    DmtpSpecWhileMappedIO*   d_io = nullptr;
    DmtpSpecWhileCtrlDevice* d_ctrl = nullptr;
    cudaGraphExec_t exec_b8_greedy   = nullptr;
    cudaGraphExec_t exec_b8_sampled  = nullptr;
    cudaGraphExec_t exec_b16_greedy  = nullptr;
    cudaGraphExec_t exec_b16_sampled = nullptr;
    bool initialized = false;
    bool ple_wait_captured = false;

    void init() {
        release();
        if (cudaHostAlloc(&h_io, sizeof(DmtpSpecWhileMappedIO), cudaHostAllocMapped) != cudaSuccess) {
            h_io = nullptr;
            return;
        }
        std::memset(h_io, 0, sizeof(DmtpSpecWhileMappedIO));
        if (cudaHostGetDevicePointer(&d_io, h_io, 0) != cudaSuccess) {
            cudaFreeHost(h_io);
            h_io = nullptr;
            d_io = nullptr;
            return;
        }
        if (cudaMalloc(&d_ctrl, sizeof(DmtpSpecWhileCtrlDevice)) != cudaSuccess) {
            cudaFreeHost(h_io);
            h_io = nullptr;
            d_io = nullptr;
            d_ctrl = nullptr;
            return;
        }
        OPTC_CK(cudaMemset(d_ctrl, 0, sizeof(DmtpSpecWhileCtrlDevice)));
        initialized = true;
    }

    void clear_graphs() noexcept {
        if (exec_b8_greedy)   { cudaGraphExecDestroy(exec_b8_greedy);   exec_b8_greedy = nullptr; }
        if (exec_b8_sampled)  { cudaGraphExecDestroy(exec_b8_sampled);  exec_b8_sampled = nullptr; }
        if (exec_b16_greedy)  { cudaGraphExecDestroy(exec_b16_greedy);  exec_b16_greedy = nullptr; }
        if (exec_b16_sampled) { cudaGraphExecDestroy(exec_b16_sampled); exec_b16_sampled = nullptr; }
        ple_wait_captured = false;
    }

    void release() noexcept {
        clear_graphs();
        if (d_ctrl) { cudaFree(d_ctrl); d_ctrl = nullptr; }
        if (h_io)   { cudaFreeHost(h_io); h_io = nullptr; d_io = nullptr; }
        initialized = false;
    }

    ~DmtpSpecWhileState() { release(); }

    cudaGraphExec_t ensure_graph(
        OptcEngine& eng,
        OptcDmtpDrafter& drafter,
        DmtpStepIo& dmtp_io,
        int T_while,
        bool is_sampled
    ) {
        if (!initialized || (T_while != 8 && T_while != 16)) return nullptr;
        const bool has_host_ple = (eng.ple.enabled && eng.ple.embed_table == nullptr && eng.host_ple && eng.host_ple->is_loaded());
        if (has_host_ple != ple_wait_captured) {
            clear_graphs();
            ple_wait_captured = has_host_ple;
        }
        cudaGraphExec_t& slot = (T_while == 8)
            ? (is_sampled ? exec_b8_sampled : exec_b8_greedy)
            : (is_sampled ? exec_b16_sampled : exec_b16_greedy);
        if (slot != nullptr) return slot;

        DmtpSpecWhileGraphArgs args{};
        args.d_io            = d_io;
        args.d_ctrl          = d_ctrl;
        args.d_pending_x_all = dmtp_io.d_pending_x_all;
        args.d_pending_x_4H  = dmtp_io.d_pending_x_4H;
        args.d_prev_taps     = dmtp_io.d_prev_taps;
        args.d_step_in       = dmtp_io.d_step_in;
        args.d_drafts_out    = dmtp_io.d_drafts_out;
        args.d_dists_out     = dmtp_io.d_dists_out;
        slot = q4::build_dmtp_spec_while_graph(eng, drafter, args, T_while, is_sampled);
        return slot;
    }
};


class Qwen4Runner final : public IModelRunner {
public:
    Qwen4Runner(
        const ServerConfig& in_cfg,
        std::shared_ptr<ITokenizer> tok_ptr,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta)
        : cfg_(in_cfg),
          tok_(std::move(tok_ptr)),
          chat_tmpl_(std::move(chat_tmpl)),
          shape_(parsed_meta.shape)
    {
        if (!tok_) {
            throw std::invalid_argument("Qwen4Runner requires a non-null ITokenizer");
        }
        if (!chat_tmpl_) {
            chat_tmpl_ = create_chat_template("qwen4");
        }

        model_path                    = cfg_.model_path;
        drafter_path                  = cfg_.drafter_path;
        drafter_v3_path               = cfg_.drafter_v3_path;
        drafter_dmtp_path             = cfg_.drafter_dmtp_path;
        solospec_lora_path            = cfg_.solospec_lora_path;
        solospec_mode                 = cfg_.solospec_mode;
        solospec_mode_explicit        = cfg_.solospec_mode_explicit;
        solospec_min_ctx              = cfg_.solospec_min_ctx;
        solospec_attn_mode            = cfg_.solospec_attn_mode;
        solospec_litetree_opt         = cfg_.solospec_litetree_opt;
        solospec_litetree_explicit    = cfg_.solospec_litetree_explicit;
        solospec_soft_carry           = cfg_.solospec_soft_carry;
        solospec_shared_topk          = cfg_.solospec_shared_topk;
        solospec_greedy_only          = cfg_.solospec_greedy_only;
        solospec_supertree            = cfg_.solospec_supertree;
        solospec_supertree_depth      = cfg_.solospec_supertree_depth;
        solospec_supertree_alpha      = cfg_.solospec_supertree_alpha;
        ple_path                      = cfg_.ple_path;
        ple_df11_path                 = cfg_.ple_df11_path;
        ple_int4                      = cfg_.ple_int4;
        ple_vram_cache_mb             = cfg_.ple_vram_cache_mb;
        sam_enabled                   = cfg_.sam_enabled;
        no_sam                        = cfg_.no_sam;
        sam_tail_only                 = cfg_.sam_tail_only;
        sam_k                         = cfg_.sam_k;
        sam_k_explicit                = cfg_.sam_k_explicit;
        sam_max_k                     = cfg_.sam_max_k;
        sam_max_k_explicit            = cfg_.sam_max_k_explicit;
        sam_min_match                 = cfg_.sam_min_match;
        sam_min_match_explicit        = cfg_.sam_min_match_explicit;
        sam_max_ext                   = cfg_.sam_max_ext;
        sam_prefix_min_match          = cfg_.sam_prefix_min_match;
        sam_prefix_min_match_explicit = cfg_.sam_prefix_min_match_explicit;
        spec_tree_size                = cfg_.spec_tree_size;
        spec_tree_size_explicit       = cfg_.spec_tree_size_explicit;
        v3_max_depth                  = cfg_.v3_max_depth;
        v3_beam_width                 = cfg_.v3_beam_width;
        v3_max_nodes                  = cfg_.v3_max_nodes;
        v3_max_nodes_explicit         = cfg_.v3_max_nodes_explicit;
        v3_min_k                      = cfg_.v3_min_k;
        v3_conf_thresh                = cfg_.v3_conf_thresh;
        v3_overlap_ingest             = cfg_.v3_overlap_ingest;
        v3_gpu_tree                   = cfg_.v3_gpu_tree;
        v3_greedy_only                = cfg_.v3_greedy_only;
        v3_archb_chain_env            = cfg_.v3_archb_chain_env;
        v3_archb_depth                = cfg_.v3_archb_depth;
        v3_stoch_chain                = cfg_.v3_stoch_chain;
        v3_archb_draft_temp           = cfg_.v3_archb_draft_temp;
        v3_archb_conf_thresh          = cfg_.v3_archb_conf_thresh;
        prefill_skip_head_override    = cfg_.prefill_skip_head_override;
        prefill_idx_group_override    = cfg_.prefill_idx_group_override;
        hc_nvfp4_2t_mask_override_set = cfg_.hc_nvfp4_2t_mask_override_set;
        hc_nvfp4_2t_mask_override     = cfg_.hc_nvfp4_2t_mask_override;
        max_ctx_override              = cfg_.max_ctx_override;
        vram_mb_override              = cfg_.vram_mb_override;
        prefill_chunk_override        = cfg_.prefill_chunk_override;
        const RequestedKvMode req_kv  = effective_requested_kv_mode(cfg_);
        k8v8_only_kv                  = cfg_.k8v8_only_kv || (req_kv == RequestedKvMode::K8v8);
        k8v8_only_explicit_off        = cfg_.k8v8_only_explicit_off || (req_kv == RequestedKvMode::Bf16);
        k4v4_only_kv                  = cfg_.k4v4_only_kv || (req_kv == RequestedKvMode::K4v4);
        defect_only_kv                = cfg_.defect_kv || (req_kv == RequestedKvMode::Defect);
        nvfp4_only_kv                 = cfg_.nvfp4_kv || (req_kv == RequestedKvMode::Nvfp4);
        k6v4_only_kv                  = (req_kv == RequestedKvMode::K6v4);
        defect_kv_codebook_path       = cfg_.defect_kv_codebook_path;
        cold_kv_prefetch              = cfg_.cold_kv_prefetch || !cfg_.cold_kv_spill_dir.empty() || optc_env_bool("OPTC_COLD_KV_PREFETCH", false);
        cold_kv_enabled               = cfg_.cold_kv_enabled || cold_kv_prefetch;
        kv_retrieve_stride            = std::max(1, (cfg_.kv_retrieve_stride > 1) ? cfg_.kv_retrieve_stride : optc_env_int("OPTC_KV_RETRIEVE_STRIDE", 1));
        vocab_block_embed_            = cfg_.vocab_block_embed || optc_env_bool("OPTC_VOCAB_BLOCK", false);
        cold_kv_hot_blocks            = cfg_.cold_kv_hot_blocks;
        lsa_indexer_enabled           = cfg_.lsa_indexer_enabled;
        defect_kidx_codebook_path     = cfg_.defect_kidx_codebook_path;
        smoke_test                    = cfg_.smoke_test;
        k_draft_override              = cfg_.k_draft_override;
        default_temperature           = cfg_.default_temperature;
        default_top_p                 = cfg_.default_top_p;
        default_top_k                 = cfg_.default_top_k;
        default_presence_penalty      = cfg_.default_presence_penalty;
        default_frequency_penalty     = cfg_.default_frequency_penalty;
        default_repetition_penalty    = cfg_.default_repetition_penalty;
        answer_room_mode              = cfg_.answer_room_mode;
        thinking_loop_tokens          = cfg_.thinking_loop_tokens;
        loop_dir                      = cfg_.loop_dir;
        loop_depth                    = cfg_.loop_depth;
        model_id_override             = cfg_.model_id_override;
        const bool use_loop           = (!loop_dir.empty() && loop_depth > 1);

        // P0-3: Auto-detect arch == "rolling_kv_ar_v3" or "optc_dmtp_v1" on --drafter using json_mini.hpp
        // Wave Z5 (VSM #1): Keep pre-opened OptcReader(s) & launch Win32 IOCP OverlappedJaneBootLoader
        // AT t = 0 ms BEFORE cudaGetDeviceProperties / cudaMemGetInfo / arena alloc!
        std::unique_ptr<OptcReader> dmtp_fast_rd;
        if (!drafter_v3_path.empty()) {
            drafter_path.clear();
        } else if (!drafter_path.empty()) {
            auto drd = std::make_unique<OptcReader>(drafter_path);
            JsonVal droot;
            if (parse_json_root_public(drd->metadata_json(), droot) && droot.kind == JsonVal::JObj) {
                if (const JsonVal* av = droot.get("arch"); av && av->kind == JsonVal::JStr) {
                    const std::string& darch = av->str;
                    if (darch == "rolling_kv_ar_v3") {
                        drafter_v3_path = drafter_path;
                        drafter_path.clear();
                        printf("[OPTC-SERVER] Auto-detected arch='rolling_kv_ar_v3' on --drafter -> routing to RollingKvArDrafterV3!\n");
                    } else if (darch == "optc_dmtp_v1") {
                        drafter_dmtp_path = drafter_path;
                        drafter_path.clear();
                        dmtp_fast_rd = std::move(drd);
                        printf("[OPTC-SERVER] Auto-detected arch='optc_dmtp_v1' on --drafter -> routing to OptcDmtpDrafter (MTP-T1 + 5L DMTP + SAM K=63)!\n");
                    }
                }
            }
        }
        if (!drafter_dmtp_path.empty() && !dmtp_fast_rd) {
            dmtp_fast_rd = std::make_unique<OptcReader>(drafter_dmtp_path);
        }

        // Open target .jane header immediately at t = 0 ms & kick Win32 Direct IOCP pre-read!
        auto tl0 = std::chrono::steady_clock::now();
        OptcReader target_fast_rd(model_path);
        uint64_t tgt_fstart = 0ULL, tgt_fend = 0ULL;
        uint64_t drf_fstart = 0ULL, drf_fend = 0ULL;
        const bool tgt_contig = fast_boot::can_map_contiguous(target_fast_rd, tgt_fstart, tgt_fend);
        const bool drf_contig = (!dmtp_fast_rd) || fast_boot::can_map_contiguous(*dmtp_fast_rd, drf_fstart, drf_fend);
        if (vocab_block_embed_ && drafter_path.empty() && drafter_v3_path.empty() && solospec_lora_path.empty() &&
            tgt_contig && target_fast_rd.has("embed_tokens.weight")) {
            const auto& ee = target_fast_rd.entry("embed_tokens.weight");
            const uint32_t emb_h = (ee.ndim >= 2) ? ee.shape[1] : 0u;
            if (ee.data_offset == tgt_fstart && emb_h > 0u && (emb_h % 64u) == 0u && (emb_h / 64u) <= 64u) {
                tgt_fstart = align_up(ee.data_offset + ee.nbytes, kOptcAlign);
            }
        }
        const uint64_t tgt_payload = (tgt_contig && tgt_fend > tgt_fstart) ? (tgt_fend - tgt_fstart) : 0ULL;
#if defined(_WIN32)
        // Wave Z5 (VSM #1): Default to DIRECT_IOCP (eliminates semi-warm MMAP_WARM 4KB page-fault traps!)
        // and 64 MiB chunks (~512 MiB pinned ring -> halves cudaHostAlloc/cudaFreeHost overhead) unless user overrides!
        if (!std::getenv("OPTC_NANO_BOOT_IO_MODE")) {
            _putenv_s("OPTC_NANO_BOOT_IO_MODE", "direct");
        }
        if (!std::getenv("OPTC_NANO_BOOT_CHUNK_MB")) {
            _putenv_s("OPTC_NANO_BOOT_CHUNK_MB", "64");
        }
        bool use_z5_fast_boot =
            fast_boot::fast_boot_enabled() &&
            fast_boot::parse_boot_io_mode() != fast_boot::BootIoMode::LEGACY &&
            tgt_contig && drf_contig &&
            (tgt_payload >= (4ULL << 20));
        fast_loader_ = std::make_unique<q4::FastBootLoaderBox>();
        bool fast_loader_streaming = false;
        if (use_z5_fast_boot) {
            std::vector<fast_boot::FastLoadSegment> segs;
            segs.push_back(fast_boot::FastLoadSegment{model_path, tgt_fstart, tgt_fend, nullptr});
            if (dmtp_fast_rd) {
                segs.push_back(fast_boot::FastLoadSegment{drafter_dmtp_path, drf_fstart, drf_fend, nullptr});
            }
            fast_loader_->start_preread(std::move(segs));
        }
#else
        const bool use_z5_fast_boot = false;
        bool fast_loader_streaming = false;
#endif

        // Resolve optional contiguous Zipf-Hot PLE tier (`OPZHv001`) sidecar
        auto parse_env_bool_ple_hot = [](const char* v, bool def_val) noexcept -> bool {
            if (!v || !*v) return def_val;
            if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
            if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
            return true;
        };
        const char* low_ram_env_pre = std::getenv("OPTC_PLE_LOW_RAM");
        const bool env_low_ram_set_pre = (low_ram_env_pre != nullptr && *low_ram_env_pre != '\0');
        size_t env_cache_mb_pre = 0;
        if (const char* cm = std::getenv("OPTC_PLE_CACHE_MB")) {
            if (*cm) {
                const long long parsed = std::strtoll(cm, nullptr, 10);
                if (parsed >= 16) env_cache_mb_pre = static_cast<size_t>(parsed);
            }
        }
        const size_t req_cache_mb_pre = (cfg_.ple_cache_mb > 0) ? cfg_.ple_cache_mb : env_cache_mb_pre;
        const uint64_t host_phys_ram_pre = q4::detect_host_total_ram_bytes();
        const bool auto_low_ram_pre = (host_phys_ram_pre > 0ULL) && (host_phys_ram_pre <= (28ULL << 30));
        const bool low_ram_pre = cfg_.ple_low_ram_explicit
            ? cfg_.ple_low_ram
            : (env_low_ram_set_pre
                ? parse_env_bool_ple_hot(low_ram_env_pre, false)
                : (auto_low_ram_pre || (req_cache_mb_pre > 0 && req_cache_mb_pre <= 128)));

        std::string ple_hot_path;
        if (!cfg_.ple_hot_disabled) {
            if (!cfg_.ple_hot_path.empty()) {
                ple_hot_path = cfg_.ple_hot_path;
            } else if (const char* eh = std::getenv("OPTC_PLE_HOT_FILE"); eh && *eh) {
                ple_hot_path = eh;
            } else if (!low_ram_pre && parse_env_bool_ple_hot(std::getenv("OPTC_PLE_HOT_AUTO"), true) && !ple_df11_path.empty()) {
                const std::string auto_cand = ple_df11_path + ".hot";
                std::error_code ec;
                if (std::filesystem::exists(auto_cand, ec) && std::filesystem::is_regular_file(auto_cand, ec)) {
                    ple_hot_path = auto_cand;
                }
            }
        }

        // Launch HostPleStore::load_df11 (+ optional contiguous Zipf-Hot tier) in background
        std::unique_ptr<HostPleStore> preloaded_ple_df11;
        std::exception_ptr preloaded_ple_err = nullptr;
        double ple_bg_load_s = 0.0;
        std::thread ple_preload_thread;
        if (!ple_df11_path.empty()) {
            preloaded_ple_df11 = std::make_unique<HostPleStore>();
            ple_preload_thread = std::thread([&]() {
                try {
                    auto tp0 = std::chrono::steady_clock::now();
                    preloaded_ple_df11->load_df11(ple_df11_path);
                    if (!ple_hot_path.empty()) {
                        try {
                            preloaded_ple_df11->load_zipf_hot_tier(ple_hot_path);
                        } catch (const std::exception& ex) {
                            fprintf(stderr, "[OPTC-SERVER] Warning: ignoring PLE hot tier '%s': %s\n",
                                    ple_hot_path.c_str(), ex.what());
                        }
                    }
                    auto tp1 = std::chrono::steady_clock::now();
                    ple_bg_load_s = std::chrono::duration<double>(tp1 - tp0).count();
                } catch (...) {
                    preloaded_ple_err = std::current_exception();
                }
            });
        }
        auto join_ple_preload = [&]() {
            if (ple_preload_thread.joinable()) ple_preload_thread.join();
        };

        // Resolve default `--solospec-mode`: `auto` when BOTH drafter_v3 & solospec_lora are loaded, else `1p_duallane`!
        if (!solospec_lora_path.empty()) {
            if (!solospec_mode_explicit) {
                solospec_mode = !drafter_v3_path.empty() ? "auto" : "1p_duallane";
            } else if (solospec_mode == "auto" && drafter_v3_path.empty()) {
                printf("[OPTC-SERVER] --solospec-mode auto requested without --drafter V3-AR -> running 1p_duallane for all contexts\n");
                solospec_mode = "1p_duallane";
            }
        } else {
            solospec_mode = "off";
        }

        OPTC_CK(cudaGetDeviceProperties(&prop_, 0));
        printf("[OPTC-SERVER] GPU 0: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop_.name, prop_.major, prop_.minor, prop_.multiProcessorCount,
               prop_.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

        ModelShape shape = shape_;
        size_t arena_bytes = parsed_meta.default_arena_bytes;
        int max_ctx = parsed_meta.default_max_ctx;
        served_model_id = model_id_override.empty() ? "Qwen4-35B-A3B-MDD" : model_id_override;
        served_arch = "qwen4_exp";

        if (max_ctx_override > 0) max_ctx = max_ctx_override;
        else if (shape.n_layers >= 40) max_ctx = 16384;
        if (shape.n_layers >= 40 && max_ctx > 16384 && !k8v8_only_kv && !k8v8_only_explicit_off && !k4v4_only_kv && !defect_only_kv && !nvfp4_only_kv && !k6v4_only_kv) {
            k8v8_only_kv = true;
            printf("[OPTC-SERVER] Auto-enabled --k8v8-only-kv for long max_ctx=%d (saves BF16 KV duplication)\n", max_ctx);
        }
        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        const bool want_ple_vram_cache = (ple_vram_cache_mb > 0) && (!ple_df11_path.empty() || (!ple_path.empty() && !ple_int4));
        const size_t ple_cache_extra   = want_ple_vram_cache ? (ple_vram_cache_mb << 20) : 0ULL;
        const int dmtp_w_tail = dmtp::dmtp_prefill_tail_window();
        const int env_prefill_chunk_default = [&]() -> int {
            const char* e = std::getenv("OPTC_PREFILL_CHUNK_DEFAULT");
            if (e && *e) {
                int v = std::atoi(e);
                if (v >= 64) return v;
            }
            if (shape.n_layers == 4) return 128;
            // Track A A2: 16K super-chunk + auto H_stripe=128 halves 40L MoE weight reloads (+1.3-1.5% @ 64K, -35ms @ 256K).
            // Auto-enable only when effective free VRAM after --vram-mb and non-arena reserves has ample headroom
            // for 64K-512K contexts; keep 8192 for <64K (0 MiB extra VRAM) and >=1M (max 2M+ ctx).
            const size_t cap_vram = (vram_mb_override > 0)
                ? std::min(free_vram, static_cast<size_t>(vram_mb_override) << 20)
                : free_vram;
            const size_t ext_res = ple_cache_extra
                + (!drafter_dmtp_path.empty() ? (1600ULL << 20) : 0ULL)
                + (!solospec_lora_path.empty() ? (320ULL << 20) : 0ULL);
            const size_t eff_free = (cap_vram > ext_res) ? (cap_vram - ext_res) : 0ULL;
            const bool auto_16k = (shape.n_layers >= 40)
                               && (max_ctx >= 65536 && max_ctx <= 524288)
                               && !cold_kv_enabled && !use_loop && drafter_v3_path.empty()
                               && (eff_free >= (26ULL << 30));
            return auto_16k ? 16384 : 8192;
        }();
        int tc_chunk = (prefill_chunk_override > 0) ? prefill_chunk_override : env_prefill_chunk_default;
        if (shape.lastkv.enabled) {
            if (!drafter_v3_path.empty() || !solospec_lora_path.empty() ||
                (!drafter_dmtp_path.empty() && dmtp_tree_mode_enabled())) {
                throw std::invalid_argument(
                    "Qwen4Runner: LastKV cross-layer KV sharing does not support tree/TiDAR/SoloSpec drafters "
                    "(use solo decode or flat DMTP verify with OPTC_DMTP_TREE_MODE=0)");
            }
            const int lkv_safe = shape.lastkv.max_safe_forward_T(512);
            if (lkv_safe > 0) {
                int lkv_cap = std::min(2048, lkv_safe);
                if (lkv_cap >= 64) lkv_cap = (lkv_cap / 64) * 64;
                if (tc_chunk > lkv_cap) {
                    printf("[OPTC-SERVER] LastKV prefill chunk clamped %d -> %d (own-KV ring non-aliasing cap=%d)\n",
                           tc_chunk, lkv_cap, lkv_safe);
                    tc_chunk = lkv_cap;
                }
            }
        }
        const bool want_vmm_kv = optc_env_bool("OPTC_VMM_KV", true) && !cold_kv_enabled;
        const LoopKvCollapseMode eff_kv_collapse = use_loop
            ? parse_loop_kv_collapse_mode(cfg_.loop_kv_collapse)
            : LoopKvCollapseMode::Off;
        const bool loop_kv_collapsed = use_loop && (eff_kv_collapse != LoopKvCollapseMode::Off);
        // Compute exact physical full-context QSA slot count via shared 4-model fleet budget contract
        // (Qwen4 default core [12..28): 18 uncollapsed -> 10 collapsed -> 1 with LastKV).
        const int est_core_start = (shape.n_layers >= 48) ? 16 : 12;
        const int est_core_end   = (shape.n_layers >= 48) ? 32 : 28;
        const auto kv_budget = compute_fleet_redapt_lastkv_budget(
            shape, est_core_start, est_core_end, use_loop ? loop_depth : 1, eff_kv_collapse);
        const int eff_qsa_slots = kv_budget.collapsed_slots;
        const size_t qsa_vmm_offload_bytes = [&]() -> size_t {
            if (!want_vmm_kv || eff_qsa_slots <= 0) return 0ULL;
            const size_t mp = static_cast<size_t>((max_ctx + 511) / 512);
            const size_t hkv = static_cast<size_t>(shape.qsa_kv_heads);
            if (defect_only_kv) {
                return static_cast<size_t>(eff_qsa_slots) * mp * hkv * 128ULL * 544ULL;
            }
            if (nvfp4_only_kv) {
                return static_cast<size_t>(eff_qsa_slots) * mp * hkv * 128ULL * (1152ULL + 8ULL * sizeof(float));
            }
            if (k6v4_only_kv) {
                return static_cast<size_t>(eff_qsa_slots) * mp * hkv * 128ULL * (1280ULL + 8ULL * sizeof(float));
            }
            if (k4v4_only_kv) {
                return static_cast<size_t>(eff_qsa_slots) * mp * hkv * 128ULL * (1024ULL + 8ULL * sizeof(float));
            }
            if (k8v8_only_kv) {
                return static_cast<size_t>(eff_qsa_slots) * mp * hkv * 128ULL * (2048ULL + 8ULL * sizeof(float));
            }
            size_t b = static_cast<size_t>(eff_qsa_slots) * mp * hkv * 512ULL * static_cast<size_t>(shape.qsa_head_dim) * 4ULL;
            if (shape.qsa_head_dim == 256) {
                b += static_cast<size_t>(eff_qsa_slots) * mp * hkv * 128ULL * (2048ULL + 8ULL * sizeof(float));
            }
            return b;
        }();
        auto compute_arena_bytes_for_chunk = [&](int try_chunk) -> size_t {
            size_t ab = arena_bytes;
            bool applied_tight_vmm = false;
            if (want_vmm_kv && (!use_loop || loop_kv_collapsed) && drafter_v3_path.empty() && !cold_kv_enabled &&
                shape.n_layers >= 40 && tgt_payload > 0) {
                // All QSA KV pages live in lazy VMM outside `rt.arena`; only weights, activations,
                // GDN recurrent slab, and per-block indexer keys (`132 B/block/QSA-layer`) live in `rt.arena`.
                const size_t idx_blks     = static_cast<size_t>((max_ctx + 3) / 4);
                const bool expect_def_kidx = !defect_kidx_codebook_path.empty() ||
                    (std::getenv("OPTC_DEFECT_KIDX_CODEBOOK") != nullptr && std::getenv("OPTC_DEFECT_KIDX_CODEBOOK")[0] != '\0');
                const size_t idx_b_per_blk = expect_def_kidx ? 32ULL : (static_cast<size_t>(shape.idx_head_dim) + sizeof(float));
                const size_t idx_kv_bytes = (eff_qsa_slots > 0 && shape.idx_head_dim > 0)
                    ? (static_cast<size_t>(eff_qsa_slots) * idx_blks * idx_b_per_blk)
                    : 0ULL;
                const size_t lsa_extra    = (lsa_indexer_enabled && eff_qsa_slots > 0 && idx_blks > 8192)
                    ? (static_cast<size_t>(eff_qsa_slots) * idx_blks * 8ULL + (64ULL << 20))
                    : 0ULL;
                const size_t extra_chunks_8k = (try_chunk > 8192)
                    ? static_cast<size_t>((try_chunk - 8192 + 8191) / 8192)
                    : 0ULL;
                size_t raw_ring_extra = 0ULL;
                if (eff_qsa_slots > 0 && shape.idx_head_dim > 0 && try_chunk > 8192) {
                    size_t p2 = 1ULL;
                    const size_t want_ring = static_cast<size_t>(try_chunk) + 8ULL;
                    while (p2 < want_ring) p2 <<= 1;
                    constexpr size_t kBaseRing8k = 16384ULL; // next_pow2(8192 + 8)
                    if (p2 > kBaseRing8k) {
                        raw_ring_extra = static_cast<size_t>(eff_qsa_slots) * (p2 - kBaseRing8k) *
                                         static_cast<size_t>(shape.idx_head_dim) * sizeof(float);
                    }
                }
                const size_t chunk_extra     = extra_chunks_8k * (1024ULL << 20) + raw_ring_extra;
                const size_t loop_gdn_extra  = use_loop ? (static_cast<size_t>(loop_depth - 1) * (128ULL << 20)) : 0ULL;
                const size_t tight_vmm_arena = static_cast<size_t>(tgt_payload) +
                                               (2048ULL << 20) + idx_kv_bytes + lsa_extra + chunk_extra + loop_gdn_extra;
                if (ab > tight_vmm_arena) ab = tight_vmm_arena;
                applied_tight_vmm = true;
            }
            if (vram_mb_override > 0) {
                // Treat `--vram-mb` as a VRAM ceiling (never inflate a smaller model's arena to eat the entire cap,
                // which would leave 0 dynamic VRAM for the batch KV pool!).
                const size_t vram_cap = static_cast<size_t>(vram_mb_override) << 20;
                const size_t min_free = (!drafter_dmtp_path.empty() ? (2048ULL << 20) : (512ULL << 20)) + ple_cache_extra;
                const size_t hard_cap = (free_vram > min_free) ? (free_vram - min_free) : free_vram;
                const size_t eff_cap  = std::min(vram_cap, hard_cap);
                if (ab > eff_cap) ab = eff_cap;
            } else {
                if (!applied_tight_vmm && shape.n_layers >= 40 && (max_ctx > 16384 || !drafter_v3_path.empty())) {
                    size_t min_long_arena = ((k4v4_only_kv || defect_only_kv || nvfp4_only_kv || k6v4_only_kv) && max_ctx >= 524288) ? (29000ULL << 20) : (27500ULL << 20);
                    if (want_vmm_kv && qsa_vmm_offload_bytes > 0) {
                        const size_t floor_arena = 24576ULL << 20;
                        min_long_arena = (min_long_arena > qsa_vmm_offload_bytes + floor_arena)
                            ? (min_long_arena - qsa_vmm_offload_bytes)
                            : floor_arena;
                    }
                    ab = std::max(ab, min_long_arena);
                }
                if (use_loop) {
                    // Extra arena headroom:
                    // - Uncollapsed: +1344 MiB/extra pass (12 GDN + 4 QSA KV/indexer slots)
                    // - Collapsed + VMM: only +12 GDN states + trace (~64 MiB/extra pass; QSA KV/idx stays at base!)
                    const size_t per_extra_pass_b = (loop_kv_collapsed && want_vmm_kv)
                        ? (128ULL << 20)
                        : (1344ULL << 20);
                    ab += static_cast<size_t>(loop_depth - 1) * per_extra_pass_b;
                }
                // Keep WDDM headroom on Windows (+ ~320 MiB SoloSpec, LoopAdapter weights+scratch, ~1350-1600 MiB OptcDmtpDrafter outside rt.arena)!
                const size_t solospec_extra = !solospec_lora_path.empty() ? (320ULL << 20) : 0ULL;
                const size_t loop_extra     = use_loop
                    ? ((try_chunk >= 8192 ? 1088ULL : (try_chunk >= 4096 ? 640ULL : 448ULL)) << 20)
                    : 0ULL;
                const bool dmtp_kv_capped   = (dmtp::dmtp_prefill_tail_window() > 0 || dmtp::dmtp_max_kv_env() > 0);
                const size_t dmtp_extra     = !drafter_dmtp_path.empty() ? ((dmtp_kv_capped ? 1350ULL : 1600ULL) << 20) : 0ULL;
                const size_t base_wddm      = ((k4v4_only_kv || defect_only_kv || nvfp4_only_kv || k6v4_only_kv) && max_ctx >= 524288)
                                               ? (1024ULL << 20)
                                               : ((!drafter_v3_path.empty() || !drafter_dmtp_path.empty() || max_ctx > 16384)
                                                  ? (1536ULL << 20) : (3584ULL << 20));
                const size_t wddm_reserve   = base_wddm + solospec_extra + loop_extra + dmtp_extra + ple_cache_extra;
                size_t safe_cap = (free_vram > wddm_reserve) ? (free_vram - wddm_reserve)
                                : ((free_vram > (512ULL << 20)) ? (free_vram - (512ULL << 20)) : free_vram);
                if (ab > safe_cap) ab = safe_cap;
            }
            return ab;
        };
        if (!model_id_override.empty()) {
            served_model_id = model_id_override;
        } else if (shape.n_layers == 40) {
            served_model_id = "Qwen4-35B-A3B-MDD";
        } else {
            served_model_id = shape.name;
        }
        if (shape.arch_family == ArchFamily::QWEN4_EXP) {
            if (shape.n_layers == 40 && shape.hidden_size == 2048) {
                served_arch = "qwen4_35b_a3b";
            } else if (shape.n_layers >= 48 && shape.hidden_size >= 2560) {
                served_arch = "flash_next_125b";
            } else {
                served_arch = shape.name.empty() ? arch_family_name(shape.arch_family) : shape.name;
            }
        } else {
            served_arch = arch_family_name(shape.arch_family);
        }

        // Wave T1: Overlap `OptcDmtpDrafter::load` (~1.0s) in parallel with `engine->load_optc` (20 GiB)!
        // (Bypassed in Wave Z5 Win32 IOCP fast-boot mode where both .jane payloads stream together via OverlappedJaneBootLoader!)
        // Triggered via `engine->on_load_weights_planned` immediately after `embed_tokens` + `lm_head`
        // pointers are assigned in `rt.arena` (0.2 ms), using its own dedicated non-blocking CUDA stream.
        std::thread dmtp_preload_thread;
        std::exception_ptr dmtp_preload_err = nullptr;
        double dmtp_bg_load_ms = 0.0;
        cudaStream_t dmtp_load_stream = nullptr;
        auto reset_dmtp_preload = [&]() {
            if (dmtp_preload_thread.joinable()) dmtp_preload_thread.join();
            if (dmtp_load_stream != nullptr) {
                cudaStreamDestroy(dmtp_load_stream);
                dmtp_load_stream = nullptr;
            }
            dmtp_preload_err = nullptr;
            dmtp_bg_load_ms = 0.0;
        };

        auto init_engine_and_load = [&](int try_chunk) {
            const size_t try_arena = compute_arena_bytes_for_chunk(try_chunk);
            engine = OptcEngine::create(shape, try_arena);
            if (cold_kv_enabled) {
                engine->cold_kv_enabled = true;
                if (cold_kv_hot_blocks > 0) engine->cold_kv_hot_blocks = cold_kv_hot_blocks;
            }
            engine->cold_kv_prefetch   = cold_kv_prefetch;
            engine->kv_retrieve_stride = kv_retrieve_stride;
            engine->cold_kv_spill_dir  = cfg_.cold_kv_spill_dir;
            engine->cold_kv_ram_gb     = cfg_.cold_kv_ram_gb;
            engine->cold_kv_nvme_gb    = cfg_.cold_kv_nvme_gb;
            engine->prefix_ram_mb      = cfg_.prefix_ram_mb;
            if (vocab_block_embed_ && drafter_path.empty() && drafter_v3_path.empty() && solospec_lora_path.empty()) {
                engine->vocab_block_embed = true;
            }
            if (lsa_indexer_enabled) {
                engine->use_lsa_indexer = true;
            }
            if (!defect_kidx_codebook_path.empty()) {
                engine->set_defect_kidx_codebook(defect_kidx_codebook_path);
            }
            if (!defect_kv_codebook_path.empty()) {
                engine->set_defect_kv_codebook(defect_kv_codebook_path);
            }
            // Wave 8B Track-B Prefill CLI overrides (always keep lossless 40L+final 2T NVFP4-HC during decode T<=64!)
            if (prefill_skip_head_override >= 0) engine->use_prefill_skip_head = (prefill_skip_head_override != 0);
            if (prefill_idx_group_override > 0)  engine->prefill_idx_group = prefill_idx_group_override;
            if (hc_nvfp4_2t_mask_override_set) {
                engine->hc_nvfp4_2t_mask = hc_nvfp4_2t_mask_override;
                if (!std::getenv("OPTC_HC_NVFP4_2T_DECODE_ONLY")) {
                    engine->hc_nvfp4_2t_decode_only = true;
                }
            } else if (!std::getenv("OPTC_HC_NVFP4_2T") && !std::getenv("OPTC_HC_NVFP4_2T_MASK")) {
                engine->hc_nvfp4_two_term = true;
            }

            if (use_loop) {
                engine->set_loop_kv_collapse_mode(cfg_.loop_kv_collapse);
                engine->set_loop_gate_config(
                    cfg_.loop_gate, cfg_.loop_gate_mode, cfg_.loop_gate_tau, cfg_.loop_gate_target,
                    cfg_.loop_gate_tau3, cfg_.loop_gate_tau3_explicit, cfg_.loop_gate_target3);
                engine->load_loop_adapter(loop_dir, loop_depth);
            }
            {
                q4::MoeRouterPruneConfigProxy pcfg = engine->moe_prune_config();
                if (cfg_.moe_topp_explicit || (cfg_.moe_topp > 0.0f && cfg_.moe_topp < 1.0f)) {
                    pcfg.topp = cfg_.moe_topp;
                }
                if (cfg_.moe_min_rel_w_explicit || (cfg_.moe_min_rel_w > 0.0f && cfg_.moe_min_rel_w < 1.0f)) {
                    pcfg.min_rel_w = cfg_.moe_min_rel_w;
                }
                if (cfg_.moe_min_k_explicit || cfg_.moe_min_k > 0) {
                    pcfg.min_k = std::max(0, std::min(cfg_.moe_min_k, 64));
                }
                if (cfg_.moe_prune_min_t_explicit || cfg_.moe_prune_min_t != 2) {
                    pcfg.min_t = std::max(1, std::min(cfg_.moe_prune_min_t, 64));
                }
                engine->set_moe_prune_config(pcfg);
                if (pcfg.topp < 1.0f || pcfg.min_rel_w > 0.0f) {
                    printf("[OPTC-SERVER] MoE Router Pruning (B8-0D): topp=%.4f min_rel_w=%.4f min_k=%d min_t=%d\n",
                           pcfg.topp, pcfg.min_rel_w, pcfg.min_k, pcfg.min_t);
                }
                if (engine->sticky_router_telemetry_active()) {
                    printf("[OPTC-SERVER] Sticky-Router Telemetry (B8-0C): ON (per_req=%d)\n",
                           engine->sticky_router_telemetry_per_req() ? 1 : 0);
                }
            }
            if (!drafter_dmtp_path.empty()) {
                // Keep dTapBuf <= 2048 rows (40 MiB on 35B) even when tc_chunk=8192 via unified tail tap capture!
                const int tap_cap_want = std::max(64, std::min(try_chunk, (dmtp_w_tail > 0) ? dmtp_w_tail : 2048));
                engine->configure_taps({0, 10, 20, 30, 39}, /*capture_post_next_hc_mix=*/true, /*max_tap_T=*/tap_cap_want);
                // Default OFF on Windows WDDM to avoid concurrent pageable-vs-pinned DMA copy-engine contention;
                // opt-in via OPTC_OVERLAP_DRAFTER_LOAD=1 on Linux or non-WDDM setups (superseded by Wave Z5 IOCP fast boot!).
                if (!use_z5_fast_boot && optc_env_bool("OPTC_OVERLAP_DRAFTER_LOAD", false)) {
                    engine->on_load_weights_planned = [&]() {
                        reset_dmtp_preload();
                        drafter_dmtp = OptcDmtpDrafter::create();
                        OPTC_CK(cudaStreamCreateWithFlags(&dmtp_load_stream, cudaStreamNonBlocking));
                        const __nv_bfloat16* emb_ptr = engine->embed_weight_device();
                        const LmHeadInt6View lm_view = engine->lm_head_int6_view();
                        dmtp_preload_thread = std::thread([&, emb_ptr, lm_view]() {
                            try {
                                OPTC_CK(cudaSetDevice(0));
                                auto td0 = std::chrono::steady_clock::now();
                                drafter_dmtp->load(
                                    drafter_dmtp_path, max_ctx,
                                    emb_ptr, lm_view,
                                    dmtp_load_stream,
                                    /*use_full_layer_fp8=*/true,
                                    /*verify_checksum=*/false);
                                auto td1 = std::chrono::steady_clock::now();
                                dmtp_bg_load_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                            } catch (...) {
                                dmtp_preload_err = std::current_exception();
                            }
                        });
                    };
                }
            }

            engine->preopened_optc_reader = &target_fast_rd;
#if defined(_WIN32)
            if (use_z5_fast_boot) {
                engine->on_contiguous_weights_ready = [&](uint8_t* d_tgt_base, size_t /*payload_b*/, uint64_t /*fstart*/) {
                    std::vector<uint8_t*> d_dsts;
                    d_dsts.push_back(d_tgt_base);
                    if (dmtp_fast_rd) {
                        drafter_dmtp = OptcDmtpDrafter::create();
                        auto dmtp_slice = drafter_dmtp->prepare_contiguous_load(
                            *dmtp_fast_rd, max_ctx,
                            engine->embed_weight_device(),
                            engine->lm_head_int6_view(),
                            engine->st_main,
                            /*use_full_layer_fp8=*/true,
                            /*init_oov_from_reader=*/false);
                        d_dsts.push_back(dmtp_slice.d_base);
                    }
                    fast_loader_->start_streaming_async(d_dsts);
                    fast_loader_streaming = true;
                };
            }
#endif

            engine->load_optc(model_path, max_ctx, /*max_batch_T=*/32, false, /*max_tc_prefill_T=*/try_chunk,
                              /*force_k8v8_kv=*/(!k4v4_only_kv && !defect_only_kv && !nvfp4_only_kv && !k6v4_only_kv),
                              /*k8v8_only=*/k8v8_only_kv, /*k4v4_only=*/k4v4_only_kv, /*defect_only=*/defect_only_kv,
                              /*nvfp4_only=*/nvfp4_only_kv, /*k6v4_only=*/k6v4_only_kv);
            engine->preopened_optc_reader = nullptr;
            printf("[OPTC-SERVER] VMM Lazy KV: %s (committed=%.1f MiB / reserved=%.1f MiB)\n",
                   engine->vmm_kv_active() ? "ON" : "OFF",
                   static_cast<double>(engine->vmm_kv_committed_bytes()) / (1024.0 * 1024.0),
                   static_cast<double>(engine->vmm_kv_reserved_bytes()) / (1024.0 * 1024.0));
            disk_kv_mode_ = engine->defect_only_kv ? "defect"
                          : (engine->nvfp4_only_kv ? "nvfp4"
                          : (engine->k6v4_only_kv  ? "k6v4"
                          : (engine->k4v4_only_kv  ? "k4v4"
                          : (engine->k8v8_only_kv  ? "k8v8" : "bf16"))));
            if (engine->defect_only_kv && engine->defect_kv_cb_hash != 0ULL) {
                char hbuf[24];
                std::snprintf(hbuf, sizeof(hbuf), "_dkm1_%08x", static_cast<uint32_t>(engine->defect_kv_cb_hash & 0xFFFFFFFFu));
                disk_kv_mode_ += hbuf;
            }
            if (engine->cold_kv_enabled) disk_kv_mode_ += "_cold";
            if (engine->use_defect_kidx_z2) disk_kv_mode_ += "_defect";
            if (shape.lastkv.enabled) disk_kv_mode_ += "_lastkv";
            if (engine->loop_enabled()) {
                disk_kv_mode_ += "_loop" + std::to_string(engine->loop_depth);
                if (engine->loop_kv_collapse_active()) {
                    disk_kv_mode_ += std::string("_kvc_") + engine->loop_kv_collapse_mode_name();
                }
            }
            if (!cfg_.kv_cache_dir.empty()) {
                std::error_code fsec;
                const uint64_t fsz = std::filesystem::file_size(model_path, fsec);
                disk_model_fp_ = DiskKvCache::make_model_fingerprint(served_model_id, served_arch, fsec ? 0ULL : fsz);
                engine->configure_disk_kv_cache(cfg_.kv_cache_dir, cfg_.kv_cache_max_gb, disk_model_fp_, disk_kv_mode_);
                printf("[OPTC-SERVER] Disk KV Cache: dir=%s max_gb=%zu fp=%s mode=%s\n",
                       cfg_.kv_cache_dir.c_str(), cfg_.kv_cache_max_gb, disk_model_fp_.c_str(), disk_kv_mode_.c_str());
            }
            if (!cfg_.thinkingless_path.empty()) {
                std::string tl_err;
                if (!engine->load_thinkingless_adapter(
                        cfg_.thinkingless_path, cfg_.thinkingless_scale, cfg_.thinkingless_effort_gate, tl_err)) {
                    throw std::runtime_error("Qwen4Runner: failed to load Thinkingless adapter: " + tl_err);
                }
            }
        };
        // Wave H (#2a): Automatic VRAM-safe cascade 8192 -> 4096 -> 2048 when --prefill-chunk is not explicitly forced
        try {
            while (true) {
                try {
                    init_engine_and_load(tc_chunk);
                    break;
                } catch (const std::runtime_error& e) {
#if defined(_WIN32)
                    if (fast_loader_streaming && fast_loader_) {
                        (void)fast_loader_->wait_streaming(/*defer_cleanup_async=*/false);
                        fast_loader_streaming = false;
                        // OverlappedJaneBootLoader is single-use once consumed; reset cleanly so
                        // fallback chunk retries via OptcCudaBulkUploader without stale IOCP state!
                        fast_loader_.reset();
                        use_z5_fast_boot = false;
                    }
#endif
                    reset_dmtp_preload();
                    drafter_dmtp.reset();
                    if (prefill_chunk_override == 0 && tc_chunk > 2048) {
                        const int next_chunk = (tc_chunk > 8192) ? 8192 : ((tc_chunk > 4096) ? 4096 : 2048);
                        printf("[OPTC-SERVER] VRAM tight at tc_chunk=%d (%s) -> auto-fallback to tc_chunk=%d\n",
                               tc_chunk, e.what(), next_chunk);
                        engine.reset();
                        tc_chunk = next_chunk;
                    } else {
                        throw;
                    }
                }
            }
        } catch (...) {
#if defined(_WIN32)
            if (fast_loader_streaming && fast_loader_) {
                (void)fast_loader_->wait_streaming(/*defer_cleanup_async=*/false);
                fast_loader_streaming = false;
            }
            fast_loader_.reset();
#endif
            reset_dmtp_preload();
            join_ple_preload();
            // tok_load_thread joined by caller TokThreadGuard on unwind
            throw;
        }
        // Wave Z5 (VSM #1): Overlap CPU tokenizer JSON parse with tail of NVMe->VRAM streaming, then wait!
        if (finish_tok_load) {
            finish_tok_load();
            finish_tok_load = nullptr;
        }
#if defined(_WIN32)
        if (fast_loader_streaming && fast_loader_) {
            const bool defer_cleanup = qwen4_async_boot_cleanup_enabled() && !smoke_test;
            const auto fb_stats = fast_loader_->wait_streaming(defer_cleanup);
            fast_loader_streaming = false;
            if (!defer_cleanup) {
                fast_loader_.reset();
            }
            if (fast_boot::boot_profile_enabled()) {
                printf("[OPTC-SERVER] Wave Z5 Overlapped IOCP Boot: %.2f GiB in %.1f ms (%.2f GB/s, mode=%s, pin=%.1fms, iocp=%.1fms, h2d_tail=%.1fms, cleanup=%.1fms%s, preread=%.2fGiB)\n",
                       fb_stats.total_bytes / (1024.0 * 1024.0 * 1024.0),
                       fb_stats.stream_ms,
                       (fb_stats.stream_ms > 0.0) ? (fb_stats.total_bytes / (fb_stats.stream_ms * 1e6)) : 0.0,
                       fast_boot::boot_io_mode_name(fb_stats.chosen_mode),
                       fb_stats.pin_alloc_ms,
                       fb_stats.iocp_ms,
                       fb_stats.h2d_tail_ms,
                       fb_stats.cleanup_ms,
                       defer_cleanup ? "(async)" : "",
                       fb_stats.preread_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        } else {
            fast_loader_.reset();
        }
#endif
        if (engine->loop_enabled()) {
            const auto ls = engine->loop_adapter_summary();
            const double loop_w_mib = ls.weight_vram_bytes / (1024.0 * 1024.0);
            const double loop_s_mib = ls.scratch_vram_bytes / (1024.0 * 1024.0);
            printf("[OPTC-SERVER] LoopAdapter: dir=%s depth=%d core=[%d..%d) VRAM=%.2f MiB (weights=%.2f + scratch=%.2f, gdn_slots=%zu, qsa_slots=%zu)\n",
                   ls.resolved_dir.c_str(),
                   engine->loop_depth,
                   ls.core_start, ls.core_end,
                   loop_w_mib + loop_s_mib, loop_w_mib, loop_s_mib,
                   engine->gdn_s_count(),
                   engine->qsa_k_pages_count());
        }
        printf("[OPTC-SERVER] Wave 8B/10/H Opts: tc_chunk=%d gdn_tsub=%d gdn_ws_T=%d gdn_dv16=%d gdn_st1_fp16=%d skip_head=%d idx_group=%d hc_2t=%d hc_2t_mask=0x%llx hc_2t_dec_only=%d dense_dec_2t=%d dense_bf16_act=%d lsa_idx=%d defect_idx=%d\n",
               tc_chunk,
               kernels::optc_gdn_prefill_tsub(),
               engine->gdn_tc_ws_max_T,
               kernels::optc_gdn_st2_dv16_2cta() ? 1 : 0,
               kernels::optc_gdn_st1_fp16_accum() ? 1 : 0,
               engine->use_prefill_skip_head ? 1 : 0,
               engine->prefill_idx_group,
               engine->hc_nvfp4_two_term ? 1 : 0,
               static_cast<unsigned long long>(engine->hc_nvfp4_2t_mask),
               engine->hc_nvfp4_2t_decode_only ? 1 : 0,
               engine->mxf4_dense_decode_2t ? 1 : 0,
               kernels::optc_use_mxf4_dense_bf16_act() ? 1 : 0,
               engine->use_lsa_indexer ? 1 : 0,
               engine->use_defect_kidx_z2 ? 1 : 0);
        sampled_topk_buf.init();
        bool defer_ple_bg_warm = !drafter_dmtp_path.empty();
        // Track A A9: Low-RAM (<128 MB) Zipf-Pinned PLE mode (CLI --ple-low-ram / --no-ple-low-ram has highest precedence!)
        auto parse_env_bool_q4 = [](const char* v) noexcept -> bool {
            if (!v || !*v) return false;
            if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
            if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
            return true;
        };
        const char* low_ram_env = std::getenv("OPTC_PLE_LOW_RAM");
        const bool env_low_ram_set = (low_ram_env != nullptr && *low_ram_env != '\0');
        const bool env_low_ram_on  = env_low_ram_set && parse_env_bool_q4(low_ram_env);
        size_t env_cache_mb = 0;
        if (const char* cm = std::getenv("OPTC_PLE_CACHE_MB")) {
            if (*cm) {
                const long long parsed = std::strtoll(cm, nullptr, 10);
                if (parsed >= 16) env_cache_mb = static_cast<size_t>(parsed);
            }
        }
        const size_t req_cache_mb = (cfg_.ple_cache_mb > 0) ? cfg_.ple_cache_mb : env_cache_mb;
        const uint64_t host_phys_ram = q4::detect_host_total_ram_bytes();
        const bool auto_low_ram = (host_phys_ram > 0ULL) && (host_phys_ram <= (28ULL << 30));
        const bool low_ram_ple = cfg_.ple_low_ram_explicit
            ? cfg_.ple_low_ram
            : (env_low_ram_set ? env_low_ram_on : (auto_low_ram || (req_cache_mb > 0 && req_cache_mb <= 128)));
        const size_t low_ram_budget_mb = (req_cache_mb > 0) ? req_cache_mb : 96ULL; // Strictly <128 MB default!

        auto build_qwen4_zipf_seed = [&]() -> std::pair<std::vector<int32_t>, std::vector<int32_t>> {
            std::vector<int32_t> hot_toks;
            const int V_loc = engine->rt.shape.vocab_size;
            hot_toks.reserve(256);
            for (int32_t t = 0; t < 128 && t < V_loc; ++t) hot_toks.push_back(t);
            static const char* kCommonPieces[] = {
                " ", "\n", "\n\n", ".", ",", ":", ";", "(", ")", "[", "]", "{", "}", "=", "==",
                " the", " a", " to", " of", " and", " in", " is", " for", " that", " with",
                " def", " return", " if", " else", " self", " import", " class", " int", " const",
                "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "\"", "'", "/", "-", "_", "+"
            };
            if (tok_) {
                for (const char* s : kCommonPieces) {
                    const auto ids = tok_->encode(s);
                    for (int32_t id : ids) {
                        if (id >= 0 && id < V_loc) hot_toks.push_back(id);
                    }
                }
            }
            std::sort(hot_toks.begin(), hot_toks.end());
            hot_toks.erase(std::unique(hot_toks.begin(), hot_toks.end()), hot_toks.end());
            if (hot_toks.size() > 256) hot_toks.resize(256);
            std::vector<int32_t> hot_prev;
            hot_prev.push_back(engine->host_ple->params().eos);
            for (size_t i = 0; i < hot_toks.size() && i < 64; ++i) hot_prev.push_back(hot_toks[i]);
            return {std::move(hot_toks), std::move(hot_prev)};
        };

        if (!ple_df11_path.empty()) {
            auto t_ple0 = std::chrono::steady_clock::now();
            join_ple_preload();
            if (preloaded_ple_err) std::rethrow_exception(preloaded_ple_err);
            const bool has_hot_tier = preloaded_ple_df11 && preloaded_ple_df11->has_zipf_hot_tier();
            // Suppress full 16 GiB mmap warming in low-RAM OR Zipf-Hot tiered mode (avoids 16 GiB OS page-cache bloat!)
            if (low_ram_ple || has_hot_tier) defer_ple_bg_warm = false;
            engine->attach_preloaded_host_ple_df11(
                std::move(preloaded_ple_df11), ple_vram_cache_mb, /*start_bg_warm=*/(!low_ram_ple && !has_hot_tier && !defer_ple_bg_warm));
            if (has_hot_tier) {
                const size_t dyn_mb = low_ram_ple ? low_ram_budget_mb : ((req_cache_mb > 0) ? req_cache_mb : 256ULL);
                engine->host_ple->enable_host_zipf_cache(dyn_mb << 20, /*try_mlock=*/low_ram_ple);
            } else if (low_ram_ple) {
                engine->host_ple->enable_host_zipf_cache(low_ram_budget_mb << 20, /*try_mlock=*/true);
            }
            auto t_ple1 = std::chrono::steady_clock::now();
            const double ple_wait_s = std::chrono::duration<double>(t_ple1 - t_ple0).count();
            const double ple_ram_gib = static_cast<double>(engine->host_ple->df11_resident_bytes()) / (1024.0 * 1024.0 * 1024.0);
            printf("[OPTC-SERVER] Attached Host-RAM PLE (%s, mode=%s, ram=%.2f GiB, wait=%.3fs, bg_open=%.3fs, scale=%.6f, anchor_prefetch=%d)\n",
                   ple_df11_path.c_str(),
                   has_hot_tier ? "DF11-FP8-zipf-hot-tiered"
                       : ((low_ram_ple && engine->host_ple->is_df11_mmap()) ? "DF11-FP8-lowram-zipf"
                       : (engine->host_ple->is_df11_mmap() ? "DF11-FP8-mmap+bgwarm"
                       : (low_ram_ple ? "DF11-FP8-resident+zipf" : "DF11-FP8-lossless"))),
                   ple_ram_gib, ple_wait_s, ple_bg_load_s, engine->host_ple->params().weight_scale,
                   engine->use_ple_anchor_prefetch ? 1 : 0);
            if (engine->host_ple->has_zipf_hot_tier()) {
                printf("[OPTC-SERVER] Loaded Zipf-Hot PLE Tier '%s': %zu rows (%.1f MiB) in %.1f ms (0-ULP lossless)\n",
                       ple_hot_path.c_str(),
                       engine->host_ple->zipf_hot_rows(),
                       static_cast<double>(engine->host_ple->zipf_hot_allocated_bytes()) / (1024.0 * 1024.0),
                       engine->host_ple->zipf_hot_load_ms());
            }
            if (engine->host_ple->has_host_zipf_cache()) {
                printf("[OPTC-SERVER] Enabled Low-RAM PLE Zipf-Pinned Host Cache: %.1f MiB (%zu rows, mlock=%d)\n",
                       static_cast<double>(engine->host_ple->host_zipf_allocated_bytes()) / (1024.0 * 1024.0),
                       engine->host_ple->host_zipf_capacity_rows(),
                       engine->host_ple->host_zipf_mlocked() ? 1 : 0);
            }
            if (engine->host_ple->has_vram_cache()) {
                printf("[OPTC-SERVER] Enabled PLE VRAM Zipf Cache: %.1f MiB (%zu slots, %zu 2-way sets)\n",
                       static_cast<double>(engine->host_ple->vram_cache().vram_bytes()) / (1024.0 * 1024.0),
                       engine->host_ple->vram_cache().total_slots(),
                       engine->host_ple->vram_cache().num_sets());
            }
        } else if (!ple_path.empty()) {
            engine->attach_host_ple(ple_path, ple_int4);
            if (low_ram_ple && !ple_int4) {
                engine->host_ple->enable_host_zipf_cache(low_ram_budget_mb << 20, /*try_mlock=*/true);
            }
            if (ple_vram_cache_mb > 0) {
                engine->enable_ple_vram_cache(ple_vram_cache_mb);
            }
            printf("[OPTC-SERVER] Attached Host-RAM PLE (%s, mode=%s, scale=%.6f, anchor_prefetch=%d)\n",
                   ple_path.c_str(), ple_int4 ? "INT4-resident" : (low_ram_ple ? "FP8-lowram-zipf" : "FP8-mmap"),
                   engine->host_ple->params().weight_scale,
                   engine->use_ple_anchor_prefetch ? 1 : 0);
            if (engine->host_ple->has_host_zipf_cache()) {
                printf("[OPTC-SERVER] Enabled Low-RAM PLE Zipf-Pinned Host Cache: %.1f MiB (%zu rows, mlock=%d)\n",
                       static_cast<double>(engine->host_ple->host_zipf_allocated_bytes()) / (1024.0 * 1024.0),
                       engine->host_ple->host_zipf_capacity_rows(),
                       engine->host_ple->host_zipf_mlocked() ? 1 : 0);
            }
            if (engine->host_ple->has_vram_cache()) {
                printf("[OPTC-SERVER] Enabled PLE VRAM Zipf Cache: %.1f MiB (%zu slots, %zu 2-way sets)\n",
                       static_cast<double>(engine->host_ple->vram_cache().vram_bytes()) / (1024.0 * 1024.0),
                       engine->host_ple->vram_cache().total_slots(),
                       engine->host_ple->vram_cache().num_sets());
            }
        }

        // Load Wave 8C M3-SoloSpec-MoE adapter if requested (can coexist with V3-AR for `--solospec-mode auto`!)
        if (!solospec_lora_path.empty()) {
            solospec = SoloSpecM3Adapter::create();
            solospec->load_optc_lora(solospec_lora_path, engine->rt.shape);
            solospec_use_litetree = solospec_litetree_explicit
                ? (solospec_litetree_opt && solospec->litetree_loaded() && solospec->litetree_gpu_loaded())
                : (solospec->litetree_loaded() && solospec->litetree_gpu_loaded());
            if (solospec_litetree_explicit && solospec_litetree_opt && !solospec_use_litetree) {
                printf("[OPTC-SERVER] Warning: --solospec-litetree requested but checkpoint has no LiteTree head -> using marginal scores\n");
            }
            solospec_bd = std::max(2, std::min({solospec->block_size, 15, std::max(2, engine->max_batch_cap - 17)}));
            solospec_2p_tree_size = spec_tree_size_explicit
                ? std::max(4, std::min(spec_tree_size, kTreeVerifyMaxNodes))
                : kTreeVerifyMaxNodes;
            solospec_use_sam = !no_sam;
            if (solospec_use_sam) {
                const int want_k = sam_max_k_explicit ? sam_max_k : (sam_k_explicit ? sam_k : 31);
                solospec_sam_max_k = std::max(1, std::min({want_k, 63, engine->spec_T_cap - 1}));
                solospec_sam_min_match = sam_prefix_min_match_explicit
                    ? sam_prefix_min_match
                    : (sam_min_match_explicit ? sam_min_match : 6);
            }
        }

        const bool has_modern_spec = (!drafter_v3_path.empty() || !drafter_dmtp_path.empty() || solospec != nullptr);
        if (has_modern_spec) {
            int max_flat_verify_T = 0;
            int max_tree_graph_T  = 0;
            int max_ingest_tc     = 0;

            if (!drafter_dmtp_path.empty()) {
                auto t_dr0 = std::chrono::steady_clock::now();
                double dmtp_wait_ms = 0.0;
                if (use_z5_fast_boot && drafter_dmtp != nullptr) {
                    // Wave Z5 (VSM #1): DMTP weights ALREADY streamed in zero-copy IOCP pass — single 128 KB D2H OOV finalize!
                    drafter_dmtp->finalize_preloaded_oov(engine->st_main);
                    auto t_dr1 = std::chrono::steady_clock::now();
                    dmtp_wait_ms = std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
                    dmtp_bg_load_ms = dmtp_wait_ms;
                } else if (dmtp_preload_thread.joinable()) {
                    dmtp_preload_thread.join();
                    if (dmtp_load_stream != nullptr) {
                        cudaStreamDestroy(dmtp_load_stream);
                        dmtp_load_stream = nullptr;
                    }
                    if (dmtp_preload_err) std::rethrow_exception(dmtp_preload_err);
                    auto t_dr1 = std::chrono::steady_clock::now();
                    dmtp_wait_ms = std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
                } else {
                    drafter_dmtp = OptcDmtpDrafter::create();
                    drafter_dmtp->load(
                        drafter_dmtp_path, max_ctx,
                        engine->embed_weight_device(),
                        engine->lm_head_int6_view(),
                        engine->st_main,
                        /*use_full_layer_fp8=*/true,
                        /*verify_checksum=*/false);
                    auto t_dr1 = std::chrono::steady_clock::now();
                    dmtp_wait_ms = std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
                    dmtp_bg_load_ms = dmtp_wait_ms;
                }
                // Start DF11 mmap background warming now (suppressed in Low-RAM or Zipf-Hot tiered mode so we never fault 16 GiB!)
                if (!low_ram_ple && defer_ple_bg_warm && engine->host_ple &&
                    engine->host_ple->is_df11_mmap() && !engine->host_ple->has_zipf_hot_tier()) {
                    engine->host_ple->start_background_df11_warm();
                    defer_ple_bg_warm = false;
                }
                auto t_dg0 = std::chrono::steady_clock::now();
                if (drafter_dmtp->has_target_layer_ids &&
                    drafter_dmtp->target_layer_ids != engine->tap_layers) {
                    engine->set_tap_config(drafter_dmtp->target_layer_ids, /*attn_gr=*/true);
                }
                drafter_dmtp->bind_target_vb1_embed(*engine);
                dmtp_io.init(engine->rt.shape.hidden_size, engine->max_batch_cap, drafter_dmtp->dmtp_block_size);
                dmtp_spec_while.init();
                const bool dmtp_tail_overlap_y2 = dmtp::tail_draft_overlap_y2_enabled() && dmtp_overlap_commit_enabled();
                dmtp_io.capture_draft_graph(
                    *drafter_dmtp, engine->st_main,
                    dmtp_overlap_commit_enabled(),
                    dmtp::dmtp_ingraph_mtp_ingest_enabled(),
                    dmtp_tree_mode_enabled(),
                    dmtp_tail_overlap_y2);
                drafter_dmtp->reset_state(engine->st_main);
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                auto t_dr2 = std::chrono::steady_clock::now();
                printf("[OPTC-SERVER] Wave T1 DMTP timing: wait=%.1f ms (bg_load=%.1f ms) draft_graph=%.1f ms\n",
                       dmtp_wait_ms, dmtp_bg_load_ms,
                       std::chrono::duration<double, std::milli>(t_dr2 - t_dg0).count());

                if (dmtp_tree_mode_enabled()) {
                    max_tree_graph_T = std::max(max_tree_graph_T, TreeVerifyPlan::pack_bucket_4(dmtp_tree_size(), kTreeVerifyMaxNodes));
                }

                // Wave Y3 (Goal 1a): Install read-only target-tail `st_aux` speculative hook BEFORE verify graph capture!
                if (dmtp_tail_overlap_y2) {
                    dmtp_tail_hook_max_T = std::min(
                        OptcDmtpDrafter::tail_spec_max_T(),
                        std::max(drafter_dmtp->dmtp_block_size, max_tree_graph_T));
                    OptcDmtpDrafter* dr_raw = drafter_dmtp.get();
                    const int cap_T = dmtp_tail_hook_max_T;
                    engine->set_tail_draft_hook(
                        [dr_raw, cap_T](const __nv_bfloat16* dTapBuf, const __nv_bfloat16* dX, int T, cudaStream_t st_aux) {
                            if (T > 0 && T <= cap_T) {
                                dr_raw->tail_spec_precompute(dTapBuf, dX, T, st_aux);
                            }
                        },
                        dmtp_tail_hook_max_T);
                } else {
                    dmtp_tail_hook_max_T = 0;
                    engine->set_tail_draft_hook(nullptr, 0);
                }

                dmtp_use_sam = !no_sam;
                const int want_dmtp_sam_k = sam_max_k_explicit ? sam_max_k : (sam_k_explicit ? sam_k : 63);
                dmtp_sam_max_k = std::max(1, std::min({want_dmtp_sam_k, 63, engine->spec_T_cap - 1}));
                dmtp_sam_min_match = sam_min_match_explicit
                    ? sam_min_match
                    : (sam_prefix_min_match_explicit ? sam_prefix_min_match : 8);
                spec_ctrl_.set_config(make_qwen4_bayesian_cfg(dmtp_sam_min_match, sam_min_match_explicit));
                spec_ctrl_.reset();
            }
            if (!drafter_v3_path.empty()) {
                drafter_v3 = RollingKvArDrafterV3::create();
                drafter_v3->use_gpu_tree = v3_gpu_tree;
                const int v3_max_evict = std::max(256, std::min(2048, (max_ctx + 255) / 256 + 64));
                drafter_v3->load_optc(*engine, drafter_v3_path, /*verify=*/true, v3_max_evict);

                v3_use_sam = !no_sam;
                if (!sam_max_k_explicit && sam_k_explicit) sam_max_k = sam_k;
                sam_max_k    = std::max(1, std::min({sam_max_k, 63, engine->spec_T_cap - 1}));
                v3_max_nodes = std::max(4, std::min(v3_max_nodes, kTreeVerifyMaxNodes));
                v3_max_depth = std::max(1, std::min(v3_max_depth, kTreeVerifyMaxNodes - 1));
                v3_min_k     = std::max(1, std::min(v3_min_k, v3_max_depth));

                const bool v3_archb_eligible = (drafter_v3->n_layers == 1) &&
                                               drafter_v3->can_use_archb_fast(1) &&
                                               drafter_v3->can_use_archb_head() &&
                                               drafter_v3->can_use_fast_chain();
                v3_use_archb_chain = v3_archb_eligible && v3_archb_chain_env;
                if (v3_use_archb_chain) {
                    v3_archb_depth = std::max(1, std::min({v3_archb_depth, v3::kMaxFastChainDepth, engine->spec_T_cap - 1}));
                }

                max_flat_verify_T = std::max(max_flat_verify_T,
                    std::min(std::max({13, (v3_use_sam ? sam_max_k : 0) + 1, v3_use_archb_chain ? (v3_archb_depth + 1) : 0}), engine->spec_T_cap));
                max_tree_graph_T = std::max(max_tree_graph_T, std::max(16, v3_max_nodes));
            }
            if (solospec) {
                if (solospec_use_sam) {
                    max_flat_verify_T = std::max(max_flat_verify_T,
                        std::min(solospec_sam_max_k + 1, engine->spec_T_cap));
                }
                if (solospec_mode == "2p_tree32") {
                    max_tree_graph_T = std::max(max_tree_graph_T, solospec_2p_tree_size);
                }
            }

            if (!engine->cold_kv_blocks_graph()) {
                auto t_cg0 = std::chrono::steady_clock::now();
                const bool eager_all_graphs = smoke_test || optc_env_bool("OPTC_EAGER_ALL_GRAPHS", false);
                // Wave Z6-4 (E3): Capture hot core verify buckets eagerly (`T=2..8` + `T=16`),
                // deferring intermediate `T=9..15` to the idle background capture thread (-65 ms boot!).
                const int eager_max_t = std::max(2, optc_env_int("OPTC_EAGER_VERIFY_MAX_T", 8));
                engine->capture_decode_graph(1);
                for (int vt = 2; vt <= max_flat_verify_T; ++vt) {
                    if (eager_all_graphs || vt <= eager_max_t) {
                        engine->capture_spec_verify_graph(vt);
                    } else {
                        deferred_spec_verify_buckets.push_back(vt);
                    }
                }
                if (drafter_dmtp) {
                    // Hot core buckets captured eagerly (T=2..eager_max_t + T=16); intermediate/wide buckets
                    // (T=9..15, 20, 32, 48, 64) are captured cleanly in the idle background warmup thread right after Listening!
                    static constexpr int kDmtpVerifyBucketsB8[]  = {2, 3, 4, 5, 6, 7, 8, 16, 20, 32, 48, 64};
                    static constexpr int kDmtpVerifyBucketsB16[] = {2, 3, 4, 5, 6, 7, 8, 16, 9, 10, 11, 12, 13, 14, 15, 20, 32, 48, 64};
                    const bool wide_dmtp = (drafter_dmtp->dmtp_block_size > dmtp::kDmtpBlock);
                    const int* bkts = wide_dmtp ? kDmtpVerifyBucketsB16 : kDmtpVerifyBucketsB8;
                    const size_t n_bkts = wide_dmtp
                        ? (sizeof(kDmtpVerifyBucketsB16) / sizeof(kDmtpVerifyBucketsB16[0]))
                        : (sizeof(kDmtpVerifyBucketsB8)  / sizeof(kDmtpVerifyBucketsB8[0]));
                    for (size_t bi = 0; bi < n_bkts; ++bi) {
                        const int tb = bkts[bi];
                        if (tb <= engine->spec_T_cap && !engine->has_spec_verify_graph(tb)) {
                            if (eager_all_graphs || tb <= eager_max_t || (wide_dmtp && tb == 16)) {
                                engine->capture_spec_verify_graph(tb);
                            } else if (std::find(deferred_spec_verify_buckets.begin(),
                                                 deferred_spec_verify_buckets.end(), tb) == deferred_spec_verify_buckets.end()) {
                                deferred_spec_verify_buckets.push_back(tb);
                            }
                        }
                    }
                }
                // Track B B2.2 + B2.4: Tree Verify now supports K8V8, K4V4+Tail, AND A3 DEFECT+Tail!
                // Capture T=6 alongside {4, 8, 12, 16} so Same-T Iso-Route Swap (`k_use=5`) has 0 padding!
                if (max_tree_graph_T >= 4) {
                    static constexpr int kTreeBuckets[] = {4, 6, 8, 12, 16, 20, 24, 28, 32};
                    for (int tb : kTreeBuckets) {
                        if (tb > max_tree_graph_T) break;
                        if (eager_all_graphs || tb <= 16) {
                            engine->capture_tree_verify_graph(tb);
                        } else {
                            deferred_tree_verify_buckets.push_back(tb);
                        }
                    }
                }
                if (solospec) {
                    engine->set_solospec_adapter(solospec.get());
                    engine->tidar_verifier_reuse    = true;
                    engine->tidar_draft_shared_topk = solospec_shared_topk;
                    if (solospec_mode == "1p_duallane" || solospec_mode == "auto") {
                        engine->capture_solospec_duallane_tree_graph(16, solospec_bd, /*sparse_mode=*/false, solospec_attn_mode);
                        engine->capture_solospec_duallane_tree_graph(16, solospec_bd, /*sparse_mode=*/true,  solospec_attn_mode);
                    }
                    if (solospec_mode == "2p_tree32") {
                        engine->capture_tidar_graph(1, solospec_bd, /*sparse_mode=*/false);
                        engine->capture_tidar_graph(1, solospec_bd, /*sparse_mode=*/true);
                    }
                    engine->set_solospec_adapter(nullptr);
                }
                auto t_cg1 = std::chrono::steady_clock::now();
                printf("[OPTC-SERVER] Wave T1 Verify Graphs: eager=%zu deferred=%zu captured in %.1f ms\n",
                       engine->spec_verify_graph_count(),
                       deferred_spec_verify_buckets.size() + deferred_tree_verify_buckets.size(),
                       std::chrono::duration<double, std::milli>(t_cg1 - t_cg0).count());
            }

            if (drafter_dmtp) {
                const char* bkt_str = (drafter_dmtp->dmtp_block_size > dmtp::kDmtpBlock)
                    ? "[2..16,20,32,48,64]" : "[2..8,16,20,32,48,64]";
                printf("[OPTC-SERVER] OptcDmtpDrafter: %s (arch=optc_dmtp_v1 MTP-T1+%dL-DMTP B=%d K=%d H=%d Vd=%d full_fp8=%d kv_cap=%d taps=[%d,%d,%d,%d,%d] VRAM=%.2f MiB tap_cap=%d)\n",
                       drafter_dmtp_path.c_str(), drafter_dmtp->dmtp_num_layers,
                       drafter_dmtp->dmtp_block_size, drafter_dmtp->dmtp_total_drafts,
                       drafter_dmtp->H, drafter_dmtp->has_draft_head ? drafter_dmtp->draft_vocab_size : drafter_dmtp->vocab_size,
                       drafter_dmtp->dmtp_full_fp8 ? 1 : 0, drafter_dmtp->max_ctx,
                       drafter_dmtp->target_layer_ids[0], drafter_dmtp->target_layer_ids[1],
                       drafter_dmtp->target_layer_ids[2], drafter_dmtp->target_layer_ids[3],
                       drafter_dmtp->target_layer_ids[4],
                       drafter_dmtp->vram_bytes() / (1024.0 * 1024.0),
                       engine->tap_buf_cap);
                printf("[OPTC-SERVER] OptcDmtpDrafter Config: draft_graph=%s mapped_io=%d overlap_commit=%d ingraph_mtp=%d single_sync=%d async_commit=%d eager_draft=%d mtp_y1=%d tail_y2=%d(maxT=%d) async_snap_z8=%d aux_overlap=%d tail_win=%d kv_only=%d spec_conf=%.2f/%d/g%.2f/greedy=%d adaptive_b=%d(b8_graph=%d,hi=%.2f,lo=%.2f) tree=%d(N=%d,min_u=%.2f) sam=%s(max_k=%d,min_match=%d,tail_ext=%d@%.2f) verify_buckets=%s loop_depth=%d\n",
                       dmtp_io.draft_graph ? "ON" : "OFF",
                       dmtp_io.mapped_io_captured ? 1 : 0,
                       dmtp_overlap_commit_enabled() ? 1 : 0,
                       dmtp_io.ingraph_mtp_captured ? 1 : 0,
                       verify_single_sync_enabled() ? 1 : 0,
                       dmtp_async_commit_enabled() ? 1 : 0,
                       (dmtp_overlap_commit_enabled() && dmtp_eager_draft_launch_enabled()) ? 1 : 0,
                       dmtp::mtp_fast_dispatch_y1_enabled() ? 1 : 0,
                       dmtp_io.tail_overlap_captured ? 1 : 0, dmtp_tail_hook_max_T,
                       dmtp::z8_async_snap_enabled() ? 1 : 0,
                       drafter_dmtp->aux_overlap_enabled ? 1 : 0,
                       dmtp::dmtp_prefill_tail_window(),
                       dmtp::dmtp_kv_only_prefill_enabled() ? 1 : 0,
                       dmtp_spec_conf_tau(drafter_dmtp->dmtp_block_size), dmtp_spec_conf_kmin(), dmtp_spec_conf_gamma(),
                       dmtp_spec_conf_greedy_active_for(drafter_dmtp->dmtp_total_drafts) ? 1 : 0,
                       (drafter_dmtp->dmtp_block_size > dmtp::kDmtpBlock && dmtp_adaptive_b_enabled()) ? 1 : 0,
                       dmtp_io.adaptive_b8_captured ? 1 : 0, dmtp_adaptive_b_hi(), dmtp_adaptive_b_lo(),
                       dmtp_tree_mode_enabled() ? 1 : 0, dmtp_tree_size(), dmtp_tree_min_uncert(),
                       dmtp_use_sam ? "ON" : "OFF", dmtp_sam_max_k, dmtp_sam_min_match,
                       dmtp_sam_tail_ext_enabled() ? 1 : 0, dmtp_sam_tail_tau(), bkt_str, engine->loop_depth);
            }
            if (drafter_v3) {
                max_ingest_tc = std::min(std::max({16, v3_max_nodes, max_flat_verify_T}), v3::kMaxGraphedIngest);
                drafter_v3->capture_step_graphs(engine->embed_tokens, engine->st_main);
                for (int tc = 1; tc <= max_ingest_tc; ++tc) {
                    drafter_v3->capture_ingest_body_graph(tc, engine->st_main);
                }
                if (drafter_v3->use_gpu_tree) {
                    drafter_v3->capture_gpu_tree_graph(v3_max_depth, v3_beam_width, engine->embed_tokens, engine->st_main);
                    if (solospec && solospec_supertree &&
                        (solospec_supertree_depth != v3_max_depth || v3_beam_width != 4)) {
                        drafter_v3->capture_gpu_tree_graph(solospec_supertree_depth, 4, engine->embed_tokens, engine->st_main);
                    }
                }
                if (v3_use_archb_chain) {
                    drafter_v3->capture_fast_chain_graph(v3_archb_depth, engine->embed_tokens, engine->st_main, /*has_oov=*/false);
                    if (drafter_v3->copy_head_enabled()) {
                        drafter_v3->capture_fast_chain_graph(v3_archb_depth, engine->embed_tokens, engine->st_main, /*has_oov=*/true);
                    }
                }
            }

            auto tl1 = std::chrono::steady_clock::now();
            printf("[OPTC-SERVER] Loaded OptcEngine (%s, %dL, V=%d, max_ctx=%d, tc_chunk=%d, k8v8_only=%d, k4v4_only=%d) in %.1f ms (%.2f MiB arena used)\n",
                   shape.name.c_str(), shape.n_layers, shape.vocab_size, max_ctx, tc_chunk,
                   engine->k8v8_only_kv ? 1 : 0, engine->k4v4_only_kv ? 1 : 0,
                   std::chrono::duration<double, std::milli>(tl1 - tl0).count(),
                   engine->rt.arena.used_bytes() / (1024.0 * 1024.0));
            if (drafter_dmtp) {
                const char* bkt_str = (drafter_dmtp->dmtp_block_size > dmtp::kDmtpBlock)
                    ? "[2..16,20,32,48,64]" : "[2..8,16,20,32,48,64]";
                printf("[OPTC-SERVER] OptcDmtpDrafter: %s (arch=optc_dmtp_v1 MTP-T1+%dL-DMTP B=%d K=%d H=%d Vd=%d full_fp8=%d kv_cap=%d taps=[%d,%d,%d,%d,%d] VRAM=%.2f MiB tap_cap=%d)\n",
                       drafter_dmtp_path.c_str(), drafter_dmtp->dmtp_num_layers,
                       drafter_dmtp->dmtp_block_size, drafter_dmtp->dmtp_total_drafts,
                       drafter_dmtp->H, drafter_dmtp->has_draft_head ? drafter_dmtp->draft_vocab_size : drafter_dmtp->vocab_size,
                       drafter_dmtp->dmtp_full_fp8 ? 1 : 0, drafter_dmtp->max_ctx,
                       drafter_dmtp->target_layer_ids[0], drafter_dmtp->target_layer_ids[1],
                       drafter_dmtp->target_layer_ids[2], drafter_dmtp->target_layer_ids[3],
                       drafter_dmtp->target_layer_ids[4],
                       drafter_dmtp->vram_bytes() / (1024.0 * 1024.0),
                       engine->tap_buf_cap);
                printf("[OPTC-SERVER] OptcDmtpDrafter Config: draft_graph=%s mapped_io=%d overlap_commit=%d ingraph_mtp=%d single_sync=%d async_commit=%d eager_draft=%d mtp_y1=%d tail_y2=%d(maxT=%d) async_snap_z8=%d aux_overlap=%d tail_win=%d kv_only=%d spec_conf=%.2f/%d/g%.2f/greedy=%d adaptive_b=%d(b8_graph=%d,hi=%.2f,lo=%.2f) tree=%d(N=%d,min_u=%.2f) sam=%s(max_k=%d,min_match=%d,tail_ext=%d@%.2f) verify_buckets=%s loop_depth=%d\n",
                       dmtp_io.draft_graph ? "ON" : "OFF",
                       dmtp_io.mapped_io_captured ? 1 : 0,
                       dmtp_overlap_commit_enabled() ? 1 : 0,
                       dmtp_io.ingraph_mtp_captured ? 1 : 0,
                       verify_single_sync_enabled() ? 1 : 0,
                       dmtp_async_commit_enabled() ? 1 : 0,
                       (dmtp_overlap_commit_enabled() && dmtp_eager_draft_launch_enabled()) ? 1 : 0,
                       dmtp::mtp_fast_dispatch_y1_enabled() ? 1 : 0,
                       dmtp_io.tail_overlap_captured ? 1 : 0, dmtp_tail_hook_max_T,
                       dmtp::z8_async_snap_enabled() ? 1 : 0,
                       drafter_dmtp->aux_overlap_enabled ? 1 : 0,
                       dmtp::dmtp_prefill_tail_window(),
                       dmtp::dmtp_kv_only_prefill_enabled() ? 1 : 0,
                       dmtp_spec_conf_tau(drafter_dmtp->dmtp_block_size), dmtp_spec_conf_kmin(), dmtp_spec_conf_gamma(),
                       dmtp_spec_conf_greedy_active_for(drafter_dmtp->dmtp_total_drafts) ? 1 : 0,
                       (drafter_dmtp->dmtp_block_size > dmtp::kDmtpBlock && dmtp_adaptive_b_enabled()) ? 1 : 0,
                       dmtp_io.adaptive_b8_captured ? 1 : 0, dmtp_adaptive_b_hi(), dmtp_adaptive_b_lo(),
                       dmtp_tree_mode_enabled() ? 1 : 0, dmtp_tree_size(), dmtp_tree_min_uncert(),
                       dmtp_use_sam ? "ON" : "OFF", dmtp_sam_max_k, dmtp_sam_min_match,
                       dmtp_sam_tail_ext_enabled() ? 1 : 0, dmtp_sam_tail_tau(), bkt_str, engine->loop_depth);
            }
            if (drafter_v3) {
                printf("[OPTC-SERVER] DrafterV3: %s (arch=%s v%d nL=%d H=%d inter=%d %dQ/%dKV fmt=%s Vd=%d copy=%d(R=%d) taps=[%d,%d,%d,%d,%d] mode=%s)\n",
                       drafter_v3_path.c_str(), drafter_v3->arch.c_str(), drafter_v3->version, drafter_v3->n_layers,
                       drafter_v3->H, drafter_v3->inter_size, drafter_v3->n_q, drafter_v3->n_kv,
                       v3::linear_fmt_name(drafter_v3->weight_fmt), drafter_v3->draft_vocab_size,
                       drafter_v3->use_copy_head, drafter_v3->copy_rank,
                       drafter_v3->tap_layers[0], drafter_v3->tap_layers[1], drafter_v3->tap_layers[2],
                       drafter_v3->tap_layers[3], drafter_v3->tap_layers[4], drafter_v3->tap_mode.c_str());
                printf("[OPTC-SERVER] DrafterV3 Config: gpu_tree=%d overlap_ingest=%d fresh_kv=%d archb_chain=%d(depth=%d,stoch=%d) max_depth=%d beam=%d tree_size=%d conf=%.2f sam=%s(max_k=%d) greedy_only=%d | graphs: flat=2..%d tree=4..%d(step4) ingest=1..%d\n",
                       drafter_v3->use_gpu_tree ? 1 : 0, v3_overlap_ingest ? 1 : 0,
                       v3_fresh_kv_enabled() ? 1 : 0,
                       v3_use_archb_chain ? 1 : 0, v3_archb_depth, v3_stoch_chain ? 1 : 0,
                       v3_max_depth, v3_beam_width, v3_max_nodes, v3_conf_thresh,
                       v3_use_sam ? "ON" : "OFF", sam_max_k, v3_greedy_only ? 1 : 0,
                       max_flat_verify_T, max_tree_graph_T, max_ingest_tc);
            }
            if (solospec) {
                int n_qsa_f = 0, n_gdn_f = 0;
                solospec->fused_layer_counts(n_gdn_f, n_qsa_f);
                printf("[OPTC-SERVER] SoloSpecM3: %s (r=%d alpha=%.1f scale=%.2f blk=%d B_d=%d projs=%d fused=%dG/%dQ exit_layer=%d bridge_mlp=%d VRAM=%.2f MiB W8C2=%d/%d)\n",
                       solospec_lora_path.c_str(), solospec->lora_rank, solospec->lora_alpha, solospec->lora_scale,
                       solospec->block_size, solospec_bd, solospec->num_loaded_projs, n_gdn_f, n_qsa_f,
                       solospec->exit_layer, solospec->bridge_mlp_dim,
                       solospec->vram_bytes() / (1024.0 * 1024.0),
                       optc_use_w8c2_lora() ? 1 : 0, optc_use_w8c2_tail() ? 1 : 0);
                printf("[OPTC-SERVER] SoloSpecM3 Config: mode=%s min_ctx=%d attn_mode=%d(%s) litetree=%s(loaded=%d) soft_carry=%d shared_topk=%d 2p_tree=%d supertree=%s(D=%d,alpha=%.2f) sam=%s(max_k=%d,min_match=%d) sampled_t_gt_0=%s\n",
                       solospec_mode.c_str(), solospec_min_ctx,
                       solospec_attn_mode, solospec_attn_mode_name(solospec_attn_mode),
                       solospec_use_litetree ? "ON" : "OFF", solospec->litetree_loaded() ? 1 : 0,
                       solospec_soft_carry ? 1 : 0, solospec_shared_topk, solospec_2p_tree_size,
                       (solospec_supertree && drafter_v3) ? "ON" : "OFF",
                       solospec_supertree_depth, solospec_supertree_alpha,
                       solospec_use_sam ? "ON" : "OFF", solospec_sam_max_k, solospec_sam_min_match,
                       solospec_greedy_only ? "FALLBACK" : "LOSSLESS_EXACT");
            }
        } else {
            if (!drafter_path.empty()) engine->enable_drafter_taps();
            if (!engine->cold_kv_blocks_graph()) {
                engine->capture_decode_graph(1);
                engine->capture_decode_graph(8);
            }
            auto tl1 = std::chrono::steady_clock::now();
            printf("[OPTC-SERVER] Loaded OptcEngine (%s, %dL, V=%d, max_ctx=%d, tc_chunk=%d, k8v8_only=%d, k4v4_only=%d) + captured T=1/T=8 CUDA Graphs (%.2f MiB used) in %.1f ms\n",
                   shape.name.c_str(), shape.n_layers, shape.vocab_size, max_ctx, tc_chunk,
                   engine->k8v8_only_kv ? 1 : 0, engine->k4v4_only_kv ? 1 : 0,
                   engine->rt.arena.used_bytes() / (1024.0 * 1024.0),
                   std::chrono::duration<double, std::milli>(tl1 - tl0).count());

            if (!drafter_path.empty()) {
                drafter = Stage3Drafter::create();
                drafter->load_optc(*engine, drafter_path, true);
                const int max_verify_T = std::min({engine->spec_T_cap, engine->max_batch_cap, 16});
                drafter_eff_k = std::min(drafter->k_draft, std::max(1, max_verify_T - 1));
                if (k_draft_override > 0) drafter_eff_k = std::min(drafter_eff_k, k_draft_override);
                drafter->capture_draft_graph(*engine, drafter_eff_k);
                const int verify_T = 1 + drafter_eff_k;
                if (!engine->cold_kv_blocks_graph()) {
                    for (int vt = 2; vt <= verify_T && vt <= engine->spec_T_cap; ++vt) {
                        engine->capture_spec_verify_graph(vt);
                    }
                }
                const std::string cap_note = (drafter_eff_k < drafter->k_draft)
                    ? (" [capped to " + std::to_string(drafter_eff_k) + "]") : "";
                printf("[OPTC-SERVER] Loaded Stage 3 Drafter: %s (arch=%s, n_layers=%d, k_draft=%d%s, verify_T=%d, inter=%d, heads=%d/%dx%d, n_taps=%d, weight_fmt=%s, CUDA-Graph spec decode ON!)\n",
                       drafter_path.c_str(), drafter->arch.c_str(), drafter->n_layers, drafter->k_draft,
                       cap_note.c_str(),
                       verify_T, drafter->inter, drafter->n_q, drafter->n_kv, drafter->head_dim,
                       drafter->n_taps, drafter_weight_fmt_name(drafter->weight_fmt));
            }

            if (sam_enabled) {
                const int max_verify_cap = std::min({engine->spec_T_cap, engine->max_batch_cap, sam_max_k_explicit ? 64 : 16});
                const int eff_legacy_sam_k = std::min(max_verify_cap - 1, sam_max_k_explicit ? sam_max_k : sam_k);
                sam_k = std::max(1, eff_legacy_sam_k);
                const int want_max_draft = drafter
                    ? std::max(sam_k, drafter_eff_k + sam_max_ext)
                    : sam_k;
                const int sam_max_verify_T = std::min(max_verify_cap, 1 + want_max_draft);
                if (!engine->cold_kv_blocks_graph()) {
                    for (int vt = 2; vt <= sam_max_verify_T; ++vt) {
                        engine->capture_spec_verify_graph(vt);
                    }
                }
                printf("[OPTC-SERVER] Enabled M2a Zero-VRAM SessionSam (%s, sam_k=%d, min_match=%d, max_ext=%d, prefix_first=%s [min=%d], captured spec_verify T=2..%d)\n",
                       drafter ? "layered+Stage3Drafter" : "standalone-zero-drafter",
                       sam_k, sam_min_match, sam_max_ext,
                       (drafter && !sam_tail_only) ? "ON" : (drafter ? "OFF" : "STANDALONE"),
                       sam_prefix_min_match, sam_max_verify_T);
            }
        }

        // P1-5: Join overlapped CPU tokenizer load right AFTER 20 GiB load_optc & graph capture!
        if (finish_tok_load) {
            finish_tok_load();
        }
        // Track A A9: Seed Low-RAM Host Zipf cache (background) & VRAM Zipf cache after `tok_` is joined (zero boot race!)
        if (engine->host_ple && engine->host_ple->is_loaded()) {
            if (engine->host_ple->has_host_zipf_cache() && !engine->host_ple->has_zipf_hot_tier()) {
                auto [ht, hp] = build_qwen4_zipf_seed();
                engine->host_ple->start_background_warm_host_zipf_vocab(std::move(ht), std::move(hp), /*pin_rows=*/true);
            }
            if (engine->host_ple->has_vram_cache()) {
                auto [ht, hp] = build_qwen4_zipf_seed();
                const size_t warmed_vram = engine->host_ple->prewarm_vram_zipf_vocab(ht.data(), ht.size(), hp.data(), hp.size());
                printf("[OPTC-SERVER] Prewarmed PLE VRAM Zipf Cache: %zu hot unigram/bigram rows\n", warmed_vram);
            }
        }

        // P1-2: Resolve EOS token IDs from ModelShape (legacy V fallback strictly gated on QWEN4_EXP + empty)
        if (!shape.eos_token_ids.empty()) {
            resolved_eos_ids_ = shape.eos_token_ids;
        } else if (shape.arch_family == ArchFamily::QWEN4_EXP) {
            if (shape.vocab_size >= 248000) {
                resolved_eos_ids_ = {248046, 248044};
            } else if (shape.vocab_size >= 151646) {
                resolved_eos_ids_ = {151645, 151643};
            }
        }
        eos0_ = (resolved_eos_ids_.size() >= 1) ? resolved_eos_ids_[0] : -1;
        eos1_ = (resolved_eos_ids_.size() >= 2) ? resolved_eos_ids_[1] : -1;

        // P1-2: Pre-encode `<think>` wrap-up phrase from IChatTemplate (gated on supports_thinking)
        const ChatTemplateTags tags = chat_tmpl_->tags();
        supports_think_  = tags.supports_thinking;
        think_close_tag_ = tags.think_close;
        if (supports_think_ && !tags.answer_room_wrap_phrase.empty()) {
            think_wrap_str     = tags.answer_room_wrap_phrase;
            think_wrap_raw_ids = tok_->encode(think_wrap_str);
        }
        if (supports_think_ && !tags.think_close.empty()) {
            const auto think_end_enc = tok_->encode(tags.think_close);
            think_end_tok = (think_end_enc.size() == 1) ? think_end_enc[0] : -1;
        } else {
            think_end_tok = -1;
        }
        if (supports_think_ && !tags.think_open.empty()) {
            const auto think_open_enc = tok_->encode(tags.think_open);
            think_open_tok = (think_open_enc.size() == 1) ? think_open_enc[0] : -1;
        } else {
            think_open_tok = -1;
        }

        // Phase 3 Continuous Batching (`c=2..64`): initialize VMM paged QSA KV pool & lazy GDN/PLE slabs (0 VRAM idle!)
        max_cow_gdn_bytes_ = optc_qwen4_cow_gdn_max_bytes();
        init_batch_resources();

        // Populate RunnerInfo & health/telemetry metadata
        info_.model_id      = served_model_id;
        info_.arch_family   = served_arch;
        info_.max_context   = engine ? engine->max_seq_cap : max_ctx;
        info_.vocab_size    = shape.vocab_size;
        info_.is_gpu_engine = true;
        info_.gpu_label     = std::string(prop_.name);
        if (cold_kv_prefetch) {
            info_.kv_label = defect_only_kv ? "DEFECT-544 DeepSelect-v2"
                           : (k4v4_only_kv  ? "K4V4 DeepSelect-v2"
                                            : "K8V8 DeepSelect-v2");
            if (!cfg_.cold_kv_spill_dir.empty()) {
                info_.kv_label += " + Tier3-NVMe";
            }
        } else {
            info_.kv_label = defect_only_kv ? "DEFECT-544 (2.13 BPE)"
                           : (nvfp4_only_kv ? "NVFP4-g16 (4.50 BPE)"
                           : (k6v4_only_kv  ? "K6V4 (5.00 BPE)"
                           : (k4v4_only_kv  ? "K4V4 (1M/24GB)"
                                            : (cold_kv_enabled ? "K8V8 Cold-KV" : "K8V8 Lossless"))));
        }
        if (kv_retrieve_stride > 1) {
            info_.kv_label += " + StrideKV(s=" + std::to_string(kv_retrieve_stride) + ")";
        }
        info_.drafter_label = drafter_dmtp
            ? ("5L DMTP B=" + std::to_string(drafter_dmtp->dmtp_block_size))
            : (drafter_v3 ? "Arch B 1L AR" : (drafter ? "Stage3" : "Plain T=1"));

        const int eff_health_tree = drafter_v3 ? v3_max_nodes
            : ((solospec && solospec_mode == "2p_tree32") ? solospec_2p_tree_size : spec_tree_size);
        const int eff_health_sam_k = solospec
            ? (solospec_use_sam ? solospec_sam_max_k : 0)
            : (drafter_dmtp ? (dmtp_use_sam ? dmtp_sam_max_k : 0)
                            : (drafter_v3 ? (v3_use_sam ? sam_max_k : 0) : (sam_enabled ? sam_k : 0)));
        const char* eff_drafter_arch = drafter_dmtp ? "optc_dmtp_v1"
            : (drafter_v3 ? "rolling_kv_ar_v3"
                          : (drafter ? drafter->arch.c_str()
                                     : (solospec ? "solospec_m3" : "none")));
        const auto loop_sum_h = engine ? engine->loop_adapter_summary() : LoopAdapterSummary{};
        {
            const bool has_any_drafter = (drafter_dmtp != nullptr || drafter_v3 != nullptr || drafter != nullptr || solospec != nullptr);
            LoopSelfDraftConfig sd_cfg{};
            sd_cfg.enabled = cfg_.loop_self_draft && engine && engine->loop_self_draft_supported() && !has_any_drafter;
            sd_cfg.draft_k = cfg_.loop_self_draft_k;
            loop_self_draft_ctrl_.configure(sd_cfg);
            if (cfg_.loop_self_draft) {
                if (sd_cfg.enabled) {
                    printf("[OPTC-SERVER] LoopSelfDraft: ENABLED (K=%d, depth=%d, TVD=0 lossless prefix-reuse verify, 0 drafter weights)\n",
                           loop_self_draft_ctrl_.config().draft_k, engine->loop_depth);
                } else {
                    printf("[OPTC-SERVER] LoopSelfDraft: auto-disabled (drafter=%d supported=%d loop_enabled=%d loop_gate=%d)\n",
                           has_any_drafter ? 1 : 0, (engine && engine->loop_self_draft_supported()) ? 1 : 0,
                           (engine && engine->loop_enabled()) ? 1 : 0,
                           (engine && engine->loop_gate_enabled()) ? 1 : 0);
                }
            }
        }
        char hbuf[2048];
        std::snprintf(hbuf, sizeof(hbuf),
            "\"solospec_lora\":%s,\"solospec_mode\":\"%s\",\"solospec_attn_mode\":%d,"
            "\"solospec_attn_mode_name\":\"%s\",\"solospec_litetree\":%s,\"solospec_min_ctx\":%d,"
            "\"solospec_supertree\":%s,\"solospec_supertree_depth\":%d,"
            "\"drafter_v3\":%s,\"drafter_dmtp\":%s,\"drafter_arch\":\"%s\",\"spec_tree_size\":%d,\"sam_max_k\":%d,"
            "\"prefill_skip_head\":%s,\"prefill_idx_group\":%d,\"hc_nvfp4_2t_mask\":\"0x%llx\",\"loop_depth\":%d,"
            "\"loop_gate_enabled\":%s,\"loop_gate_policy\":\"%s\",\"loop_gate_mode\":\"%s\","
            "\"loop_gate_tau\":%.4f,\"loop_gate_tau3\":%.4f,\"loop_gate_target\":%.4f,\"loop_gate_target3\":%.4f,"
            "\"loop_self_draft\":%s,\"loop_self_draft_k\":%d,"
            "\"loop_kv_collapse\":\"%s\",\"n_qsa_slots\":%zu,\"n_qsa_full_donors\":%zu,"
            "\"vmm_kv\":%s,\"bayesian_spec\":%s,\"sam_short_hit\":%s,\"disk_kv\":%s,"
            "\"batch_ready\":%s,\"batch_max_slots\":%d",
            solospec ? "true" : "false",
            json_escape(solospec_mode).c_str(),
            solospec_attn_mode,
            solospec_attn_mode_name(solospec_attn_mode),
            solospec_use_litetree ? "true" : "false",
            solospec_min_ctx,
            (solospec && drafter_v3 && solospec_supertree) ? "true" : "false",
            solospec_supertree_depth,
            drafter_v3 ? "true" : "false",
            drafter_dmtp ? "true" : "false",
            json_escape(eff_drafter_arch).c_str(),
            eff_health_tree,
            eff_health_sam_k,
            (engine && engine->use_prefill_skip_head) ? "true" : "false",
            engine ? engine->prefill_idx_group : 2,
            static_cast<unsigned long long>(engine ? engine->hc_nvfp4_2t_mask : 0ULL),
            engine ? engine->loop_depth : 1,
            loop_sum_h.gate_enabled ? "true" : "false",
            json_escape(loop_sum_h.gate_policy).c_str(),
            json_escape(loop_sum_h.gate_mode).c_str(),
            loop_sum_h.gate_tau,
            loop_sum_h.gate_tau3,
            loop_sum_h.gate_target,
            loop_sum_h.gate_target3,
            loop_self_draft_ctrl_.config().enabled ? "true" : "false",
            loop_self_draft_ctrl_.config().draft_k,
            (engine && engine->loop_enabled()) ? engine->loop_kv_collapse_mode_name() : "off",
            engine ? engine->qsa_k_pages_count() : size_t(0),
            engine ? engine->qsa_full_donor_count() : size_t(0),
            (engine && engine->vmm_kv_active()) ? "true" : "false",
            spec_ctrl_.config().bayesian_enabled ? "true" : "false",
            spec_ctrl_.config().sam_short_hit_enabled ? "true" : "false",
            !cfg_.kv_cache_dir.empty() ? "true" : "false",
            batch_ready_ ? "true" : "false",
            batch_max_slots_configured_);
        health_extra_json_ = hbuf;
        mid_edit_cfg_ = mid_edit::resolve_mid_edit_heal_config(
            cfg_.mid_edit_heal_enabled, cfg_.mid_edit_heal_enabled_explicit,
            cfg_.mid_edit_heal_buf, cfg_.mid_edit_heal_buf_explicit,
            cfg_.mid_edit_heal_stride, cfg_.mid_edit_heal_stride_explicit);
        mid_edit_active_ = mid_edit_cfg_.enabled && engine && engine->mid_edit_supported();
        if (mid_edit_cfg_.enabled) {
            printf("[OPTC-SERVER] Mid-Edit Spliced Prefix Healing: %s (buf=%d, stride=%d, max_edit=%d, min_tail=%d, ram_cap=%zu MiB)\n",
                   mid_edit_active_ ? "ON (opt-in approximate GDN+QSA splice)" : "INACTIVE (unsupported KV/cold/loop mode)",
                   mid_edit_cfg_.heal_buffer, mid_edit_cfg_.ckpt_stride,
                   mid_edit_cfg_.max_edit_tokens, mid_edit_cfg_.min_tail_tokens, mid_edit_cfg_.max_ram_mb);
        }
        if (engine) {
            {
                char meb[192];
                std::snprintf(meb, sizeof(meb),
                    ",\"mid_edit_heal\":%s,\"mid_edit_heal_buf\":%d,\"mid_edit_heal_stride\":%d",
                    mid_edit_active_ ? "true" : "false",
                    mid_edit_cfg_.heal_buffer, mid_edit_cfg_.ckpt_stride);
                health_extra_json_ += meb;
            }
            const auto pcfg = engine->moe_prune_config();
            if (pcfg.topp < 1.0f || pcfg.min_rel_w > 0.0f) {
                char pb[256];
                std::snprintf(pb, sizeof(pb),
                    ",\"moe_prune\":{\"topp\":%.4f,\"min_rel_w\":%.4f,\"min_k\":%d,\"min_t\":%d}",
                    pcfg.topp, pcfg.min_rel_w, pcfg.min_k, pcfg.min_t);
                health_extra_json_ += pb;
            }
            if (engine->host_ple && engine->host_ple->has_zipf_hot_tier()) {
                char zhb[256];
                std::snprintf(zhb, sizeof(zhb),
                    ",\"ple_hot_tier\":true,\"ple_hot_rows\":%zu,\"ple_hot_mib\":%.1f,\"ple_hot_load_ms\":%.1f",
                    engine->host_ple->zipf_hot_rows(),
                    static_cast<double>(engine->host_ple->zipf_hot_allocated_bytes()) / (1024.0 * 1024.0),
                    engine->host_ple->zipf_hot_load_ms());
                health_extra_json_ += zhb;
            }
        }
    }

    ~Qwen4Runner() override {
        stop_background_warmup();
#if defined(_WIN32)
        if (fast_loader_) {
            fast_loader_->join_async_cleanup();
            fast_loader_.reset();
        }
#endif
        if (engine) {
            engine->set_vmm_growth_guard(nullptr);
            if (engine->st_aux) (void)cudaStreamSynchronize(engine->st_aux);
            if (engine->st_main) (void)cudaStreamSynchronize(engine->st_main);
            engine->destroy_batch_graphs();
            engine->free_batch_spec_scratch();
        }
        if (drafter_dmtp) {
            drafter_dmtp->sync_ckpt_host_nothrow();
            drafter_dmtp->free_batch_scratch();
        }
        if (d_fsm_sample_pos_ != nullptr) {
            (void)cudaFree(d_fsm_sample_pos_);
            d_fsm_sample_pos_ = nullptr;
        }
        batch_cow_gdn_cache_.clear();
        batch_cow_pinned_pool_.clear();
        batch_cow_gdn_bytes_ = 0;
        dmtp_kv_slab_.reset();
        qsa_kv_pool_.reset();
        state_slab_.reset();
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
    }

    RunnerInfo info() const override { return info_; }

    std::string health_extra_json() const override {
        if (!engine || !engine->sticky_router_telemetry_active()) {
            return health_extra_json_;
        }
        q4::StickyRouterTelemetrySummary rtel{};
        {
            std::lock_guard<std::mutex> rlk(router_tel_mu_);
            rtel = last_router_telemetry_;
            rtel.enabled = true;
        }
        char rb[512];
        std::snprintf(rb, sizeof(rb),
            ",\"router_telemetry\":{\"enabled\":true,\"samples\":%llu,\"mean_t\":%.2f,"
            "\"mean_u\":%.2f,\"k_eff\":%.2f,\"nominal_top_k\":%d,\"pruned_pct\":%.1f,"
            "\"jaccard\":%.3f,\"hbm_ratio\":%.3f}",
            static_cast<unsigned long long>(rtel.sample_count),
            rtel.mean_t(), rtel.mean_u(), rtel.k_eff(), rtel.nominal_top_k,
            rtel.pruned_pct(), rtel.mean_jaccard(), rtel.mean_hbm_ratio());
        return health_extra_json_ + rb;
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const double used_mib  = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
        const double total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
        const double vmm_comm_mib = engine ? (static_cast<double>(engine->vmm_kv_committed_bytes()) / (1024.0 * 1024.0)) : 0.0;
        const double vmm_res_mib  = engine ? (static_cast<double>(engine->vmm_kv_reserved_bytes()) / (1024.0 * 1024.0)) : 0.0;
        const double batch_vmm_mib = static_cast<double>(batch_vmm_committed_bytes()) / (1024.0 * 1024.0);
        const double batch_kv_mib  = (qsa_kv_pool_.is_valid())
            ? (static_cast<double>(qsa_kv_pool_.stats().committed_bytes) / (1024.0 * 1024.0)) : 0.0;
        char tb[1024];
        std::snprintf(tb, sizeof(tb),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,"
            "\"vmm_kv\":%s,\"vmm_kv_committed_mib\":%.1f,\"vmm_kv_reserved_mib\":%.1f,"
            "\"batch_vmm_committed_mib\":%.1f,\"batch_vmm_kv_committed_mib\":%.1f,"
            "\"bayesian_spec\":%s,\"disk_kv\":%s",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            info_.max_context, used_mib, total_mib,
            (engine && engine->vmm_kv_active()) ? "true" : "false",
            vmm_comm_mib, vmm_res_mib,
            batch_vmm_mib, batch_kv_mib,
            spec_ctrl_.config().bayesian_enabled ? "true" : "false",
            !cfg_.kv_cache_dir.empty() ? "true" : "false");
        std::string out(tb);
        if (engine && engine->host_ple && engine->host_ple->has_zipf_hot_tier()) {
            char ztb[320];
            std::snprintf(ztb, sizeof(ztb),
                ",\"ple_hot_tier\":true,\"ple_hot_rows\":%zu,\"ple_hot_mib\":%.1f,"
                "\"ple_hot_load_ms\":%.1f,\"ple_hot_hit_rate\":%.4f,\"ple_hot_hits\":%llu,\"ple_hot_misses\":%llu",
                engine->host_ple->zipf_hot_rows(),
                static_cast<double>(engine->host_ple->zipf_hot_allocated_bytes()) / (1024.0 * 1024.0),
                engine->host_ple->zipf_hot_load_ms(),
                engine->host_ple->zipf_hot_hit_rate(),
                static_cast<unsigned long long>(engine->host_ple->zipf_hot_hits()),
                static_cast<unsigned long long>(engine->host_ple->zipf_hot_misses()));
            out += ztb;
        }
        if (engine && engine->sticky_router_telemetry_active()) {
            q4::StickyRouterTelemetrySummary rtel{};
            {
                std::lock_guard<std::mutex> rlk(router_tel_mu_);
                rtel = last_router_telemetry_;
                rtel.enabled = true;
            }
            char rb[512];
            std::snprintf(rb, sizeof(rb),
                ",\"router_telemetry\":{\"enabled\":true,\"samples\":%llu,\"mean_t\":%.2f,"
                "\"mean_u\":%.2f,\"k_eff\":%.2f,\"nominal_top_k\":%d,\"pruned_pct\":%.1f,"
                "\"jaccard\":%.3f,\"hbm_ratio\":%.3f}",
                static_cast<unsigned long long>(rtel.sample_count),
                rtel.mean_t(), rtel.mean_u(), rtel.k_eff(), rtel.nominal_top_k,
                rtel.pruned_pct(), rtel.mean_jaccard(), rtel.mean_hbm_ratio());
            out += rb;
        }
        if (engine && engine->loop_enabled()) {
            char kvcb[160];
            std::snprintf(kvcb, sizeof(kvcb),
                ",\"loop_kv_collapse\":\"%s\",\"n_qsa_slots\":%zu,\"n_qsa_full_donors\":%zu",
                engine->loop_kv_collapse_mode_name(),
                engine->qsa_k_pages_count(),
                engine->qsa_full_donor_count());
            out += kvcb;
        }
        if (engine && engine->loop_gate_enabled()) {
            q4::LoopGateStatsProxy lgs{};
            {
                std::lock_guard<std::mutex> llk(loop_tel_mu_);
                lgs = last_loop_gate_stats_;
            }
            char lgb[512];
            std::snprintf(lgb, sizeof(lgb),
                ",\"loop_gate_total_tokens\":%llu,\"loop_gate_pass2_tokens\":%llu,\"loop_gate_pass2_rate\":%.4f,"
                "\"loop_gate_pass3_tokens\":%llu,\"loop_gate_pass3_rate\":%.4f,\"loop_gate_avg_passes\":%.4f,"
                "\"loop_gate_fast_skips\":%llu,\"loop_gate_pass3_fast_skips\":%llu,\"loop_gate_batch_calls\":%llu,"
                "\"loop_gate_tau\":%.4f,\"loop_gate_tau3\":%.4f",
                static_cast<unsigned long long>(lgs.total_tokens),
                static_cast<unsigned long long>(lgs.pass2_tokens),
                lgs.pass2_rate(),
                static_cast<unsigned long long>(lgs.pass3_tokens),
                lgs.pass3_rate(),
                lgs.avg_passes(engine->loop_depth),
                static_cast<unsigned long long>(lgs.batch_fast_skips),
                static_cast<unsigned long long>(lgs.pass3_fast_skips),
                static_cast<unsigned long long>(lgs.batch_calls),
                lgs.current_tau,
                lgs.current_tau3);
            out += lgb;
        }
        if (loop_self_draft_ctrl_.config().enabled) {
            LoopSelfDraftStats sds{};
            {
                std::lock_guard<std::mutex> llk(loop_tel_mu_);
                sds = last_loop_self_draft_stats_;
            }
            char sdb[384];
            std::snprintf(sdb, sizeof(sdb),
                ",\"loop_self_draft_rounds\":%llu,\"loop_self_draft_drafted\":%llu,"
                "\"loop_self_draft_accepted\":%llu,\"loop_self_draft_emitted\":%llu,"
                "\"loop_self_draft_accept_rate\":%.4f,\"loop_self_draft_emit_per_round\":%.3f",
                static_cast<unsigned long long>(sds.rounds),
                static_cast<unsigned long long>(sds.drafted),
                static_cast<unsigned long long>(sds.accepted),
                static_cast<unsigned long long>(sds.emitted),
                sds.accept_rate(),
                sds.emit_per_round());
            out += sdb;
        }
        {
            char meb[320];
            std::snprintf(meb, sizeof(meb),
                ",\"mid_edit_heal\":{\"enabled\":%s,\"buf\":%d,\"stride\":%d,"
                "\"hits\":%llu,\"fallbacks\":%llu,\"tokens_saved\":%llu,\"tokens_recomputed\":%llu}",
                mid_edit_active_ ? "true" : "false",
                mid_edit_cfg_.heal_buffer, mid_edit_cfg_.ckpt_stride,
                static_cast<unsigned long long>(mid_edit_hits_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(mid_edit_fallbacks_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(mid_edit_tokens_saved_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(mid_edit_tokens_recomputed_.load(std::memory_order_relaxed)));
            out += meb;
        }
        return out;
    }

    size_t flush_prefix_cache_to_disk() override {
        std::lock_guard<std::mutex> lk(eng_mu);
        return engine ? engine->flush_prefix_cache_to_disk() : 0;
    }

    size_t warm_prefix_cache_from_disk() override {
        std::lock_guard<std::mutex> lk(eng_mu);
        return engine ? engine->warm_prefix_cache_from_disk() : 0;
    }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!engine) return;
        if (engine->st_main) {
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
        }
        if (drafter_dmtp) {
            drafter_dmtp->sync_ckpt_host();
        }
        engine->clear_prefix_cache();
        if (mid_edit_active_) engine->mid_edit_clear();
        inplace_dmtp_prefix.valid = false;
        inplace_dmtp_prefix.entry.reset();
        inplace_dmtp_prethink_prefix.valid = false;
        inplace_dmtp_prethink_prefix.entry.reset();
        spec_ctrl_.reset();
        if (qsa_kv_pool_.is_valid()) {
            qsa_kv_pool_.evict_all_prefix_cache();
        }
        batch_cow_gdn_cache_.clear();
        batch_cow_pinned_pool_.clear();
        batch_cow_gdn_bytes_ = 0;
        bool any_batch_active = false;
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) {
                any_batch_active = true;
                break;
            }
        }
        if (!any_batch_active) {
            evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
            if (state_slab_.is_valid()) (void)state_slab_.trim_unused_tail();
            if (qsa_kv_pool_.is_valid()) (void)qsa_kv_pool_.trim_unused_vmm_tail();
        }
        solo_promoted_pending_ = false;
        clear_solo_promote_cancel();
        engine->sample_temperature = 0.0f;
        engine->sample_top_k              = 1;
        engine->sample_top_p              = 1.0f;
        engine->sample_seed               = 0;
        engine->sample_min_p              = 0.0f;
        engine->sample_repetition_penalty = 1.0f;
        if (!any_batch_active && optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
    }

    size_t yield_idle_vram_for_pressure(size_t target_reclaim_bytes) override {
        if (target_reclaim_bytes == 0ULL) return 0ULL;
        std::unique_lock<std::mutex> lk(eng_mu, std::try_to_lock);
        if (!lk.owns_lock() || !engine || solo_promoted_pending_) return 0ULL;
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) return 0ULL;
        }
        if (drafter_dmtp) {
            drafter_dmtp->sync_ckpt_host();
        }
        const size_t reclaimed = engine->yield_solo_vmm_kv(target_reclaim_bytes);
        if (reclaimed > 0ULL) {
            if (mid_edit_active_) engine->mid_edit_clear();
            inplace_dmtp_prefix.valid = false;
            inplace_dmtp_prefix.entry.reset();
            inplace_dmtp_prethink_prefix.valid = false;
            inplace_dmtp_prethink_prefix.entry.reset();
        }
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        return reclaimed;
    }

    RunnerDiagnostics diagnostics() override {
        RunnerDiagnostics d;
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!engine) return d;
        d.k8v8_or_k4v4_only = (engine->k8v8_only_kv || engine->k4v4_only_kv || engine->defect_only_kv || engine->nvfp4_only_kv || engine->k6v4_only_kv);
        // P2-3: Wait for any async prefix archive before inspecting host capacities
        engine->wait_prefix_archive_done();
        d.leaked_bf16_snapshot_bytes += engine->leaked_bf16_snapshot_bytes();
        return d;
    }

    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!engine || !engine->can_run_decode_chain_t1() || engine->decode_graph_while == nullptr) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "decode_graph_while not captured/ready (can_run=%d, graph=%p)",
                (engine && engine->can_run_decode_chain_t1()) ? 1 : 0,
                engine ? static_cast<void*>(engine->decode_graph_while) : nullptr);
            err_out = buf;
            return false;
        }
        engine->clear_prefix_cache();
        engine->reset_kv();
        engine->sample_temperature       = 0.0f;
        engine->sample_top_k             = 1;
        engine->sample_top_p             = 1.0f;
        engine->sample_seed              = 0;
        engine->sample_presence_penalty  = 0.0f;
        engine->sample_frequency_penalty = 0.0f;
        engine->sample_min_p             = 0.0f;
        engine->sample_repetition_penalty = 1.0f;

        const int32_t V = engine->rt.shape.vocab_size;
        const bool is_synthetic_mini = (engine->rt.shape.n_layers == 4 && V <= 1024);
        std::vector<int32_t> prompt_ids = tok_->encode("Check 11 decode_graph_while determinism");
        if (prompt_ids.empty()) prompt_ids = {1, 2, 3, 4};
        for (auto& id : prompt_ids) {
            if (id < 0 || id >= V) {
                if (is_synthetic_mini) {
                    id = ((id % V) + V) % V;
                } else {
                    err_out = "Check 11 prompt token out of range for vocab_size=" + std::to_string(V);
                    return false;
                }
            }
        }
        const int32_t anchor_tok = engine->prefill_tokens(prompt_ids);
        const int saved_pos = engine->save_spec_state_gpu();

        std::vector<int32_t> ref_tokens;
        std::vector<uint32_t> ref_logits_bits(static_cast<size_t>(V), 0u);
        std::vector<uint32_t> cur_logits_bits(static_cast<size_t>(V), 0u);
        const auto& sh = engine->rt.shape;
        const size_t gdn_s_elems = engine->gdn_s_count()
            * static_cast<size_t>(sh.gdn_v_heads) * sh.gdn_head_dim * sh.gdn_head_dim;
        std::vector<uint32_t> ref_gdn_bits(gdn_s_elems, 0u);
        std::vector<uint32_t> cur_gdn_bits(gdn_s_elems, 0u);

        for (int rep = 0; rep < replays; ++rep) {
            engine->restore_spec_state_gpu(saved_pos);
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
            std::vector<int32_t> cur_tokens;
            cur_tokens.reserve(static_cast<size_t>(steps));
            auto cres = engine->run_decode_chain_t1(
                anchor_tok, steps, /*eos0=*/-1, /*eos1=*/-1,
                [&](int32_t tk) -> optc::q4::ChainStepAction {
                    cur_tokens.push_back(tk);
                    return optc::q4::ChainStepAction::CONTINUE;
                });
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
            if (static_cast<int>(cur_tokens.size()) != steps || cres.hit_eos || cres.stopped_by_cb ||
                engine->cur_pos != saved_pos + steps) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                    "rep=%d produced %zu tokens (cur_pos=%d, expected %d, eos=%d, stopped=%d)",
                    rep, cur_tokens.size(), engine->cur_pos, saved_pos + steps,
                    cres.hit_eos ? 1 : 0, cres.stopped_by_cb ? 1 : 0);
                err_out = buf;
                return false;
            }
            if (engine->rt.scratch.logits != nullptr) {
                OPTC_CK(cudaMemcpy(cur_logits_bits.data(), engine->rt.scratch.logits,
                                   static_cast<size_t>(V) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            if (gdn_s_elems > 0 && engine->gdn_S_all != nullptr) {
                OPTC_CK(cudaMemcpy(cur_gdn_bits.data(), engine->gdn_S_all,
                                   gdn_s_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            if (rep == 0) {
                ref_tokens = std::move(cur_tokens);
                ref_logits_bits = cur_logits_bits;
                ref_gdn_bits = cur_gdn_bits;
            } else {
                if (cur_tokens != ref_tokens) {
                    err_out = "token sequence mismatch on rep=" + std::to_string(rep);
                    return false;
                }
                size_t diff_bits = 0;
                for (size_t i = 0; i < ref_logits_bits.size(); ++i) {
                    if (cur_logits_bits[i] != ref_logits_bits[i]) ++diff_bits;
                }
                for (size_t i = 0; i < ref_gdn_bits.size(); ++i) {
                    if (cur_gdn_bits[i] != ref_gdn_bits[i]) ++diff_bits;
                }
                if (diff_bits != 0) {
                    err_out = "rep=" + std::to_string(rep) + " bitwise drift (diff_bits=" + std::to_string(diff_bits) + " != 0)";
                    return false;
                }
            }
        }
        printf("  [PASS 11/11] Wave Z4b decode_graph_while Determinism (%dx %d-step replays, diff_bits=0, host_ple=%d)\n",
               replays, steps, engine->decode_graph_chain_uses_ple_wait ? 1 : 0);
        return true;
    }

    void start_background_warmup() override {
        const bool has_deferred_boot_cleanup =
#if defined(_WIN32)
            (fast_loader_ != nullptr);
#else
            false;
#endif
        const bool want_prethink_prealloc = qwen4_prethink_prefix_enabled() && think_open_tok >= 0;
        if (!engine ||
            (deferred_spec_verify_buckets.empty() && deferred_tree_verify_buckets.empty() &&
             !has_deferred_boot_cleanup && !want_prethink_prealloc)) {
            return;
        }
        if (deferred_graph_thread_.joinable()) return;
        deferred_graph_stop_.store(false, std::memory_order_release);
        deferred_graph_thread_ = std::thread([this]() {
            OPTC_CK(cudaSetDevice(0));
            auto run_one = [&](auto fn) -> bool {
                while (!deferred_graph_stop_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(eng_mu, std::try_to_lock);
                    if (!lk.owns_lock()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        continue;
                    }
                    fn();
                    return true;
                }
                return false;
            };
            for (int tb : deferred_spec_verify_buckets) {
                if (!run_one([&]() {
                    if (!engine->has_spec_verify_graph(tb)) {
                        engine->capture_spec_verify_graph(tb);
                    }
                })) return;
            }
            for (int tb : deferred_tree_verify_buckets) {
                if (!run_one([&]() {
                    if (!engine->has_tree_verify_graph(tb)) {
                        engine->capture_tree_verify_graph(tb);
                    }
                })) return;
            }
#if defined(_WIN32)
            if (fast_loader_) {
                (void)run_one([&]() {
                    if (fast_loader_) {
                        fast_loader_->join_async_cleanup();
                        fast_loader_.reset();
                    }
                });
            }
#endif
            if (qwen4_prethink_prefix_enabled() && think_open_tok >= 0) {
                (void)run_one([&]() {
                    if (engine) engine->prealloc_prethink_pinned_slab();
                });
            }
        });
    }

    void stop_background_warmup() override {
        deferred_graph_stop_.store(true, std::memory_order_release);
        if (deferred_graph_thread_.joinable()) {
            deferred_graph_thread_.join();
        }
    }

    GenerateStats generate(const GenerateRequest& raw_req, TokenCallback cb) override {
        ITokenizer& tok = *tok_;
        GenerateRequest req = raw_req;
        if (!req.has_temperature) req.temperature = default_temperature;
        if (!req.has_top_p) req.top_p = default_top_p;
        if (!req.has_top_k) req.top_k = default_top_k;
        GenerateStats st;
        std::string prompt = req.use_raw_prompt
            ? req.raw_prompt
            : chat_tmpl_->format_prompt_with_options(
                  req.messages, req.enable_thinking, req.tools_json, req.reasoning_effort, req.preserve_thinking);
        auto prompt_ids = tok.encode(prompt);
        st.prompt_tokens = static_cast<int>(prompt_ids.size());

        std::lock_guard<std::mutex> lk(eng_mu);
            solo_promoted_pending_ = false;
            spec_ctrl_.begin_new_request();
            if (!engine->thinkingless_loaded() && req.has_thinkingless_scale &&
                canonicalize_thinkingless_scale(req.thinkingless_scale) != 0.0f) {
                throw std::invalid_argument(
                    "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>");
            }
            const float req_tl_scale = engine->resolve_thinkingless_request_scale(
                req.has_thinkingless_scale, req.thinkingless_scale,
                req.enable_thinking, req.reasoning_effort, cfg_.reasoning_effort);
            const uint64_t req_steering_salt = thinkingless_prefix_salt(req_tl_scale, engine->thinkingless_fingerprint());
            engine->set_solo_thinkingless_state(req_tl_scale, req_steering_salt);
            if (engine && engine->sticky_router_telemetry_active() && engine->sticky_router_telemetry_per_req()) {
                engine->reset_router_telemetry();
            }
            if (loop_self_draft_ctrl_.config().enabled) {
                loop_self_draft_ctrl_.reset_sequence();
            }
            const int V = engine->rt.shape.vocab_size;
            const bool is_synthetic_mini = (engine->rt.shape.n_layers == 4 && V <= 1024);
            auto normalize_tok_id = [&](int32_t id) -> int32_t {
                if (id >= 0 && id < V) return id;
                if (is_synthetic_mini) return ((id % V) + V) % V;
                throw std::runtime_error(
                    "Token ID " + std::to_string(id) + " out of range for model vocab_size=" +
                    std::to_string(V) + " (tokenizer/model vocab mismatch)");
            };
            std::vector<int32_t> safe_ids(prompt_ids.size());
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                safe_ids[i] = normalize_tok_id(prompt_ids[i]);
            }
            if (safe_ids.empty()) safe_ids.push_back(0);

            // P0 Fix: Always reset sampling params & token counts BEFORE try_restore_prefix / prefill_tokens / save_prefix_snapshot
            // so stale prior-request temperature/top_k/seed/penalties NEVER poison prefill argmax or snap.last_argmax!
            const int prompt_len = static_cast<int>(safe_ids.size());
            const float eff_pres_pen = req.has_presence_penalty ? req.presence_penalty : default_presence_penalty;
            const float eff_freq_pen = req.has_frequency_penalty ? req.frequency_penalty : default_frequency_penalty;
            const float eff_rep_pen  = req.has_repetition_penalty ? req.repetition_penalty : default_repetition_penalty;
            const bool  has_rep_pen  = (eff_rep_pen > 0.0f && eff_rep_pen != 1.0f);
            const float eff_min_p    = (req.temperature > 0.0f)
                ? (req.has_min_p ? std::max(0.0f, std::min(0.9999f, req.min_p)) : optc_qwen4_min_p_default())
                : 0.0f;
            const bool is_sampled_req = (req.temperature > 0.0f && req.top_k > 1);
            const bool has_penalties  = (is_sampled_req && (eff_pres_pen != 0.0f || eff_freq_pen != 0.0f || has_rep_pen));
            std::unique_ptr<JsonSchemaFsm> solo_fsm;
            if (req.response_format.active()) {
                std::string fsm_err;
                solo_fsm = create_configured_fsm(
                    req.response_format, tok, fsm_vcache_, "qwen4_exp",
                    req.enable_thinking, req.use_raw_prompt, &fsm_err, &resolved_eos_ids_);
                if (!solo_fsm) {
                    throw std::invalid_argument(
                        fsm_err.empty() ? "Invalid response_format schema" : fsm_err);
                }
            }
            const bool has_fsm = (solo_fsm != nullptr);

            // Speculative TargetTopKDist holds at most kMaxGumbelTopK (20) entries; bypass spec when top_k > 20
            // so solo uses launch_sample_radix_topk64 (exact parity with batch top_k <= 64).
            const bool needs_topk64   = (is_sampled_req && req.top_k > kernels::kMaxGumbelTopK);
            const bool solospec_eligible = !req.logprobs && !has_fsm && (solospec != nullptr) && (!is_sampled_req || (!solospec_greedy_only && !has_penalties && !needs_topk64));
            const bool v3_eligible       = !req.logprobs && !has_fsm && (drafter_v3 != nullptr) && (!is_sampled_req || (!v3_greedy_only && !has_penalties && !needs_topk64));
            const bool dmtp_eligible     = (drafter_dmtp != nullptr) && (!is_sampled_req || (!has_penalties && !needs_topk64));
            const bool want_solospec_by_mode = (solospec != nullptr) && (
                (solospec_mode == "1p_duallane") ||
                (solospec_mode == "2p_tree32") ||
                (solospec_mode == "auto" && (drafter_v3 == nullptr || prompt_len >= solospec_min_ctx))
            );
            const bool will_use_solospec    = solospec_eligible && want_solospec_by_mode;
            const bool will_use_solospec_2p = will_use_solospec && (solospec_mode == "2p_tree32");
            const bool will_use_supertree   = will_use_solospec && !will_use_solospec_2p && solospec_supertree && v3_eligible;
            const bool will_use_v3_decode   = !will_use_solospec && v3_eligible;
            const bool will_use_dmtp        = !will_use_solospec && !will_use_v3_decode && dmtp_eligible;
            const bool need_v3_prefill_warm = will_use_v3_decode || will_use_supertree;
            const bool any_sam_req = !has_fsm && (
                                     (will_use_solospec && solospec_use_sam)
                                  || (will_use_v3_decode && v3_use_sam)
                                  || (will_use_dmtp && dmtp_use_sam)
                                  || (!req.logprobs && !drafter_v3 && !drafter_dmtp && !solospec && sam_enabled));

            // Guard `solospec_adapter` & `solo_token_bitmask_` so exceptions NEVER leave stale engine state!
            engine->set_solospec_adapter(nullptr);
            engine->set_solo_token_bitmask(nullptr);
            struct SoloSpecAdapterGuard {
                OptcEngine* eng;
                ~SoloSpecAdapterGuard() {
                    if (eng) {
                        eng->set_solospec_adapter(nullptr);
                        eng->set_solo_token_bitmask(nullptr);
                    }
                }
            } solospec_guard{engine.get()};

            engine->sample_temperature       = 0.0f;
            engine->sample_top_k             = 1;
            engine->sample_top_p             = 1.0f;
            engine->sample_seed              = 0;
            engine->sample_presence_penalty  = 0.0f;
            engine->sample_frequency_penalty = 0.0f;
            engine->sample_min_p             = 0.0f;
            engine->sample_repetition_penalty = 1.0f;
            engine->reset_token_counts();

            // Always clear per-request drafter_v3 & SAM state at request start (zero stale state across requests!)
            if (drafter_v3) drafter_v3->reset(0);
            if (sam_enabled || v3_use_sam || solospec_use_sam || dmtp_use_sam) session_sam.reset();

            // Helper to ingest `count` MTP-T1 KV rows (`d_x_4H[0..count-1]`, shifted `h_next_toks[0..count-1]`, `pos0..pos0+count-1`)
            // Wave Q3: For decode/SAM batches (`tc <= 64`), write tokens+positions via Compute-Engine pass-by-value kernel
            // (ZERO H2D `cudaMemcpyAsync`, eliminating the `52.8 us/r` WDDM DMA gap between `dmtp_ctx_kv_write` and `dmtp_embed_gather`!).
            auto dmtp_ingest_mtp_rows = [&](const __nv_bfloat16* d_x_4H, const int32_t* h_next_toks, int pos0, int count, int slot_off = 0, bool precomputed_fc_hid = false) {
                if (count <= 0) return;
                for (int off = 0; off < count; off += dmtp_io.max_chunk_T) {
                    const int tc = std::min(dmtp_io.max_chunk_T, count - off);
                    if (tc <= 64) {
                        dmtp::launch_dmtp_write_tok_pos(
                            dmtp_io.d_next_tokens + slot_off, dmtp_io.d_positions + slot_off,
                            h_next_toks + off, pos0 + off, tc, engine->st_main);
                    } else {
                        std::memcpy(dmtp_io.h_next_tokens + slot_off, h_next_toks + off, static_cast<size_t>(tc) * sizeof(int32_t));
                        OPTC_CK(cudaMemcpyAsync(dmtp_io.d_next_tokens + slot_off, dmtp_io.h_next_tokens + slot_off, static_cast<size_t>(tc) * sizeof(int32_t), cudaMemcpyHostToDevice, engine->st_main));
                        dmtp::launch_dmtp_iota_i32(dmtp_io.d_positions + slot_off, pos0 + off, tc, engine->st_main);
                    }
                    drafter_dmtp->ingest_prefill_chunk(
                        nullptr,
                        d_x_4H + static_cast<size_t>(off) * 4 * engine->rt.shape.hidden_size,
                        dmtp_io.d_next_tokens + slot_off,
                        dmtp_io.d_positions + slot_off,
                        tc, pos0 + off, engine->st_main,
                        /*skip_swa=*/false, /*tap_T=*/-1, precomputed_fc_hid);
                    if (off + tc < count) OPTC_CK(cudaStreamSynchronize(engine->st_main));
                }
            };

            // Guard `tap_capture_all_prefill` & `tap_capture_tail_n` so exceptions never leave stale tap state!
            struct TapPrefillGuard {
                OptcEngine* eng;
                bool saved;
                int  saved_tail_n;
                ~TapPrefillGuard() {
                    if (eng) {
                        eng->tap_capture_all_prefill = saved;
                        eng->tap_capture_tail_n      = saved_tail_n;
                    }
                }
            } tap_guard{engine.get(), engine->tap_capture_all_prefill, engine->tap_capture_tail_n};

            const int dmtp_B = drafter_dmtp ? drafter_dmtp->dmtp_block_size : dmtp::kDmtpBlock;
            const int dmtp_K = drafter_dmtp ? drafter_dmtp->dmtp_total_drafts : dmtp::kDmtpTotalDrafts;
            int dmtp_kv_len = 0;
            int mtp_kv_len  = 0;
            int dmtp_pos_base = 0;
            int pending_dmtp_taps_pos0 = 0;
            int pending_dmtp_taps_n    = 0;
            int pending_mtp_pos0       = 0;
            int pending_mtp_n          = 0;
            bool pending_dmtp_ctx_precomp = false;
            bool pending_mtp_h_ready      = false;
            int32_t pending_mtp_toks[dmtp::kDmtpMaxTotalDrafts]{};
            auto flush_pending_dmtp_taps = [&]() {
                if (pending_dmtp_taps_n > 0) {
                    if (pending_dmtp_ctx_precomp) {
                        drafter_dmtp->ingest_precomputed_dmtp_ctx_n(
                            dmtp_io.d_prev_ctx_n,
                            pending_dmtp_taps_n, pending_dmtp_taps_pos0,
                            engine->st_main, /*skip_swa=*/false);
                    } else {
                        drafter_dmtp->ingest_prefill_chunk(
                            dmtp_io.d_prev_taps, nullptr, nullptr, nullptr,
                            pending_dmtp_taps_n, pending_dmtp_taps_pos0,
                            engine->st_main, /*skip_swa=*/false, dmtp_B);
                    }
                    dmtp_kv_len = pending_dmtp_taps_pos0 + pending_dmtp_taps_n;
                    pending_dmtp_taps_n = 0;
                    pending_dmtp_ctx_precomp = false;
                }
            };
            auto flush_pending_mtp_rows = [&]() {
                if (pending_mtp_n > 0) {
                    if (pending_mtp_h_ready) {
                        dmtp_ingest_mtp_rows(
                            dmtp_io.d_prev_mtp_h + static_cast<size_t>(4 * engine->rt.shape.hidden_size),
                            pending_mtp_toks,
                            pending_mtp_pos0,
                            pending_mtp_n,
                            /*slot_off=*/0,
                            /*precomputed_fc_hid=*/true);
                    } else {
                        dmtp_ingest_mtp_rows(
                            dmtp_io.d_pending_x_all + static_cast<size_t>(4 * engine->rt.shape.hidden_size),
                            pending_mtp_toks,
                            pending_mtp_pos0,
                            pending_mtp_n);
                    }
                    mtp_kv_len = pending_mtp_pos0 + pending_mtp_n;
                    pending_mtp_n = 0;
                }
            };

            // Wave R1: Exception-safe RAII async prompt-SAM builder so SessionSam construction overlaps
            // the final GPU prefill chunk on multi-chunk prompts (`off > 0 && is_last`, after ALL DF11 PLE
            // prefetching is already complete -> ZERO PLE pool contention and ZERO `prompt_ms` stall!).
            bool sam_prefill_built = false;
            auto build_session_sam_from_prompt = [&]() {
                if (!any_sam_req || sam_prefill_built) return;
                const int est_max_gen_raw = (req.max_tokens > 0) ? req.max_tokens : 64;
                const int est_avail = std::max(1, engine->max_seq_cap - static_cast<int>(safe_ids.size()) - 2);
                const int est_max_gen = std::min(est_max_gen_raw, est_avail);
                session_sam.reset();
                const size_t sam_cap = static_cast<size_t>(std::max(1024, session_sam.max_tokens() - std::min(est_max_gen + 64, session_sam.max_tokens() / 2)));
                const size_t n_push = std::min(safe_ids.size(), sam_cap);
                session_sam.reserve(n_push + static_cast<size_t>(std::min(est_max_gen, 8192)));
                if (safe_ids.size() <= sam_cap) {
                    session_sam.push_tokens(safe_ids);
                } else {
                    const size_t start_off = safe_ids.size() - sam_cap;
                    for (size_t i = start_off; i < safe_ids.size(); ++i) session_sam.push_token(safe_ids[i]);
                }
                sam_prefill_built = true;
            };
            struct SamFutureGuard {
                std::future<void> fut;
                void wait() { if (fut.valid()) fut.get(); }
                ~SamFutureGuard() { if (fut.valid()) { try { fut.get(); } catch (...) {} } }
            } sam_build_guard;
            auto start_async_sam_build = [&]() {
                if (!any_sam_req || sam_build_guard.fut.valid() || sam_prefill_built) return;
                sam_build_guard.fut = std::async(std::launch::async, [&]() {
                    build_session_sam_from_prompt();
                });
            };

            const bool short_ttft_z1 = short_ttft_z1_enabled() && engine->use_short_ttft_z1;
            bool z1_eng_ckpt_started = false;
            struct Z1CkptGuard {
                OptcEngine* eng;
                bool* started;
                ~Z1CkptGuard() {
                    if (eng && started && *started) {
                        eng->abort_pending_prefix_checkpoint_z1();
                        *started = false;
                    }
                }
            } z1_ckpt_guard{engine.get(), &z1_eng_ckpt_started};

            auto acquire_dmtp_prefix_entry = [&]() -> std::shared_ptr<DmtpPrefixEntry> {
                if (short_ttft_z1) {
                    if (inplace_dmtp_prefix.entry && inplace_dmtp_prefix.entry.use_count() == 1) {
                        auto p = std::move(inplace_dmtp_prefix.entry);
                        inplace_dmtp_prefix.valid = false;
                        return p;
                    }
                    if (!dmtp_prefix_recycle.empty()) {
                        auto p = std::move(dmtp_prefix_recycle.back());
                        dmtp_prefix_recycle.pop_back();
                        return p;
                    }
                }
                return std::make_shared<DmtpPrefixEntry>();
            };

            auto recycle_dmtp_prefix_entry = [&](std::shared_ptr<DmtpPrefixEntry>&& p) {
                if (short_ttft_z1 && p && p.use_count() == 1 && dmtp_prefix_recycle.size() < 2) {
                    dmtp_prefix_recycle.push_back(std::move(p));
                }
            };

            auto find_prethink_split_pos = [&](const std::vector<int32_t>& ids, size_t min_base) -> size_t {
                static const size_t kMinPrethinkLen = static_cast<size_t>(
                    std::max(16, optc_env_int("OPTC_QWEN4_PRETHINK_MIN_LEN", 512)));
                if (!qwen4_prethink_prefix_enabled() || think_open_tok < 0 || ids.size() < kMinPrethinkLen) {
                    return 0;
                }
                const size_t lo = std::max<size_t>(min_base + 1, (ids.size() > 12) ? (ids.size() - 12) : 1);
                for (size_t i = ids.size(); i > lo; --i) {
                    if (ids[i - 1] == think_open_tok) {
                        return i - 1;
                    }
                }
                return 0;
            };

            const bool z8_async_snap = dmtp::z8_async_snap_enabled();

            auto save_dmtp_prethink_state = [&](size_t pt_pos, int tap_T_arg) {
                if (!will_use_dmtp || pt_pos == 0 || pt_pos >= safe_ids.size()) return;
                std::vector<int32_t> pt_ids(safe_ids.begin(), safe_ids.begin() + pt_pos);
                if (!engine->save_prethink_prefix_checkpoint(pt_ids, tap_T_arg)) {
                    inplace_dmtp_prethink_prefix.valid = false;
                    return;
                }
                const int H_eng = engine->rt.shape.hidden_size;
                std::shared_ptr<DmtpPrefixEntry> ep;
                if (inplace_dmtp_prethink_prefix.entry && inplace_dmtp_prethink_prefix.entry.use_count() == 1) {
                    ep = std::move(inplace_dmtp_prethink_prefix.entry);
                } else {
                    ep = std::make_shared<DmtpPrefixEntry>();
                }
                inplace_dmtp_prethink_prefix.valid = false;
                ep->token_ids     = std::move(pt_ids);
                ep->dmtp_pos_base = dmtp_pos_base;
                ep->dmtp_kv_len   = static_cast<int>(pt_pos) - dmtp_pos_base;
                ep->mtp_kv_len    = ep->dmtp_kv_len - 1;
                const size_t px_bytes = static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16);
                if (z8_async_snap) {
                    ep->pending_x_4H.clear();
                    drafter_dmtp->save_snapshot_inplace_prefix(
                        ep->snap, engine->st_main, /*sync=*/false,
                        dmtp_io.d_pending_x_4H, px_bytes, /*use_async_ckpt_stream=*/true);
                } else {
                    ep->pending_x_4H.resize(static_cast<size_t>(4 * H_eng));
                    OPTC_CK(cudaMemcpyAsync(
                        ep->pending_x_4H.data(), dmtp_io.d_pending_x_4H,
                        px_bytes, cudaMemcpyDeviceToHost, engine->st_main));
                    drafter_dmtp->save_snapshot_inplace_prefix(ep->snap, engine->st_main, /*sync=*/false);
                }
                inplace_dmtp_prethink_prefix.entry         = std::move(ep);
                inplace_dmtp_prethink_prefix.kv_generation = engine->inplace_prefix_generation();
                inplace_dmtp_prethink_prefix.valid         = true;
            };

            auto save_dmtp_prefix_states = [&](int logits_row_arg, int tap_T_arg, bool allow_l2_and_disk = true) {
                const size_t L_cur = safe_ids.size();
                const int H_eng = engine->rt.shape.hidden_size;
                bool saved_inplace_eng = false;
                bool engine_l2_handled = false;
                if (short_ttft_z1) {
                    const bool want_eng_l2 = allow_l2_and_disk && (L_cur <= 4096 || cfg_.prefix_ram_mb > 0);
                    if (z1_eng_ckpt_started) {
                        engine->finalize_prefix_checkpoint_z1(logits_row_arg);
                        z1_eng_ckpt_started = false;
                        saved_inplace_eng = true;
                        engine_l2_handled = want_eng_l2;
                    } else {
                        saved_inplace_eng = engine->save_prefix_checkpoint_z1(
                            safe_ids, logits_row_arg, tap_T_arg, /*save_l2=*/want_eng_l2);
                        engine_l2_handled = saved_inplace_eng && want_eng_l2;
                    }
                } else {
                    saved_inplace_eng = engine->save_inplace_prefix_checkpoint(safe_ids, logits_row_arg, tap_T_arg);
                }
                bool saved_dmtp_snap = false;
                if (saved_inplace_eng) {
                    inplace_dmtp_prefix.valid = false;
                    auto ep = acquire_dmtp_prefix_entry();
                    ep->token_ids     = safe_ids;
                    ep->dmtp_kv_len   = dmtp_kv_len;
                    ep->mtp_kv_len    = mtp_kv_len;
                    ep->dmtp_pos_base = dmtp_pos_base;
                    const size_t px_bytes = static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16);
                    if (L_cur > 4096) {
                        // Wave Z5/Z6-1b + Z8-S1: O(1) pinned async in-place prefix snapshot on dedicated `st_ckpt_`!
                        if (z8_async_snap) {
                            ep->pending_x_4H.clear();
                            drafter_dmtp->save_snapshot_inplace_prefix(
                                ep->snap, engine->st_main, /*sync=*/false,
                                dmtp_io.d_pending_x_4H, px_bytes, /*use_async_ckpt_stream=*/true);
                        } else {
                            ep->pending_x_4H.resize(static_cast<size_t>(4 * H_eng));
                            OPTC_CK(cudaMemcpyAsync(
                                ep->pending_x_4H.data(), dmtp_io.d_pending_x_4H,
                                px_bytes, cudaMemcpyDeviceToHost, engine->st_main));
                            drafter_dmtp->save_snapshot_inplace_prefix(ep->snap, engine->st_main, /*sync=*/false);
                        }
                    } else {
                        ep->pending_x_4H.resize(static_cast<size_t>(4 * H_eng));
                        OPTC_CK(cudaMemcpyAsync(
                            ep->pending_x_4H.data(), dmtp_io.d_pending_x_4H,
                            px_bytes, cudaMemcpyDeviceToHost, engine->st_main));
                        drafter_dmtp->save_snapshot(ep->snap, engine->st_main);
                    }
                    inplace_dmtp_prefix.entry = std::move(ep);
                    inplace_dmtp_prefix.kv_generation = engine->inplace_prefix_generation();
                    inplace_dmtp_prefix.valid = true;
                    if (inplace_dmtp_prethink_prefix.valid && inplace_dmtp_prethink_prefix.entry != nullptr) {
                        if (engine->match_prethink_prefix(safe_ids) == InplacePrefixMatch::PREFIX_EXT) {
                            inplace_dmtp_prethink_prefix.kv_generation = inplace_dmtp_prefix.kv_generation;
                        } else {
                            inplace_dmtp_prethink_prefix.valid = false;
                        }
                    }
                    saved_dmtp_snap = true;
                }
                if (allow_l2_and_disk && L_cur <= 4096) {
                    if (!engine_l2_handled) {
                        engine->save_prefix_snapshot(safe_ids, logits_row_arg, tap_T_arg);
                    }
                    const uint64_t pkey = OptcEngine::hash_prefix(safe_ids, req_steering_salt);
                    auto lit = std::find(dmtp_prefix_lru.begin(), dmtp_prefix_lru.end(), pkey);
                    if (lit != dmtp_prefix_lru.end()) dmtp_prefix_lru.erase(lit);
                    while (dmtp_prefix_cache.find(pkey) == dmtp_prefix_cache.end() &&
                           dmtp_prefix_cache.size() >= kMaxDmtpPrefixCache &&
                           !dmtp_prefix_lru.empty()) {
                        auto ev_it = dmtp_prefix_cache.find(dmtp_prefix_lru.front());
                        if (ev_it != dmtp_prefix_cache.end()) {
                            auto ev_ptr = std::move(ev_it->second);
                            dmtp_prefix_cache.erase(ev_it);
                            recycle_dmtp_prefix_entry(std::move(ev_ptr));
                        }
                        dmtp_prefix_lru.erase(dmtp_prefix_lru.begin());
                    }
                    if (saved_dmtp_snap) {
                        if (short_ttft_z1) {
                            // Wave Z1c: O(1) zero-copy immutable shared_ptr share (eliminates 4.55 ms 18.6 MiB deep copy!)
                            auto prev_it = dmtp_prefix_cache.find(pkey);
                            if (prev_it != dmtp_prefix_cache.end()) {
                                auto old_ptr = std::move(prev_it->second);
                                prev_it->second = inplace_dmtp_prefix.entry;
                                recycle_dmtp_prefix_entry(std::move(old_ptr));
                            } else {
                                dmtp_prefix_cache[pkey] = inplace_dmtp_prefix.entry;
                            }
                        } else {
                            dmtp_prefix_cache[pkey] = std::make_shared<DmtpPrefixEntry>(*inplace_dmtp_prefix.entry);
                        }
                    } else {
                        auto ep = acquire_dmtp_prefix_entry();
                        ep->token_ids     = safe_ids;
                        ep->dmtp_kv_len   = dmtp_kv_len;
                        ep->mtp_kv_len    = mtp_kv_len;
                        ep->dmtp_pos_base = dmtp_pos_base;
                        ep->pending_x_4H.resize(static_cast<size_t>(4 * H_eng));
                        OPTC_CK(cudaMemcpyAsync(
                            ep->pending_x_4H.data(), dmtp_io.d_pending_x_4H,
                            ep->pending_x_4H.size() * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToHost, engine->st_main));
                        drafter_dmtp->save_snapshot(ep->snap, engine->st_main);
                        dmtp_prefix_cache[pkey] = std::move(ep);
                    }
                    dmtp_prefix_lru.push_back(pkey);
                }
            };

            auto t_pre0 = std::chrono::steady_clock::now();
            int32_t next_tok = 0;
            int last_T = 1;
            int last_pos_off = 0;
            bool prefill_handled = false;
            if (will_use_dmtp) {
                // 1) Fast path: Zero-VRAM In-Place GPU Prefix Reuse (EXACT match at ANY L up to 1M!)
                if (inplace_dmtp_prefix.valid &&
                    inplace_dmtp_prefix.entry != nullptr &&
                    inplace_dmtp_prefix.kv_generation == engine->inplace_prefix_generation() &&
                    engine->match_inplace_prefix(safe_ids, /*allow_extension=*/false) == InplacePrefixMatch::EXACT &&
                    inplace_dmtp_prefix.entry->token_ids == safe_ids) {
                    if (engine->try_restore_inplace_prefix(safe_ids, /*allow_extension=*/false, nullptr, /*sync=*/false) > 0) {
                        const auto& entry = *inplace_dmtp_prefix.entry;
                        const size_t px_bytes = static_cast<size_t>(4 * engine->rt.shape.hidden_size) * sizeof(__nv_bfloat16);
                        const bool use_z8_restore = z8_async_snap && entry.snap.has_pinned_pending_x(px_bytes);
                        if (use_z8_restore) {
                            // Wave Z8-S1: Stream 18.5 MiB DMTP H2D + pinned pending_x_4H onto `st_ckpt_` so
                            // `sample_from_current_logits()` & TTFT never stall behind DMTP restore!
                            drafter_dmtp->restore_snapshot_inplace_prefix(
                                entry.snap, engine->st_main, dmtp_io.d_pending_x_4H, px_bytes, /*use_async_ckpt_stream=*/true);
                        } else if (entry.snap.has_pinned_pending_x(px_bytes)) {
                            // Snapshot was captured with pinned `pending_x_4H` (runtime toggle OFF): restore from pinned slab on `st_main`!
                            drafter_dmtp->restore_snapshot_inplace_prefix(
                                entry.snap, engine->st_main, dmtp_io.d_pending_x_4H, px_bytes, /*use_async_ckpt_stream=*/false);
                        } else {
                            // Wave Z5 (VSM #6): O(1) in-place prefix restore (87.5 ms -> ~3-5 ms Warm 64K TTFT!)
                            drafter_dmtp->restore_snapshot_inplace_prefix(entry.snap, engine->st_main);
                            OPTC_CK(cudaMemcpyAsync(
                                dmtp_io.d_pending_x_4H, entry.pending_x_4H.data(),
                                entry.pending_x_4H.size() * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, engine->st_main));
                        }
                        dmtp_kv_len   = entry.dmtp_kv_len;
                        mtp_kv_len    = entry.mtp_kv_len;
                        dmtp_pos_base = entry.dmtp_pos_base;
                        if (!use_z8_restore) {
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                        } else if (!is_sampled_req && !(engine->last_out_was_mapped && engine->h_out_mapped != nullptr)) {
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                        }
                        st.cache_n = st.prompt_tokens;
                        last_T = engine->last_tap_T;
                        last_pos_off = 0;
                        next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                        if (use_z8_restore) {
                            drafter_dmtp->observe_session_tokens_async_ckpt(&next_tok, 1, engine->st_main);
                        } else {
                            drafter_dmtp->observe_session_tokens(&next_tok, 1, engine->st_main);
                        }
                        prefill_handled = true;
                    }
                }
                // 2) Fallback: Short-context host LRU DMTP prefix cache (L <= 4096 multi-prompt switching)
                if (!prefill_handled) {
                    const uint64_t pkey = OptcEngine::hash_prefix(safe_ids, req_steering_salt);
                    auto dit = dmtp_prefix_cache.find(pkey);
                    if (dit != dmtp_prefix_cache.end() && dit->second != nullptr && dit->second->token_ids == safe_ids) {
                        if (engine->try_restore_prefix(safe_ids)) {
                            const auto& entry = *dit->second;
                            auto lit = std::find(dmtp_prefix_lru.begin(), dmtp_prefix_lru.end(), pkey);
                            if (lit != dmtp_prefix_lru.end()) {
                                dmtp_prefix_lru.erase(lit);
                                dmtp_prefix_lru.push_back(pkey);
                            }
                            drafter_dmtp->restore_snapshot(entry.snap, engine->st_main);
                            OPTC_CK(cudaMemcpyAsync(
                                dmtp_io.d_pending_x_4H, entry.pending_x_4H.data(),
                                entry.pending_x_4H.size() * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, engine->st_main));
                            dmtp_kv_len   = entry.dmtp_kv_len;
                            mtp_kv_len    = entry.mtp_kv_len;
                            dmtp_pos_base = entry.dmtp_pos_base;
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            st.cache_n = st.prompt_tokens;
                            last_T = engine->last_tap_T;
                            last_pos_off = 0;
                            next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                            drafter_dmtp->observe_session_tokens(&next_tok, 1, engine->st_main);
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            prefill_handled = true;
                        } else {
                            // Engine prefix cache was cleared/evicted -> drop stale DMTP snapshot too
                            auto ev_ptr = std::move(dit->second);
                            dmtp_prefix_cache.erase(dit);
                            recycle_dmtp_prefix_entry(std::move(ev_ptr));
                            auto lit = std::find(dmtp_prefix_lru.begin(), dmtp_prefix_lru.end(), pkey);
                            if (lit != dmtp_prefix_lru.end()) dmtp_prefix_lru.erase(lit);
                        }
                    }
                }
            } else if (!need_v3_prefill_warm) {
                // 1) Fast path: Zero-VRAM In-Place GPU Prefix Reuse (EXACT match at ANY L up to 1M!)
                if (engine->try_restore_inplace_prefix(safe_ids, /*allow_extension=*/false, nullptr, /*sync=*/true) > 0) {
                    st.cache_n = st.prompt_tokens;
                    last_T = engine->last_tap_T;
                    last_pos_off = 0;
                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                    prefill_handled = true;
                } else if (engine->try_restore_prefix(safe_ids)) {
                    // P0 Fix: PrefixSnapshot already contains post-final-token state (cur_pos == N),
                    // exact last-token logits/argmax (row 0), dPosIds[0] == N-1, and compacted taps (last_tap_T == 1).
                    // NEVER re-ingest safe_ids.back() or advance cur_pos!
                    st.cache_n = st.prompt_tokens;
                    last_T = engine->last_tap_T;
                    last_pos_off = 0;
                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                    prefill_handled = true;
                }
            }

            // 3) Multi-Turn Zero-VRAM In-Place GPU Prefix Extension (prefills ONLY the new suffix `safe_ids[L_old .. L_new)`!)
            if (!prefill_handled && !need_v3_prefill_warm) {
                if (static_cast<int>(safe_ids.size()) > engine->max_seq_cap) {
                    throw std::out_of_range(
                        "Prompt length " + std::to_string(safe_ids.size()) +
                        " exceeds max_seq_cap " + std::to_string(engine->max_seq_cap));
                }
                const size_t step_sz = (engine->gdn_tc_max_T >= 64) ? static_cast<size_t>(engine->gdn_tc_max_T) : 12;
                const bool dmtp_ext_primary =
                    will_use_dmtp &&
                    inplace_dmtp_prefix.valid &&
                    inplace_dmtp_prefix.entry != nullptr &&
                    inplace_dmtp_prefix.kv_generation == engine->inplace_prefix_generation() &&
                    engine->match_inplace_prefix_primary(safe_ids, /*allow_extension=*/true) == InplacePrefixMatch::PREFIX_EXT;
                const bool dmtp_ext_prethink =
                    !dmtp_ext_primary &&
                    will_use_dmtp &&
                    inplace_dmtp_prethink_prefix.valid &&
                    inplace_dmtp_prethink_prefix.entry != nullptr &&
                    inplace_dmtp_prethink_prefix.kv_generation == engine->inplace_prefix_generation() &&
                    engine->match_prethink_prefix(safe_ids) == InplacePrefixMatch::PREFIX_EXT;
                if (dmtp_ext_primary || dmtp_ext_prethink) {
                    std::shared_ptr<DmtpPrefixEntry> ext_src_entry =
                        dmtp_ext_primary ? inplace_dmtp_prefix.entry : inplace_dmtp_prethink_prefix.entry;
                    const size_t L_old = ext_src_entry->token_ids.size();
                    const size_t L_new = safe_ids.size();
                    const size_t delta = L_new - L_old;
                    const int H_eng = engine->rt.shape.hidden_size;
                    const int W_tail = dmtp::dmtp_prefill_tail_window();
                    const int decode_headroom = std::min(
                        drafter_dmtp->max_ctx / 2,
                        std::max(4096, (req.max_tokens > 0 ? req.max_tokens : 4096)));
                    const bool fits_dmtp_kv =
                        (ext_src_entry->dmtp_kv_len + static_cast<int>(delta) <= drafter_dmtp->max_ctx);
                    const bool prefer_tail_reset =
                        (W_tail > 0 && delta >= static_cast<size_t>(W_tail) &&
                         W_tail <= engine->tap_buf_cap && W_tail <= dmtp_io.max_chunk_T &&
                         ext_src_entry->dmtp_kv_len + static_cast<int>(delta) + decode_headroom > drafter_dmtp->max_ctx);
                    const bool can_extend_dmtp_kv = fits_dmtp_kv && !prefer_tail_reset;
                    const size_t reset_win = (W_tail > 0) ? std::min(delta, static_cast<size_t>(W_tail)) : 0;
                    const bool can_reset_dmtp_tail =
                        (!can_extend_dmtp_kv && reset_win >= 1 &&
                         reset_win <= static_cast<size_t>(engine->tap_buf_cap) &&
                         reset_win <= static_cast<size_t>(dmtp_io.max_chunk_T));

                    if (can_extend_dmtp_kv || can_reset_dmtp_tail) {
                        struct ExtGuard {
                            OptcEngine* eng;
                            InplaceDmtpPrefixEntry* dmtp_ck;
                            InplaceDmtpPrefixEntry* dmtp_pt_ck;
                            bool committed = false;
                            ~ExtGuard() {
                                if (!committed) {
                                    if (eng) eng->invalidate_inplace_prefix();
                                    if (dmtp_ck) dmtp_ck->valid = false;
                                    if (dmtp_pt_ck) dmtp_pt_ck->valid = false;
                                }
                            }
                        } ext_guard{engine.get(), &inplace_dmtp_prefix, &inplace_dmtp_prethink_prefix};

                        if (can_extend_dmtp_kv) {
                            const int restored_len = dmtp_ext_prethink
                                ? engine->try_restore_prethink_prefix(safe_ids, /*sync=*/false)
                                : engine->try_restore_inplace_prefix(safe_ids, /*allow_extension=*/true, nullptr, /*sync=*/false);
                            if (restored_len == static_cast<int>(L_old)) {
                                const auto& entry = *ext_src_entry;
                                const size_t px_bytes = static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16);
                                const bool use_z8_ext_restore = z8_async_snap && entry.snap.has_pinned_pending_x(px_bytes);
                                if (use_z8_ext_restore) {
                                    // Wave Z8-S1: Stream 18.5 MiB DMTP H2D onto `st_ckpt_` in parallel with target
                                    // multi-turn suffix prefill (`engine->prefill_tokens`) — 0 host stall!
                                    drafter_dmtp->restore_snapshot_inplace_prefix(
                                        entry.snap, engine->st_main, dmtp_io.d_pending_x_4H, px_bytes, /*use_async_ckpt_stream=*/true);
                                } else if (entry.snap.has_pinned_pending_x(px_bytes)) {
                                    drafter_dmtp->restore_snapshot_inplace_prefix(
                                        entry.snap, engine->st_main, dmtp_io.d_pending_x_4H, px_bytes, /*use_async_ckpt_stream=*/false);
                                } else {
                                    drafter_dmtp->restore_snapshot_inplace_prefix(entry.snap, engine->st_main);
                                    OPTC_CK(cudaMemcpyAsync(
                                        dmtp_io.d_pending_x_4H, entry.pending_x_4H.data(),
                                        entry.pending_x_4H.size() * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, engine->st_main));
                                }
                                dmtp_kv_len   = entry.dmtp_kv_len;
                                mtp_kv_len    = entry.mtp_kv_len;
                                dmtp_pos_base = entry.dmtp_pos_base;
                                if (!use_z8_ext_restore) {
                                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                }

                                bool deferred_ext_mtp_pending = false;
                                if (use_z8_ext_restore) {
                                    deferred_ext_mtp_pending = (dmtp_kv_len > 0 && mtp_kv_len == dmtp_kv_len - 1);
                                } else {
                                    if (dmtp_kv_len > 0 && mtp_kv_len == dmtp_kv_len - 1) {
                                        dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[L_old], mtp_kv_len, 1);
                                        mtp_kv_len = dmtp_kv_len;
                                    }
                                    drafter_dmtp->observe_session_tokens(safe_ids.data() + L_old, static_cast<int>(delta), engine->st_main);
                                }
                                engine->tap_capture_all_prefill = true;
                                engine->tap_capture_tail_n      = 0;
                                const size_t chunk_cap = std::min({step_sz, static_cast<size_t>(std::max(1, engine->tap_buf_cap)), static_cast<size_t>(dmtp_io.max_chunk_T)});
                                const size_t prethink_pos = find_prethink_split_pos(safe_ids, L_old);
                                size_t off = L_old;
                                while (off < L_new) {
                                    size_t len = std::min(chunk_cap, L_new - off);
                                    if (prethink_pos > off && prethink_pos < off + len) {
                                        len = prethink_pos - off;
                                    }
                                    const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                                    const bool is_last = (off + len >= L_new);
                                    const int rel_off = static_cast<int>(off) - dmtp_pos_base;
                                    std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                                    if (off > L_old && is_last) start_async_sam_build();
                                    next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, nullptr, 0, /*defer_sync=*/(is_last && short_ttft_z1));
                                    last_T = engine->last_tap_T;
                                    last_pos_off = static_cast<int>(len) - 1;
                                    if (is_last && short_ttft_z1) {
                                        z1_eng_ckpt_started = engine->begin_prefix_checkpoint_z1(
                                            safe_ids, /*logits_row=*/0, /*tap_T=*/last_T,
                                            /*save_l2=*/(L_new <= 4096 || cfg_.prefix_ram_mb > 0), /*defer_argmax_and_archive=*/true);
                                    }
                                    if (use_z8_ext_restore && off == L_old) {
                                        if (deferred_ext_mtp_pending) {
                                            dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[L_old], mtp_kv_len, 1);
                                            mtp_kv_len = dmtp_kv_len;
                                            deferred_ext_mtp_pending = false;
                                        }
                                        drafter_dmtp->observe_session_tokens(safe_ids.data() + L_old, static_cast<int>(delta), engine->st_main);
                                    }

                                    const bool skip_swa = (off + len + static_cast<size_t>(dmtp::kDmtpRing) <= L_new);
                                    drafter_dmtp->ingest_prefill_chunk(
                                        engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                        static_cast<int32_t>(len), rel_off,
                                        engine->st_main, skip_swa, last_T);

                                    const size_t mtp_n = (is_last || is_prethink_cut) ? (len - 1) : len;
                                    if (mtp_n > 0) {
                                        dmtp_ingest_mtp_rows(
                                            engine->last_layer_dX(),
                                            safe_ids.data() + off + 1,
                                            rel_off,
                                            static_cast<int>(mtp_n));
                                    }
                                    if (is_last || is_prethink_cut) {
                                        OPTC_CK(cudaMemcpyAsync(
                                            dmtp_io.d_pending_x_4H,
                                            engine->last_layer_dX() + static_cast<size_t>(len - 1) * 4 * H_eng,
                                            static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16),
                                            cudaMemcpyDeviceToDevice, engine->st_main));
                                    }
                                    if (is_prethink_cut) {
                                        save_dmtp_prethink_state(prethink_pos, last_T);
                                        const int pt_kv_len = static_cast<int>(prethink_pos) - dmtp_pos_base;
                                        if (pt_kv_len > 0) {
                                            dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[prethink_pos], pt_kv_len - 1, 1);
                                        }
                                    } else {
                                        OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                        if (is_last && short_ttft_z1) engine->note_prefill_stream_synced();
                                    }
                                    off += len;
                                }
                                dmtp_kv_len = static_cast<int>(L_new) - dmtp_pos_base;
                                mtp_kv_len  = dmtp_kv_len - 1;
                                st.cache_n  = static_cast<int>(L_old);
                                save_dmtp_prefix_states(/*logits_row=*/0, /*tap_T=*/last_T);
                                ext_guard.committed = true;
                                if (mid_edit_active_) {
                                    engine->mid_edit_erase_range(static_cast<int32_t>(L_old), (std::numeric_limits<int32_t>::max)());
                                    engine->mid_edit_commit_session(safe_ids, req_steering_salt);
                                }
                                next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                                drafter_dmtp->observe_session_tokens(&next_tok, 1, engine->st_main);
                                prefill_handled = true;
                            }
                        } else if (can_reset_dmtp_tail) {
                            const int restored_len = dmtp_ext_prethink
                                ? engine->try_restore_prethink_prefix(safe_ids, /*sync=*/true)
                                : engine->try_restore_inplace_prefix(safe_ids, /*allow_extension=*/true, nullptr, /*sync=*/true);
                            if (restored_len == static_cast<int>(L_old)) {
                                const size_t split_pos = L_new - reset_win;
                                const size_t prethink_pos = find_prethink_split_pos(safe_ids, std::max(L_old, split_pos));
                                dmtp_pos_base = static_cast<int>(split_pos);
                                bool dmtp_reset_done = false;
                                bool dmtp_obs_done   = false;
                                size_t off = L_old;
                                while (off < L_new) {
                                    size_t len = std::min(step_sz, L_new - off);
                                    if (prethink_pos > off && prethink_pos < off + len) {
                                        len = prethink_pos - off;
                                    }
                                    const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                                    const bool is_last = (off + len >= L_new);
                                    const size_t next_off = off + len;
                                    const int32_t* next_ptr = (next_off < L_new) ? (safe_ids.data() + next_off) : nullptr;
                                    const int next_len = (next_off < L_new) ? static_cast<int>(std::min(step_sz, L_new - next_off)) : 0;
                                    const size_t ov_start = std::max(off, split_pos);
                                    const size_t ov_end   = off + len;
                                    const size_t ov_n     = (ov_end > ov_start) ? (ov_end - ov_start) : 0;
                                    std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);

                                    if (ov_n == 0) {
                                        engine->tap_capture_all_prefill = false;
                                        engine->tap_capture_tail_n      = 0;
                                        next_tok = engine->prefill_tokens(chunk, /*skip_head=*/true, next_ptr, next_len);
                                        last_T = engine->last_tap_T;
                                        last_pos_off = static_cast<int>(len) - 1;
                                    } else {
                                        if (!dmtp_reset_done) {
                                            drafter_dmtp->reset_state(engine->st_main);
                                            dmtp_reset_done = true;
                                            drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L_new), engine->st_main);
                                            dmtp_obs_done = true;
                                        }
                                        engine->tap_capture_all_prefill = true;
                                        engine->tap_capture_tail_n      = static_cast<int>(ov_n);
                                        if (off > L_old && is_last) start_async_sam_build();
                                        next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len, /*defer_sync=*/(is_last && short_ttft_z1));
                                        last_T = engine->last_tap_T;
                                        last_pos_off = static_cast<int>(len) - 1;
                                        if (is_last && short_ttft_z1) {
                                            z1_eng_ckpt_started = engine->begin_prefix_checkpoint_z1(
                                                safe_ids, /*logits_row=*/0, /*tap_T=*/last_T,
                                                /*save_l2=*/(L_new <= 4096 || cfg_.prefix_ram_mb > 0), /*defer_argmax_and_archive=*/true);
                                        }

                                        const int rel_off = static_cast<int>(ov_start) - dmtp_pos_base;
                                        const size_t local_row0 = ov_start - off;
                                        const bool skip_swa = (ov_end + static_cast<size_t>(dmtp::kDmtpRing) <= L_new);
                                        drafter_dmtp->ingest_prefill_chunk(
                                            engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                            static_cast<int32_t>(ov_n), rel_off,
                                            engine->st_main, skip_swa, last_T);
                                        const size_t mtp_n = (is_last || is_prethink_cut) ? (ov_n - 1) : ov_n;
                                        if (mtp_n > 0) {
                                            dmtp_ingest_mtp_rows(
                                                engine->last_layer_dX() + local_row0 * 4 * static_cast<size_t>(H_eng),
                                                safe_ids.data() + ov_start + 1,
                                                rel_off,
                                                static_cast<int>(mtp_n));
                                        }
                                        if (is_last || is_prethink_cut) {
                                            OPTC_CK(cudaMemcpyAsync(
                                                dmtp_io.d_pending_x_4H,
                                                engine->last_layer_dX() + static_cast<size_t>(len - 1) * 4 * H_eng,
                                                static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16),
                                                cudaMemcpyDeviceToDevice, engine->st_main));
                                        }
                                        if (is_prethink_cut) {
                                            save_dmtp_prethink_state(prethink_pos, last_T);
                                            const int pt_kv_len = static_cast<int>(prethink_pos) - dmtp_pos_base;
                                            if (pt_kv_len > 0) {
                                                dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[prethink_pos], pt_kv_len - 1, 1);
                                            }
                                        } else {
                                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                            if (is_last && short_ttft_z1) engine->note_prefill_stream_synced();
                                        }
                                    }
                                    off += len;
                                }
                                engine->tap_capture_tail_n = 0;
                                if (!dmtp_obs_done) {
                                    drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L_new), engine->st_main);
                                }
                                dmtp_kv_len = static_cast<int>(L_new) - dmtp_pos_base;
                                mtp_kv_len  = dmtp_kv_len - 1;
                                st.cache_n  = static_cast<int>(L_old);
                                save_dmtp_prefix_states(/*logits_row=*/0, /*tap_T=*/last_T);
                                ext_guard.committed = true;
                                if (mid_edit_active_) {
                                    engine->mid_edit_erase_range(static_cast<int32_t>(L_old), (std::numeric_limits<int32_t>::max)());
                                    engine->mid_edit_commit_session(safe_ids, req_steering_salt);
                                }
                                next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                                drafter_dmtp->observe_session_tokens(&next_tok, 1, engine->st_main);
                                prefill_handled = true;
                            }
                        }
                    }
                } else if (!will_use_dmtp &&
                           engine->match_inplace_prefix(safe_ids, /*allow_extension=*/true) == InplacePrefixMatch::PREFIX_EXT) {
                    struct ExtGuard {
                        OptcEngine* eng;
                        bool committed = false;
                        ~ExtGuard() { if (!committed && eng) eng->invalidate_inplace_prefix(); }
                    } ext_guard{engine.get()};

                    const int restored_len = engine->try_restore_inplace_prefix(safe_ids, /*allow_extension=*/true, nullptr, /*sync=*/true);
                    if (restored_len > 0) {
                        if (drafter_v3 || drafter_dmtp) engine->tap_capture_all_prefill = false;
                        const size_t prethink_pos = find_prethink_split_pos(safe_ids, static_cast<size_t>(restored_len));
                        size_t off = static_cast<size_t>(restored_len);
                        while (off < safe_ids.size()) {
                            size_t len = std::min(step_sz, safe_ids.size() - off);
                            if (prethink_pos > off && prethink_pos < off + len) {
                                len = prethink_pos - off;
                            }
                            const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                            const bool is_last = (off + len >= safe_ids.size());
                            const size_t next_off = off + len;
                            const int32_t* next_ptr = (next_off < safe_ids.size()) ? (safe_ids.data() + next_off) : nullptr;
                            const int next_len = (next_off < safe_ids.size()) ? static_cast<int>(std::min(step_sz, safe_ids.size() - next_off)) : 0;
                            std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                            if (off > static_cast<size_t>(restored_len) && is_last) start_async_sam_build();
                            next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len);
                            last_T = engine->last_tap_T;
                            last_pos_off = static_cast<int>(len) - 1;
                            if (is_prethink_cut) {
                                std::vector<int32_t> pt_ids(safe_ids.begin(), safe_ids.begin() + prethink_pos);
                                (void)engine->save_prethink_prefix_checkpoint(pt_ids, /*tap_T=*/last_T);
                            }
                            off += len;
                        }
                        st.cache_n = restored_len;
                        if (short_ttft_z1) {
                            const bool saved_z1 = engine->save_prefix_checkpoint_z1(
                                safe_ids, /*logits_row=*/0, /*tap_T=*/last_T, /*save_l2=*/(safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0));
                            if (!saved_z1 && (safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0)) {
                                engine->save_prefix_snapshot(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                            }
                        } else {
                            engine->save_inplace_prefix_checkpoint(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                            if (safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0) engine->save_prefix_snapshot(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                        }
                        ext_guard.committed = true;
                        if (mid_edit_active_) {
                            engine->mid_edit_erase_range(restored_len, (std::numeric_limits<int32_t>::max)());
                            engine->mid_edit_commit_session(safe_ids, req_steering_salt);
                        }
                        next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                        prefill_handled = true;
                    }
                } else if (!will_use_dmtp) {
                    // Track D3a-2: Multi-Branch RadixPrefixPool O(L) longest-prefix restore for diverging branches!
                    bool radix_exact = false;
                    const int restored_len = engine->try_restore_longest_prefix(safe_ids, &radix_exact);
                    if (restored_len > 0) {
                        if (radix_exact && restored_len == static_cast<int>(safe_ids.size())) {
                            st.cache_n = st.prompt_tokens;
                            last_T = engine->last_tap_T;
                            last_pos_off = 0;
                            next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                            prefill_handled = true;
                        } else if (restored_len < static_cast<int>(safe_ids.size())) {
                            if (drafter_v3 || drafter_dmtp) engine->tap_capture_all_prefill = false;
                            const size_t prethink_pos = find_prethink_split_pos(safe_ids, static_cast<size_t>(restored_len));
                            size_t off = static_cast<size_t>(restored_len);
                            while (off < safe_ids.size()) {
                                size_t len = std::min(step_sz, safe_ids.size() - off);
                                if (prethink_pos > off && prethink_pos < off + len) {
                                    len = prethink_pos - off;
                                }
                                const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                                const bool is_last = (off + len >= safe_ids.size());
                                const size_t next_off = off + len;
                                const int32_t* next_ptr = (next_off < safe_ids.size()) ? (safe_ids.data() + next_off) : nullptr;
                                const int next_len = (next_off < safe_ids.size()) ? static_cast<int>(std::min(step_sz, safe_ids.size() - next_off)) : 0;
                                std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                                if (off > static_cast<size_t>(restored_len) && is_last) start_async_sam_build();
                                next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len);
                                last_T = engine->last_tap_T;
                                last_pos_off = static_cast<int>(len) - 1;
                                if (is_prethink_cut) {
                                    std::vector<int32_t> pt_ids(safe_ids.begin(), safe_ids.begin() + prethink_pos);
                                    (void)engine->save_prethink_prefix_checkpoint(pt_ids, /*tap_T=*/last_T);
                                }
                                off += len;
                            }
                            st.cache_n = restored_len;
                            if (short_ttft_z1) {
                                const bool saved_z1 = engine->save_prefix_checkpoint_z1(
                                    safe_ids, /*logits_row=*/0, /*tap_T=*/last_T, /*save_l2=*/(safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0));
                                if (!saved_z1 && (safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0)) {
                                    engine->save_prefix_snapshot(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                                }
                            } else {
                                engine->save_inplace_prefix_checkpoint(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                                if (safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0) engine->save_prefix_snapshot(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                            }
                            next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                            prefill_handled = true;
                        }
                    }
                }
            }

            // Opt-in Mid-Context Edit Spliced Prefix Healing (hybrid GDN+QSA only; 0% overhead when OFF!)
            auto cut_len_for_mid_edit = [&](size_t cur_off, size_t cur_len, size_t stride_sz, size_t end_ckpt_sz) -> size_t {
                if (!mid_edit_active_ || stride_sz == 0) return cur_len;
                const size_t next_stride = ((cur_off / stride_sz) + 1ULL) * stride_sz;
                if (next_stride > cur_off && next_stride < cur_off + cur_len) {
                    cur_len = next_stride - cur_off;
                }
                if (end_ckpt_sz > cur_off && end_ckpt_sz < cur_off + cur_len) {
                    cur_len = end_ckpt_sz - cur_off;
                }
                return cur_len;
            };
            auto maybe_capture_mid_edit = [&](size_t new_pos, size_t stride_sz, size_t end_ckpt_sz, int32_t pinned_pos = -1) {
                if (!mid_edit_active_ || new_pos == 0 || (new_pos % 16ULL) != 0) return;
                if ((stride_sz > 0 && (new_pos % stride_sz) == 0) || (end_ckpt_sz > 0 && new_pos == end_ckpt_sz)) {
                    (void)engine->mid_edit_capture_ckpt(mid_edit_cfg_.max_ram_mb, pinned_pos);
                }
            };

            const int32_t dmtp_splice_tail_win = will_use_dmtp ? dmtp::dmtp_prefill_tail_window() : 0;
            const bool dmtp_splice_ok = !will_use_dmtp || (dmtp_splice_tail_win > 0);
            if (!prefill_handled && mid_edit_active_ && dmtp_splice_ok && !need_v3_prefill_warm &&
                !engine->should_use_layer_prefill(static_cast<int>(safe_ids.size())) &&
                static_cast<int>(safe_ids.size()) <= engine->max_seq_cap) {
                std::vector<int32_t> me_old_toks;
                std::vector<int32_t> me_ckpts;
                if (engine->mid_edit_query_bank(req_steering_salt, me_old_toks, me_ckpts)) {
                    const int32_t dmtp_min_tail = will_use_dmtp
                        ? std::max<int32_t>(dmtp::kDmtpRing, dmtp_splice_tail_win)
                        : 0;
                    const mid_edit::MidEditSplicePlan me_plan = mid_edit::detect_mid_edit_splice_plan(
                        me_old_toks, safe_ids, me_ckpts, mid_edit_cfg_, dmtp_min_tail, /*exact_dmtp_ckpt_pos=*/-1);
                    if (me_plan.valid && engine->ensure_vmm_kv_committed(static_cast<int>(safe_ids.size()))) {
                        struct MidEditSpliceGuard {
                            OptcEngine* eng = nullptr;
                            InplaceDmtpPrefixEntry* dmtp_ck = nullptr;
                            InplaceDmtpPrefixEntry* dmtp_pt_ck = nullptr;
                            bool committed = false;
                            ~MidEditSpliceGuard() {
                                if (eng) {
                                    eng->tap_capture_tail_n = 0;
                                    eng->tap_capture_all_prefill = false;
                                    if (!committed) {
                                        eng->invalidate_inplace_prefix();
                                        eng->mid_edit_clear();
                                    }
                                }
                                if (!committed) {
                                    if (dmtp_ck) dmtp_ck->valid = false;
                                    if (dmtp_pt_ck) dmtp_pt_ck->valid = false;
                                }
                            }
                        } splice_guard{engine.get(), &inplace_dmtp_prefix, &inplace_dmtp_prethink_prefix};

                        const size_t L = safe_ids.size();
                        const size_t step_sz = (engine->gdn_tc_max_T >= 64) ? static_cast<size_t>(engine->gdn_tc_max_T) : 12;
                        const size_t eff_stride = static_cast<size_t>(mid_edit::compute_effective_ckpt_stride(
                            static_cast<int32_t>(L), engine->mid_edit_ckpt_bytes(), mid_edit_cfg_));
                        const size_t end_ckpt_pos = (L > 16) ? (((L - 1ULL) / 16ULL) * 16ULL) : 0ULL;

                        // Erase stale checkpoints inside overwritten edit+heal span and past ckpt_tail_pos before Phase 1
                        engine->mid_edit_erase_range(me_plan.ckpt_edit_pos, me_plan.heal_end);
                        engine->mid_edit_erase_range(me_plan.ckpt_tail_pos, (std::numeric_limits<int32_t>::max)());

                        // Phase 1: Re-prefill ONLY [ckpt_edit_pos .. heal_end) overwriting QSA KV & Indexer in-place
                        if (engine->mid_edit_restore_ckpt(me_plan.ckpt_edit_pos)) {
                            engine->tap_capture_all_prefill = false;
                            engine->tap_capture_tail_n      = 0;
                            size_t off = static_cast<size_t>(me_plan.ckpt_edit_pos);
                            const size_t p1_end = static_cast<size_t>(me_plan.heal_end);
                            while (off < p1_end) {
                                size_t len = std::min(step_sz, p1_end - off);
                                len = cut_len_for_mid_edit(off, len, eff_stride, 0ULL);
                                const size_t next_off = off + len;
                                const int32_t* next_ptr = (next_off < p1_end) ? (safe_ids.data() + next_off) : nullptr;
                                const int next_len = (next_off < p1_end) ? static_cast<int>(std::min(step_sz, p1_end - next_off)) : 0;
                                std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                                (void)engine->prefill_tokens(chunk, /*skip_head=*/true, next_ptr, next_len);
                                off += len;
                                maybe_capture_mid_edit(off, eff_stride, 0ULL, /*pinned_pos=*/me_plan.ckpt_tail_pos);
                            }

                            // Phase 2: Splice jump to ckpt_tail_pos and prefill [ckpt_tail_pos .. L)
                            if (engine->mid_edit_restore_ckpt(me_plan.ckpt_tail_pos)) {
                                if (will_use_dmtp) {
                                    const int H_eng = engine->rt.shape.hidden_size;
                                    const int W_tail = std::max<int>(dmtp::kDmtpRing, dmtp_splice_tail_win);
                                    const size_t split_pos = (L > static_cast<size_t>(W_tail)) ? (L - static_cast<size_t>(W_tail)) : static_cast<size_t>(me_plan.ckpt_tail_pos);
                                    dmtp_pos_base = static_cast<int>(split_pos);
                                    const size_t prethink_pos = find_prethink_split_pos(safe_ids, split_pos);
                                    const size_t tail_chunk_cap = std::min({step_sz, static_cast<size_t>(std::max(1, engine->tap_buf_cap)), static_cast<size_t>(dmtp_io.max_chunk_T)});

                                    bool dmtp_reset_done = false;
                                    bool dmtp_obs_done   = false;
                                    size_t off2 = static_cast<size_t>(me_plan.ckpt_tail_pos);
                                    while (off2 < L) {
                                        const bool in_dmtp_tail = (off2 >= split_pos);
                                        size_t len = std::min(in_dmtp_tail ? tail_chunk_cap : step_sz, L - off2);
                                        if (!in_dmtp_tail && split_pos > off2 && split_pos < off2 + len) {
                                            len = split_pos - off2;
                                        }
                                        if (prethink_pos > off2 && prethink_pos < off2 + len) {
                                            len = prethink_pos - off2;
                                        }
                                        len = cut_len_for_mid_edit(off2, len, eff_stride, end_ckpt_pos);
                                        const bool is_prethink_cut = (prethink_pos > 0 && off2 + len == prethink_pos);
                                        const bool is_last = (off2 + len >= L);
                                        const size_t next_off = off2 + len;
                                        const int32_t* next_ptr = (next_off < L) ? (safe_ids.data() + next_off) : nullptr;
                                        const int next_len = (next_off < L) ? static_cast<int>(std::min(step_sz, L - next_off)) : 0;
                                        const size_t ov_start = std::max(off2, split_pos);
                                        const size_t ov_end   = off2 + len;
                                        const size_t ov_n     = (ov_end > ov_start) ? (ov_end - ov_start) : 0;
                                        std::vector<int32_t> chunk(safe_ids.begin() + off2, safe_ids.begin() + off2 + len);

                                        if (ov_n == 0) {
                                            engine->tap_capture_all_prefill = false;
                                            engine->tap_capture_tail_n      = 0;
                                            next_tok = engine->prefill_tokens(chunk, /*skip_head=*/true, next_ptr, next_len);
                                            last_T = engine->last_tap_T;
                                            last_pos_off = static_cast<int>(len) - 1;
                                        } else {
                                            if (!dmtp_reset_done) {
                                                drafter_dmtp->reset_state(engine->st_main);
                                                dmtp_reset_done = true;
                                                drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L), engine->st_main);
                                                dmtp_obs_done = true;
                                            }
                                            engine->tap_capture_all_prefill = true;
                                            engine->tap_capture_tail_n      = static_cast<int>(ov_n);
                                            if (is_last) start_async_sam_build();
                                            next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len, /*defer_sync=*/false);
                                            last_T = engine->last_tap_T;
                                            last_pos_off = static_cast<int>(len) - 1;

                                            const int rel_off = static_cast<int>(ov_start) - dmtp_pos_base;
                                            const size_t local_row0 = ov_start - off2;
                                            const bool skip_swa = (ov_end + static_cast<size_t>(dmtp::kDmtpRing) <= L);
                                            drafter_dmtp->ingest_prefill_chunk(
                                                engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                                static_cast<int32_t>(ov_n), rel_off,
                                                engine->st_main, skip_swa, last_T);
                                            const size_t mtp_n = (is_last || is_prethink_cut) ? (ov_n - 1) : ov_n;
                                            if (mtp_n > 0) {
                                                dmtp_ingest_mtp_rows(
                                                    engine->last_layer_dX() + local_row0 * 4 * static_cast<size_t>(H_eng),
                                                    safe_ids.data() + ov_start + 1,
                                                    rel_off, static_cast<int>(mtp_n));
                                            }
                                            if (is_last || is_prethink_cut) {
                                                OPTC_CK(cudaMemcpyAsync(
                                                    dmtp_io.d_pending_x_4H,
                                                    engine->last_layer_dX() + static_cast<size_t>(len - 1) * 4 * H_eng,
                                                    static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16),
                                                    cudaMemcpyDeviceToDevice, engine->st_main));
                                            }
                                            if (is_prethink_cut) {
                                                save_dmtp_prethink_state(prethink_pos, last_T);
                                                const int pt_kv_len = static_cast<int>(prethink_pos) - dmtp_pos_base;
                                                if (pt_kv_len > 0) {
                                                    dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[prethink_pos], pt_kv_len - 1, 1);
                                                }
                                            } else {
                                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                            }
                                        }
                                        off2 += len;
                                        maybe_capture_mid_edit(off2, eff_stride, end_ckpt_pos);
                                    }
                                    engine->tap_capture_tail_n = 0;
                                    if (!dmtp_obs_done) {
                                        drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L), engine->st_main);
                                    }
                                    dmtp_kv_len = static_cast<int>(L) - dmtp_pos_base;
                                    mtp_kv_len  = dmtp_kv_len - 1;
                                    // Never persist approximate spliced KV into L2 RAM or disk prefix caches.
                                    save_dmtp_prefix_states(/*logits_row=*/0, /*tap_T=*/last_T, /*allow_l2_and_disk=*/false);
                                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                                    drafter_dmtp->observe_session_tokens(&next_tok, 1, engine->st_main);
                                } else {
                                    if (drafter_v3 || drafter_dmtp) engine->tap_capture_all_prefill = false;
                                    const size_t prethink_pos = find_prethink_split_pos(safe_ids, static_cast<size_t>(me_plan.ckpt_tail_pos));
                                    size_t off2 = static_cast<size_t>(me_plan.ckpt_tail_pos);
                                    while (off2 < L) {
                                        size_t len = std::min(step_sz, L - off2);
                                        if (prethink_pos > off2 && prethink_pos < off2 + len) {
                                            len = prethink_pos - off2;
                                        }
                                        len = cut_len_for_mid_edit(off2, len, eff_stride, end_ckpt_pos);
                                        const bool is_prethink_cut = (prethink_pos > 0 && off2 + len == prethink_pos);
                                        const bool is_last = (off2 + len >= L);
                                        const size_t next_off = off2 + len;
                                        const int32_t* next_ptr = (next_off < L) ? (safe_ids.data() + next_off) : nullptr;
                                        const int next_len = (next_off < L) ? static_cast<int>(std::min(step_sz, L - next_off)) : 0;
                                        std::vector<int32_t> chunk(safe_ids.begin() + off2, safe_ids.begin() + off2 + len);
                                        if (is_last) start_async_sam_build();
                                        next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len);
                                        last_T = engine->last_tap_T;
                                        last_pos_off = static_cast<int>(len) - 1;
                                        if (is_prethink_cut) {
                                            std::vector<int32_t> pt_ids(safe_ids.begin(), safe_ids.begin() + prethink_pos);
                                            (void)engine->save_prethink_prefix_checkpoint(pt_ids, /*tap_T=*/last_T);
                                        }
                                        off2 += len;
                                        maybe_capture_mid_edit(off2, eff_stride, end_ckpt_pos);
                                    }
                                    // Never persist approximate spliced KV into L2 RAM or disk prefix caches.
                                    if (short_ttft_z1) {
                                        (void)engine->save_prefix_checkpoint_z1(
                                            safe_ids, /*logits_row=*/0, /*tap_T=*/last_T, /*save_l2=*/false);
                                    } else {
                                        (void)engine->save_inplace_prefix_checkpoint(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                                    }
                                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                                }

                                engine->mid_edit_commit_session(safe_ids, req_steering_salt);
                                splice_guard.committed = true;
                                mid_edit_hits_.fetch_add(1, std::memory_order_relaxed);
                                mid_edit_tokens_saved_.fetch_add(static_cast<uint64_t>(me_plan.skipped_tokens), std::memory_order_relaxed);
                                mid_edit_tokens_recomputed_.fetch_add(static_cast<uint64_t>(me_plan.total_recompute_tokens), std::memory_order_relaxed);
                                st.cache_n = std::max(0, static_cast<int>(L) - me_plan.total_recompute_tokens);
                                prefill_handled = true;
                            } else {
                                mid_edit_fallbacks_.fetch_add(1, std::memory_order_relaxed);
                            }
                        } else {
                            mid_edit_fallbacks_.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (me_plan.lcp_tokens >= 1024 &&
                               me_plan.reject_reason != mid_edit::MidEditRejectReason::NoDivergenceOrPureExtension) {
                        mid_edit_fallbacks_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            if (prefill_handled) {
                // Already restored (exact hit, in-place prefix extension, or spliced mid-edit heal)!
            } else {
                // Guard oversized prompts up-front before chunked prefill (returns HTTP 400 cleanly via std::out_of_range)
                if (static_cast<int>(safe_ids.size()) > engine->max_seq_cap) {
                    throw std::out_of_range(
                        "Prompt length " + std::to_string(safe_ids.size()) +
                        " exceeds max_seq_cap " + std::to_string(engine->max_seq_cap));
                }
                engine->reset_state();
                if (mid_edit_active_) engine->mid_edit_clear();
                const size_t me_eff_stride = mid_edit_active_
                    ? static_cast<size_t>(mid_edit::compute_effective_ckpt_stride(
                          static_cast<int32_t>(safe_ids.size()), engine->mid_edit_ckpt_bytes(), mid_edit_cfg_))
                    : 0ULL;
                const size_t me_end_ckpt = (mid_edit_active_ && safe_ids.size() > 16)
                    ? (((safe_ids.size() - 1ULL) / 16ULL) * 16ULL) : 0ULL;
                const size_t step_sz = (engine->gdn_tc_max_T >= 64) ? static_cast<size_t>(engine->gdn_tc_max_T) : 12;
                if (will_use_dmtp) {
                    const size_t L = safe_ids.size();
                    const int H_eng = engine->rt.shape.hidden_size;
                    const int W_tail = dmtp::dmtp_prefill_tail_window();
                    const size_t split_pos = (W_tail > 0 && L > static_cast<size_t>(W_tail))
                        ? (L - static_cast<size_t>(W_tail)) : 0;
                    dmtp_pos_base = static_cast<int>(split_pos);

                    const bool can_unified_tail = (W_tail > 0)
                        && (W_tail <= engine->tap_buf_cap)
                        && (W_tail <= dmtp_io.max_chunk_T);
                    const size_t prethink_pos = find_prethink_split_pos(safe_ids, split_pos);

                    if (can_unified_tail) {
                        // Wave H #2b: Unified Zero-Split Prefill Loop!
                        // Runs OptcEngine in clean full `step_sz` chunks (e.g. 28,817 -> 3x8192 + 4241 = 4 chunks;
                        // 64,645 -> 7x8192 + 7301 = 8 chunks!), NEVER splitting a base-model chunk for DMTP!
                        // Chunks strictly before `split_pos` run 100% async with zero tap capture / zero DMTP work;
                        // the final 1-2 chunks overlapping `[split_pos .. L)` capture ONLY their exact tail `ov_n <= W_tail`
                        // into `dTapBuf[5, ov_n, H]` and ingest `[0 .. L - split_pos - 1]` hole-free into DMTP + MTP-T1!
                        bool dmtp_reset_done = false;
                        bool dmtp_obs_done   = false;
                        size_t off = 0;
                        while (off < L) {
                            size_t len = std::min(step_sz, L - off);
                            if (prethink_pos > off && prethink_pos < off + len) {
                                len = prethink_pos - off;
                            }
                            if (mid_edit_active_) {
                                len = cut_len_for_mid_edit(off, len, me_eff_stride, me_end_ckpt);
                            }
                            const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                            const bool is_last = (off + len >= L);
                            const size_t next_off = off + len;
                            const int32_t* next_ptr = (next_off < L) ? (safe_ids.data() + next_off) : nullptr;
                            const int next_len = (next_off < L) ? static_cast<int>(std::min(step_sz, L - next_off)) : 0;
                            const size_t ov_start = std::max(off, split_pos);
                            const size_t ov_end   = off + len;
                            const size_t ov_n     = (ov_end > ov_start) ? (ov_end - ov_start) : 0;
                            std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);

                            if (ov_n == 0) {
                                engine->tap_capture_all_prefill = false;
                                engine->tap_capture_tail_n      = 0;
                                next_tok = engine->prefill_tokens(chunk, /*skip_head=*/true, next_ptr, next_len);
                                last_T = engine->last_tap_T;
                                last_pos_off = static_cast<int>(len) - 1;
                            } else {
                                if (!dmtp_reset_done) {
                                    drafter_dmtp->reset_state(engine->st_main);
                                    dmtp_reset_done = true;
                                    // Wave Q3: Run OOV bitset scan + H2D upload BEFORE final prefill chunk sync so 100% overlaps GPU!
                                    drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L), engine->st_main);
                                    dmtp_obs_done = true;
                                }
                                engine->tap_capture_all_prefill = true;
                                engine->tap_capture_tail_n      = static_cast<int>(ov_n);
                                if (off > 0 && is_last) start_async_sam_build();
                                next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len, /*defer_sync=*/(is_last && short_ttft_z1));
                                last_T = engine->last_tap_T;
                                last_pos_off = static_cast<int>(len) - 1;
                                if (is_last && short_ttft_z1) {
                                    z1_eng_ckpt_started = engine->begin_prefix_checkpoint_z1(
                                        safe_ids, /*logits_row=*/0, /*tap_T=*/last_T,
                                        /*save_l2=*/(L <= 4096 || cfg_.prefix_ram_mb > 0), /*defer_argmax_and_archive=*/true);
                                }

                                const int rel_off = static_cast<int>(ov_start) - dmtp_pos_base;
                                const size_t local_row0 = ov_start - off; // == len - ov_n

                                // 1) DMTP 5-layer context KV materialize for tail overlap `[rel_off .. rel_off + ov_n - 1]`
                                const bool skip_swa = (ov_end + static_cast<size_t>(dmtp::kDmtpRing) <= L);
                                drafter_dmtp->ingest_prefill_chunk(
                                    engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                    static_cast<int32_t>(ov_n), rel_off,
                                    engine->st_main, skip_swa, last_T);

                                // 2) MTP-T1 KV-only prep for `[rel_off .. rel_off + mtp_n - 1]` using shifted `safe_ids[pos + 1]`
                                const size_t mtp_n = (is_last || is_prethink_cut) ? (ov_n - 1) : ov_n;
                                if (mtp_n > 0) {
                                    dmtp_ingest_mtp_rows(
                                        engine->last_layer_dX() + local_row0 * 4 * static_cast<size_t>(H_eng),
                                        safe_ids.data() + ov_start + 1,
                                        rel_off,
                                        static_cast<int>(mtp_n));
                                }
                                if (is_last || is_prethink_cut) {
                                    OPTC_CK(cudaMemcpyAsync(
                                        dmtp_io.d_pending_x_4H,
                                        engine->last_layer_dX() + static_cast<size_t>(len - 1) * 4 * H_eng,
                                        static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, engine->st_main));
                                }
                                if (is_prethink_cut) {
                                    save_dmtp_prethink_state(prethink_pos, last_T);
                                    const int pt_kv_len = static_cast<int>(prethink_pos) - dmtp_pos_base;
                                    if (pt_kv_len > 0) {
                                        dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[prethink_pos], pt_kv_len - 1, 1);
                                    }
                                } else {
                                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                    if (is_last && short_ttft_z1) engine->note_prefill_stream_synced();
                                }
                            }
                            off += len;
                            if (mid_edit_active_) {
                                maybe_capture_mid_edit(off, me_eff_stride, me_end_ckpt);
                            }
                        }
                        engine->tap_capture_tail_n = 0;
                        if (!dmtp_obs_done) {
                            drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L), engine->st_main);
                        }
                    } else {
                        // Explicit fallback when OPTC_DMTP_PREFILL_TAIL_WINDOW==0 (full-prompt DMTP ingest) or W_tail > tap_buf_cap
                        engine->tap_capture_tail_n = 0;
                        if (split_pos > 0) {
                            engine->tap_capture_all_prefill = false;
                            for (size_t off = 0; off < split_pos; off += step_sz) {
                                const size_t len = std::min(step_sz, split_pos - off);
                                std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                                next_tok = engine->prefill_tokens(chunk, /*skip_head=*/true);
                                last_T = engine->last_tap_T;
                                last_pos_off = static_cast<int>(len) - 1;
                            }
                        }
                        drafter_dmtp->reset_state(engine->st_main);
                        drafter_dmtp->observe_session_tokens(safe_ids.data(), static_cast<int>(L), engine->st_main);
                        engine->tap_capture_all_prefill = true;
                        const size_t chunk_cap = std::min({step_sz, static_cast<size_t>(std::max(1, engine->tap_buf_cap)), static_cast<size_t>(dmtp_io.max_chunk_T)});
                        size_t off = split_pos;
                        while (off < L) {
                            size_t len = std::min(chunk_cap, L - off);
                            if (prethink_pos > off && prethink_pos < off + len) {
                                len = prethink_pos - off;
                            }
                            const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                            const bool is_last = (off + len >= L);
                            const int rel_off = static_cast<int>(off) - dmtp_pos_base;
                            std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                            if (off > 0 && is_last) start_async_sam_build();
                            next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, nullptr, 0, /*defer_sync=*/(is_last && short_ttft_z1));
                            last_T = engine->last_tap_T;
                            last_pos_off = static_cast<int>(len) - 1;
                            if (is_last && short_ttft_z1) {
                                z1_eng_ckpt_started = engine->begin_prefix_checkpoint_z1(
                                    safe_ids, /*logits_row=*/0, /*tap_T=*/last_T,
                                    /*save_l2=*/(L <= 4096 || cfg_.prefix_ram_mb > 0), /*defer_argmax_and_archive=*/true);
                            }

                            const bool skip_swa = (off + len + static_cast<size_t>(dmtp::kDmtpRing) <= L);
                            drafter_dmtp->ingest_prefill_chunk(
                                engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                static_cast<int32_t>(len), rel_off,
                                engine->st_main, skip_swa, last_T);

                            const size_t mtp_n = (is_last || is_prethink_cut) ? (len - 1) : len;
                            if (mtp_n > 0) {
                                dmtp_ingest_mtp_rows(
                                    engine->last_layer_dX(),
                                    safe_ids.data() + off + 1,
                                    rel_off,
                                    static_cast<int>(mtp_n));
                            }
                            if (is_last || is_prethink_cut) {
                                OPTC_CK(cudaMemcpyAsync(
                                    dmtp_io.d_pending_x_4H,
                                    engine->last_layer_dX() + static_cast<size_t>(len - 1) * 4 * H_eng,
                                    static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, engine->st_main));
                            }
                            if (is_prethink_cut) {
                                save_dmtp_prethink_state(prethink_pos, last_T);
                                const int pt_kv_len = static_cast<int>(prethink_pos) - dmtp_pos_base;
                                if (pt_kv_len > 0) {
                                    dmtp_ingest_mtp_rows(dmtp_io.d_pending_x_4H, &safe_ids[prethink_pos], pt_kv_len - 1, 1);
                                }
                            } else {
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                if (is_last && short_ttft_z1) engine->note_prefill_stream_synced();
                            }
                            off += len;
                        }
                    }
                    dmtp_kv_len = static_cast<int>(L) - dmtp_pos_base;
                    mtp_kv_len  = dmtp_kv_len - 1;
                    save_dmtp_prefix_states(/*logits_row=*/0, /*tap_T=*/last_T);
                    if (mid_edit_active_) {
                        engine->mid_edit_commit_session(safe_ids, req_steering_salt);
                    }
                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                    // Wave Q3: `observe_session_tokens(&next_tok, 1)` uses pass-by-value kernel on st_main (no extra sync needed!)
                    drafter_dmtp->observe_session_tokens(&next_tok, 1, engine->st_main);
                } else if (need_v3_prefill_warm) {
                    // Preserve full 60K+ tok/s Wave 8B chunked prefill on long prompts while giving
                    // RollingKvArDrafterV3 full recent Rolling-KV context at the exact target RoPE position!
                    const size_t L = safe_ids.size();
                    const size_t tail_chunk_cap = std::min(step_sz, static_cast<size_t>(std::max(1, engine->tap_buf_cap)));
                    const size_t swa_w = static_cast<size_t>(std::max(1, drafter_v3->swa_window));
                    size_t split_pos = 0;
                    if (L > swa_w) {
                        size_t tail_budget = std::min({L, swa_w, tail_chunk_cap * 2});
                        if (const char* env_tw = std::getenv("OPTC_V3_PREFILL_TAIL_WINDOW"); env_tw && env_tw[0] != '\0') {
                            const int tw = std::atoi(env_tw);
                            if (tw > 0) tail_budget = std::min({L, swa_w, static_cast<size_t>(tw)});
                        }
                        split_pos = L - tail_budget;
                    }
                    if (split_pos > 0) {
                        engine->tap_capture_all_prefill = false;
                        engine->tap_capture_tail_n      = 0;
                        for (size_t off = 0; off < split_pos; off += step_sz) {
                            size_t len = std::min(step_sz, split_pos - off);
                            std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                            next_tok = engine->prefill_tokens(chunk, /*skip_head=*/true);
                            last_T = engine->last_tap_T;
                            last_pos_off = static_cast<int>(len) - 1;
                        }
                    }
                    engine->tap_capture_all_prefill = true;
                    engine->tap_capture_tail_n      = 0;
                    drafter_v3->reset(static_cast<int>(split_pos));
                    for (size_t off = split_pos; off < L; off += tail_chunk_cap) {
                        size_t len = std::min(tail_chunk_cap, L - off);
                        const bool is_last = (off + len >= L);
                        std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                        if (off > 0 && is_last) start_async_sam_build();
                        next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last);
                        last_T = engine->last_tap_T;
                        last_pos_off = static_cast<int>(len) - 1;
                        drafter_v3->ingest_taps_from_engine(engine->dTapBuf, last_T, static_cast<int>(len), engine->st_main);
                    }
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                    const size_t obs_win = v3_use_archb_chain ? std::max<size_t>(8192, swa_w * 4) : 8192;
                    const size_t obs_start = (L > obs_win) ? (L - obs_win) : 0;
                    drafter_v3->observe_tokens(safe_ids.data() + obs_start, static_cast<int>(L - obs_start), engine->st_main);
                    drafter_v3->observe_tokens(&next_tok, 1, engine->st_main);
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                } else {
                    // Full-speed Wave 8B Track-B chunked prefill (zero V3/DMTP tap overhead when SoloSpec / T=1 active!)
                    if (drafter_v3 || drafter_dmtp) engine->tap_capture_all_prefill = false;
                    if (engine->should_use_layer_prefill(static_cast<int>(safe_ids.size()))) {
                        start_async_sam_build();
                        next_tok = engine->prefill_tokens_chunked(safe_ids, static_cast<int>(step_sz), /*skip_final_head=*/false);
                        last_T = engine->last_tap_T;
                        last_pos_off = 0;
                    } else {
                        const size_t prethink_pos = find_prethink_split_pos(safe_ids, 0);
                        size_t off = 0;
                        while (off < safe_ids.size()) {
                            size_t len = std::min(step_sz, safe_ids.size() - off);
                            if (prethink_pos > off && prethink_pos < off + len) {
                                len = prethink_pos - off;
                            }
                            if (mid_edit_active_) {
                                len = cut_len_for_mid_edit(off, len, me_eff_stride, me_end_ckpt);
                            }
                            const bool is_prethink_cut = (prethink_pos > 0 && off + len == prethink_pos);
                            const bool is_last = (off + len >= safe_ids.size());
                            const size_t next_off = off + len;
                            const int32_t* next_ptr = (next_off < safe_ids.size()) ? (safe_ids.data() + next_off) : nullptr;
                            const int next_len = (next_off < safe_ids.size()) ? static_cast<int>(std::min(step_sz, safe_ids.size() - next_off)) : 0;
                            std::vector<int32_t> chunk(safe_ids.begin() + off, safe_ids.begin() + off + len);
                            if (off > 0 && is_last) start_async_sam_build();
                            next_tok = engine->prefill_tokens(chunk, /*skip_head=*/!is_last, next_ptr, next_len);
                            last_T = engine->last_tap_T;
                            last_pos_off = static_cast<int>(len) - 1;
                            if (is_prethink_cut) {
                                std::vector<int32_t> pt_ids(safe_ids.begin(), safe_ids.begin() + prethink_pos);
                                (void)engine->save_prethink_prefix_checkpoint(pt_ids, /*tap_T=*/last_T);
                            }
                            off += len;
                            if (mid_edit_active_) {
                                maybe_capture_mid_edit(off, me_eff_stride, me_end_ckpt);
                            }
                        }
                    }
                    if (short_ttft_z1) {
                        const bool saved_z1 = engine->save_prefix_checkpoint_z1(
                            safe_ids, /*logits_row=*/0, /*tap_T=*/last_T, /*save_l2=*/(safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0));
                        if (!saved_z1 && (safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0)) {
                            engine->save_prefix_snapshot(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                        }
                    } else {
                        engine->save_inplace_prefix_checkpoint(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                        if (safe_ids.size() <= 4096 || cfg_.prefix_ram_mb > 0) engine->save_prefix_snapshot(safe_ids, /*logits_row=*/0, /*tap_T=*/last_T);
                    }
                    if (mid_edit_active_) {
                        engine->mid_edit_commit_session(safe_ids, req_steering_salt);
                    }
                    next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                }
            }
            if (has_fsm) {
                // Apply TVD=0 FSM mask onto raw prefill logits AFTER prefix snapshot save (0 cache pollution!).
                if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V, engine->st_main)) {
                    if (is_sampled_req) {
                        engine->apply_token_bitmask_on_logits(d_mask);
                        next_tok = sample_from_current_logits(req, last_pos_off, eff_pres_pen, eff_freq_pen);
                    } else {
                        next_tok = engine->apply_token_bitmask_and_argmax_current_logits(d_mask);
                    }
                }
            }
            auto t_pre1 = std::chrono::steady_clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
            hooks_.emit_prefill(st.prompt_tokens, st.cache_n);

            // Auto-gated Persisting L2 Window (`OPTC_L2_PERSIST_WINDOW=1` default, `=0` disables):
            // pins contiguous GDN `S_t` (60 MiB) in L2 when `buf_bytes <= MaxPersistingL2CacheSize`
            // (`hitRatio == 1.0`, `missProp=Streaming`, 0 bit diffs, RAII stream reset on exit).
            optc::l2::ScopedL2PersistWindow l2_persist_guard;
            if (optc::l2::persist_window_enabled() && engine && engine->gdn_S_all != nullptr) {
                const auto slab_info = engine->solo_recurrent_slab_info();
                const size_t gdn_bytes = static_cast<size_t>(slab_info.n_gdn_layers) * slab_info.gdn_s_layer_bytes;
                if (gdn_bytes > 0) {
                    l2_persist_guard.activate(
                        engine->st_main,
                        optc::l2::make_hot_state_window(engine->gdn_S_all, gdn_bytes, cudaAccessPropertyStreaming));
                }
            }

            int max_gen = (req.max_tokens > 0) ? req.max_tokens : 64;
            int avail_ctx = engine->max_seq_cap - engine->cur_pos - 2;
            if (avail_ctx < 1) avail_ctx = 1;
            if (max_gen > avail_ctx) max_gen = avail_ctx;

            // Prepare `<think>` answer_room & thinking_loop_tokens safeguards (P1-2: gated on supports_thinking)
            const bool use_think_wrap = req.enable_thinking && supports_think_ && !think_wrap_str.empty();
            std::vector<int32_t> wrap_safe_ids;
            if (use_think_wrap) {
                wrap_safe_ids.resize(think_wrap_raw_ids.size());
                for (size_t i = 0; i < think_wrap_raw_ids.size(); ++i) {
                    wrap_safe_ids[i] = normalize_tok_id(think_wrap_raw_ids[i]);
                }
            }
            const int reserve_toks = use_think_wrap ? compute_answer_room_reserve(max_gen) : 0;
            const int think_budget = (reserve_toks > 0 && max_gen > reserve_toks + static_cast<int>(wrap_safe_ids.size()) + 1)
                ? (max_gen - reserve_toks - static_cast<int>(wrap_safe_ids.size()))
                : max_gen;
            bool in_think = use_think_wrap;
            bool wrap_triggered = false;
            std::string think_tail_text;

            auto check_think_closed = [&](int32_t tid) {
                if (!in_think) return;
                if (think_end_tok >= 0) {
                    if (tid == think_end_tok) in_think = false;
                    return;
                }
                std::string piece = tok.decode_token(tid);
                if (!piece.empty()) {
                    think_tail_text += piece;
                    if (!think_close_tag_.empty() && think_tail_text.find(think_close_tag_) != std::string::npos) {
                        in_think = false;
                        think_tail_text.clear();
                    } else if (think_tail_text.size() > 64) {
                        think_tail_text.erase(0, think_tail_text.size() - 32);
                    }
                }
            };

            auto t_dec0 = std::chrono::steady_clock::now();
            bool hit_eos = false;
            bool hit_user_stop = false;
            bool used_spec = false;
            bool used_v3_spec = false;
            bool used_solospec = false;
            bool used_dmtp = false;
            SpeculativeStats spec_st;
            V3SpecStats v3_st;
            SoloSpecStats ss_st;
            DmtpSpecStats dmtp_st;
            StopStringFilter stop_filter;
            stop_filter.init(req.stop);
            auto eos_pred = [&](int32_t tid) -> bool { return is_eos_token(tid, V); };

            std::string utf8_carry;
            std::vector<int32_t> solo_emitted_ids;
            solo_emitted_ids.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
            bool promoted_out = false;
            int32_t promote_anchor_tok = -1;
            struct PromoteFlagCleanup {
                Qwen4Runner* self;
                const bool& promoted;
                ~PromoteFlagCleanup() {
                    if (!promoted && self) {
                        self->clear_solo_promote_cancel();
                    }
                }
            } promote_cleanup{this, promoted_out};

            auto can_promote_now = [&](bool need_wrap_now, bool client_ok_now) noexcept -> bool {
                if (req.logprobs || has_fsm) return false;
                if (!solo_promote_requested_.load(std::memory_order_acquire)) return false;
                if (!batch_ready_ || batch_max_slots_configured_ < 2) {
                    clear_solo_promote_cancel();
                    return false;
                }
                if (hit_eos || hit_user_stop || stop_filter.matched || need_wrap_now || !client_ok_now) {
                    return false;
                }
                if (st.completion_tokens >= max_gen || engine->cur_pos >= engine->max_seq_cap - 1) {
                    return false;
                }
                if (!can_solo_promote_fit(engine->cur_pos)) {
                    clear_solo_promote_cancel();
                    return false;
                }
                return true;
            };

            auto flush_utf8_on_finish = [&](std::string& non_stream_acc, bool& client_ok_now) {
                if (!utf8_carry.empty() && !stop_filter.matched) {
                    stop_filter.push(utf8_carry, cb, req.stream, non_stream_acc, client_ok_now);
                    utf8_carry.clear();
                }
            };

            auto flush_non_stream_for_promote = [&](const std::string& prefix_text,
                                                    const std::string& safe_text,
                                                    const std::vector<int32_t>& raw_ids) {
                if (req.stream) return;
                std::string out_chunk = prefix_text;
                if (stop_filter.active()) {
                    out_chunk += safe_text;
                } else {
                    for (int32_t tid : raw_ids) {
                        out_chunk += tok.decode_stream_piece(tid, utf8_carry);
                    }
                }
                if (!out_chunk.empty()) {
                    cb(out_chunk);
                }
            };

            sam_build_guard.wait();
            build_session_sam_from_prompt();

            // Bucket B Strike 1 + Commit 6 Win 2 + Wave Z5: Propagate sampling + min_p + true multiplicative repetition_penalty into OptcEngine!
            engine->sample_temperature        = req.temperature;
            // Match batch sampler `kQwen4BatchSamplerMaxTopK == kernels::kSamplerMaxTopK == 64` so solo
            // and batch sample identically across `top_k in [1..64]` (including across promotion!).
            engine->sample_top_k              = (req.temperature > 0.0f)
                ? std::max(1, std::min(req.top_k, kernels::kSamplerMaxTopK)) : 1;
            engine->sample_top_p              = req.top_p;
            engine->sample_seed               = req.seed;
            engine->sample_presence_penalty   = (req.temperature > 0.0f) ? eff_pres_pen : 0.0f;
            engine->sample_frequency_penalty  = (req.temperature > 0.0f) ? eff_freq_pen : 0.0f;
            engine->sample_min_p              = (req.temperature > 0.0f) ? eff_min_p : 0.0f;
            engine->sample_repetition_penalty = (req.temperature > 0.0f) ? eff_rep_pen : 1.0f;

            // Helper to inject wrap-up phrase into KV/GDN/PLE (and DrafterV3!) state & return first post-wrap token!
            // Pass pending_anchor < 0 when triggered by EOS-in-<think> (all prior non-EOS tokens already committed).
            auto inject_think_wrap = [&](int32_t pending_anchor, std::vector<int32_t>& out_ids, bool& client_ok) -> int32_t {
                wrap_triggered = true;
                in_think = false;
                engine->set_solospec_adapter(nullptr);
                std::vector<int32_t> inject_seq;
                inject_seq.reserve((pending_anchor >= 0 ? 1 : 0) + wrap_safe_ids.size());
                if (pending_anchor >= 0) inject_seq.push_back(pending_anchor);
                for (int32_t wtid : wrap_safe_ids) inject_seq.push_back(wtid);

                // Emit wrap string directly (preserves clean UTF-8/ASCII text even on mini-vocab models!)
                if (!utf8_carry.empty()) {
                    if (req.stream && client_ok) {
                        if (!cb(utf8_carry)) client_ok = false;
                    }
                    utf8_carry.clear();
                }
                if (req.stream) {
                    if (!cb(think_wrap_str)) client_ok = false;
                } else {
                    for (int32_t wtid : wrap_safe_ids) out_ids.push_back(wtid);
                }
                for (int32_t wtid : wrap_safe_ids) {
                    solo_emitted_ids.push_back(wtid);
                    if (solo_fsm) (void)solo_fsm->advance_token(wtid);
                }
                st.completion_tokens += static_cast<int>(wrap_safe_ids.size());
                if (!wrap_safe_ids.empty()) {
                    hooks_.emit_tokens(static_cast<int>(wrap_safe_ids.size()));
                }
                if (any_sam_req) {
                    session_sam.push_tokens(wrap_safe_ids);
                }
                engine->record_generated_tokens(wrap_safe_ids.data(), static_cast<int>(wrap_safe_ids.size()));

                // Ingest [pending_anchor, wrap_safe_ids...] in chunks <= max_batch_cap (and <= tap_buf_cap when DrafterV3/DMTP active!)
                const size_t base_step = (engine->gdn_tc_max_T >= 64) ? static_cast<size_t>(engine->gdn_tc_max_T) : 12;
                const size_t step_sz = (need_v3_prefill_warm || will_use_dmtp)
                    ? std::min(base_step, static_cast<size_t>(std::max(1, engine->tap_buf_cap)))
                    : base_step;
                if (need_v3_prefill_warm || will_use_dmtp) engine->tap_capture_all_prefill = true;
                if (will_use_dmtp) {
                    flush_pending_dmtp_taps();
                    flush_pending_mtp_rows();
                }
                const int rel_wrap_cur = engine->cur_pos - dmtp_pos_base;
                if (will_use_dmtp && !inject_seq.empty() && rel_wrap_cur > 0 &&
                    rel_wrap_cur <= drafter_dmtp->max_ctx && mtp_kv_len == rel_wrap_cur - 1) {
                    // Flush pending post-Layer-39 state at `rel_wrap_cur - 1` using `inject_seq[0]` as its shifted next token!
                    dmtp_ingest_mtp_rows(
                        pending_mtp_h_ready ? dmtp_io.d_prev_mtp_h : dmtp_io.d_pending_x_4H,
                        &inject_seq[0], rel_wrap_cur - 1, 1, /*slot_off=*/0, pending_mtp_h_ready);
                    mtp_kv_len = rel_wrap_cur;
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                }
                const int H_eng = engine->rt.shape.hidden_size;
                int32_t post_tok = 0;
                int lpo = 0;
                for (size_t off = 0; off < inject_seq.size(); off += step_sz) {
                    size_t len = std::min(step_sz, inject_seq.size() - off);
                    if (engine->cur_pos + static_cast<int>(len) > engine->max_seq_cap) break;
                    const int chunk_pos0 = engine->cur_pos;
                    const int rel_chunk_pos0 = chunk_pos0 - dmtp_pos_base;
                    const bool is_last = (off + len >= inject_seq.size());
                    std::vector<int32_t> ch(inject_seq.begin() + off, inject_seq.begin() + off + len);
                    post_tok = engine->prefill_tokens(ch, /*skip_head=*/!is_last);
                    last_T = engine->last_tap_T;
                    lpo = static_cast<int>(len) - 1;
                    if (need_v3_prefill_warm) {
                        drafter_v3->ingest_taps_from_engine(engine->dTapBuf, last_T, static_cast<int>(len), engine->st_main);
                    }
                    if (will_use_dmtp && rel_chunk_pos0 >= 0 && rel_chunk_pos0 + static_cast<int>(len) <= drafter_dmtp->max_ctx) {
                        drafter_dmtp->ingest_prefill_chunk(
                            engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                            static_cast<int32_t>(len), rel_chunk_pos0, engine->st_main, /*skip_swa=*/false, last_T);
                        const size_t mtp_n = is_last ? (len - 1) : len;
                        if (mtp_n > 0) {
                            dmtp_ingest_mtp_rows(
                                engine->last_layer_dX(),
                                inject_seq.data() + off + 1,
                                rel_chunk_pos0,
                                static_cast<int>(mtp_n));
                        }
                        if (is_last) {
                            OPTC_CK(cudaMemcpyAsync(
                                dmtp_io.d_pending_x_4H,
                                engine->last_layer_dX() + static_cast<size_t>(len - 1) * 4 * H_eng,
                                static_cast<size_t>(4 * H_eng) * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, engine->st_main));
                            pending_mtp_h_ready = false;
                        }
                        OPTC_CK(cudaStreamSynchronize(engine->st_main));
                    }
                }
                if (will_use_dmtp) {
                    dmtp_kv_len = std::min(drafter_dmtp->max_ctx, engine->cur_pos - dmtp_pos_base);
                    mtp_kv_len  = std::max(0, dmtp_kv_len - 1);
                }
                if (need_v3_prefill_warm) OPTC_CK(cudaStreamSynchronize(engine->st_main));
                if (solo_fsm) {
                    if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V, engine->st_main)) {
                        if (is_sampled_req) {
                            engine->apply_token_bitmask_on_logits(d_mask);
                            post_tok = sample_from_current_logits(req, lpo, engine->sample_presence_penalty, engine->sample_frequency_penalty);
                        } else {
                            post_tok = engine->apply_token_bitmask_and_argmax_current_logits(d_mask);
                        }
                    } else {
                        post_tok = sample_from_current_logits(req, lpo, engine->sample_presence_penalty, engine->sample_frequency_penalty);
                    }
                } else {
                    post_tok = sample_from_current_logits(req, lpo, engine->sample_presence_penalty, engine->sample_frequency_penalty);
                }
                if (need_v3_prefill_warm) {
                    drafter_v3->observe_tokens(wrap_safe_ids.data(), static_cast<int>(wrap_safe_ids.size()), engine->st_main);
                    drafter_v3->observe_tokens(&post_tok, 1, engine->st_main);
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                }
                if (will_use_dmtp) {
                    drafter_dmtp->observe_session_tokens(wrap_safe_ids.data(), static_cast<int>(wrap_safe_ids.size()), engine->st_main);
                    drafter_dmtp->observe_session_tokens(&post_tok, 1, engine->st_main);
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                }
                return post_tok;
            };

            auto run_spec_phase = [&](int32_t start_tok, int start_lT, int phase_budget,
                                      std::function<bool(const std::vector<int32_t>&)> stop_fn,
                                      SpeculativeStats& acc_st) -> std::vector<int32_t> {
                SpeculativeStats pst;
                std::vector<int32_t> ids;
                if (drafter) {
                    ids = run_lossless_speculative_decode(
                        *engine, start_tok, start_lT, phase_budget, drafter_eff_k,
                        [&](int32_t anchor, int lT, int K) {
                            auto d = drafter->draft_k(*engine, anchor, lT, K);
                            if (static_cast<int>(d.size()) > K) d.resize(K);
                            return d;
                        },
                        &pst,
                        sam_enabled ? &session_sam : nullptr,
                        sam_min_match,
                        sam_enabled ? sam_max_ext : 0,
                        sam_enabled && !sam_tail_only,
                        sam_prefix_min_match,
                        sam_k,
                        eos_pred,
                        std::move(stop_fn));
                } else {
                    ids = run_lossless_sam_decode(
                        *engine, start_tok, phase_budget, session_sam, sam_k, sam_min_match, &pst, eos_pred, std::move(stop_fn));
                }
                acc_st.total_generated    += pst.total_generated;
                acc_st.total_rounds       += pst.total_rounds;
                acc_st.total_drafted      += pst.total_drafted;
                acc_st.total_accepted     += pst.total_accepted;
                acc_st.total_rollbacks    += pst.total_rollbacks;
                acc_st.neural_rounds      += pst.neural_rounds;
                acc_st.neural_drafted     += pst.neural_drafted;
                acc_st.neural_accepted    += pst.neural_accepted;
                acc_st.sam_queries        += pst.sam_queries;
                acc_st.sam_hits           += pst.sam_hits;
                acc_st.sam_prefix_rounds  += pst.sam_prefix_rounds;
                acc_st.sam_tail_rounds    += pst.sam_tail_rounds;
                acc_st.sam_drafted        += pst.sam_drafted;
                acc_st.sam_accepted       += pst.sam_accepted;
                acc_st.sam_query_us_total += pst.sam_query_us_total;
                return ids;
            };

            if (will_use_solospec) {
                used_solospec = true;
                bool need_wrap = false;
                bool wrap_from_eos = false;
                auto think_stop = [&](const std::vector<int32_t>& cur_gen) -> bool {
                    if (!in_think || cur_gen.empty()) return false;
                    check_think_closed(cur_gen.back());
                    if (!in_think) return false;
                    if (static_cast<int>(cur_gen.size()) >= think_budget ||
                        detect_thinking_loop(cur_gen, thinking_loop_tokens)) {
                        need_wrap = true;
                        return true;
                    }
                    return false;
                };

                SampledSpecRng spec_rng(req.seed, 0x576176653843ULL);

                auto run_solospec_phase = [&](int32_t start_tok, int phase_budget,
                                              const std::function<bool(const std::vector<int32_t>&)>& stop_fn,
                                              std::vector<int32_t>& out_ids,
                                              std::string& out_text,
                                              bool& client_ok) -> std::vector<int32_t> {
                    std::vector<int32_t> phase_ids;
                    if (phase_budget <= 0 || !client_ok || hit_eos || hit_user_stop) return phase_ids;
                    phase_ids.reserve(static_cast<size_t>(std::min(phase_budget, 8192)));

                    auto emit_one = [&](int32_t tid) -> bool {
                        if (is_eos_token(tid, V)) {
                            if (use_think_wrap && in_think && !wrap_triggered) {
                                need_wrap = true;
                                wrap_from_eos = true;
                            } else {
                                hit_eos = true;
                            }
                            return true;
                        }
                        phase_ids.push_back(tid);
                        solo_emitted_ids.push_back(tid);
                        ++st.completion_tokens;
                        hooks_.emit_tokens(1);
                        if (solospec_use_sam) session_sam.push_token(tid);
                        if (req.stream) {
                            std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                            if (stop_filter.push(piece, cb, true, out_text, client_ok)) { hit_user_stop = true; return true; }
                            if (!client_ok) return true;
                        } else if (stop_filter.active()) {
                            std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                            if (stop_filter.push(piece, cb, false, out_text, client_ok)) { hit_user_stop = true; return true; }
                        } else {
                            out_ids.push_back(tid);
                        }
                        if (stop_fn && stop_fn(phase_ids)) return true;
                        return false;
                    };

                    if (emit_one(start_tok)) return phase_ids;
                    int32_t anchor = start_tok;

                    constexpr int B_v = 16;
                    const int B_d = solospec_bd;
                    const int H   = engine->rt.shape.hidden_size;
                    const int K_lt = solospec->litetree_gpu_loaded() ? solospec->litetree_gpu_top_k() : kSoloSpecMaxTopK;
                    const bool use_gpu_lt = solospec_use_litetree && solospec->litetree_gpu_loaded();
                    const int32_t safe_mask_id = (solospec->mask_token_id >= 0 && solospec->mask_token_id < V)
                        ? solospec->mask_token_id : (V - 1);
                    const int eff_2p_tree = std::max(4, std::min(solospec_2p_tree_size, kTreeVerifyMaxNodes));
                    const int max_spec_drafts = std::max(1, engine->spec_T_cap - 1);

                    // Wave 10 #2: Super-Tree-16 overlapped V3-AR stream sync & fusion config
                    const float st_alpha_d1 = std::min(1.0f, solospec_supertree_alpha + 0.05f);
                    const float st_alpha_d2 = std::max(0.0f, solospec_supertree_alpha - 0.10f);
                    const float st_alpha_d3 = std::max(0.0f, solospec_supertree_alpha - 0.25f);
                    auto make_supertree_v3_cfg = [&](int max_nodes_v3) -> DraftTree16Config {
                        DraftTree16Config cfg;
                        cfg.max_depth             = solospec_supertree_depth;
                        cfg.beam_width            = 4;
                        cfg.topk_per_node         = 4;
                        cfg.max_nodes             = max_nodes_v3;
                        cfg.conf_thresh           = 0.0f;
                        cfg.min_k                 = solospec_supertree_depth;
                        cfg.branch_ratio          = 0.0f;
                        cfg.preserve_greedy_spine = !is_sampled_req;
                        cfg.pack_bucket_4         = false;
                        return cfg;
                    };
                    cudaEvent_t ev_st_gather_done = nullptr;
                    if (will_use_supertree) {
                        OPTC_CK(cudaEventCreateWithFlags(&ev_st_gather_done, cudaEventDisableTiming));
                    }
                    struct SuperTreeStreamGuard {
                        OptcEngine* eng;
                        cudaEvent_t ev_g;
                        ~SuperTreeStreamGuard() {
                            if (eng && ev_g) {
                                cudaStreamSynchronize(eng->st_aux);
                                cudaStreamSynchronize(eng->st_main);
                            }
                            if (ev_g) cudaEventDestroy(ev_g);
                        }
                    } st_guard{engine.get(), ev_st_gather_done};

                    TreeVerifyPlan plan = build_solospec_reset_tree16(anchor, safe_mask_id);
                    if (will_use_supertree && drafter_v3->cur_pos >= 1) {
                        TreeVerifyPlan v3_boot = drafter_v3->draft_tree_16(
                            anchor, nullptr, make_supertree_v3_cfg(16), engine->st_main, engine->embed_tokens);
                        plan = fuse_supertree16_v3_and_solospec(
                            anchor, v3_boot, nullptr, nullptr, nullptr, 0, 0, 0,
                            st_alpha_d1, st_alpha_d2, st_alpha_d3, 16, 10, safe_mask_id);
                    }
                    std::vector<int32_t> h_ids(static_cast<size_t>(B_d) * K_lt, safe_mask_id);
                    std::vector<float>   h_lp(static_cast<size_t>(B_d) * K_lt, -60.0f);
                    std::vector<int32_t> carry_ids;
                    std::vector<float>   carry_probs;
                    int carry_k = 0;

                    int32_t sam_buf[64];
                    std::vector<int32_t> sam_ver;
                    sam_ver.reserve(64);
                    std::vector<int32_t> win_nodes;
                    win_nodes.reserve(kTreeVerifyMaxNodes);
                    std::vector<int32_t> newly_emitted;
                    newly_emitted.reserve(kTreeVerifyMaxNodes);

                    while (static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok) {
                        if (can_promote_now(need_wrap, client_ok)) {
                            OPTC_CK(cudaStreamSynchronize(engine->st_aux));
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            promoted_out = true;
                            promote_anchor_tok = anchor;
                            break;
                        }
                        const int rem = phase_budget - static_cast<int>(phase_ids.size());
                        const int ctx_rem = std::max(0, engine->max_seq_cap - engine->cur_pos - 1);
                        const int eff_rem = std::min(rem, ctx_rem);
                        if (eff_rem <= 0) break;

                        // 1) Zero-cost SessionSam fast path (K <= 63, min_match=6 matching 3,038 tok/s agentic edit winner!)
                        if (solospec_use_sam && !sam_tail_only && solospec_sam_max_k > 0) {
                            const int ask_k = std::min({solospec_sam_max_k, eff_rem, max_spec_drafts, 63});
                            if (ask_k >= 2) {
                                auto tq0 = std::chrono::steady_clock::now();
                                SamMatchInfo sinfo;
                                const int ns = session_sam.propose_from_tail(sam_buf, ask_k, solospec_sam_min_match, &sinfo);
                                auto tq1 = std::chrono::steady_clock::now();
                                ++ss_st.sam_queries;
                                ss_st.sam_query_us_total += std::chrono::duration<double, std::micro>(tq1 - tq0).count();
                                if (ns >= 2 && engine->cur_pos + 1 + ns <= engine->max_seq_cap) {
                                    sam_ver.resize(static_cast<size_t>(1 + ns));
                                    sam_ver[0] = anchor;
                                    for (int i = 0; i < ns; ++i) sam_ver[static_cast<size_t>(1 + i)] = sam_buf[i];
                                    const int T_ver = static_cast<int>(sam_ver.size());

                                    engine->set_solospec_adapter(nullptr);
                                    auto vp = engine->forward_tokens_spec_verify(sam_ver);
                                    ++ss_st.rounds;
                                    ++ss_st.sam_hits;
                                    ++ss_st.sam_rounds;
                                    ss_st.drafted += ns;
                                    ss_st.sam_drafted += ns;

                                    int n_acc = 0;
                                    int32_t bonus_tok = 0;
                                    if (is_sampled_req) {
                                        const TargetTopKDist* dists = sampled_topk_buf.extract(
                                            *engine, T_ver, req.temperature, req.top_p);
                                        auto fres = verify_flat_chain_sampled(dists, sam_buf, ns, spec_rng);
                                        n_acc = fres.n_accept;
                                        bonus_tok = fres.bonus_token;
                                    } else {
                                        while (n_acc < ns && vp[static_cast<size_t>(n_acc)] == sam_ver[static_cast<size_t>(1 + n_acc)]) ++n_acc;
                                        bonus_tok = vp[static_cast<size_t>(n_acc)];
                                    }

                                    newly_emitted.clear();
                                    bool stop_round = false;
                                    int round_acc = 0;
                                    int round_emit = 0;
                                    for (int k = 0; k < n_acc && static_cast<int>(phase_ids.size()) < phase_budget; ++k) {
                                        const int32_t tk = sam_buf[k];
                                        newly_emitted.push_back(tk);
                                        ++round_acc;
                                        ++round_emit;
                                        if (emit_one(tk)) { stop_round = true; break; }
                                    }
                                    if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                        newly_emitted.push_back(bonus_tok);
                                        ++round_emit;
                                        if (emit_one(bonus_tok)) { stop_round = true; }
                                    }
                                    const int n_commit = static_cast<int>(newly_emitted.size());
                                    if (!newly_emitted.empty()) anchor = newly_emitted.back();
                                    const bool cont_sam = (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                                    const bool upd_v3_sam = (will_use_supertree && n_commit > 0 && (cont_sam || need_wrap));
                                    bool sam_v3_async = false;
                                    if (upd_v3_sam) {
                                        drafter_v3->gather_engine_taps_flat(engine->dTapBuf, T_ver, n_commit, engine->st_main);
                                        OPTC_CK(cudaEventRecord(ev_st_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_st_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, n_commit, engine->st_aux);
                                        const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                        if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_aux);
                                        if (cont_sam && drafter_v3->use_gpu_tree && drafter_v3->can_use_gpu_tree()) {
                                            drafter_v3->draft_tree_16_gpu_async(
                                                anchor, nullptr, make_supertree_v3_cfg(16), engine->st_aux, engine->embed_tokens);
                                            sam_v3_async = true;
                                        }
                                    }
                                    if (n_commit > 0) {
                                        engine->commit_spec_state_prefix(n_commit, T_ver, sam_ver.data());
                                    }
                                    ss_st.accepted     += round_acc;
                                    ss_st.sam_accepted += round_acc;
                                    ss_st.emitted      += round_emit;

                                    if (!cont_sam) {
                                        if (upd_v3_sam) OPTC_CK(cudaStreamSynchronize(engine->st_aux));
                                        break;
                                    }
                                    if (!will_use_solospec_2p) {
                                        if (will_use_supertree && upd_v3_sam) {
                                            TreeVerifyPlan v3_boot = sam_v3_async
                                                ? drafter_v3->sync_and_read_gpu_tree_plan(engine->st_aux)
                                                : drafter_v3->draft_tree_16(anchor, nullptr, make_supertree_v3_cfg(16), engine->st_aux, engine->embed_tokens);
                                            plan = fuse_supertree16_v3_and_solospec(
                                                anchor, v3_boot, nullptr, nullptr, nullptr, 0, 0, 0,
                                                st_alpha_d1, st_alpha_d2, st_alpha_d3, 16, 10, safe_mask_id);
                                        } else {
                                            plan = build_solospec_reset_tree16(anchor, safe_mask_id);
                                        }
                                        carry_k = 0;
                                    }
                                    continue;
                                }
                            }
                        }

                        // 2) Graceful T=1 fallback near max_seq_cap boundary so multi-row SoloSpec never throws out_of_range
                        const int min_ctx_room = will_use_solospec_2p
                            ? (std::max(1 + B_d, eff_2p_tree) + 2)
                            : (std::max(plan.max_depth(), B_d) + 2);
                        if (engine->cur_pos + min_ctx_room > engine->max_seq_cap) {
                            engine->set_solospec_adapter(nullptr);
                            const int32_t t1_tok = engine->forward_tokens_all_argmax({anchor})[0];
                            ++ss_st.rounds;
                            ++ss_st.t1_tail_rounds;
                            ++ss_st.emitted;
                            anchor = t1_tok;
                            if (emit_one(t1_tok)) break;
                            continue;
                        }

                        if (will_use_solospec_2p) {
                            // 3A) Two-Pass SoloSpec `1A+15D` Fused + `Tree-32` Verify (greedy + exact lossless t > 0!)
                            engine->set_solospec_adapter(solospec.get());
                            engine->tidar_verifier_reuse    = true;
                            engine->tidar_draft_shared_topk = solospec_shared_topk;
                            SoloSpecGpuTreeOut tout = engine->forward_solospec_pass_a_to_tree16_fused(
                                anchor, B_d, use_gpu_lt, K_lt, /*graphed=*/true, /*commit_anchor=*/true,
                                eff_2p_tree, solospec->mask_token_id);
                            engine->set_solospec_adapter(nullptr);

                            const int32_t bonus_a = tout.bonus_a;
                            ++ss_st.emitted;
                            anchor = bonus_a;
                            if (emit_one(bonus_a) || static_cast<int>(phase_ids.size()) >= phase_budget) {
                                ++ss_st.rounds;
                                ++ss_st.neural_rounds;
                                break;
                            }

                            TreeVerifyPlan plan2p = SoloSpecM3Adapter::tree_plan_from_gpu_out(tout);
                            auto v_preds = engine->forward_tokens_spec_verify_tree(plan2p);
                            ++ss_st.rounds;
                            ++ss_st.neural_rounds;
                            ss_st.drafted += std::max(0, plan2p.size - 1);

                            TreeVerifyResult vres;
                            if (is_sampled_req) {
                                const TargetTopKDist* dists = sampled_topk_buf.extract(
                                    *engine, plan2p.size, req.temperature, req.top_p);
                                vres = verify_tree_sampled_deterministic(plan2p, dists, spec_rng);
                            } else {
                                vres = plan2p.verify_tree_greedy(v_preds.data());
                            }

                            win_nodes.clear();
                            newly_emitted.clear();
                            bool stop_round = false;
                            int round_acc = 0;
                            int round_emit = 0;
                            for (int i = 0; i < vres.n_accept && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                const int32_t tok_i = vres.emitted_tokens[static_cast<size_t>(i)];
                                win_nodes.push_back(vres.win_path[static_cast<size_t>(i)]);
                                newly_emitted.push_back(tok_i);
                                ++round_acc;
                                ++round_emit;
                                if (emit_one(tok_i)) { stop_round = true; break; }
                            }
                            if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                const int32_t bonus_b = vres.bonus_token;
                                win_nodes.push_back(vres.win_path[static_cast<size_t>(vres.n_accept)]);
                                newly_emitted.push_back(bonus_b);
                                ++round_emit;
                                if (emit_one(bonus_b)) { stop_round = true; }
                            }
                            if (!win_nodes.empty()) {
                                engine->commit_spec_state_tree(plan2p, win_nodes);
                            }
                            ss_st.accepted += round_acc;
                            ss_st.emitted  += round_emit;
                            if (!newly_emitted.empty()) anchor = newly_emitted.back();
                            if (stop_round) break;
                        } else {
                            // 3B) Wave 8C True Dual-Lane One-Pass (`16V Tree + 1dup + 15D = 32` rows in ONE pass/round!)
                            //     - Greedy (t == 0): uses W8C2 in-graph draft-only FP16 LM-Head/Top-20 + graphed TF32 LiteTree tail!
                            //     - Sampled (t > 0, no penalties): engine.hpp automatically sets greedy_ok=false -> disables W8C2
                            //       draft_f16_topk_tail -> runs full FP32 verifier+draft logits & Stage-1 Top-K (`argmax_blk_val/idx`)
                            //       -> exact lossless TVD=0 verification via `sampled_topk_buf.extract` + `verify_tree_sampled_deterministic`!
                            engine->set_solospec_adapter(solospec.get());
                            engine->tidar_verifier_reuse    = true;
                            engine->tidar_draft_shared_topk = solospec_shared_topk;
                            const int in_graph_t16_mode = (!is_sampled_req && !engine->canonical_prefix_invariant && optc_use_w9c_litetree())
                                ? (use_gpu_lt ? 2 : 1) : 0;
                            auto preds = engine->forward_tokens_solospec_duallane_tree(
                                plan, B_d, solospec_attn_mode, /*graphed=*/true,
                                /*out_logits=*/nullptr, /*out_draft_hidden=*/nullptr,
                                (carry_k > 0) ? carry_ids.data() : nullptr,
                                (carry_k > 0) ? carry_probs.data() : nullptr,
                                carry_k, /*force_write_logits=*/true, in_graph_t16_mode);
                            engine->set_solospec_adapter(nullptr);
                            ++ss_st.rounds;
                            ++ss_st.neural_rounds;
                            ss_st.drafted += std::max(0, plan.size - 1);

                            TreeVerifyResult vres;
                            if (is_sampled_req) {
                                const TargetTopKDist* dists = sampled_topk_buf.extract(
                                    *engine, plan.size, req.temperature, req.top_p);
                                vres = verify_tree_sampled_deterministic(plan, dists, spec_rng);
                            } else {
                                vres = plan.verify_tree_greedy(preds.data());
                            }

                            win_nodes.clear();
                            newly_emitted.clear();
                            bool stop_round = false;
                            int round_acc = 0;
                            int round_emit = 0;
                            for (int i = 0; i < vres.n_accept && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                const int32_t tok_i = vres.emitted_tokens[static_cast<size_t>(i)];
                                win_nodes.push_back(vres.win_path[static_cast<size_t>(i)]);
                                newly_emitted.push_back(tok_i);
                                ++round_acc;
                                ++round_emit;
                                if (emit_one(tok_i)) { stop_round = true; break; }
                            }
                            if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                const int32_t bonus = vres.bonus_token;
                                win_nodes.push_back(vres.win_path[static_cast<size_t>(vres.n_accept)]);
                                newly_emitted.push_back(bonus);
                                ++round_emit;
                                if (emit_one(bonus)) { stop_round = true; }
                            }
                            const int committed = static_cast<int>(win_nodes.size());
                            ss_st.accepted += round_acc;
                            ss_st.emitted  += round_emit;
                            if (!newly_emitted.empty()) anchor = newly_emitted.back();

                            const bool cont_dl   = (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                            const int  live_rows = std::max(0, B_d - committed);
                            const bool upd_v3_dl = (will_use_supertree && committed > 0 && (cont_dl || need_wrap));
                            bool dl_v3_async     = false;

                            // Wave 10 #2: Fork winning-path tap gather -> st_aux (V3-AR ingest + 3-step GPU tree)
                            //             OVERLAPPED with `commit_spec_state_tree` on st_main!
                            if (upd_v3_dl) {
                                engine->gather_winning_path_taps(
                                    win_nodes.data(), committed, drafter_v3->dIngestTapFlat, engine->st_main, drafter_v3->n_taps);
                                OPTC_CK(cudaEventRecord(ev_st_gather_done, engine->st_main));
                                OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_st_gather_done, 0));
                                drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, committed, engine->st_aux);
                                const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_aux);
                                if (cont_dl && drafter_v3->use_gpu_tree && drafter_v3->can_use_gpu_tree()) {
                                    drafter_v3->draft_tree_16_gpu_async(
                                        anchor, nullptr, make_supertree_v3_cfg((live_rows > 0) ? 12 : 16),
                                        engine->st_aux, engine->embed_tokens);
                                    dl_v3_async = true;
                                }
                            }
                            if (committed > 0) {
                                engine->commit_spec_state_tree(plan, win_nodes);
                            }
                            if (!cont_dl) {
                                if (upd_v3_dl) OPTC_CK(cudaStreamSynchronize(engine->st_aux));
                                break;
                            }

                            // 4) Zero-Copy GPU Top-20 (hits W9C/W8C2 in-graph cache on greedy!) + Shifted `draft[committed..14]`
                            //    + In-Graph W9C BF16 LiteTree+Tree-16 (0 extra launch/sync!) or Graphed Post-Commit Fallback!
                            const bool want_host_topk = (solospec_soft_carry || will_use_supertree);
                            TreeVerifyPlan ss_plan;
                            if (live_rows > 0) {
                                bool used_in_graph_t16 = false;
                                SoloSpecGpuTreeOut tout{};
                                if (!is_sampled_req && solospec->precomputed_tree16_valid
                                    && solospec->precomputed_tree16_use_lt == use_gpu_lt
                                    && solospec->precomputed_tree16_bd == B_d
                                    && solospec->precomputed_tree16_k == K_lt) {
                                    const SoloSpecGpuGreedyVerifyOut gv = solospec->read_precomputed_greedy_verify();
                                    if (gv.n_commit == committed && gv.bonus_token == anchor) {
                                        tout = solospec->read_precomputed_tree16();
                                        solospec->clear_precomputed_tree16();
                                        solospec->clear_precomputed_topk();
                                        if (want_host_topk && solospec->h_topk_ids_pinned != nullptr && solospec->h_topk_lp_pinned != nullptr) {
                                            std::memcpy(h_ids.data(), solospec->h_topk_ids_pinned, h_ids.size() * sizeof(int32_t));
                                            std::memcpy(h_lp.data(),  solospec->h_topk_lp_pinned,  h_lp.size() * sizeof(float));
                                        }
                                        used_in_graph_t16 = true;
                                    }
                                }
                                if (!used_in_graph_t16) {
                                    solospec->extract_draft_topk_gpu_async(
                                        engine->rt.scratch.logits + static_cast<size_t>(B_v + 1) * V,
                                        B_d, V, K_lt, engine->st_main, solospec->mask_token_id);
                                    if (want_host_topk) {
                                        OPTC_CK(cudaMemcpyAsync(h_ids.data(), solospec->d_topk_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, engine->st_main));
                                        OPTC_CK(cudaMemcpyAsync(h_lp.data(),  solospec->d_topk_lp,  h_lp.size() * sizeof(float),   cudaMemcpyDeviceToHost, engine->st_main));
                                    }
                                    if (!engine->canonical_prefix_invariant && (optc_use_w8c2_tail() || optc_use_w9c_litetree())) {
                                        tout = solospec->run_post_commit_tree16_graphed(
                                            engine->dY + static_cast<size_t>(B_v + 1) * H, engine->embed_tokens,
                                            live_rows, committed, B_d, anchor, V, K_lt, use_gpu_lt, 16, engine->st_main);
                                    } else {
                                        if (use_gpu_lt) {
                                            solospec->litetree_gpu_score_async(
                                                solospec->d_topk_ids, solospec->d_topk_lp, solospec->d_topk_none_lp,
                                                engine->dY + static_cast<size_t>(B_v + 1) * H, engine->embed_tokens,
                                                live_rows, anchor, V, engine->st_main,
                                                /*row_offset=*/committed, /*src_rows=*/B_d);
                                        }
                                        solospec->build_tree16_gpu_async(
                                            live_rows, K_lt, /*after_bonus_mode=*/false, use_gpu_lt,
                                            /*d_bonus_tok=*/nullptr, anchor, engine->st_main, /*row_offset=*/committed, 16);
                                        tout = solospec->sync_and_read_tree16(engine->st_main);
                                    }
                                }
                                ss_plan = SoloSpecM3Adapter::tree_plan_from_gpu_out(tout);

                                if (solospec_soft_carry) {
                                    SoloSpecM3Adapter::build_shifted_soft_carry(
                                        h_ids, h_lp, B_d, K_lt, committed, /*carry_k=*/8, carry_ids, carry_probs);
                                    carry_k = 8;
                                } else {
                                    carry_k = 0;
                                }
                            } else {
                                carry_k = 0;
                            }

                            if (will_use_supertree && upd_v3_dl) {
                                TreeVerifyPlan v3_plan = dl_v3_async
                                    ? drafter_v3->sync_and_read_gpu_tree_plan(engine->st_aux)
                                    : drafter_v3->draft_tree_16(
                                          anchor, nullptr, make_supertree_v3_cfg((live_rows > 0) ? 12 : 16),
                                          engine->st_aux, engine->embed_tokens);
                                plan = fuse_supertree16_v3_and_solospec(
                                    anchor,
                                    v3_plan,
                                    (live_rows > 0) ? &ss_plan : nullptr,
                                    (live_rows > 0) ? h_ids.data() : nullptr,
                                    (live_rows > 0) ? h_lp.data()  : nullptr,
                                    (live_rows > 0) ? B_d : 0,
                                    K_lt,
                                    committed,
                                    st_alpha_d1, st_alpha_d2, st_alpha_d3,
                                    /*max_nodes=*/16,
                                    /*max_depth=*/10,
                                    safe_mask_id);
                            } else if (live_rows > 0) {
                                plan = ss_plan;
                            } else {
                                plan = build_solospec_reset_tree16(anchor, safe_mask_id);
                            }
                        }
                    }

                    engine->set_solospec_adapter(nullptr);
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                    return phase_ids;
                };

                std::vector<int32_t> out_ids;
                out_ids.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
                std::string out_text;
                bool client_ok = true;

                auto phase1_ids = run_solospec_phase(next_tok, max_gen, think_stop, out_ids, out_text, client_ok);

                if (promoted_out) {
                    flush_non_stream_for_promote("", out_text, out_ids);
                } else if (!hit_eos && !hit_user_stop && client_ok && need_wrap && (!phase1_ids.empty() || wrap_from_eos) &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                    engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    std::string pre_wrap_text;
                    if (!req.stream) {
                        pre_wrap_text = stop_filter.active() ? out_text : tok.decode(out_ids, false);
                        out_ids.clear();
                        out_text.clear();
                    }
                    std::vector<int32_t> wrap_dummy;
                    const int32_t wrap_anchor = wrap_from_eos ? -1 : phase1_ids.back();
                    int32_t post_tok = inject_think_wrap(wrap_anchor, wrap_dummy, client_ok);
                    int rem_gen = std::min(max_gen - st.completion_tokens, std::max(0, engine->max_seq_cap - engine->cur_pos - 2));
                    if (client_ok && rem_gen > 0) {
                        std::vector<int32_t> post_ids;
                        post_ids.reserve(static_cast<size_t>(std::min(rem_gen, 8192)));
                        std::string post_text;
                        (void)run_solospec_phase(post_tok, rem_gen, nullptr, post_ids, post_text, client_ok);
                        if (promoted_out) {
                            flush_non_stream_for_promote(pre_wrap_text + think_wrap_str, post_text, post_ids);
                        } else {
                            flush_utf8_on_finish(post_text, client_ok);
                            stop_filter.flush(cb, req.stream, post_text, client_ok);
                            if (!req.stream) {
                                cb(pre_wrap_text + think_wrap_str + (stop_filter.active() ? post_text : tok.decode(post_ids, false)));
                            }
                        }
                    } else if (!req.stream) {
                        cb(pre_wrap_text + think_wrap_str);
                    }
                } else {
                    if (wrap_from_eos) hit_eos = true;
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    if (!req.stream) {
                        if (stop_filter.active()) {
                            if (!out_text.empty()) cb(out_text);
                        } else if (!out_ids.empty()) {
                            cb(tok.decode(out_ids, false));
                        }
                    }
                }
            } else if (will_use_v3_decode) {
                used_v3_spec = true;
                bool need_wrap = false;
                bool wrap_from_eos = false;
                auto think_stop = [&](const std::vector<int32_t>& cur_gen) -> bool {
                    if (!in_think || cur_gen.empty()) return false;
                    check_think_closed(cur_gen.back());
                    if (!in_think) return false;
                    if (static_cast<int>(cur_gen.size()) >= think_budget ||
                        detect_thinking_loop(cur_gen, thinking_loop_tokens)) {
                        need_wrap = true;
                        return true;
                    }
                    return false;
                };

                SampledSpecRng spec_rng(req.seed, 0x576176653642ULL);
                uint64_t archb_round_seq = 0ULL;
                const bool v3_single_sync_ver = verify_single_sync_enabled();
                const bool v3_fresh_kv = v3_fresh_kv_enabled();

                auto run_v3_spec_phase = [&](int32_t start_tok, int phase_budget,
                                             const std::function<bool(const std::vector<int32_t>&)>& stop_fn,
                                             std::vector<int32_t>& out_ids,
                                             std::string& out_text,
                                             bool& client_ok) -> std::vector<int32_t> {
                    std::vector<int32_t> phase_ids;
                    if (phase_budget <= 0 || !client_ok || hit_eos || hit_user_stop) return phase_ids;
                    phase_ids.reserve(static_cast<size_t>(std::min(phase_budget, 8192)));

                    auto emit_one = [&](int32_t tid) -> bool {
                        if (is_eos_token(tid, V)) {
                            if (use_think_wrap && in_think && !wrap_triggered) {
                                need_wrap = true;
                                wrap_from_eos = true;
                            } else {
                                hit_eos = true;
                            }
                            return true;
                        }
                        phase_ids.push_back(tid);
                        solo_emitted_ids.push_back(tid);
                        ++st.completion_tokens;
                        hooks_.emit_tokens(1);
                        if (v3_use_sam) session_sam.push_token(tid);
                        if (req.stream) {
                            std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                            if (stop_filter.push(piece, cb, true, out_text, client_ok)) { hit_user_stop = true; return true; }
                            if (!client_ok) return true;
                        } else if (stop_filter.active()) {
                            std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                            if (stop_filter.push(piece, cb, false, out_text, client_ok)) { hit_user_stop = true; return true; }
                        } else {
                            out_ids.push_back(tid);
                        }
                        if (stop_fn && stop_fn(phase_ids)) return true;
                        return false;
                    };

                    if (emit_one(start_tok)) return phase_ids;
                    int32_t anchor = start_tok;

                    const int max_spec_drafts = std::max(1, engine->spec_T_cap - 1);
                    int32_t sam_buf[64];
                    int32_t tail_buf[64];

                    cudaEvent_t ev_gather_done = nullptr;
                    cudaEvent_t ev_ingest_done = nullptr;
                    OPTC_CK(cudaEventCreateWithFlags(&ev_gather_done, cudaEventDisableTiming));
                    OPTC_CK(cudaEventCreateWithFlags(&ev_ingest_done, cudaEventDisableTiming));
                    struct V3StreamGuard {
                        OptcEngine* eng;
                        cudaEvent_t ev_g;
                        cudaEvent_t ev_i;
                        ~V3StreamGuard() {
                            if (eng) {
                                cudaStreamSynchronize(eng->st_aux);
                                cudaStreamSynchronize(eng->st_main);
                            }
                            if (ev_g) cudaEventDestroy(ev_g);
                            if (ev_i) cudaEventDestroy(ev_i);
                        }
                    } v3_guard{engine.get(), ev_gather_done, ev_ingest_done};

                    bool pending_ingest_ev = false;
                    const cudaStream_t draft_stream = v3_overlap_ingest ? engine->st_aux : engine->st_main;

                    while (static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok) {
                        if (can_promote_now(need_wrap, client_ok)) {
                            OPTC_CK(cudaStreamSynchronize(engine->st_aux));
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            promoted_out = true;
                            promote_anchor_tok = anchor;
                            break;
                        }
                        const int rem = phase_budget - static_cast<int>(phase_ids.size());
                        const int ctx_rem = std::max(0, engine->max_seq_cap - engine->cur_pos - 1);
                        const int eff_rem = std::min(rem, ctx_rem);
                        if (eff_rem <= 0) break;

                        // 1) Uncapped SessionSam prefix-first fast path (K <= min(sam_max_k, 63, spec_T_cap-1))
                        bool sam_prefix_hit = false;
                        std::vector<int32_t> flat_drafts;
                        if (v3_use_sam && !sam_tail_only) {
                            const int want_k = std::min({sam_max_k, eff_rem, max_spec_drafts, 63});
                            if (want_k > 0) {
                                auto tq0 = std::chrono::steady_clock::now();
                                SamMatchInfo info;
                                const int n_p = session_sam.propose_from_tail(sam_buf, want_k, sam_prefix_min_match, &info);
                                auto tq1 = std::chrono::steady_clock::now();
                                ++v3_st.sam_queries;
                                v3_st.sam_query_us_total += std::chrono::duration<double, std::micro>(tq1 - tq0).count();
                                if (n_p > 0) {
                                    flat_drafts.assign(sam_buf, sam_buf + n_p);
                                    sam_prefix_hit = true;
                                    ++v3_st.sam_hits;
                                    ++v3_st.sam_prefix_rounds;
                                }
                            }
                        }

                        if (!sam_prefix_hit && v3_use_archb_chain) {
                            // 2A-ArchB) Single-Graph 1L Arch B FastChain + Lossless TVD=0 Stochastic Top-8 Leviathan Verifier!
                            const bool do_stoch = is_sampled_req && v3_stoch_chain;
                            const float eff_draft_temp = (v3_archb_draft_temp > 0.0f) ? v3_archb_draft_temp : req.temperature;
                            const uint64_t round_seed = do_stoch
                                ? ((req.seed ^ 0xA2C2A2C253544F43ULL) + (++archb_round_seq) * 0x9e3779b97f4a7c15ULL)
                                : 0ULL;

                            FastChainResult chain_res = drafter_v3->draft_chain_fast(
                                anchor, v3_archb_depth, draft_stream, engine->embed_tokens, nullptr,
                                v3_archb_conf_thresh, std::min(v3_min_k, v3_archb_depth),
                                do_stoch, do_stoch ? eff_draft_temp : 1.0f, round_seed);
                            pending_ingest_ev = false; // draft_chain_fast synchronized draft_stream!

                            const int k_use = std::min({chain_res.completed_steps, eff_rem, max_spec_drafts});
                            if (k_use <= 0) break;

                            std::vector<int32_t> batch(static_cast<size_t>(1 + k_use));
                            batch[0] = anchor;
                            for (int k = 0; k < k_use; ++k) {
                                int32_t dt = chain_res.tokens[static_cast<size_t>(k)];
                                if (dt < 0 || dt >= V) dt = 0;
                                batch[static_cast<size_t>(1 + k)] = dt;
                                chain_res.tokens[static_cast<size_t>(k)] = dt;
                            }
                            const int T_ver = static_cast<int>(batch.size());

                            ++v3_st.rounds;
                            ++v3_st.chain_rounds;
                            if (do_stoch) ++v3_st.stoch_chain_rounds;
                            v3_st.drafted += k_use;
                            v3_st.neural_drafted += k_use;

                            int n_acc = 0;
                            int32_t bonus_tok = 0;
                            if (is_sampled_req) {
                                const TargetTopKDist* dists = nullptr;
                                if (v3_single_sync_ver) {
                                    dists = engine->forward_tokens_spec_verify_sampled(batch);
                                } else {
                                    (void)engine->forward_tokens_spec_verify(batch);
                                    dists = sampled_topk_buf.extract(
                                        *engine, T_ver, req.temperature, req.top_p);
                                }
                                auto fres = q4::verify_fast_chain_leviathan_top8(
                                    dists, chain_res, k_use, [&]() noexcept { return spec_rng.next_uniform(); });
                                n_acc = fres.n_accept;
                                bonus_tok = fres.bonus_token;
                            } else {
                                auto preds = engine->forward_tokens_spec_verify(batch);
                                while (n_acc < k_use && preds[static_cast<size_t>(n_acc)] == batch[static_cast<size_t>(1 + n_acc)]) {
                                    ++n_acc;
                                }
                                bonus_tok = preds[static_cast<size_t>(n_acc)];
                            }

                            std::vector<int32_t> newly_emitted;
                            newly_emitted.reserve(static_cast<size_t>(n_acc + 1));
                            bool stop_round = false;
                            int round_acc = 0;
                            int round_emit = 0;

                            for (int i = 0; i < n_acc && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                const int32_t tok_i = batch[static_cast<size_t>(1 + i)];
                                newly_emitted.push_back(tok_i);
                                ++round_acc;
                                ++round_emit;
                                if (emit_one(tok_i)) { stop_round = true; break; }
                            }
                            if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                newly_emitted.push_back(bonus_tok);
                                ++round_emit;
                                if (emit_one(bonus_tok)) { stop_round = true; }
                            }
                            v3_st.accepted += round_acc;
                            v3_st.neural_accepted += round_acc;
                            v3_st.emitted += round_emit;

                            const int n_commit = static_cast<int>(newly_emitted.size());
                            const bool need_ingest = (n_commit > 0 && !hit_eos && !hit_user_stop && client_ok &&
                                                      (need_wrap || static_cast<int>(phase_ids.size()) < phase_budget));
                            if (v3_overlap_ingest) {
                                if (need_ingest) {
                                    if (v3_fresh_kv) {
                                        drafter_v3->gather_engine_taps_flat(engine->dTapBuf, T_ver, 1, engine->st_main, n_commit - 1);
                                        OPTC_CK(cudaEventRecord(ev_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, 1, engine->st_aux);
                                    } else {
                                        drafter_v3->gather_engine_taps_flat(engine->dTapBuf, T_ver, n_commit, engine->st_main);
                                        OPTC_CK(cudaEventRecord(ev_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, n_commit, engine->st_aux);
                                    }
                                    const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                    if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_aux);
                                    OPTC_CK(cudaEventRecord(ev_ingest_done, engine->st_aux));
                                    pending_ingest_ev = true;
                                }
                                if (n_commit > 0) engine->commit_spec_state_prefix(n_commit, T_ver, batch.data());
                            } else {
                                if (need_ingest) {
                                    drafter_v3->ingest_taps_from_engine(engine->dTapBuf, T_ver, n_commit, engine->st_main);
                                    const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                    if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                }
                                if (n_commit > 0) engine->commit_spec_state_prefix(n_commit, T_ver, batch.data());
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            }
                            if (!newly_emitted.empty()) anchor = newly_emitted.back();
                            if (stop_round) break;
                        } else if (!sam_prefix_hit) {
                            // 2A) Zero-Sync GPU-Resident Tree-16 Draft + Optional SAM Tail Extension + Exact Tree Verify!
                            DraftTree16Config tcfg;
                            tcfg.max_depth             = std::min(v3_max_depth, eff_rem);
                            tcfg.beam_width            = v3_beam_width;
                            tcfg.topk_per_node         = 4;
                            tcfg.max_nodes             = std::min(v3_max_nodes, kTreeVerifyMaxNodes);
                            tcfg.conf_thresh           = v3_conf_thresh;
                            tcfg.min_k                 = std::min(v3_min_k, tcfg.max_depth);
                            tcfg.branch_ratio          = 0.0f;
                            tcfg.pack_bucket_4         = true;
                            tcfg.preserve_greedy_spine = !is_sampled_req;

                            int stopped_depth = 0;
                            TreeVerifyPlan plan = drafter_v3->draft_tree_16(
                                anchor, nullptr, tcfg, draft_stream, engine->embed_tokens, &stopped_depth);
                            pending_ingest_ev = false; // draft_tree_16 synchronized draft_stream (st_aux)!

                            int n_sam_ext = 0;
                            if (v3_use_sam && sam_max_ext > 0 && plan.size < tcfg.max_nodes) {
                                int32_t spine_leaf = 0;
                                for (int32_t i = 1; i < plan.size; ++i) {
                                    if (plan.depth[i] > plan.depth[spine_leaf] ||
                                        (plan.depth[i] == plan.depth[spine_leaf] && plan.cum_logp[i] > plan.cum_logp[spine_leaf])) {
                                        spine_leaf = i;
                                    }
                                }
                                auto sp_path = plan.path_to_root(spine_leaf);
                                const int avail_nodes = std::min(tcfg.max_nodes - plan.size, sam_max_ext);
                                const int avail_depth = std::max(0, eff_rem - plan.depth[spine_leaf]);
                                const int max_e = std::min(avail_nodes, avail_depth);
                                if (max_e > 0) {
                                    const int keep = std::min<int>(static_cast<int>(phase_ids.size()), 16);
                                    int tlen = 0;
                                    for (int i = static_cast<int>(phase_ids.size()) - keep; i < static_cast<int>(phase_ids.size()); ++i) {
                                        tail_buf[tlen++] = phase_ids[i];
                                    }
                                    for (size_t k = 1; k < sp_path.size() && tlen < 64; ++k) {
                                        tail_buf[tlen++] = plan.token_ids[sp_path[k]];
                                    }
                                    auto tq0 = std::chrono::steady_clock::now();
                                    SamMatchInfo info;
                                    const int n_ext = session_sam.propose_extension_into(tail_buf, tlen, sam_buf, sam_min_match, max_e, &info);
                                    auto tq1 = std::chrono::steady_clock::now();
                                    ++v3_st.sam_queries;
                                    v3_st.sam_query_us_total += std::chrono::duration<double, std::micro>(tq1 - tq0).count();
                                    if (n_ext > 0) {
                                        std::vector<int32_t> toks(plan.token_ids.begin(), plan.token_ids.begin() + plan.size);
                                        std::vector<int32_t> pars(plan.parent_idx.begin(), plan.parent_idx.begin() + plan.size);
                                        std::vector<float>   lps(plan.cum_logp.begin(), plan.cum_logp.begin() + plan.size);
                                        int32_t par = spine_leaf;
                                        for (int e = 0; e < n_ext; ++e) {
                                            const int32_t nid = static_cast<int32_t>(toks.size());
                                            toks.push_back(sam_buf[e]);
                                            pars.push_back(par);
                                            lps.push_back(lps[par]);
                                            par = nid;
                                        }
                                        plan = TreeVerifyPlan::from_topology(toks, pars, lps);
                                        n_sam_ext = n_ext;
                                        ++v3_st.sam_hits;
                                        ++v3_st.sam_tail_rounds;
                                    }
                                }
                            }

                            auto preds = engine->forward_tokens_spec_verify_tree(plan, /*force_eager=*/false);
                            ++v3_st.rounds;
                            ++v3_st.tree_rounds;
                            v3_st.tree_nodes_sum += plan.size;
                            const int n_cand = std::max(0, plan.size - 1);
                            v3_st.drafted += n_cand;
                            v3_st.neural_drafted += std::max(0, n_cand - n_sam_ext);
                            v3_st.sam_drafted += n_sam_ext;

                            TreeVerifyResult vres;
                            if (is_sampled_req) {
                                const TargetTopKDist* dists = sampled_topk_buf.extract(
                                    *engine, plan.size, req.temperature, req.top_p);
                                vres = verify_tree_sampled_deterministic(plan, dists, spec_rng);
                            } else {
                                vres = plan.verify_tree_greedy(preds.data());
                            }
                            for (int k = 1; k < vres.n_commit; ++k) {
                                const int32_t u = vres.win_path[k - 1];
                                const int32_t c = vres.win_path[k];
                                int32_t first_child = -1;
                                for (int32_t j = u + 1; j < plan.size; ++j) {
                                    if (plan.parent_idx[j] == u) { first_child = j; break; }
                                }
                                if (first_child >= 0 && c != first_child) { ++v3_st.non_spine_wins; break; }
                            }

                            std::vector<int32_t> win_nodes;
                            win_nodes.reserve(static_cast<size_t>(vres.n_commit));
                            std::vector<int32_t> newly_emitted;
                            newly_emitted.reserve(static_cast<size_t>(vres.n_commit));
                            bool stop_round = false;
                            int round_acc = 0;
                            int round_emit = 0;

                            for (int i = 0; i < vres.n_accept && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                const int32_t tok_i = vres.emitted_tokens[i];
                                win_nodes.push_back(vres.win_path[i]);
                                newly_emitted.push_back(tok_i);
                                ++round_acc;
                                ++round_emit;
                                if (emit_one(tok_i)) { stop_round = true; break; }
                            }
                            if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                const int32_t bonus = vres.bonus_token;
                                win_nodes.push_back(vres.win_path[vres.n_accept]);
                                newly_emitted.push_back(bonus);
                                ++round_emit;
                                if (emit_one(bonus)) { stop_round = true; }
                            }
                            v3_st.accepted += round_acc;
                            v3_st.neural_accepted += round_acc;
                            v3_st.emitted += round_emit;

                            const int n_commit = static_cast<int>(win_nodes.size());
                            const bool need_ingest = (n_commit > 0 && !hit_eos && !hit_user_stop && client_ok &&
                                                      (need_wrap || static_cast<int>(phase_ids.size()) < phase_budget));
                            if (v3_overlap_ingest) {
                                if (need_ingest) {
                                    if (v3_fresh_kv) {
                                        engine->gather_winning_path_taps(&win_nodes.back(), 1, drafter_v3->dIngestTapFlat, engine->st_main, drafter_v3->n_taps);
                                        OPTC_CK(cudaEventRecord(ev_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, 1, engine->st_aux);
                                    } else {
                                        engine->gather_winning_path_taps(win_nodes.data(), n_commit, drafter_v3->dIngestTapFlat, engine->st_main, drafter_v3->n_taps);
                                        OPTC_CK(cudaEventRecord(ev_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, n_commit, engine->st_aux);
                                    }
                                    const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                    if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_aux);
                                    OPTC_CK(cudaEventRecord(ev_ingest_done, engine->st_aux));
                                    pending_ingest_ev = true;
                                }
                                if (n_commit > 0) engine->commit_spec_state_tree(plan, win_nodes);
                            } else {
                                if (need_ingest) {
                                    if (v3_fresh_kv) {
                                        engine->gather_winning_path_taps(&win_nodes.back(), 1, drafter_v3->dIngestTapFlat, engine->st_main, drafter_v3->n_taps);
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, 1, engine->st_main);
                                    } else {
                                        engine->gather_winning_path_taps(win_nodes.data(), n_commit, drafter_v3->dIngestTapFlat, engine->st_main, drafter_v3->n_taps);
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, n_commit, engine->st_main);
                                    }
                                    const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                    if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                }
                                if (n_commit > 0) engine->commit_spec_state_tree(plan, win_nodes);
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            }
                            if (!newly_emitted.empty()) anchor = newly_emitted.back();
                            if (stop_round) break;
                        } else {
                            // 2B) Flat Uncapped SessionSam Prefix Verify (T <= 64) + Overlapped Ingest
                            if (v3_overlap_ingest && pending_ingest_ev) {
                                // Ensure previous round's st_aux ingest finished before verify's dual-stream graph uses st_aux!
                                OPTC_CK(cudaStreamWaitEvent(engine->st_main, ev_ingest_done, 0));
                                pending_ingest_ev = false;
                            }
                            std::vector<int32_t> batch;
                            batch.reserve(1 + flat_drafts.size());
                            batch.push_back(anchor);
                            for (int32_t d : flat_drafts) batch.push_back(d);
                            const int T_ver = static_cast<int>(batch.size());

                            auto preds = engine->forward_tokens_spec_verify(batch);
                            ++v3_st.rounds;
                            const int n_dr = static_cast<int>(flat_drafts.size());
                            v3_st.drafted += n_dr;
                            v3_st.sam_drafted += n_dr;

                            int n_acc = 0;
                            int32_t bonus_tok = 0;
                            if (is_sampled_req) {
                                const TargetTopKDist* dists = sampled_topk_buf.extract(
                                    *engine, T_ver, req.temperature, req.top_p);
                                auto fres = verify_flat_chain_sampled(dists, flat_drafts.data(), n_dr, spec_rng);
                                n_acc = fres.n_accept;
                                bonus_tok = fres.bonus_token;
                            } else {
                                for (size_t j = 0; j < flat_drafts.size(); ++j) {
                                    if (preds[j] == flat_drafts[j]) ++n_acc;
                                    else break;
                                }
                                bonus_tok = preds[n_acc];
                            }

                            std::vector<int32_t> newly_emitted;
                            newly_emitted.reserve(static_cast<size_t>(n_acc + 1));
                            bool stop_round = false;
                            int round_acc = 0;
                            int round_emit = 0;

                            for (int i = 0; i < n_acc && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                const int32_t tok_i = flat_drafts[i];
                                newly_emitted.push_back(tok_i);
                                ++round_acc;
                                ++round_emit;
                                if (emit_one(tok_i)) { stop_round = true; break; }
                            }
                            if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                const int32_t bonus = bonus_tok;
                                newly_emitted.push_back(bonus);
                                ++round_emit;
                                if (emit_one(bonus)) { stop_round = true; }
                            }
                            v3_st.accepted += round_acc;
                            v3_st.sam_accepted += round_acc;
                            v3_st.emitted += round_emit;

                            const int n_commit = static_cast<int>(newly_emitted.size());
                            const bool need_ingest = (n_commit > 0 && !hit_eos && !hit_user_stop && client_ok &&
                                                      (need_wrap || static_cast<int>(phase_ids.size()) < phase_budget));
                            if (v3_overlap_ingest) {
                                if (need_ingest) {
                                    if (v3_fresh_kv) {
                                        drafter_v3->gather_engine_taps_flat(engine->dTapBuf, T_ver, 1, engine->st_main, n_commit - 1);
                                        OPTC_CK(cudaEventRecord(ev_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, 1, engine->st_aux);
                                    } else {
                                        drafter_v3->gather_engine_taps_flat(engine->dTapBuf, T_ver, n_commit, engine->st_main);
                                        OPTC_CK(cudaEventRecord(ev_gather_done, engine->st_main));
                                        OPTC_CK(cudaStreamWaitEvent(engine->st_aux, ev_gather_done, 0));
                                        drafter_v3->ingest_taps(drafter_v3->dIngestTapFlat, n_commit, engine->st_aux);
                                    }
                                    const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                    if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_aux);
                                    OPTC_CK(cudaEventRecord(ev_ingest_done, engine->st_aux));
                                    pending_ingest_ev = true;
                                }
                                if (n_commit > 0) engine->commit_spec_state_prefix(n_commit, T_ver, batch.data());
                            } else {
                                if (need_ingest) {
                                    drafter_v3->ingest_taps_from_engine(engine->dTapBuf, T_ver, n_commit, engine->st_main);
                                    const int obs_n = wrap_from_eos ? std::max(0, static_cast<int>(newly_emitted.size()) - 1) : static_cast<int>(newly_emitted.size());
                                    if (obs_n > 0) drafter_v3->observe_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                }
                                if (n_commit > 0) engine->commit_spec_state_prefix(n_commit, T_ver, batch.data());
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            }
                            if (!newly_emitted.empty()) anchor = newly_emitted.back();
                            if (stop_round) break;
                        }
                    }

                    OPTC_CK(cudaStreamSynchronize(engine->st_aux));
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                    return phase_ids;
                };

                std::vector<int32_t> out_ids;
                out_ids.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
                std::string out_text;
                bool client_ok = true;

                auto phase1_ids = run_v3_spec_phase(next_tok, max_gen, think_stop, out_ids, out_text, client_ok);

                if (promoted_out) {
                    flush_non_stream_for_promote("", out_text, out_ids);
                } else if (!hit_eos && !hit_user_stop && client_ok && need_wrap && (!phase1_ids.empty() || wrap_from_eos) &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                    engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    std::string pre_wrap_text;
                    if (!req.stream) {
                        pre_wrap_text = stop_filter.active() ? out_text : tok.decode(out_ids, false);
                        out_ids.clear();
                        out_text.clear();
                    }
                    std::vector<int32_t> wrap_dummy;
                    const int32_t wrap_anchor = wrap_from_eos ? -1 : phase1_ids.back();
                    int32_t post_tok = inject_think_wrap(wrap_anchor, wrap_dummy, client_ok);
                    int rem_gen = std::min(max_gen - st.completion_tokens, std::max(0, engine->max_seq_cap - engine->cur_pos - 2));
                    if (client_ok && rem_gen > 0) {
                        std::vector<int32_t> post_ids;
                        post_ids.reserve(static_cast<size_t>(std::min(rem_gen, 8192)));
                        std::string post_text;
                        (void)run_v3_spec_phase(post_tok, rem_gen, nullptr, post_ids, post_text, client_ok);
                        if (promoted_out) {
                            flush_non_stream_for_promote(pre_wrap_text + think_wrap_str, post_text, post_ids);
                        } else {
                            flush_utf8_on_finish(post_text, client_ok);
                            stop_filter.flush(cb, req.stream, post_text, client_ok);
                            if (!req.stream) {
                                cb(pre_wrap_text + think_wrap_str + (stop_filter.active() ? post_text : tok.decode(post_ids, false)));
                            }
                        }
                    } else if (!req.stream) {
                        cb(pre_wrap_text + think_wrap_str);
                    }
                } else {
                    if (wrap_from_eos) hit_eos = true;
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    if (!req.stream) {
                        if (stop_filter.active()) {
                            if (!out_text.empty()) cb(out_text);
                        } else if (!out_ids.empty()) {
                            cb(tok.decode(out_ids, false));
                        }
                    }
                }
            } else if (will_use_dmtp) {
                used_dmtp = true;
                if (req.logprobs) {
                    st.token_logprobs.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
                }
                bool need_wrap = false;
                bool wrap_from_eos = false;
                auto think_stop = [&](const std::vector<int32_t>& cur_gen) -> bool {
                    if (!in_think || cur_gen.empty()) return false;
                    check_think_closed(cur_gen.back());
                    if (!in_think) return false;
                    if (static_cast<int>(cur_gen.size()) >= think_budget ||
                        detect_thinking_loop(cur_gen, thinking_loop_tokens)) {
                        need_wrap = true;
                        return true;
                    }
                    return false;
                };

                SampledSpecRng spec_rng(req.seed, 0x444D54505631ULL);
                uint32_t dmtp_rng_seq = 0u;
                const int H_eng = engine->rt.shape.hidden_size;

                auto run_dmtp_phase = [&](int32_t start_tok, int phase_budget,
                                          const std::function<bool(const std::vector<int32_t>&)>& stop_fn,
                                          std::vector<int32_t>& out_ids,
                                          std::string& out_text,
                                          bool& client_ok) -> std::vector<int32_t> {
                    std::vector<int32_t> phase_ids;
                    if (phase_budget <= 0 || !client_ok || hit_eos || hit_user_stop) return phase_ids;
                    phase_ids.reserve(static_cast<size_t>(std::min(phase_budget, 8192)));

                    // Wave Q3: Split token emission into fast stop/EOS decision (before GPU commit) and
                    // deferred SAM push + SSE decode/callback (strictly overlapped with GPU commit!).
                    auto accept_one_fast = [&](int32_t tid) -> bool {
                        if (is_eos_token(tid, V)) {
                            if (use_think_wrap && in_think && !wrap_triggered) {
                                need_wrap = true;
                                wrap_from_eos = true;
                            } else {
                                if (solo_fsm) (void)solo_fsm->advance_token(tid);
                                hit_eos = true;
                            }
                            return true;
                        }
                        if (solo_fsm) (void)solo_fsm->advance_token(tid);
                        phase_ids.push_back(tid);
                        solo_emitted_ids.push_back(tid);
                        ++st.completion_tokens;
                        if (stop_filter.active()) {
                            std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                            if (stop_filter.push(piece, cb, req.stream, out_text, client_ok)) { hit_user_stop = true; return true; }
                            if (req.stream && !client_ok) return true;
                        } else if (!req.stream) {
                            out_ids.push_back(tid);
                        }
                        if (stop_fn && stop_fn(phase_ids)) return true;
                        return false;
                    };

                    const bool dmtp_sam_active = dmtp_use_sam && !has_fsm;

                    auto push_emitted_sam_and_stats = [&](size_t phase_start_idx) {
                        const size_t phase_end_idx = phase_ids.size();
                        const int emitted_this_round = static_cast<int>(phase_end_idx - phase_start_idx);
                        if (emitted_this_round > 0) {
                            hooks_.emit_tokens(emitted_this_round);
                        }
                        if (dmtp_sam_active) {
                            for (size_t idx = phase_start_idx; idx < phase_end_idx; ++idx) {
                                session_sam.push_token(phase_ids[idx]);
                            }
                        }
                    };

                    std::array<GpuTokenLogprobPod, 64> round_lp_pods{};
                    std::array<int32_t, 64>            lp_cand_ids{};
                    std::array<int32_t, 64>            lp_cand_rows{};
                    auto emit_one_logprob = [&](const GpuTokenLogprobPod& pod) {
                        TokenLogprobStep lstep = gpu_logprob_pod_to_step(
                            pod, V, [&](int32_t id) { return tok.decode_token(id); });
                        if (req.on_token_logprob) req.on_token_logprob(lstep);
                        st.token_logprobs.push_back(std::move(lstep));
                    };

                    auto flush_emitted_sse = [&](size_t phase_start_idx) {
                        const size_t phase_end_idx = phase_ids.size();
                        if (!stop_filter.active()) {
                            if (req.stream) {
                                for (size_t idx = phase_start_idx; idx < phase_end_idx && client_ok; ++idx) {
                                    if (req.logprobs) {
                                        emit_one_logprob(round_lp_pods[idx - phase_start_idx]);
                                    }
                                    std::string piece = tok.decode_stream_piece(phase_ids[idx], utf8_carry);
                                    if (!piece.empty() && !cb(piece)) client_ok = false;
                                }
                            } else if (req.logprobs) {
                                for (size_t idx = phase_start_idx; idx < phase_end_idx; ++idx) {
                                    emit_one_logprob(round_lp_pods[idx - phase_start_idx]);
                                }
                            }
                        }
                    };

                    auto finish_emitted_after_commit = [&](size_t phase_start_idx) {
                        push_emitted_sam_and_stats(phase_start_idx);
                        flush_emitted_sse(phase_start_idx);
                    };

                    auto emit_one = [&](int32_t tid) -> bool {
                        const size_t ps = phase_ids.size();
                        if (req.logprobs && !is_eos_token(tid, V)) {
                            engine->extract_top_logprobs(nullptr, &tid, nullptr, 1, req.top_logprobs, &round_lp_pods[0]);
                            if (stop_filter.active()) {
                                emit_one_logprob(round_lp_pods[0]);
                            }
                        }
                        const bool stopped = accept_one_fast(tid);
                        finish_emitted_after_commit(ps);
                        return stopped || !client_ok;
                    };

                    if (emit_one(start_tok)) return phase_ids;
                    int32_t anchor = start_tok;

                    const int max_spec_drafts = std::max(1, engine->spec_T_cap - 1);
                    const bool overlap_commit = dmtp_overlap_commit_enabled();
                    const bool ingraph_mtp    = overlap_commit && dmtp::dmtp_ingraph_mtp_ingest_enabled();
                    const bool tail_overlap_active = !has_fsm && overlap_commit && dmtp::tail_draft_overlap_y2_enabled() && dmtp_io.tail_overlap_captured;
                    const bool single_sync_ver = verify_single_sync_enabled();
                    const bool async_commit   = dmtp_async_commit_enabled();
                    const bool eager_draft_launch = !has_fsm && overlap_commit && dmtp_eager_draft_launch_enabled();
                    const float spec_conf_tau_hi = dmtp_spec_conf_tau(dmtp_B);
                    const int spec_conf_kmin  = dmtp_spec_conf_kmin();
                    const float spec_conf_gamma = dmtp_spec_conf_gamma();
                    const bool adaptive_b_active = (dmtp_B > dmtp::kDmtpBlock) && dmtp_adaptive_b_enabled();
                    dmtp::DmtpAdaptiveBState adapt_b;
                    adapt_b.reset(dmtp_B, dmtp_adaptive_b_hi(), dmtp_adaptive_b_lo(), dmtp_adaptive_b_alpha());
                    const bool sam_tail_ext   = dmtp_sam_active && dmtp_sam_tail_ext_enabled();
                    const float tau_sam_ext   = dmtp_sam_tail_tau();
                    const bool tree_mode      = !has_fsm && dmtp_tree_mode_enabled();
                    const int tree_size       = dmtp_tree_size();
                    const float tree_min_u    = dmtp_tree_min_uncert();
                    const auto& temp_ramp     = dmtp_draft_temp_ramp();
                    const auto& cut_ramp      = dmtp_draft_cut_ramp();
                    struct SamAdaptiveKConfig {
                        bool enabled = true;
                        int k_short = 15;
                        int k_med = 31;
                        int match_med = 12;
                        int match_full = 16;
                        int streak_acc = 12;
                    };
                    static const SamAdaptiveKConfig sam_adapt_cfg = []() -> SamAdaptiveKConfig {
                        SamAdaptiveKConfig c;
                        if (const char* e = std::getenv("OPTC_SAM_ADAPTIVE_K"); e && *e) {
                            c.enabled = (std::atoi(e) != 0);
                        }
                        if (const char* e = std::getenv("OPTC_SAM_K_SHORT"); e && *e) {
                            c.k_short = std::max(2, std::min(63, std::atoi(e)));
                        }
                        if (const char* e = std::getenv("OPTC_SAM_K_MED"); e && *e) {
                            c.k_med = std::max(2, std::min(63, std::atoi(e)));
                        }
                        if (const char* e = std::getenv("OPTC_SAM_MATCH_MED"); e && *e) {
                            c.match_med = std::max(1, std::atoi(e));
                        }
                        if (const char* e = std::getenv("OPTC_SAM_MATCH_FULL"); e && *e) {
                            c.match_full = std::max(1, std::atoi(e));
                        }
                        if (const char* e = std::getenv("OPTC_SAM_STREAK_ACC"); e && *e) {
                            c.streak_acc = std::max(1, std::atoi(e));
                        }
                        return c;
                    }();
                    auto compute_adaptive_sam_k = [](int ns, int match_len, int prev_sam_acc,
                                                     const SamAdaptiveKConfig& cfg) noexcept -> int {
                        if (!cfg.enabled) return ns;
                        if (match_len >= cfg.match_full || prev_sam_acc >= cfg.streak_acc) return ns;
                        if (match_len >= cfg.match_med) return std::min(ns, cfg.k_med);
                        return std::min(ns, cfg.k_short);
                    };

                    int32_t sam_buf[64];
                    int32_t sam_ext_q[32];
                    int32_t sam_ext_buf[32];
                    dmtp::DmtpDraftDist ext_q_dists[64];
                    std::vector<int32_t> sam_ver;
                    sam_ver.reserve(64);
                    std::vector<int32_t> verify_batch;
                    verify_batch.reserve(64);
                    std::vector<int32_t> newly_emitted;
                    newly_emitted.reserve(64);
                    int prev_sam_accepted = 0;

                    struct EagerDraftState {
                        bool launched = false;
                        int pos0 = 0;
                        int rel_pos0 = 0;
                        int cur_dmtp_B = 0;
                        int cur_dmtp_K = 0;
                        float spec_conf_tau = 0.0f;
                    };
                    EagerDraftState eager_draft{};

                    struct PrefetchedSamState {
                        bool valid = false;
                        bool hit = false;
                        int ns_use = 0;
                        int T_raw = 0;
                        int T_pad = 0;
                        int match_len = 0;
                        SpecActionKind action = SpecActionKind::SAM_BURST;
                    };
                    PrefetchedSamState prefetched_sam{};
                    const bool bayesian_on = spec_ctrl_.config().bayesian_enabled;
                    const bool sam_short_on = bayesian_on && spec_ctrl_.config().sam_short_hit_enabled;
                    PreDrawSlotFeature last_dmtp_pre_feat{};
                    PreDrawSlotFeature dmtp_slot_feats[dmtp::kDmtpMaxTotalDrafts]{};

                    auto probe_sam_fast_path = [&](int cur_eff_rem, int pos_override = -1, bool const_probe = false) -> PrefetchedSamState {
                        PrefetchedSamState res{};
                        res.valid = true;
                        if (!(dmtp_sam_active && !sam_tail_only && dmtp_sam_max_k > 0)) return res;
                        const int ask_k = std::min({dmtp_sam_max_k, cur_eff_rem, max_spec_drafts, 63});
                        if (ask_k < 2) return res;
                        const int base_min_match = (sam_short_on && !sam_min_match_explicit)
                            ? std::min(dmtp_sam_min_match, spec_ctrl_.config().sam_short_min_match_len)
                            : dmtp_sam_min_match;
                        // Prevent spurious prose echoes from wasting SAM_BURST probes before a
                        // strong exact suffix match (`>= max(dmtp_sam_min_match, 10)`) confirms a copy regime.
                        const bool burst_unconfirmed = (bayesian_on && !sam_min_match_explicit &&
                                                        spec_ctrl_.source_obs_steps(SpecSource::SAM_BURST) == 0);
                        const int query_min_match = burst_unconfirmed
                            ? std::max(base_min_match, spec_ctrl_.config().sam_strong_match_len)
                            : base_min_match;
                        auto tq0 = std::chrono::steady_clock::now();
                        SamMatchInfo sinfo;
                        const int ns = session_sam.propose_from_tail(sam_buf, ask_k, query_min_match, &sinfo);
                        auto tq1 = std::chrono::steady_clock::now();
                        ++dmtp_st.sam_queries;
                        dmtp_st.sam_query_us_total += std::chrono::duration<double, std::micro>(tq1 - tq0).count();
                        if (ns >= 2) {
                            const int eff_pos = (pos_override >= 0) ? pos_override : engine->cur_pos;
                            int ns_use = 0;
                            SpecActionKind chosen_act = SpecActionKind::SAM_BURST;
                            if (bayesian_on) {
                                SpecStepQuery sq{};
                                sq.is_sampled           = is_sampled_req;
                                sq.drafter_available    = true;
                                sq.drafter_is_tree      = tree_mode;
                                sq.sam_available        = true;
                                sq.sam_available_k      = ns;
                                sq.sam_match_len        = sinfo.match_len;
                                sq.max_tokens_remaining = ask_k;
                                sq.pre_step_feature     = last_dmtp_pre_feat;
                                const SpecDecision dec = const_probe
                                    ? spec_ctrl_.peek_action_const(sq)
                                    : spec_ctrl_.select_action(sq);
                                if (dec.action == SpecActionKind::SAM_SHORT || dec.action == SpecActionKind::SAM_BURST) {
                                    ns_use = std::min(ns, dec.width_k);
                                    chosen_act = dec.action;
                                } else if (!sam_short_on && sinfo.match_len >= dmtp_sam_min_match) {
                                    // Clean Wave Z5 compatibility when OPTC_SAM_SHORT_HIT=0 and strong match >= dmtp_sam_min_match
                                    ns_use = compute_adaptive_sam_k(ns, sinfo.match_len, prev_sam_accepted, sam_adapt_cfg);
                                    chosen_act = SpecActionKind::SAM_BURST;
                                }
                            } else {
                                ns_use = compute_adaptive_sam_k(ns, sinfo.match_len, prev_sam_accepted, sam_adapt_cfg);
                                chosen_act = (ns_use < spec_ctrl_.config().sam_burst_min_k)
                                    ? SpecActionKind::SAM_SHORT : SpecActionKind::SAM_BURST;
                            }
                            if (ns_use >= 2) {
                                const int T_raw = 1 + ns_use;
                                const int max_bucket = std::min({64, engine->spec_T_cap, engine->max_seq_cap - eff_pos});
                                const int T_pad = pick_sam_verify_bucket(T_raw, max_bucket);
                                if (T_pad >= T_raw && eff_pos + T_pad <= engine->max_seq_cap) {
                                    res.hit = true;
                                    res.ns_use = ns_use;
                                    res.T_raw = T_raw;
                                    res.T_pad = T_pad;
                                    res.match_len = sinfo.match_len;
                                    res.action = chosen_act;
                                }
                            }
                        }
                        return res;
                    };

                    auto launch_dmtp_draft_round = [&](int pos0_in, int rel_pos0_in, bool run_prefetch_ple, bool kick_wddm_now = true) -> EagerDraftState {
                        DmtpStepInPacked& sin = *dmtp_io.h_step_in;
                        sin.mtp_toks[0] = anchor;
                        sin.mtp_pos[0]  = rel_pos0_in - 1;
                        if (ingraph_mtp && pending_mtp_n > 0) {
                            sin.valid_mtp = pending_mtp_n;
                            for (int i = 0; i < pending_mtp_n; ++i) {
                                sin.mtp_toks[1 + i] = pending_mtp_toks[i];
                                sin.mtp_pos[1 + i]  = pending_mtp_pos0 + i;
                            }
                            for (int i = pending_mtp_n; i < dmtp_K; ++i) {
                                sin.mtp_toks[1 + i] = 0;
                                sin.mtp_pos[1 + i]  = 0;
                            }
                        } else {
                            sin.valid_mtp = 0;
                            for (int i = 1; i < dmtp_B; ++i) {
                                sin.mtp_toks[i] = 0;
                                sin.mtp_pos[i]  = 0;
                            }
                        }
                        const bool has_deferred_taps = overlap_commit && (pending_dmtp_taps_n > 0);
                        if (has_deferred_taps) {
                            sin.pos0       = pending_dmtp_taps_pos0;
                            sin.valid_taps = pending_dmtp_taps_n;
                        } else {
                            sin.pos0       = rel_pos0_in;
                            sin.valid_taps = 0;
                        }
                        // Wave Z8-S1: Fence any in-flight `st_ckpt_` save/restore before `draft_graph` / `draft_step`!
                        // On Round 0 (`!has_deferred_taps`), fences ONLY Phase-1 MTP (`ev_ckpt_mtp_done_`),
                        // letting Phase-2 16 MiB SWA D2H finish in parallel with Round-0 Draft + Verify!
                        drafter_dmtp->fence_ckpt_for_draft_step(engine->st_main, has_deferred_taps);

                        // Wave Y3 (Goal 1a): Ensure precomputed buffers are populated on cold/non-spec/fallback boundaries
                        // so `draft_graph` (captured with `precomputed_tail_spec=true`) NEVER reads stale scratch!
                        if (tail_overlap_active) {
                            if (has_deferred_taps && !pending_dmtp_ctx_precomp) {
                                drafter_dmtp->precompute_dmtp_ctx_n(
                                    dmtp_io.d_prev_taps, dmtp_io.d_prev_ctx_n,
                                    pending_dmtp_taps_n, dmtp_B, engine->st_main);
                                pending_dmtp_ctx_precomp = true;
                            }
                            if (!pending_mtp_h_ready) {
                                const int n_h = (ingraph_mtp && pending_mtp_n > 0) ? (1 + pending_mtp_n) : 1;
                                drafter_dmtp->precompute_mtp_fc_hidden(
                                    dmtp_io.d_pending_x_all, dmtp_io.d_prev_mtp_h, n_h, engine->st_main);
                                pending_mtp_h_ready = true;
                            }
                        }
                        sin.seq             = dmtp_rng_seq++;
                        sin.cfg.temperature = is_sampled_req ? req.temperature : 0.0f;
                        sin.cfg.seed        = req.seed;
                        // Lossless draft proposal shaping (Wave G2d: env-tunable per-slot temp/cut ramp; legacy default 0.6/0.9)
                        for (int s = 0; s < dmtp::kDmtpMaxBlock; ++s) {
                            sin.cfg.draft_temp_scale[s] = is_sampled_req ? temp_ramp[static_cast<size_t>(s)] : 1.0f;
                            sin.cfg.draft_cut[s]        = is_sampled_req ? cut_ramp[static_cast<size_t>(s)] : 1.0f;
                        }
                        const int cur_dmtp_B = adaptive_b_active ? adapt_b.cur_b : dmtp_B;
                        const int cur_dmtp_K = cur_dmtp_B - 1;
                        const float spec_conf_tau = (cur_dmtp_B == dmtp_B) ? spec_conf_tau_hi : dmtp_spec_conf_tau(cur_dmtp_B);
                        const bool use_b8_graph = (cur_dmtp_B == dmtp::kDmtpBlock && dmtp_B > dmtp::kDmtpBlock);
                        cudaGraphExec_t active_draft_graph = use_b8_graph ? dmtp_io.draft_graph_b8 : dmtp_io.draft_graph;
                        const bool graph_matches = (active_draft_graph != nullptr &&
                                                    dmtp_io.overlap_commit_captured == overlap_commit &&
                                                    dmtp_io.ingraph_mtp_captured == ingraph_mtp &&
                                                    dmtp_io.tree_extras_captured == tree_mode &&
                                                    dmtp_io.tail_overlap_captured == tail_overlap_active);
                        const bool use_mapped_graph = graph_matches && dmtp_io.mapped_io_captured;
                        if (use_mapped_graph) {
                            // Wave Q3 + S2: Zero-copy mapped h_step_in + in-graph publish (adaptive B=8/B=16 dual-graph!)
                            std::atomic_thread_fence(std::memory_order_release);
                            OPTC_CK(cudaGraphLaunch(active_draft_graph, engine->st_main));
                        } else {
                            if (dmtp_io.use_mapped_io && dmtp_io.d_step_in_mapped != nullptr) {
                                std::atomic_thread_fence(std::memory_order_release);
                                dmtp::launch_dmtp_copy_u32(
                                    reinterpret_cast<const uint32_t*>(dmtp_io.d_step_in_mapped),
                                    reinterpret_cast<uint32_t*>(dmtp_io.d_step_in),
                                    static_cast<int32_t>(sizeof(DmtpStepInPacked) >> 2),
                                    engine->st_main);
                            } else {
                                OPTC_CK(cudaMemcpyAsync(dmtp_io.d_step_in, dmtp_io.h_step_in, sizeof(DmtpStepInPacked), cudaMemcpyHostToDevice, engine->st_main));
                            }
                            if (graph_matches) {
                                OPTC_CK(cudaGraphLaunch(active_draft_graph, engine->st_main));
                            } else if (overlap_commit) {
                                drafter_dmtp->draft_step(
                                    tail_overlap_active ? dmtp_io.d_prev_mtp_h : dmtp_io.d_pending_x_4H,
                                    &dmtp_io.d_step_in->mtp_toks[0],
                                    &dmtp_io.d_step_in->mtp_pos[0],
                                    &dmtp_io.d_step_in->pos0,
                                    &dmtp_io.d_step_in->valid_taps,
                                    &dmtp_io.d_step_in->seq,
                                    &dmtp_io.d_step_in->cfg,
                                    dmtp_io.d_drafts_out,
                                    dmtp_io.d_dists_out,
                                    engine->st_main,
                                    tail_overlap_active ? dmtp_io.d_prev_ctx_n : dmtp_io.d_prev_taps,
                                    dmtp_B,
                                    &dmtp_io.d_step_in->valid_taps,
                                    ingraph_mtp ? (tail_overlap_active ? dmtp_io.d_prev_mtp_h : dmtp_io.d_pending_x_all) : nullptr,
                                    ingraph_mtp ? dmtp_io.d_step_in->mtp_toks : nullptr,
                                    ingraph_mtp ? dmtp_io.d_step_in->mtp_pos : nullptr,
                                    ingraph_mtp ? &dmtp_io.d_step_in->valid_mtp : nullptr,
                                    tree_mode ? dmtp_io.d_tree_extras : nullptr,
                                    use_b8_graph ? dmtp::kDmtpBlock : 0,
                                    /*capture_chain2_bridge=*/false,
                                    /*precomputed_tail_spec=*/tail_overlap_active);
                            } else {
                                drafter_dmtp->draft_step(
                                    dmtp_io.d_pending_x_4H,
                                    &dmtp_io.d_step_in->mtp_toks[0],
                                    &dmtp_io.d_step_in->mtp_pos[0],
                                    &dmtp_io.d_step_in->pos0,
                                    nullptr,
                                    &dmtp_io.d_step_in->seq,
                                    &dmtp_io.d_step_in->cfg,
                                    dmtp_io.d_drafts_out,
                                    dmtp_io.d_dists_out,
                                    engine->st_main,
                                    nullptr, 0, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    tree_mode ? dmtp_io.d_tree_extras : nullptr,
                                    use_b8_graph ? dmtp::kDmtpBlock : 0);
                            }
                        }
                        // draft_step wrote MTP-T1 KV through `rel_pos0_in - 1` (and materialized deferred DMTP taps if any)!
                        mtp_kv_len = rel_pos0_in;
                        pending_mtp_n = 0;
                        pending_mtp_h_ready = false;
                        if (has_deferred_taps) {
                            dmtp_kv_len = rel_pos0_in;
                            pending_dmtp_taps_n = 0;
                            pending_dmtp_ctx_precomp = false;
                        }

                        if (!use_mapped_graph) {
                            const bool need_dists_d2h = is_sampled_req ||
                                (spec_conf_tau > 0.0f && dmtp_spec_conf_greedy_active_for(cur_dmtp_K));
                            if (dmtp_io.use_mapped_io && dmtp_io.d_drafts_out_mapped != nullptr) {
                                dmtp::launch_dmtp_publish_step_out(
                                    dmtp_io.d_drafts_out, dmtp_io.d_drafts_out_mapped, cur_dmtp_K,
                                    need_dists_d2h ? dmtp_io.d_dists_out : nullptr,
                                    need_dists_d2h ? dmtp_io.d_dists_out_mapped : nullptr,
                                    cur_dmtp_K,
                                    tree_mode ? dmtp_io.d_tree_extras : nullptr,
                                    tree_mode ? dmtp_io.d_tree_extras_mapped : nullptr,
                                    engine->st_main);
                            } else {
                                OPTC_CK(cudaMemcpyAsync(
                                    dmtp_io.h_drafts_out, dmtp_io.d_drafts_out,
                                    static_cast<size_t>(cur_dmtp_K) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, engine->st_main));
                                if (need_dists_d2h) {
                                    OPTC_CK(cudaMemcpyAsync(
                                        dmtp_io.h_dists_out, dmtp_io.d_dists_out,
                                        static_cast<size_t>(cur_dmtp_K) * sizeof(dmtp::DmtpDraftDist),
                                        cudaMemcpyDeviceToHost, engine->st_main));
                                }
                                if (tree_mode) {
                                    OPTC_CK(cudaMemcpyAsync(
                                        dmtp_io.h_tree_extras, dmtp_io.d_tree_extras,
                                        sizeof(dmtp::DmtpTreeExtras),
                                        cudaMemcpyDeviceToHost, engine->st_main));
                                }
                            }
                        }
                        if (run_prefetch_ple) {
                            // Item #6A: Pre-gather t=0 anchor PLE on CPU strictly in parallel with GPU COMMIT || DRAFT!
                            engine->prefetch_anchor_ple_async(anchor);
                        } else if (kick_wddm_now) {
                            // Wave Y1a (SG-2): Kick Windows WDDM command queue immediately so GPU runs
                            // `st_commit || active_draft_graph` in parallel with CPU SSE socket flush & PLE gather!
                            const cudaError_t q_wddm = cudaStreamQuery(engine->st_main);
                            if (q_wddm != cudaSuccess && q_wddm != cudaErrorNotReady) OPTC_CK(q_wddm);
                        }
                        EagerDraftState ds{};
                        ds.launched = true;
                        ds.pos0 = pos0_in;
                        ds.rel_pos0 = rel_pos0_in;
                        ds.cur_dmtp_B = cur_dmtp_B;
                        ds.cur_dmtp_K = cur_dmtp_K;
                        ds.spec_conf_tau = spec_conf_tau;
                        return ds;
                    };

                    auto finish_round_with_eager_overlap = [&](size_t round_phase_start, bool upd_dmtp_in, bool cont_round_in,
                                                               int pos_override = -1, const std::function<void()>& deferred_commit = nullptr) {
                        push_emitted_sam_and_stats(round_phase_start);
                        const int eff_cur_pos = (pos_override >= 0) ? pos_override : engine->cur_pos;
                        bool did_eager = false;
                        if (eager_draft_launch && upd_dmtp_in && cont_round_in && client_ok &&
                            !solo_promote_requested_.load(std::memory_order_acquire)) {
                            const int next_rem     = phase_budget - static_cast<int>(phase_ids.size());
                            const int next_ctx_rem = std::max(0, engine->max_seq_cap - eff_cur_pos - 1);
                            const int next_eff_rem = std::min(next_rem, next_ctx_rem);
                            if (next_eff_rem > 0) {
                                const bool next_hit_engine_cap = (eff_cur_pos + dmtp_B > engine->max_seq_cap);
                                const bool next_hit_dmtp_cap   = !next_hit_engine_cap && ((eff_cur_pos - dmtp_pos_base) + dmtp_B > drafter_dmtp->max_ctx);
                                bool sam_will_hit = false;
                                if (dmtp_sam_active && !sam_tail_only && dmtp_sam_max_k > 0) {
                                    prefetched_sam = probe_sam_fast_path(next_eff_rem, eff_cur_pos);
                                    sam_will_hit = prefetched_sam.hit;
                                }
                                if (!sam_will_hit && !next_hit_engine_cap && !next_hit_dmtp_cap) {
                                    prev_sam_accepted = 0;
                                    const int next_pos0 = eff_cur_pos;
                                    const int next_rel_pos0 = next_pos0 - dmtp_pos_base;
                                    eager_draft = launch_dmtp_draft_round(
                                        next_pos0, next_rel_pos0, /*run_prefetch_ple=*/false,
                                        /*kick_wddm_now=*/!static_cast<bool>(deferred_commit));
                                    did_eager = true;
                                }
                            }
                        }
                        // Wave Z5 (VSM #3): Enqueue async `st_commit` BEFORE flushing WDDM so `draft_graph` + `st_commit`
                        // enter the SAME WDDM submission batch for FULL `Commit || Draft` overlap!
                        if (deferred_commit) {
                            deferred_commit();
                            if (did_eager) {
                                const cudaError_t q_wddm = cudaStreamQuery(engine->st_main);
                                if (q_wddm != cudaSuccess && q_wddm != cudaErrorNotReady) OPTC_CK(q_wddm);
                            }
                        }
                        // Wave Y1a (SG-2): Run UTF-8 decode + HTTP SSE socket flush + anchor PLE gather
                        // STRICTLY IN PARALLEL while GPU executes `draft_graph || st_commit`!
                        flush_emitted_sse(round_phase_start);
                        if (did_eager && client_ok) {
                            engine->prefetch_anchor_ple_async(anchor);
                        }
                    };

                    while (static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok) {
                        if (can_promote_now(need_wrap, client_ok)) {
                            engine->wait_pending_commit_on(engine->st_main);
                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            eager_draft.launched = false;
                            promoted_out = true;
                            promote_anchor_tok = anchor;
                            break;
                        }
                        const int rem = phase_budget - static_cast<int>(phase_ids.size());
                        const int ctx_rem = std::max(0, engine->max_seq_cap - engine->cur_pos - 1);
                        const int eff_rem = std::min(rem, ctx_rem);
                        if (eff_rem <= 0) break;

                        // 1) Hybrid SessionSam K<=63 fast path (Wave J2: adaptive K(match_len, prev_sam_accepted), padded to graphed verify bucket 4/8/16/20/32/48/64!)
                        if (!eager_draft.launched && dmtp_sam_active && !sam_tail_only && dmtp_sam_max_k > 0) {
                            PrefetchedSamState sres{};
                            if (prefetched_sam.valid) {
                                sres = prefetched_sam;
                                prefetched_sam.valid = false;
                            } else {
                                sres = probe_sam_fast_path(eff_rem);
                            }
                            if (sres.hit) {
                                const auto t_sam_r0 = std::chrono::steady_clock::now();
                                const int ns_use = sres.ns_use;
                                const int T_raw  = sres.T_raw;
                                const int T_pad  = sres.T_pad;
                                const int pos0 = engine->cur_pos;
                                const int rel_pos0 = pos0 - dmtp_pos_base;
                                sam_ver.assign(static_cast<size_t>(T_pad), anchor);
                                sam_ver[0] = anchor;
                                for (int i = 0; i < ns_use; ++i) sam_ver[static_cast<size_t>(1 + i)] = sam_buf[i];

                                ++dmtp_st.rounds;
                                ++dmtp_st.sam_hits;
                                ++dmtp_st.sam_rounds;
                                if (sres.action == SpecActionKind::SAM_SHORT) ++dmtp_st.sam_short_rounds;
                                dmtp_st.drafted     += ns_use;
                                dmtp_st.sam_drafted += ns_use;

                                int n_acc = 0;
                                int32_t bonus_tok = 0;
                                if (is_sampled_req) {
                                    const TargetTopKDist* dists = nullptr;
                                    if (single_sync_ver) {
                                        dists = engine->forward_tokens_spec_verify_sampled(sam_ver);
                                    } else {
                                        (void)engine->forward_tokens_spec_verify(sam_ver, /*need_logits=*/req.logprobs);
                                        dists = sampled_topk_buf.extract(
                                            *engine, T_raw, req.temperature, req.top_p);
                                    }
                                    auto fres = verify_flat_chain_sampled(dists, sam_buf, ns_use, spec_rng);
                                    n_acc = fres.n_accept;
                                    bonus_tok = fres.bonus_token;
                                } else {
                                    auto vp = engine->forward_tokens_spec_verify(sam_ver, /*need_logits=*/req.logprobs);
                                    while (n_acc < ns_use && vp[static_cast<size_t>(n_acc)] == sam_buf[n_acc]) ++n_acc;
                                    bonus_tok = vp[static_cast<size_t>(n_acc)];
                                }

                                if (req.logprobs) {
                                    const int max_cand = std::min(64, std::max(0, phase_budget - static_cast<int>(phase_ids.size())));
                                    int cand_n = 0;
                                    for (int i = 0; i < n_acc && cand_n < max_cand; ++i) {
                                        if (is_eos_token(sam_buf[i], V)) break;
                                        lp_cand_ids[static_cast<size_t>(cand_n++)] = sam_buf[i];
                                    }
                                    if (cand_n == n_acc && cand_n < max_cand && !is_eos_token(bonus_tok, V)) {
                                        lp_cand_ids[static_cast<size_t>(cand_n++)] = bonus_tok;
                                    }
                                    if (cand_n > 0) {
                                        engine->extract_top_logprobs(
                                            nullptr, lp_cand_ids.data(), nullptr, cand_n, req.top_logprobs, round_lp_pods.data());
                                    }
                                }

                                newly_emitted.clear();
                                const size_t sam_phase_start = phase_ids.size();
                                bool stop_round = false;
                                int round_acc = 0;
                                int round_emit = 0;
                                int sam_lp_idx = 0;
                                for (int i = 0; i < n_acc && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                    const int32_t tk = sam_buf[i];
                                    newly_emitted.push_back(tk);
                                    ++round_acc;
                                    ++round_emit;
                                    if (req.logprobs && stop_filter.active() && !is_eos_token(tk, V)) {
                                        emit_one_logprob(round_lp_pods[static_cast<size_t>(sam_lp_idx++)]);
                                    }
                                    if (accept_one_fast(tk)) { stop_round = true; break; }
                                }
                                if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                    newly_emitted.push_back(bonus_tok);
                                    ++round_emit;
                                    if (req.logprobs && stop_filter.active() && !is_eos_token(bonus_tok, V)) {
                                        emit_one_logprob(round_lp_pods[static_cast<size_t>(sam_lp_idx++)]);
                                    }
                                    if (accept_one_fast(bonus_tok)) { stop_round = true; }
                                }
                                dmtp_st.accepted     += round_acc;
                                dmtp_st.sam_accepted += round_acc;
                                dmtp_st.emitted      += round_emit;
                                prev_sam_accepted     = round_acc;
                                if (bayesian_on) {
                                    const double sam_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_sam_r0).count();
                                    SpecStepOutcome so{};
                                    so.action              = sres.action;
                                    so.width_k             = ns_use;
                                    so.n_accepted          = round_acc;
                                    so.is_sampled          = is_sampled_req;
                                    so.sam_match_len       = sres.match_len;
                                    so.observed_latency_ms = sam_ms;
                                    spec_ctrl_.observe_outcome(so);
                                }

                                const int n_commit = static_cast<int>(newly_emitted.size());
                                if (!newly_emitted.empty()) anchor = newly_emitted.back();
                                const bool cont_round = (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                                const bool upd_dmtp   = (n_commit > 0 && (cont_round || need_wrap) && rel_pos0 >= 0 && rel_pos0 + n_commit <= drafter_dmtp->max_ctx);
                                if (upd_dmtp) {
                                    // Advance drafter_dmtp BEFORE commit_spec_state_prefix compacts dTapBuf!
                                    flush_pending_dmtp_taps();
                                    flush_pending_mtp_rows();
                                    // 1) Flush pending MTP-T1 row at `rel_pos0 - 1` using `sam_ver[0]` (= prev anchor)
                                    bool flushed_prev_mtp = false;
                                    if (rel_pos0 > 0 && mtp_kv_len == rel_pos0 - 1) {
                                        dmtp_ingest_mtp_rows(
                                            pending_mtp_h_ready ? dmtp_io.d_prev_mtp_h : dmtp_io.d_pending_x_4H,
                                            &sam_ver[0], rel_pos0 - 1, 1, /*slot_off=*/0, pending_mtp_h_ready);
                                        mtp_kv_len = rel_pos0;
                                        flushed_prev_mtp = true;
                                    }
                                    // 2) Materialize DMTP 5L context KV for `n_commit` rows `[rel_pos0 .. rel_pos0 + n_commit - 1]` (tap stride = T_pad!)
                                    drafter_dmtp->ingest_prefill_chunk(
                                        engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                        n_commit, rel_pos0, engine->st_main, /*skip_swa=*/false, T_pad);
                                    dmtp_kv_len = rel_pos0 + n_commit;
                                    // 3) Append MTP-T1 KV for `n_commit - 1` intermediate rows `[rel_pos0 .. rel_pos0 + n_commit - 2]`
                                    if (n_commit > 1) {
                                        dmtp_ingest_mtp_rows(
                                            engine->last_layer_dX(),
                                            sam_ver.data() + 1,
                                            rel_pos0,
                                            n_commit - 1,
                                            flushed_prev_mtp ? 1 : 0);
                                        mtp_kv_len = rel_pos0 + n_commit - 1;
                                    }
                                    // 4) Save post-Layer-39 state of last committed token `dX[n_commit - 1]` on Compute Engine (ZERO D2D DMA!)
                                    dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                        nullptr, nullptr,
                                        engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                        n_commit, T_pad, dmtp_B, 0, H_eng, /*copy_all_x=*/false, engine->st_main);
                                    pending_mtp_h_ready = false;
                                    if (!overlap_commit) {
                                        const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                        if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                        OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                    }
                                }
                                const bool use_async_commit_sam = (n_commit > 0) && async_commit && overlap_commit && !engine->use_lsa_indexer && !engine->cold_kv_enabled && engine->st_commit != nullptr;
                                if (n_commit > 0) {
                                    engine->commit_spec_state_prefix(
                                        n_commit, T_pad, sam_ver.data(),
                                        use_async_commit_sam ? engine->st_commit : nullptr);
                                }
                                if (upd_dmtp && overlap_commit) {
                                    const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                    if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                }
                                finish_round_with_eager_overlap(sam_phase_start, upd_dmtp, cont_round);
                                if (!cont_round || !client_ok) break;
                                continue;
                            }
                        }

                        // 1b) Zero-Sync Deterministic FSM Forced-Bridge Jump (0 us DMTP draft skip, exact TVD=0!):
                        //     When structured output is active and the current FSM state exposes a deterministic
                        //     forced bridge (>= 4 tokens or reaching EOS), bypass DMTP drafting completely and
                        //     verify the bridge directly in ONE graphed target forward pass with overlapped FSM masking.
                        if (has_fsm && !eager_draft.launched &&
                            !solo_fsm->in_thinking_prefix() && !solo_fsm->is_dead() && !solo_fsm->is_finished() &&
                            eff_rem >= 2) {
                            const int max_b_bkt = std::min({32, engine->spec_T_cap, engine->max_seq_cap - engine->cur_pos});
                            const int max_bridge_k = std::min({eff_rem - 1, max_spec_drafts, max_b_bkt - 1});
                            if (max_bridge_k >= 1) {
                                GrammarSpecPlan bplan = solo_fsm->build_spec_plan(
                                    nullptr, 0, max_bridge_k, nullptr,
                                    /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/false);
                                const int nb = static_cast<int>(bplan.draft_tokens.size());
                                if (nb >= 4 || (nb >= 1 && bplan.reaches_eos)) {
                                    const int T_raw = 1 + nb;
                                    int T_pad = (T_raw == dmtp_B || T_raw == 8 || T_raw == 16)
                                        ? T_raw : pick_sam_verify_bucket(T_raw, max_b_bkt);
                                    if (T_pad < T_raw || T_pad > max_b_bkt) T_pad = T_raw;
                                    const int pos0 = engine->cur_pos;
                                    const int rel_pos0 = pos0 - dmtp_pos_base;
                                    sam_ver.assign(static_cast<size_t>(T_pad), anchor);
                                    sam_ver[0] = anchor;
                                    for (int i = 0; i < nb; ++i) sam_ver[static_cast<size_t>(1 + i)] = bplan.draft_tokens[static_cast<size_t>(i)];

                                    ++dmtp_st.rounds;
                                    dmtp_st.drafted += nb;

                                    engine->enqueue_spec_verify_logits_only(sam_ver);
                                    FsmGpuMaskBuffer::BatchUpload fsm_up{};
                                    try {
                                        fsm_up = fsm_mask_buf_.upload_spec_snapshots(
                                            *solo_fsm, bplan.row_states, V, engine->st_main, static_cast<size_t>(T_raw));
                                    } catch (...) {
                                        (void)cudaStreamSynchronize(engine->st_main);
                                        throw;
                                    }
                                    int n_acc = 0;
                                    int32_t bonus_tok = 0;
                                    if (is_sampled_req) {
                                        const TargetTopKDist* dists = engine->finish_spec_verify_masked_sampled(
                                            T_raw, fsm_up.d_masks, fsm_up.d_active, fsm_up.mask_row_stride);
                                        auto fres = verify_flat_chain_sampled(dists, bplan.draft_tokens.data(), nb, spec_rng);
                                        n_acc = fres.n_accept;
                                        bonus_tok = fres.bonus_token;
                                    } else {
                                        auto vp = engine->finish_spec_verify_masked_greedy(
                                            T_raw, fsm_up.d_masks, fsm_up.d_active, fsm_up.mask_row_stride);
                                        while (n_acc < nb && vp[static_cast<size_t>(n_acc)] == bplan.draft_tokens[static_cast<size_t>(n_acc)]) {
                                            ++n_acc;
                                            if (is_eos_token(bplan.draft_tokens[static_cast<size_t>(n_acc - 1)], V)) break;
                                        }
                                        bonus_tok = (n_acc < T_raw) ? vp[static_cast<size_t>(n_acc)] : 0;
                                    }

                                    if (req.logprobs) {
                                        const int max_cand = std::min(64, std::max(0, phase_budget - static_cast<int>(phase_ids.size())));
                                        int cand_n = 0;
                                        for (int i = 0; i < n_acc && cand_n < max_cand; ++i) {
                                            if (is_eos_token(bplan.draft_tokens[static_cast<size_t>(i)], V)) break;
                                            lp_cand_ids[static_cast<size_t>(cand_n++)] = bplan.draft_tokens[static_cast<size_t>(i)];
                                        }
                                        if (cand_n == n_acc && cand_n < max_cand && !is_eos_token(bonus_tok, V)) {
                                            lp_cand_ids[static_cast<size_t>(cand_n++)] = bonus_tok;
                                        }
                                        if (cand_n > 0) {
                                            engine->extract_top_logprobs(
                                                nullptr, lp_cand_ids.data(), nullptr, cand_n, req.top_logprobs, round_lp_pods.data());
                                        }
                                    }

                                    newly_emitted.clear();
                                    const size_t br_phase_start = phase_ids.size();
                                    bool stop_round = false;
                                    int round_acc = 0;
                                    int round_emit = 0;
                                    int br_lp_idx = 0;
                                    for (int i = 0; i < n_acc && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                        const int32_t tk = bplan.draft_tokens[static_cast<size_t>(i)];
                                        newly_emitted.push_back(tk);
                                        ++round_acc;
                                        ++round_emit;
                                        if (req.logprobs && stop_filter.active() && !is_eos_token(tk, V)) {
                                            emit_one_logprob(round_lp_pods[static_cast<size_t>(br_lp_idx++)]);
                                        }
                                        if (accept_one_fast(tk)) { stop_round = true; break; }
                                    }
                                    if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                        newly_emitted.push_back(bonus_tok);
                                        ++round_emit;
                                        if (req.logprobs && stop_filter.active() && !is_eos_token(bonus_tok, V)) {
                                            emit_one_logprob(round_lp_pods[static_cast<size_t>(br_lp_idx++)]);
                                        }
                                        if (accept_one_fast(bonus_tok)) { stop_round = true; }
                                    }
                                    dmtp_st.accepted += round_acc;
                                    dmtp_st.emitted  += round_emit;

                                    const int n_commit = static_cast<int>(newly_emitted.size());
                                    if (!newly_emitted.empty()) anchor = newly_emitted.back();
                                    const bool cont_round = (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                                    const bool upd_dmtp   = (n_commit > 0 && (cont_round || need_wrap) && rel_pos0 >= 0 && rel_pos0 + n_commit <= drafter_dmtp->max_ctx);
                                    if (upd_dmtp) {
                                        flush_pending_dmtp_taps();
                                        flush_pending_mtp_rows();
                                        bool flushed_prev_mtp = false;
                                        if (rel_pos0 > 0 && mtp_kv_len == rel_pos0 - 1) {
                                            dmtp_ingest_mtp_rows(
                                                pending_mtp_h_ready ? dmtp_io.d_prev_mtp_h : dmtp_io.d_pending_x_4H,
                                                &sam_ver[0], rel_pos0 - 1, 1, /*slot_off=*/0, pending_mtp_h_ready);
                                            mtp_kv_len = rel_pos0;
                                            flushed_prev_mtp = true;
                                        }
                                        drafter_dmtp->ingest_prefill_chunk(
                                            engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                            n_commit, rel_pos0, engine->st_main, /*skip_swa=*/false, T_pad);
                                        dmtp_kv_len = rel_pos0 + n_commit;
                                        if (n_commit > 1) {
                                            dmtp_ingest_mtp_rows(
                                                engine->last_layer_dX(),
                                                sam_ver.data() + 1,
                                                rel_pos0,
                                                n_commit - 1,
                                                flushed_prev_mtp ? 1 : 0);
                                            mtp_kv_len = rel_pos0 + n_commit - 1;
                                        }
                                        dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                            nullptr, nullptr,
                                            engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                            n_commit, T_pad, dmtp_B, 0, H_eng, /*copy_all_x=*/false, engine->st_main);
                                        pending_mtp_h_ready = false;
                                        if (!overlap_commit) {
                                            const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                            if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                            OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                        }
                                    }
                                    const bool use_async_commit_br = (n_commit > 0) && async_commit && overlap_commit && !engine->use_lsa_indexer && !engine->cold_kv_enabled && engine->st_commit != nullptr;
                                    if (n_commit > 0) {
                                        engine->commit_spec_state_prefix(
                                            n_commit, T_pad, sam_ver.data(),
                                            use_async_commit_br ? engine->st_commit : nullptr);
                                    }
                                    if (upd_dmtp && overlap_commit) {
                                        const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                        if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                    }
                                    finish_round_with_eager_overlap(br_phase_start, upd_dmtp, cont_round);
                                    if (!cont_round || !client_ok) break;
                                    continue;
                                }
                            }
                        }

                        // Any non-SAM round (T=1 tail fallback, DMTP tree, or flat DMTP) resets the SAM streak.
                        prev_sam_accepted = 0;

                        // 2) Graceful T=1 tail fallback near `max_seq_cap`, OR 1-token soft-reset of DMTP KV
                        //    when reaching `drafter_dmtp->max_ctx` mid-generation (eliminates multi-hundred-round T=1 cliffs
                        //    while preserving 100% TVD=0 lossless exact target verification!).
                        const bool hit_engine_cap = !eager_draft.launched && (engine->cur_pos + dmtp_B > engine->max_seq_cap);
                        const bool hit_dmtp_cap   = !eager_draft.launched && !hit_engine_cap && ((engine->cur_pos - dmtp_pos_base) + dmtp_B > drafter_dmtp->max_ctx);
                        if (hit_engine_cap || hit_dmtp_cap) {
                            const int pos0 = engine->cur_pos;
                            const int rel_pos0 = pos0 - dmtp_pos_base;
                            const int32_t prev_anchor = anchor;
                            int32_t t1_tok = 0;
                            if (has_fsm) {
                                engine->set_solo_token_bitmask(fsm_mask_buf_.upload_single(*solo_fsm, V, engine->st_main));
                                try {
                                    // `need_logits=true` preserves masked stochastic sampling (`sample_temperature > 0`) as well as greedy.
                                    t1_tok = engine->forward_tokens_all_argmax({anchor}, /*need_logits=*/true)[0];
                                } catch (...) {
                                    engine->set_solo_token_bitmask(nullptr);
                                    throw;
                                }
                                engine->set_solo_token_bitmask(nullptr);
                            } else {
                                t1_tok = engine->forward_tokens_all_argmax({anchor}, /*need_logits=*/req.logprobs)[0];
                            }
                            ++dmtp_st.rounds;
                            ++dmtp_st.t1_tail_rounds;
                            ++dmtp_st.emitted;
                            anchor = t1_tok;
                            const bool stopped = emit_one(t1_tok);
                            const bool cont_t1 = (!stopped && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                            if (hit_dmtp_cap && (cont_t1 || need_wrap)) {
                                const int old_base = dmtp_pos_base;
                                pending_dmtp_taps_n = 0;
                                pending_dmtp_ctx_precomp = false;
                                pending_mtp_n = 0;
                                pending_mtp_h_ready = false;
                                drafter_dmtp->reset_state(engine->st_main);
                                dmtp_pos_base = pos0;
                                drafter_dmtp->ingest_prefill_chunk(
                                    engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                    1, /*pos0_host=*/0, engine->st_main, /*skip_swa=*/false, 1);
                                dmtp_kv_len = 1;
                                mtp_kv_len  = 0;
                                dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                    nullptr, nullptr,
                                    engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                    1, 1, dmtp_B, 0, H_eng, /*copy_all_x=*/false, engine->st_main);
                                if (!phase_ids.empty()) {
                                    drafter_dmtp->observe_session_tokens(
                                        phase_ids.data(), static_cast<int>(phase_ids.size()), engine->st_main);
                                }
                                if (!safe_ids.empty()) {
                                    const size_t oov_tail = std::min<size_t>(safe_ids.size(), 16384);
                                    drafter_dmtp->observe_session_tokens(
                                        safe_ids.data() + (safe_ids.size() - oov_tail),
                                        static_cast<int>(oov_tail), engine->st_main);
                                }
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                printf("[OPTC-SERVER] DMTP KV soft-reset at cur_pos=%d (base %d -> %d, kv_cap=%d)\n",
                                       engine->cur_pos, old_base, dmtp_pos_base, drafter_dmtp->max_ctx);
                            } else if ((cont_t1 || need_wrap) && rel_pos0 >= 0 && rel_pos0 + 1 < drafter_dmtp->max_ctx) {
                                flush_pending_dmtp_taps();
                                flush_pending_mtp_rows();
                                if (rel_pos0 > 0 && mtp_kv_len == rel_pos0 - 1) {
                                    dmtp_ingest_mtp_rows(
                                        pending_mtp_h_ready ? dmtp_io.d_prev_mtp_h : dmtp_io.d_pending_x_4H,
                                        &prev_anchor, rel_pos0 - 1, 1, /*slot_off=*/0, pending_mtp_h_ready);
                                    mtp_kv_len = rel_pos0;
                                }
                                drafter_dmtp->ingest_prefill_chunk(
                                    engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                    1, rel_pos0, engine->st_main, /*skip_swa=*/false, 1);
                                dmtp_kv_len = rel_pos0 + 1;
                                dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                    nullptr, nullptr,
                                    engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                    1, 1, dmtp_B, 0, H_eng, /*copy_all_x=*/false, engine->st_main);
                                pending_mtp_h_ready = false;
                                if (!wrap_from_eos) drafter_dmtp->observe_session_tokens(&t1_tok, 1, engine->st_main);
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            }
                            if (!cont_t1) break;
                            continue;
                        }

                        // 3a) Wave Z5 (VSM #3): In-Graph `dmtp_spec_while_graph` + Full In-Graph `Commit || Draft` Fork!
                        //     Executes up to `qwen4_dmtp_spec_while_rounds()` rounds inside ONE CUDA Graph launch with
                        //     Layer-0 overlapped DF11 PLE handshake, live host SSE streaming, live SAM probe cancel,
                        //     and 100% exact Greedy (`T=0`) & Leviathan Sampled (`T>0, min_p`) parity!
                        const int spec_while_T_ovr = qwen4_dmtp_spec_while_T_override();
                        const int spec_while_T = (spec_while_T_ovr > 0)
                            ? ((spec_while_T_ovr <= dmtp_B) ? spec_while_T_ovr : dmtp::kDmtpBlock)
                            : ((adaptive_b_active && adapt_b.cur_b == dmtp::kDmtpBlock)
                               ? dmtp::kDmtpBlock
                               : ((dmtp_B == 8 || dmtp_B == 16) ? dmtp_B : 0));
                        const bool has_host_ple_while = (engine->ple.enabled && engine->ple.embed_table == nullptr &&
                                                         engine->host_ple && engine->host_ple->is_loaded());
                        const bool ple_while_ok = !has_host_ple_while ||
                            (!engine->host_ple->is_int4() && !engine->use_ple_vram_cache_for(spec_while_T) &&
                             engine->h_ple_raw_pinned != nullptr && engine->d_io_packed_mapped != nullptr);
                        const bool can_run_dmtp_spec_while =
                            !has_fsm &&
                            !req.logprobs &&
                            qwen4_dmtp_spec_while_enabled() &&
                            dmtp_spec_while.initialized &&
                            (spec_while_T == 8 || spec_while_T == 16) &&
                            !eager_draft.launched &&
                            !tree_mode &&
                            !sam_tail_ext &&
                            !tail_overlap_active &&
                            overlap_commit && ingraph_mtp &&
                            dmtp_io.use_mapped_io &&
                            !engine->cold_kv_enabled &&
                            !engine->use_lsa_indexer &&
                            !engine->fixed_origin_gdn &&
                            !engine->force_serial_gdn &&
                            !engine->has_causal_ema_router() &&
                            !engine->use_defect_kidx_z2 &&
                            ple_while_ok &&
                            (eff_rem >= 2) &&
                            (engine->cur_pos + spec_while_T <= engine->max_seq_cap) &&
                            ((engine->cur_pos - dmtp_pos_base) + spec_while_T <= drafter_dmtp->max_ctx);
                        if (can_run_dmtp_spec_while) {
                            cudaGraphExec_t while_exec = dmtp_spec_while.ensure_graph(
                                *engine, *drafter_dmtp, dmtp_io, spec_while_T, is_sampled_req);
                            if (while_exec != nullptr) {
                                drafter_dmtp->fence_ckpt_full_on(engine->st_main);
                                engine->wait_pending_commit_on(engine->st_main);
                                engine->sync_pending_prefill_ple_io();
                                const int max_rds = std::min(qwen4_dmtp_spec_while_rounds(), kDmtpSpecWhileMaxRounds);
                                const int start_pos0 = engine->cur_pos;
                                const int start_rel_pos0 = start_pos0 - dmtp_pos_base;
                                engine->note_kv_high_water(std::min(engine->max_seq_cap, start_pos0 + max_rds * spec_while_T));

                                // Populate initial DmtpStepInPacked into mapped h_step_in (copied on-device in init_kernel)
                                DmtpStepInPacked& sin = *dmtp_io.h_step_in;
                                sin.mtp_toks[0] = anchor;
                                sin.mtp_pos[0]  = start_rel_pos0 - 1;
                                if (pending_mtp_n > 0) {
                                    sin.valid_mtp = pending_mtp_n;
                                    for (int i = 0; i < pending_mtp_n; ++i) {
                                        sin.mtp_toks[1 + i] = pending_mtp_toks[i];
                                        sin.mtp_pos[1 + i]  = pending_mtp_pos0 + i;
                                    }
                                    for (int i = pending_mtp_n; i < dmtp_K; ++i) {
                                        sin.mtp_toks[1 + i] = 0;
                                        sin.mtp_pos[1 + i]  = 0;
                                    }
                                } else {
                                    sin.valid_mtp = 0;
                                    for (int i = 1; i < dmtp_B; ++i) {
                                        sin.mtp_toks[i] = 0;
                                        sin.mtp_pos[i]  = 0;
                                    }
                                }
                                if (pending_dmtp_taps_n > 0) {
                                    sin.pos0       = pending_dmtp_taps_pos0;
                                    sin.valid_taps = pending_dmtp_taps_n;
                                } else {
                                    sin.pos0       = start_rel_pos0;
                                    sin.valid_taps = 0;
                                }
                                sin.seq             = dmtp_rng_seq;
                                sin.cfg.temperature = is_sampled_req ? req.temperature : 0.0f;
                                sin.cfg.seed        = req.seed;
                                for (int s = 0; s < dmtp::kDmtpMaxBlock; ++s) {
                                    sin.cfg.draft_temp_scale[s] = is_sampled_req ? temp_ramp[static_cast<size_t>(s)] : 1.0f;
                                    sin.cfg.draft_cut[s]        = is_sampled_req ? cut_ramp[static_cast<size_t>(s)] : 1.0f;
                                }

                                DmtpSpecWhileCtrlDevice init_ctrl{};
                                init_ctrl.cur_pos            = start_pos0;
                                init_ctrl.rel_pos0           = start_rel_pos0;
                                init_ctrl.anchor             = anchor;
                                init_ctrl.rem_tokens         = eff_rem;
                                init_ctrl.max_rounds         = max_rds;
                                init_ctrl.round_idx          = 0;
                                init_ctrl.max_seq_cap        = engine->max_seq_cap;
                                init_ctrl.dmtp_max_ctx       = drafter_dmtp->max_ctx;
                                init_ctrl.eos0               = eos0_;
                                init_ctrl.eos1               = eos1_;
                                init_ctrl.V                  = V;
                                init_ctrl.ple_target_seq     = 0ULL;
                                init_ctrl.spec_rng_seed      = spec_rng.seed;
                                init_ctrl.spec_rng_stream_id = spec_rng.stream_id;
                                init_ctrl.spec_rng_counter   = spec_rng.counter;

                                kernels::SampleParamsDevice init_sp{};
                                engine->fill_sample_params_struct(init_sp, /*apply_batch_pen=*/true);

                                DmtpSpecWhileMappedIO* h_wio = dmtp_spec_while.h_io;
                                h_wio->ple_req_seq     = 0ULL;
                                h_wio->ple_ready_seq   = 0ULL;
                                h_wio->host_cancel     = 0;
                                h_wio->rounds_executed = 0u;
                                h_wio->final_cur_pos   = start_pos0;
                                h_wio->final_rel_pos0  = start_rel_pos0;
                                h_wio->final_anchor    = anchor;
                                h_wio->final_dmtp_rng_seq     = dmtp_rng_seq;
                                h_wio->final_spec_rng_counter = spec_rng.counter;
                                for (int r = 0; r < max_rds; ++r) {
                                    h_wio->rounds[r].n_commit_ready = 0;
                                }
                                std::atomic_thread_fence(std::memory_order_release);

                                q4::launch_dmtp_spec_while_init(
                                    dmtp_spec_while.d_ctrl, engine->dSampleParams, dmtp_io.d_step_in, dmtp_io.d_step_in_mapped,
                                    init_ctrl, init_sp, engine->st_main);
                                OPTC_CK(cudaGraphLaunch(while_exec, engine->st_main));
                                (void)cudaStreamQuery(engine->st_main);

                                // Live host service loop: serve DF11 PLE requests strictly in parallel with GPU Layer 0,
                                // emit committed tokens & flush SSE, and cancel early on stop string / SAM hit / disconnect!
                                int r_drained = 0;
                                uint64_t ple_served = 0ULL;
                                bool host_cancelled = false;
                                std::vector<int32_t> chunk_emitted_oov;
                                chunk_emitted_oov.reserve(static_cast<size_t>(max_rds) * static_cast<size_t>(spec_while_T));
                                auto cancel_while_now = [&]() noexcept {
                                    if (!host_cancelled) {
                                        host_cancelled = true;
                                        std::atomic_thread_fence(std::memory_order_release);
                                        *reinterpret_cast<volatile int32_t*>(&h_wio->host_cancel) = 1;
                                    }
                                };
                                auto drain_ready_rounds = [&]() {
                                    while (r_drained < max_rds) {
                                        const int32_t ready = *reinterpret_cast<const volatile int32_t*>(&h_wio->rounds[r_drained].n_commit_ready);
                                        if (ready <= 0) break;
                                        std::atomic_thread_fence(std::memory_order_acquire);
                                        const DmtpSpecWhileRoundRec& rec = h_wio->rounds[r_drained];
                                        const int nc = rec.n_commit;
                                        if (has_host_ple_while) {
                                            engine->ple_history = engine->ple_history.advanced(
                                                rec.input_toks, nc, engine->host_ple->params().eos);
                                            engine->invalidate_anchor_ple_prefetch();
                                        }
                                        const size_t r_phase_start = phase_ids.size();
                                        bool stop_hit = false;
                                        for (int i = 0; i < nc && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                            const int32_t tk = rec.committed_toks[i];
                                            chunk_emitted_oov.push_back(tk);
                                            if (accept_one_fast(tk)) { stop_hit = true; break; }
                                        }
                                        ++dmtp_st.rounds;
                                        ++dmtp_st.dmtp_rounds;
                                        dmtp_st.dmtp_verify_T_sum += spec_while_T;
                                        dmtp_st.drafted      += (spec_while_T - 1);
                                        dmtp_st.dmtp_drafted += (spec_while_T - 1);
                                        dmtp_st.accepted     += rec.n_acc;
                                        dmtp_st.dmtp_accepted += rec.n_acc;
                                        dmtp_st.emitted      += nc;
                                        if (adaptive_b_active) adapt_b.update(nc);
                                        if (bayesian_on) {
                                            SpecStepOutcome wo{};
                                            wo.action              = SpecActionKind::DRAFTER;
                                            wo.width_k             = spec_while_T - 1;
                                            wo.n_accepted          = rec.n_acc;
                                            wo.is_sampled          = is_sampled_req;
                                            wo.observed_latency_ms = 0.0;
                                            spec_ctrl_.observe_outcome(wo);
                                        }
                                        push_emitted_sam_and_stats(r_phase_start);
                                        flush_emitted_sse(r_phase_start);
                                        ++r_drained;
                                        if (stop_hit || rec.hit_eos || !client_ok || static_cast<int>(phase_ids.size()) >= phase_budget) {
                                            cancel_while_now();
                                        } else if (dmtp_sam_active && !sam_tail_only && dmtp_sam_max_k > 0) {
                                            const int next_rem = phase_budget - static_cast<int>(phase_ids.size());
                                            const int next_ctx_rem = std::max(0, engine->max_seq_cap - rec.next_pos - 1);
                                            const int next_eff = std::min(next_rem, next_ctx_rem);
                                            if (next_eff >= 2) {
                                                if (bayesian_on) {
                                                    const auto chk_sam = probe_sam_fast_path(next_eff, rec.next_pos, /*const_probe=*/true);
                                                    if (chk_sam.hit) {
                                                        cancel_while_now();
                                                    }
                                                } else {
                                                    SamMatchInfo sinfo_chk;
                                                    const int ns_chk = session_sam.propose_from_tail(
                                                        sam_buf, std::min({dmtp_sam_max_k, next_eff, max_spec_drafts, 63}),
                                                        dmtp_sam_min_match, &sinfo_chk);
                                                    if (ns_chk >= 2) {
                                                        cancel_while_now();
                                                    }
                                                }
                                            }
                                        }
                                    }
                                };

                                std::exception_ptr while_ple_ex = nullptr;
                                uint32_t spins = 0;
                                const auto t_w0 = std::chrono::steady_clock::now();
                                for (;;) {
                                    drain_ready_rounds();
                                    // Phase 3: Signal clean WHILE exit at round end on promote request (NEVER touch ple_ready_seq!)
                                    if (!host_cancelled && solo_promote_requested_.load(std::memory_order_acquire)) {
                                        host_cancelled = true;
                                        int32_t expected_c = 0;
                                        std::atomic_ref<int32_t>(h_wio->host_cancel)
                                            .compare_exchange_strong(expected_c, kCancelPromoteToBatch,
                                                                     std::memory_order_acq_rel, std::memory_order_relaxed);
                                    }
                                    if (has_host_ple_while) {
                                        const uint64_t req_seq = *reinterpret_cast<const volatile uint64_t*>(&h_wio->ple_req_seq);
                                        if (req_seq > ple_served) {
                                            std::atomic_thread_fence(std::memory_order_acquire);
                                            // Ensure prior round's ple_history update is applied before gathering next round's PLE!
                                            const int want_r = h_wio->ple_req_round_idx;
                                            while (r_drained < want_r) {
                                                drain_ready_rounds();
                                                OPTC_CPU_PAUSE();
                                            }
                                            try {
                                                engine->host_ple->gather_tokens(
                                                    h_wio->ple_req_toks, spec_while_T, engine->ple_history, engine->h_ple_raw_pinned);
                                            } catch (...) {
                                                while_ple_ex = std::current_exception();
                                                cancel_while_now();
                                                OptcEngine::store_release_u64_host(&h_wio->ple_ready_seq, 0xFFFFFFFFFFFFFFFFULL);
                                                break;
                                            }
                                            ple_served = req_seq;
                                            OptcEngine::store_release_u64_host(&h_wio->ple_ready_seq, req_seq);
                                        }
                                    }
                                    const uint32_t done_r = *reinterpret_cast<const volatile uint32_t*>(&h_wio->rounds_executed);
                                    if (done_r > 0u) {
                                        break;
                                    }
                                    OPTC_CPU_PAUSE();
                                    if ((++spins & 1023u) == 0u) {
                                        const cudaError_t qst = cudaStreamQuery(engine->st_main);
                                        if (qst == cudaSuccess) break;
                                        if (qst != cudaErrorNotReady) OPTC_CK(qst);
                                        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                            std::chrono::steady_clock::now() - t_w0).count();
                                        if (elapsed_ms >= 10000) {
                                            cancel_while_now();
                                            if (has_host_ple_while) {
                                                OptcEngine::store_release_u64_host(&h_wio->ple_ready_seq, 0xFFFFFFFFFFFFFFFFULL);
                                            }
                                            break;
                                        }
                                    }
                                }
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                if (while_ple_ex) std::rethrow_exception(while_ple_ex);
                                std::atomic_thread_fence(std::memory_order_acquire);
                                drain_ready_rounds();

                                // Reconcile exact engine & DMTP drafter state upon WHILE chunk exit!
                                const int total_r = static_cast<int>(h_wio->rounds_executed);
                                engine->cur_pos    = h_wio->final_cur_pos;
                                engine->last_tap_T = 1;
                                anchor             = h_wio->final_anchor;
                                dmtp_rng_seq       = h_wio->final_dmtp_rng_seq;
                                spec_rng.counter   = h_wio->final_spec_rng_counter;
                                if (total_r > 0) {
                                    const DmtpSpecWhileRoundRec& last_rec = h_wio->rounds[total_r - 1];
                                    const int last_nc = last_rec.n_commit;
                                    const int last_rel_p0 = h_wio->final_rel_pos0 - last_nc;
                                    dmtp_kv_len              = last_rel_p0;
                                    mtp_kv_len               = last_rel_p0;
                                    pending_dmtp_taps_pos0   = last_rel_p0;
                                    pending_dmtp_taps_n      = last_nc;
                                    pending_dmtp_ctx_precomp = false;
                                    pending_mtp_h_ready      = false;
                                    if (last_nc > 1) {
                                        pending_mtp_pos0 = last_rel_p0;
                                        pending_mtp_n    = last_nc - 1;
                                        for (int i = 0; i < pending_mtp_n; ++i) {
                                            pending_mtp_toks[i] = last_rec.committed_toks[i];
                                        }
                                    } else {
                                        pending_mtp_n = 0;
                                    }
                                }
                                if (!chunk_emitted_oov.empty()) {
                                    const int obs_n = wrap_from_eos
                                        ? std::max(0, static_cast<int>(chunk_emitted_oov.size()) - 1)
                                        : static_cast<int>(chunk_emitted_oov.size());
                                    if (obs_n > 0) {
                                        drafter_dmtp->observe_session_tokens(chunk_emitted_oov.data(), obs_n, engine->st_main);
                                    }
                                }
                                if (hit_eos || hit_user_stop || !client_ok || static_cast<int>(phase_ids.size()) >= phase_budget) {
                                    break;
                                }
                                if (can_promote_now(need_wrap, client_ok)) {
                                    promoted_out = true;
                                    promote_anchor_tok = anchor;
                                    break;
                                }
                                continue;
                            }
                        }

                        // 3) Native MTP-T1 + 5L DMTP B=8/16 Draft + Optional G2c SAM Tail Ext + Graphed Verify Round!
                        const auto t_dmtp_r0 = std::chrono::steady_clock::now();
                        EagerDraftState cur_draft{};
                        if (eager_draft.launched) {
                            cur_draft = eager_draft;
                            eager_draft.launched = false;
                            prefetched_sam.valid = false;
                        } else {
                            const int cur_pos0 = engine->cur_pos;
                            cur_draft = launch_dmtp_draft_round(cur_pos0, cur_pos0 - dmtp_pos_base, /*run_prefetch_ple=*/true);
                        }
                        const int rel_pos0 = cur_draft.rel_pos0;
                        const int cur_dmtp_B = cur_draft.cur_dmtp_B;
                        const int cur_dmtp_K = cur_draft.cur_dmtp_K;
                        const float spec_conf_tau = cur_draft.spec_conf_tau;
                        (void)cur_dmtp_B;
                        OPTC_CK(cudaStreamSynchronize(engine->st_main));
                        if (dmtp_io.use_mapped_io) std::atomic_thread_fence(std::memory_order_acquire);

                        // Lever C1 + G2d + Wave Q3 + Wave S2: Exact Causal Confidence Spec Width (TVD=0 sampled + exact greedy B=16!)
                        const int k_use = std::min(
                            choose_dmtp_spec_width_local(
                                dmtp_io.h_drafts_out, dmtp_io.h_dists_out,
                                eff_rem, is_sampled_req, spec_conf_tau, spec_conf_kmin, spec_conf_gamma, cur_dmtp_K,
                                bayesian_on ? &spec_ctrl_ : nullptr),
                            max_spec_drafts);
                        int n_dmtp_feats = 0;
                        if (bayesian_on && dmtp_io.h_dists_out != nullptr &&
                            (is_sampled_req || (spec_conf_tau > 0.0f && dmtp_spec_conf_greedy_active_for(cur_dmtp_K)))) {
                            n_dmtp_feats = extract_dmtp_pre_draw_features(
                                dmtp_io.h_dists_out, k_use, dmtp_slot_feats, dmtp::kDmtpMaxTotalDrafts);
                            if (n_dmtp_feats > 0 && dmtp_slot_feats[0].valid) {
                                last_dmtp_pre_feat = dmtp_slot_feats[0];
                            }
                        }
                        verify_batch.resize(static_cast<size_t>(1 + k_use));
                        verify_batch[0] = anchor;
                        for (int k = 0; k < k_use; ++k) {
                            int32_t dt = dmtp_io.h_drafts_out[k];
                            if (dt < 0 || dt >= V) dt = 0;
                            verify_batch[static_cast<size_t>(1 + k)] = dt;
                        }

                        // Lever G2c: Hybrid `DMTP -> SAM` Tail Extension (`TVD = 0`)
                        // If cum_prob of reaching `k_use` >= tau_sam_ext, extend with exact deterministic SAM match
                        // (`q_dists[i].n = 0`, verified in existing graphed buckets {16, 20, 32, 48}!).
                        int n_sam_ext = 0;
                        if (sam_tail_ext && k_use < eff_rem && k_use < max_spec_drafts) {
                            double cum_prob = 1.0;
                            if (is_sampled_req) {
                                for (int j = 0; j < k_use; ++j) {
                                    const auto& d = dmtp_io.h_dists_out[j];
                                    double pj = (d.n > 0) ? 0.0 : 1.0;
                                    const int lim = std::min<int>(d.n, dmtp::kDmtpSelectorTopK);
                                    for (int i = 0; i < lim; ++i) {
                                        if (d.ids[i] == verify_batch[static_cast<size_t>(1 + j)]) {
                                            pj += static_cast<double>(d.probs[i]);
                                        }
                                    }
                                    cum_prob *= pj;
                                }
                            }
                            if (cum_prob >= static_cast<double>(tau_sam_ext)) {
                                const int max_ext_avail = std::min({
                                    24,
                                    eff_rem - k_use,
                                    max_spec_drafts - k_use,
                                    47 - k_use,
                                    std::max(0, drafter_dmtp->max_ctx - rel_pos0 - 1 - k_use)
                                });
                                if (max_ext_avail >= 1) {
                                    const auto& sam_toks = session_sam.tokens();
                                    const int tail_n = std::min<int>(32 - k_use, static_cast<int>(sam_toks.size()));
                                    const size_t tail_start = sam_toks.size() - static_cast<size_t>(tail_n);
                                    for (int i = 0; i < tail_n; ++i) sam_ext_q[i] = sam_toks[tail_start + static_cast<size_t>(i)];
                                    for (int k = 0; k < k_use; ++k) sam_ext_q[tail_n + k] = verify_batch[static_cast<size_t>(1 + k)];
                                    SamMatchInfo ext_info;
                                    const int n_ext = session_sam.propose_extension_into(
                                        sam_ext_q, tail_n + k_use, sam_ext_buf, /*min_match=*/4, max_ext_avail, &ext_info);
                                    if (n_ext >= 1) {
                                        const int T_raw_ext = 1 + k_use + n_ext;
                                        const int max_bkt = std::min({48, engine->spec_T_cap, engine->max_seq_cap - engine->cur_pos});
                                        const int T_pad_ext = (T_raw_ext <= dmtp_B)
                                            ? T_raw_ext : pick_sam_verify_bucket(T_raw_ext, max_bkt);
                                        if (T_pad_ext >= T_raw_ext && T_pad_ext <= max_bkt) {
                                            n_sam_ext = n_ext;
                                            verify_batch.resize(static_cast<size_t>(T_pad_ext), anchor);
                                            for (int e = 0; e < n_ext; ++e) {
                                                verify_batch[static_cast<size_t>(1 + k_use + e)] = sam_ext_buf[e];
                                            }
                                            ++dmtp_st.sam_tail_ext_hits;
                                            dmtp_st.sam_tail_ext_drafted += n_ext;
                                        }
                                    }
                                }
                            }
                        }

                        // Wave G4: Zero-Training DMTP Multi-Branch Tree-12/16 with Exact Recursive Residual Sampling (TVD = 0!)
                        if (tree_mode && n_sam_ext == 0 && k_use >= 1) {
                            DmtpTreePlan dtree = build_dmtp_tree_plan(
                                anchor,
                                dmtp_io.h_drafts_out,
                                is_sampled_req ? dmtp_io.h_dists_out : nullptr,
                                *dmtp_io.h_tree_extras,
                                k_use,
                                tree_size,
                                tree_min_u,
                                eff_rem,
                                is_sampled_req,
                                V,
                                cur_dmtp_K);
                            if (dtree.is_tree && engine->cur_pos + dtree.plan.max_depth() + 1 <= engine->max_seq_cap) {
                                TreeVerifyResult tv;
                                if (is_sampled_req) {
                                    const TargetTopKDist* dists = nullptr;
                                    if (single_sync_ver) {
                                        dists = engine->forward_tokens_spec_verify_tree_sampled(dtree.plan);
                                    } else {
                                        (void)engine->forward_tokens_spec_verify_tree(dtree.plan, /*force_eager=*/false, /*out_logits=*/nullptr, /*need_logits=*/req.logprobs);
                                        dists = sampled_topk_buf.extract(
                                            *engine, dtree.plan.size, req.temperature, req.top_p);
                                    }
                                    tv = verify_dmtp_tree_sampled(dtree, dists, spec_rng);
                                } else {
                                    auto vp = engine->forward_tokens_spec_verify_tree(dtree.plan, /*force_eager=*/false, /*out_logits=*/nullptr, /*need_logits=*/req.logprobs);
                                    tv = dtree.plan.verify_tree_greedy(vp.data());
                                }
                                const int tap_src_T = engine->last_tap_T;

                                if (req.logprobs) {
                                    const int max_cand = std::min(64, std::max(0, phase_budget - static_cast<int>(phase_ids.size())));
                                    int cand_n = 0;
                                    for (int i = 0; i < tv.n_accept && cand_n < max_cand; ++i) {
                                        const int32_t tk = tv.emitted_tokens[static_cast<size_t>(i)];
                                        if (is_eos_token(tk, V)) break;
                                        lp_cand_rows[static_cast<size_t>(cand_n)] = tv.win_path[static_cast<size_t>(i)];
                                        lp_cand_ids[static_cast<size_t>(cand_n)]  = tk;
                                        ++cand_n;
                                    }
                                    if (cand_n == tv.n_accept && cand_n < max_cand && !is_eos_token(tv.bonus_token, V)) {
                                        lp_cand_rows[static_cast<size_t>(cand_n)] = tv.win_path[static_cast<size_t>(tv.n_accept)];
                                        lp_cand_ids[static_cast<size_t>(cand_n)]  = tv.bonus_token;
                                        ++cand_n;
                                    }
                                    if (cand_n > 0) {
                                        engine->extract_top_logprobs(
                                            lp_cand_rows.data(), lp_cand_ids.data(), nullptr, cand_n, req.top_logprobs, round_lp_pods.data());
                                    }
                                }

                                newly_emitted.clear();
                                const size_t tree_phase_start = phase_ids.size();
                                bool stop_round = false;
                                int round_acc = 0;
                                int round_emit = 0;
                                int tree_lp_idx = 0;
                                for (int i = 0; i < tv.n_accept && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                                    const int32_t tk = tv.emitted_tokens[static_cast<size_t>(i)];
                                    newly_emitted.push_back(tk);
                                    ++round_acc;
                                    ++round_emit;
                                    if (req.logprobs && stop_filter.active() && !is_eos_token(tk, V)) {
                                        emit_one_logprob(round_lp_pods[static_cast<size_t>(tree_lp_idx++)]);
                                    }
                                    if (accept_one_fast(tk)) { stop_round = true; break; }
                                }
                                if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                                    newly_emitted.push_back(tv.bonus_token);
                                    ++round_emit;
                                    if (req.logprobs && stop_filter.active() && !is_eos_token(tv.bonus_token, V)) {
                                        emit_one_logprob(round_lp_pods[static_cast<size_t>(tree_lp_idx++)]);
                                    }
                                    if (accept_one_fast(tv.bonus_token)) { stop_round = true; }
                                }

                                const int n_commit = static_cast<int>(newly_emitted.size());
                                std::vector<int32_t> win_nodes(static_cast<size_t>(n_commit));
                                bool branch_won = false;
                                for (int i = 0; i < n_commit; ++i) {
                                    win_nodes[static_cast<size_t>(i)] = tv.win_path[static_cast<size_t>(i)];
                                    if (i > 0 && win_nodes[static_cast<size_t>(i)] > dtree.k_spine) branch_won = true;
                                }

                                ++dmtp_st.rounds;
                                ++dmtp_st.dmtp_rounds;
                                ++dmtp_st.dmtp_tree_rounds;
                                dmtp_st.dmtp_tree_nodes_sum += dtree.plan.size;
                                if (branch_won) ++dmtp_st.dmtp_tree_branch_wins;
                                dmtp_st.dmtp_verify_T_sum += tap_src_T;
                                dmtp_st.drafted      += (dtree.plan.size - 1);
                                dmtp_st.dmtp_drafted += (dtree.plan.size - 1);
                                dmtp_st.accepted      += round_acc;
                                dmtp_st.dmtp_accepted += round_acc;
                                dmtp_st.emitted       += round_emit;
                                if (adaptive_b_active) adapt_b.update(round_emit);
                                if (bayesian_on) {
                                    const double dmtp_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_dmtp_r0).count();
                                    SpecStepOutcome bo{};
                                    bo.action              = SpecActionKind::DRAFTER;
                                    bo.width_k             = k_use;
                                    bo.n_accepted          = std::min(round_acc, k_use);
                                    bo.is_sampled          = is_sampled_req;
                                    bo.observed_latency_ms = dmtp_ms;
                                    bo.slot_features       = (n_dmtp_feats > 0) ? dmtp_slot_feats : nullptr;
                                    bo.num_slot_features   = n_dmtp_feats;
                                    spec_ctrl_.observe_outcome(bo);
                                }

                                if (!newly_emitted.empty()) anchor = newly_emitted.back();
                                const bool cont_round = (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                                const bool upd_dmtp   = (n_commit > 0 && (cont_round || need_wrap) && rel_pos0 >= 0 && rel_pos0 + n_commit <= drafter_dmtp->max_ctx);
                                if (upd_dmtp) {
                                    // Gather non-contiguous winning-path taps & dX in exact path order BEFORE commit_spec_state_tree compacts dTapBuf!
                                    dmtp::DmtpWinNodes16 win_n{};
                                    for (int i = 0; i < n_commit && i < dmtp::kDmtpMaxBlock; ++i) {
                                        win_n.nodes[i] = win_nodes[static_cast<size_t>(i)];
                                    }
                                    const bool can_defer = overlap_commit && (n_commit <= dmtp_B);
                                    const bool use_tail_spec = tail_overlap_active && can_defer &&
                                                               (tap_src_T > 0) && (tap_src_T <= dmtp_tail_hook_max_T) &&
                                                               (drafter_dmtp->spec_dmtp_ctx_n_device() != nullptr) &&
                                                               (drafter_dmtp->spec_mtp_fc_hid_device() != nullptr);
                                    if (use_tail_spec) {
                                        // Wave Y3 (Goal 1a): ONE fused 5-plane gather copies precomputed `ctx_n[win]` + `fc_hid[win]`!
                                        dmtp::launch_dmtp_gather_tree_spec_ctx_and_h(
                                            drafter_dmtp->spec_dmtp_ctx_n_device(), dmtp_io.d_prev_ctx_n,
                                            drafter_dmtp->spec_mtp_fc_hid_device(), dmtp_io.d_prev_mtp_h,
                                            win_n, n_commit, H_eng, /*copy_all_h=*/(n_commit > 1), engine->st_main);
                                        pending_dmtp_taps_pos0   = rel_pos0;
                                        pending_dmtp_taps_n      = n_commit;
                                        pending_dmtp_ctx_precomp = true;
                                        pending_mtp_h_ready      = true;
                                        if (ingraph_mtp) {
                                            if (n_commit > 1) {
                                                pending_mtp_pos0 = rel_pos0;
                                                pending_mtp_n    = n_commit - 1;
                                                for (int i = 0; i < pending_mtp_n; ++i) {
                                                    pending_mtp_toks[i] = newly_emitted[static_cast<size_t>(i)];
                                                }
                                            } else {
                                                pending_mtp_n = 0;
                                            }
                                        } else {
                                            if (n_commit > 1) {
                                                dmtp_ingest_mtp_rows(
                                                    dmtp_io.d_prev_mtp_h + static_cast<size_t>(4 * H_eng),
                                                    newly_emitted.data(),
                                                    rel_pos0,
                                                    n_commit - 1,
                                                    /*slot_off=*/0,
                                                    /*precomputed_fc_hid=*/true);
                                                mtp_kv_len = rel_pos0 + n_commit - 1;
                                            }
                                            pending_mtp_n = 0;
                                        }
                                    } else {
                                        dmtp::launch_dmtp_gather_tree_taps(
                                            engine->tap_buffer_device(), dmtp_io.d_prev_taps,
                                            win_n, n_commit, tap_src_T, dmtp_B,
                                            drafter_dmtp->dmtp_n_taps, H_eng, engine->st_main);
                                        pending_dmtp_ctx_precomp = false;
                                        pending_mtp_h_ready      = false;
                                        if (can_defer) {
                                            pending_dmtp_taps_pos0 = rel_pos0;
                                            pending_dmtp_taps_n    = n_commit;
                                        } else {
                                            drafter_dmtp->ingest_prefill_chunk(
                                                dmtp_io.d_prev_taps, nullptr, nullptr, nullptr,
                                                n_commit, rel_pos0, engine->st_main, /*skip_swa=*/false, dmtp_B);
                                            dmtp_kv_len = rel_pos0 + n_commit;
                                            pending_dmtp_taps_n = 0;
                                        }

                                        // Gather winning-path dX: slot 0 = dX[win[n_commit-1]], slots 1..n_commit-1 = dX[win[0..n_commit-2]]
                                        dmtp::launch_dmtp_gather_tree_x_for_mtp(
                                            engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                            win_n, n_commit, 4 * H_eng, engine->st_main);
                                        if (can_defer && ingraph_mtp) {
                                            if (n_commit > 1) {
                                                pending_mtp_pos0 = rel_pos0;
                                                pending_mtp_n    = n_commit - 1;
                                                for (int i = 0; i < pending_mtp_n; ++i) {
                                                    pending_mtp_toks[i] = newly_emitted[static_cast<size_t>(i)];
                                                }
                                            } else {
                                                pending_mtp_n = 0;
                                            }
                                        } else {
                                            if (n_commit > 1) {
                                                dmtp_ingest_mtp_rows(
                                                    dmtp_io.d_pending_x_all + static_cast<size_t>(4 * H_eng),
                                                    newly_emitted.data(),
                                                    rel_pos0,
                                                    n_commit - 1);
                                                mtp_kv_len = rel_pos0 + n_commit - 1;
                                            }
                                            pending_mtp_n = 0;
                                        }
                                    }
                                    if (!overlap_commit) {
                                        const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                        if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                        OPTC_CK(cudaStreamSynchronize(engine->st_main));
                                    }
                                }
                                const bool use_async_commit_tree = (n_commit > 0) && async_commit && overlap_commit && !engine->use_lsa_indexer && !engine->cold_kv_enabled && engine->st_commit != nullptr;
                                const bool draft_first_tree = engine->should_draft_first(n_commit) && use_async_commit_tree && eager_draft_launch && upd_dmtp && cont_round && client_ok;
                                if (draft_first_tree) {
                                    engine->record_commit_fork_on(engine->st_main);
                                    const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                    if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                    finish_round_with_eager_overlap(
                                        tree_phase_start, upd_dmtp, cont_round,
                                        /*pos_override=*/engine->cur_pos + n_commit,
                                        [&]() {
                                            engine->commit_spec_state_tree(dtree.plan, win_nodes, engine->st_commit, /*fork_already_recorded=*/true);
                                        });
                                } else {
                                    if (n_commit > 0) {
                                        engine->commit_spec_state_tree(
                                            dtree.plan, win_nodes,
                                            use_async_commit_tree ? engine->st_commit : nullptr);
                                    }
                                    if (upd_dmtp && overlap_commit) {
                                        const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                        if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                    }
                                    finish_round_with_eager_overlap(tree_phase_start, upd_dmtp, cont_round);
                                }
                                if (!cont_round || !client_ok) break;
                                continue;
                            }
                        }

                        GrammarSpecPlan fsm_dmtp_plan;
                        int k_total = k_use + n_sam_ext;
                        if (has_fsm) {
                            const int max_fsm_bkt = std::min({std::max(dmtp_B, 32), engine->spec_T_cap, engine->max_seq_cap - engine->cur_pos});
                            const int max_fsm_k = std::min({eff_rem - 1, max_spec_drafts, max_fsm_bkt - 1});
                            std::array<GrammarSpecCandidateList, dmtp::kDmtpMaxTotalDrafts> dmtp_cands{};
                            const GrammarSpecCandidateList* cand_ptr = nullptr;
                            if (dmtp_io.h_dists_out != nullptr && k_use > 0) {
                                for (int k = 0; k < k_use && k < dmtp::kDmtpMaxTotalDrafts; ++k) {
                                    dmtp_cands[static_cast<size_t>(k)] = GrammarSpecCandidateList{
                                        dmtp_io.h_dists_out[k].ids,
                                        dmtp_io.h_dists_out[k].probs,
                                        std::min<int>(dmtp_io.h_dists_out[k].n, dmtp::kDmtpSelectorTopK)
                                    };
                                }
                                cand_ptr = dmtp_cands.data();
                            }
                            fsm_dmtp_plan = solo_fsm->build_spec_plan(
                                verify_batch.data() + 1, k_use, max_fsm_k, cand_ptr,
                                /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
                            k_total = static_cast<int>(fsm_dmtp_plan.draft_tokens.size());
                            const int T_raw_fsm = 1 + k_total;
                            int T_pad_fsm = (T_raw_fsm == dmtp_B || T_raw_fsm == 8 || T_raw_fsm == 16)
                                ? T_raw_fsm : pick_sam_verify_bucket(T_raw_fsm, max_fsm_bkt);
                            if (T_pad_fsm < T_raw_fsm || T_pad_fsm > max_fsm_bkt) T_pad_fsm = T_raw_fsm;
                            verify_batch.assign(static_cast<size_t>(T_pad_fsm), anchor);
                            verify_batch[0] = anchor;
                            for (int k = 0; k < k_total; ++k) {
                                verify_batch[static_cast<size_t>(1 + k)] = fsm_dmtp_plan.draft_tokens[static_cast<size_t>(k)];
                            }
                        }
                        const int T_verify = static_cast<int>(verify_batch.size());

                        ++dmtp_st.rounds;
                        ++dmtp_st.dmtp_rounds;
                        dmtp_st.dmtp_verify_T_sum += T_verify;
                        dmtp_st.drafted      += k_total;
                        dmtp_st.dmtp_drafted += k_use;

                        int n_acc = 0;
                        int32_t bonus_tok = 0;
                        if (engine->loop_gate_enabled() && dmtp_io.d_dists_out != nullptr) {
                            engine->set_loop_gate_draft_p1_from_dists(
                                &dmtp_io.d_dists_out[0].probs[0],
                                static_cast<int>(sizeof(dmtp::DmtpDraftDist) / sizeof(float)),
                                dmtp::kDmtpSelectorTopK, k_use, T_verify);
                        }
                        if (has_fsm) {
                            const int T_active = 1 + k_total;
                            engine->enqueue_spec_verify_logits_only(verify_batch);
                            FsmGpuMaskBuffer::BatchUpload fsm_up{};
                            try {
                                fsm_up = fsm_mask_buf_.upload_spec_snapshots(
                                    *solo_fsm, fsm_dmtp_plan.row_states, V, engine->st_main, static_cast<size_t>(T_active));
                            } catch (...) {
                                (void)cudaStreamSynchronize(engine->st_main);
                                throw;
                            }
                            if (is_sampled_req) {
                                // Unconditionally exact TVD=0: set deterministic point-mass proposal (`q.n = 0`)
                                // on every slot so unmasked drafter mass on grammar-illegal tokens can never skew
                                // Leviathan's residual distribution `max(0, P_masked - Q)`.
                                for (int k = 0; k < k_total; ++k) {
                                    ext_q_dists[k].n = 0;
                                }
                                const TargetTopKDist* dists = engine->finish_spec_verify_masked_sampled(
                                    T_active, fsm_up.d_masks, fsm_up.d_active, fsm_up.mask_row_stride);
                                auto fres = verify_dmtp_chain_sampled(
                                    dists, verify_batch.data() + 1, ext_q_dists, k_total, spec_rng);
                                n_acc = fres.n_accept;
                                bonus_tok = fres.bonus_token;
                            } else {
                                auto vp = engine->finish_spec_verify_masked_greedy(
                                    T_active, fsm_up.d_masks, fsm_up.d_active, fsm_up.mask_row_stride);
                                while (n_acc < k_total && vp[static_cast<size_t>(n_acc)] == verify_batch[static_cast<size_t>(1 + n_acc)]) {
                                    ++n_acc;
                                    if (is_eos_token(verify_batch[static_cast<size_t>(n_acc)], V)) break;
                                }
                                bonus_tok = (n_acc < T_active) ? vp[static_cast<size_t>(n_acc)] : 0;
                            }
                        } else if (is_sampled_req) {
                            const dmtp::DmtpDraftDist* q_ptr = dmtp_io.h_dists_out;
                            if (n_sam_ext > 0) {
                                for (int k = 0; k < k_use; ++k) ext_q_dists[k] = dmtp_io.h_dists_out[k];
                                for (int k = k_use; k < k_total; ++k) ext_q_dists[k].n = 0;
                                q_ptr = ext_q_dists;
                            }
                            const TargetTopKDist* dists = nullptr;
                            if (single_sync_ver) {
                                dists = engine->forward_tokens_spec_verify_sampled(verify_batch);
                            } else {
                                (void)engine->forward_tokens_spec_verify(verify_batch, /*need_logits=*/req.logprobs);
                                dists = sampled_topk_buf.extract(
                                    *engine, 1 + k_total, req.temperature, req.top_p);
                            }
                            auto fres = verify_dmtp_chain_sampled(
                                dists, verify_batch.data() + 1, q_ptr, k_total, spec_rng);
                            n_acc = fres.n_accept;
                            bonus_tok = fres.bonus_token;
                        } else {
                            auto vp = engine->forward_tokens_spec_verify(verify_batch, /*need_logits=*/req.logprobs);
                            while (n_acc < k_total && vp[static_cast<size_t>(n_acc)] == verify_batch[static_cast<size_t>(1 + n_acc)]) ++n_acc;
                            bonus_tok = vp[static_cast<size_t>(n_acc)];
                        }

                        if (req.logprobs) {
                            const int max_cand = std::min(64, std::max(0, phase_budget - static_cast<int>(phase_ids.size())));
                            int cand_n = 0;
                            for (int i = 0; i < n_acc && cand_n < max_cand; ++i) {
                                const int32_t tk = verify_batch[static_cast<size_t>(1 + i)];
                                if (is_eos_token(tk, V)) break;
                                lp_cand_ids[static_cast<size_t>(cand_n++)] = tk;
                            }
                            if (cand_n == n_acc && cand_n < max_cand && !is_eos_token(bonus_tok, V)) {
                                lp_cand_ids[static_cast<size_t>(cand_n++)] = bonus_tok;
                            }
                            if (cand_n > 0) {
                                engine->extract_top_logprobs(
                                    nullptr, lp_cand_ids.data(), nullptr, cand_n, req.top_logprobs, round_lp_pods.data());
                            }
                        }

                        newly_emitted.clear();
                        const size_t flat_phase_start = phase_ids.size();
                        bool stop_round = false;
                        int round_acc = 0;
                        int round_emit = 0;
                        int flat_lp_idx = 0;
                        for (int i = 0; i < n_acc && static_cast<int>(phase_ids.size()) < phase_budget; ++i) {
                            const int32_t tk = verify_batch[static_cast<size_t>(1 + i)];
                            newly_emitted.push_back(tk);
                            ++round_acc;
                            ++round_emit;
                            if (req.logprobs && stop_filter.active() && !is_eos_token(tk, V)) {
                                emit_one_logprob(round_lp_pods[static_cast<size_t>(flat_lp_idx++)]);
                            }
                            if (accept_one_fast(tk)) { stop_round = true; break; }
                        }
                        if (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget) {
                            newly_emitted.push_back(bonus_tok);
                            ++round_emit;
                            if (req.logprobs && stop_filter.active() && !is_eos_token(bonus_tok, V)) {
                                emit_one_logprob(round_lp_pods[static_cast<size_t>(flat_lp_idx++)]);
                            }
                            if (accept_one_fast(bonus_tok)) { stop_round = true; }
                        }
                        int round_dmtp_acc = std::min(round_acc, k_use);
                        int round_ext_acc  = std::max(0, round_acc - k_use);
                        if (has_fsm) {
                            round_dmtp_acc = 0;
                            for (int i = 0; i < round_acc && i < static_cast<int>(fsm_dmtp_plan.from_forced_bridge.size()); ++i) {
                                if (fsm_dmtp_plan.from_forced_bridge[static_cast<size_t>(i)] == 0u) {
                                    ++round_dmtp_acc;
                                }
                            }
                            round_ext_acc = std::max(0, round_acc - round_dmtp_acc);
                        }
                        dmtp_st.accepted              += round_acc;
                        dmtp_st.dmtp_accepted         += round_dmtp_acc;
                        dmtp_st.sam_tail_ext_accepted += round_ext_acc;
                        dmtp_st.emitted               += round_emit;
                        if (adaptive_b_active) adapt_b.update(round_emit);
                        if (bayesian_on) {
                            const double dmtp_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_dmtp_r0).count();
                            SpecStepOutcome bo{};
                            bo.action              = SpecActionKind::DRAFTER;
                            bo.width_k             = k_use;
                            bo.n_accepted          = round_dmtp_acc;
                            bo.is_sampled          = is_sampled_req;
                            bo.observed_latency_ms = dmtp_ms;
                            bo.slot_features       = (n_dmtp_feats > 0) ? dmtp_slot_feats : nullptr;
                            bo.num_slot_features   = n_dmtp_feats;
                            spec_ctrl_.observe_outcome(bo);
                        }

                        const int n_commit = static_cast<int>(newly_emitted.size());
                        if (!newly_emitted.empty()) anchor = newly_emitted.back();
                        const bool cont_round = (!stop_round && static_cast<int>(phase_ids.size()) < phase_budget && !hit_eos && !hit_user_stop && client_ok);
                        const bool upd_dmtp   = (n_commit > 0 && (cont_round || need_wrap) && rel_pos0 >= 0 && rel_pos0 + n_commit <= drafter_dmtp->max_ctx);
                        if (upd_dmtp) {
                            // Advance drafter_dmtp BEFORE commit_spec_state_prefix compacts dTapBuf!
                            const bool can_defer = overlap_commit && (n_commit <= dmtp_B);
                            const bool use_tail_spec = tail_overlap_active && can_defer &&
                                                       (T_verify > 0) && (T_verify <= dmtp_tail_hook_max_T) &&
                                                       (drafter_dmtp->spec_dmtp_ctx_n_device() != nullptr) &&
                                                       (drafter_dmtp->spec_mtp_fc_hid_device() != nullptr);
                            if (use_tail_spec && ingraph_mtp) {
                                // Wave Y3 (Goal 1a): Single 5-plane Compute-Engine launch copies precomputed
                                // `d_dmtp_ctx_n_spec_[0..n_commit-1]` + `d_mtp_fc_hid_spec_` -> skips `dmtp_fc` + `mtp.fc_hidden` in `draft_step`!
                                dmtp::launch_dmtp_copy_spec_ctx_and_h(
                                    drafter_dmtp->spec_dmtp_ctx_n_device(), dmtp_io.d_prev_ctx_n,
                                    drafter_dmtp->spec_mtp_fc_hid_device(), dmtp_io.d_prev_mtp_h,
                                    n_commit, H_eng, /*copy_all_h=*/(n_commit > 1), engine->st_main);
                                pending_dmtp_taps_pos0   = rel_pos0;
                                pending_dmtp_taps_n      = n_commit;
                                pending_dmtp_ctx_precomp = true;
                                pending_mtp_h_ready      = true;
                                if (n_commit > 1) {
                                    pending_mtp_pos0 = rel_pos0;
                                    pending_mtp_n    = n_commit - 1;
                                    for (int i = 0; i < pending_mtp_n; ++i) {
                                        pending_mtp_toks[i] = verify_batch[static_cast<size_t>(1 + i)];
                                    }
                                } else {
                                    pending_mtp_n = 0;
                                }
                            } else if (use_tail_spec) {
                                dmtp::launch_dmtp_copy_spec_ctx_and_h(
                                    drafter_dmtp->spec_dmtp_ctx_n_device(), dmtp_io.d_prev_ctx_n,
                                    drafter_dmtp->spec_mtp_fc_hid_device(), dmtp_io.d_prev_mtp_h,
                                    n_commit, H_eng, /*copy_all_h=*/false, engine->st_main);
                                pending_dmtp_taps_pos0   = rel_pos0;
                                pending_dmtp_taps_n      = n_commit;
                                pending_dmtp_ctx_precomp = true;
                                pending_mtp_h_ready      = true;
                                if (n_commit > 1) {
                                    dmtp_ingest_mtp_rows(
                                        drafter_dmtp->spec_mtp_fc_hid_device(),
                                        verify_batch.data() + 1,
                                        rel_pos0,
                                        n_commit - 1,
                                        /*slot_off=*/0,
                                        /*precomputed_fc_hid=*/true);
                                    mtp_kv_len = rel_pos0 + n_commit - 1;
                                }
                                pending_mtp_n = 0;
                            } else if (can_defer && ingraph_mtp) {
                                // Wave Q3: Single fused Compute-Engine launch copies BOTH `n_commit` accepted taps AND
                                // `d_pending_x_all[0..n_commit-1]` (eliminates BOTH 49KB + 16KB D2D cudaMemcpyAsync calls
                                // and the 41.5 us/r WDDM Compute -> DMA -> Compute handoff before `gdn_commit`!).
                                dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                    engine->tap_buffer_device(), dmtp_io.d_prev_taps,
                                    engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                    n_commit, T_verify, dmtp_B, drafter_dmtp->dmtp_n_taps, H_eng,
                                    /*copy_all_x=*/(n_commit > 1), engine->st_main);
                                pending_dmtp_taps_pos0   = rel_pos0;
                                pending_dmtp_taps_n      = n_commit;
                                pending_dmtp_ctx_precomp = false;
                                pending_mtp_h_ready      = false;
                                if (n_commit > 1) {
                                    pending_mtp_pos0 = rel_pos0;
                                    pending_mtp_n    = n_commit - 1;
                                    for (int i = 0; i < pending_mtp_n; ++i) {
                                        pending_mtp_toks[i] = verify_batch[static_cast<size_t>(1 + i)];
                                    }
                                } else {
                                    pending_mtp_n = 0;
                                }
                            } else if (can_defer) {
                                // Copy accepted taps + anchor dX[n_commit-1] fused on Compute Engine, then eagerly ingest intermediate MTP rows
                                dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                    engine->tap_buffer_device(), dmtp_io.d_prev_taps,
                                    engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                    n_commit, T_verify, dmtp_B, drafter_dmtp->dmtp_n_taps, H_eng,
                                    /*copy_all_x=*/false, engine->st_main);
                                pending_dmtp_taps_pos0   = rel_pos0;
                                pending_dmtp_taps_n      = n_commit;
                                pending_dmtp_ctx_precomp = false;
                                pending_mtp_h_ready      = false;
                                if (n_commit > 1) {
                                    dmtp_ingest_mtp_rows(
                                        engine->last_layer_dX(),
                                        verify_batch.data() + 1,
                                        rel_pos0,
                                        n_commit - 1);
                                    mtp_kv_len = rel_pos0 + n_commit - 1;
                                }
                                pending_mtp_n = 0;
                            } else {
                                // 1) Materialize DMTP 5L context KV for `n_commit` accepted rows `[rel_pos0 .. rel_pos0 + n_commit - 1]` (tap stride = T_verify!)
                                drafter_dmtp->ingest_prefill_chunk(
                                    engine->tap_buffer_device(), nullptr, nullptr, nullptr,
                                    n_commit, rel_pos0, engine->st_main, /*skip_swa=*/false, T_verify);
                                dmtp_kv_len = rel_pos0 + n_commit;
                                pending_dmtp_taps_n = 0;
                                pending_dmtp_ctx_precomp = false;
                                // 2) Eagerly append MTP-T1 KV for `n_commit - 1` intermediate rows `[rel_pos0 .. rel_pos0 + n_commit - 2]`
                                if (n_commit > 1) {
                                    dmtp_ingest_mtp_rows(
                                        engine->last_layer_dX(),
                                        verify_batch.data() + 1,
                                        rel_pos0,
                                        n_commit - 1);
                                    mtp_kv_len = rel_pos0 + n_commit - 1;
                                }
                                pending_mtp_n = 0;
                                // 3) Save post-Layer-39 state of last committed token `dX[n_commit - 1]` on Compute Engine (ZERO D2D DMA!)
                                dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                                    nullptr, nullptr,
                                    engine->last_layer_dX(), dmtp_io.d_pending_x_all,
                                    n_commit, T_verify, dmtp_B, 0, H_eng, /*copy_all_x=*/false, engine->st_main);
                                pending_mtp_h_ready = false;
                            }
                            if (!overlap_commit) {
                                const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                            }
                        }
                        const bool use_async_commit_flat = (n_commit > 0) && async_commit && overlap_commit && !engine->use_lsa_indexer && engine->st_commit != nullptr;
                        const bool draft_first_flat = engine->should_draft_first(n_commit) && use_async_commit_flat && eager_draft_launch && upd_dmtp && cont_round && client_ok;
                        if (draft_first_flat) {
                            // Wave Z3a: Record fork right after copy_taps_and_x, launch critical-path `draft_graph` FIRST,
                            // then enqueue `st_commit` concurrently underneath the running 650us `draft_graph`!
                            engine->record_commit_fork_on(engine->st_main);
                            const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                            if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                            finish_round_with_eager_overlap(
                                flat_phase_start, upd_dmtp, cont_round,
                                /*pos_override=*/engine->cur_pos + n_commit,
                                [&]() {
                                    engine->commit_spec_state_prefix(n_commit, T_verify, verify_batch.data(), engine->st_commit, /*fork_already_recorded=*/true);
                                });
                        } else {
                            if (n_commit > 0) {
                                engine->commit_spec_state_prefix(
                                    n_commit, T_verify, verify_batch.data(),
                                    use_async_commit_flat ? engine->st_commit : nullptr);
                            }
                            // Wave Q3: Run OOV observe (50 ns bitset + pass-by-value kernel), SAM push, and SSE streaming
                            // STRICTLY IN PARALLEL while GPU executes `copy_taps_and_x` + `commit_spec_state_prefix`!
                            if (upd_dmtp && overlap_commit) {
                                const int obs_n = wrap_from_eos ? std::max(0, n_commit - 1) : n_commit;
                                if (obs_n > 0) drafter_dmtp->observe_session_tokens(newly_emitted.data(), obs_n, engine->st_main);
                            }
                            finish_round_with_eager_overlap(flat_phase_start, upd_dmtp, cont_round);
                        }
                        if (!cont_round || !client_ok) break;
                    }

                    engine->wait_pending_commit_on(engine->st_main);
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                    return phase_ids;
                };

                std::vector<int32_t> out_ids;
                out_ids.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
                std::string out_text;
                bool client_ok = true;

                auto phase1_ids = run_dmtp_phase(next_tok, max_gen, think_stop, out_ids, out_text, client_ok);

                if (promoted_out) {
                    flush_non_stream_for_promote("", out_text, out_ids);
                } else if (!hit_eos && !hit_user_stop && client_ok && need_wrap && (!phase1_ids.empty() || wrap_from_eos) &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                    engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    std::string pre_wrap_text;
                    if (!req.stream) {
                        pre_wrap_text = stop_filter.active() ? out_text : tok.decode(out_ids, false);
                        out_ids.clear();
                        out_text.clear();
                    }
                    std::vector<int32_t> wrap_dummy;
                    const int32_t wrap_anchor = wrap_from_eos ? -1 : phase1_ids.back();
                    int32_t post_tok = inject_think_wrap(wrap_anchor, wrap_dummy, client_ok);
                    int rem_gen = std::min(max_gen - st.completion_tokens, std::max(0, engine->max_seq_cap - engine->cur_pos - 2));
                    if (client_ok && rem_gen > 0) {
                        std::vector<int32_t> post_ids;
                        post_ids.reserve(static_cast<size_t>(std::min(rem_gen, 8192)));
                        std::string post_text;
                        (void)run_dmtp_phase(post_tok, rem_gen, nullptr, post_ids, post_text, client_ok);
                        if (promoted_out) {
                            flush_non_stream_for_promote(pre_wrap_text + think_wrap_str, post_text, post_ids);
                        } else {
                            flush_utf8_on_finish(post_text, client_ok);
                            stop_filter.flush(cb, req.stream, post_text, client_ok);
                            if (!req.stream) {
                                cb(pre_wrap_text + think_wrap_str + (stop_filter.active() ? post_text : tok.decode(post_ids, false)));
                            }
                        }
                    } else if (!req.stream) {
                        cb(pre_wrap_text + think_wrap_str);
                    }
                } else {
                    if (wrap_from_eos) hit_eos = true;
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    if (!req.stream) {
                        if (stop_filter.active()) {
                            if (!out_text.empty()) cb(out_text);
                        } else if (!out_ids.empty()) {
                            cb(tok.decode(out_ids, false));
                        }
                    }
                }
            } else if (!req.logprobs && !has_fsm && !drafter_v3 && !drafter_dmtp && !solospec && (drafter || sam_enabled)) {
                used_spec = true;
                bool need_wrap = false;
                bool wrap_from_eos = false;
                auto think_stop = [&](const std::vector<int32_t>& cur_gen) -> bool {
                    if (can_promote_now(need_wrap, /*client_ok_now=*/true)) {
                        return true;
                    }
                    if (!in_think || cur_gen.empty()) return false;
                    check_think_closed(cur_gen.back());
                    if (!in_think) return false;
                    if (static_cast<int>(cur_gen.size()) >= think_budget ||
                        detect_thinking_loop(cur_gen, thinking_loop_tokens)) {
                        need_wrap = true;
                        return true;
                    }
                    return false;
                };

                auto phase1_ids = run_spec_phase(next_tok, last_T, max_gen, think_stop, spec_st);
                std::vector<int32_t> out_ids;
                out_ids.reserve(static_cast<size_t>(max_gen));
                std::string out_text;
                bool client_ok = true;
                for (int32_t tid : phase1_ids) {
                    if (is_eos_token(tid, V)) {
                        if (use_think_wrap && in_think && !wrap_triggered) {
                            need_wrap = true;
                            wrap_from_eos = true;
                        } else {
                            hit_eos = true;
                        }
                        break;
                    }
                    solo_emitted_ids.push_back(tid);
                    ++st.completion_tokens;
                    hooks_.emit_tokens(1);
                    if (req.stream) {
                        std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                        if (stop_filter.push(piece, cb, true, out_text, client_ok)) { hit_user_stop = true; break; }
                        if (!client_ok) break;
                    } else if (stop_filter.active()) {
                        std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                        if (stop_filter.push(piece, cb, false, out_text, client_ok)) { hit_user_stop = true; break; }
                    } else {
                        out_ids.push_back(tid);
                    }
                }

                if (!phase1_ids.empty() && can_promote_now(need_wrap, client_ok)) {
                    promoted_out = true;
                    promote_anchor_tok = phase1_ids.back();
                    flush_non_stream_for_promote("", out_text, out_ids);
                } else if (!hit_eos && !hit_user_stop && client_ok && need_wrap && (!phase1_ids.empty() || wrap_from_eos) &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                    engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    std::string pre_wrap_text;
                    if (!req.stream) {
                        pre_wrap_text = stop_filter.active() ? out_text : tok.decode(out_ids, false);
                        out_ids.clear();
                        out_text.clear();
                    }
                    const int32_t wrap_anchor = wrap_from_eos ? -1 : phase1_ids.back();
                    int32_t post_tok = inject_think_wrap(wrap_anchor, out_ids, client_ok);
                    int rem_gen = std::min(max_gen - st.completion_tokens, std::max(0, engine->max_seq_cap - engine->cur_pos - 2));
                    if (client_ok && rem_gen > 0) {
                        std::vector<int32_t> phase2_ids = run_spec_phase(post_tok, last_T, rem_gen, nullptr, spec_st);
                        std::vector<int32_t> post_out;
                        post_out.reserve(phase2_ids.size());
                        std::string post_text;
                        for (int32_t tid : phase2_ids) {
                            if (is_eos_token(tid, V)) { hit_eos = true; break; }
                            solo_emitted_ids.push_back(tid);
                            ++st.completion_tokens;
                            hooks_.emit_tokens(1);
                            if (req.stream) {
                                std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                                if (stop_filter.push(piece, cb, true, post_text, client_ok)) { hit_user_stop = true; break; }
                                if (!client_ok) break;
                            } else if (stop_filter.active()) {
                                std::string piece = tok.decode_stream_piece(tid, utf8_carry);
                                if (stop_filter.push(piece, cb, false, post_text, client_ok)) { hit_user_stop = true; break; }
                            } else {
                                post_out.push_back(tid);
                            }
                        }
                        flush_utf8_on_finish(post_text, client_ok);
                        stop_filter.flush(cb, req.stream, post_text, client_ok);
                        if (!req.stream) {
                            cb(pre_wrap_text + think_wrap_str + (stop_filter.active() ? post_text : tok.decode(post_out, false)));
                        }
                    } else if (!req.stream) {
                        cb(pre_wrap_text + think_wrap_str);
                    }
                } else {
                    if (wrap_from_eos) hit_eos = true;
                    flush_utf8_on_finish(out_text, client_ok);
                    stop_filter.flush(cb, req.stream, out_text, client_ok);
                    if (!req.stream) {
                        if (stop_filter.active()) {
                            if (!out_text.empty()) cb(out_text);
                        } else if (!out_ids.empty()) {
                            cb(tok.decode(out_ids, false));
                        }
                    }
                }
            } else {
                std::vector<int32_t> gen_ids;
                gen_ids.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
                std::string full_non_stream;
                bool client_ok = true;
                if (req.logprobs) {
                    st.token_logprobs.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
                }
                while (st.completion_tokens < max_gen && client_ok) {
                    if (is_eos_token(next_tok, V)) {
                        if (use_think_wrap && in_think && !wrap_triggered &&
                            st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                            engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                            flush_utf8_on_finish(full_non_stream, client_ok);
                            stop_filter.flush(cb, req.stream, full_non_stream, client_ok);
                            if (!req.stream) {
                                if (!stop_filter.active() && !gen_ids.empty()) full_non_stream += tok.decode(gen_ids, false);
                                full_non_stream += think_wrap_str;
                                gen_ids.clear();
                            }
                            std::vector<int32_t> dummy_out;
                            next_tok = inject_think_wrap(/*pending_anchor=*/-1, dummy_out, client_ok);
                            continue;
                        }
                        hit_eos = true;
                        break;
                    }
                    if (req.logprobs && engine->rt.scratch.logits != nullptr) {
                        GpuTokenLogprobPod pod{};
                        engine->extract_top_logprobs(nullptr, &next_tok, nullptr, 1, req.top_logprobs, &pod);
                        TokenLogprobStep lstep = gpu_logprob_pod_to_step(
                            pod, V, [&](int32_t id) { return tok.decode_token(id); });
                        if (req.on_token_logprob) req.on_token_logprob(lstep);
                        st.token_logprobs.push_back(std::move(lstep));
                    }
                    ++st.completion_tokens;
                    hooks_.emit_tokens(1);
                    gen_ids.push_back(next_tok);
                    solo_emitted_ids.push_back(next_tok);
                    if (solo_fsm) (void)solo_fsm->advance_token(next_tok);
                    engine->record_generated_tokens(&next_tok, 1);
                    if (req.stream) {
                        std::string piece = tok.decode_stream_piece(next_tok, utf8_carry);
                        if (stop_filter.push(piece, cb, true, full_non_stream, client_ok)) { hit_user_stop = true; break; }
                        if (!client_ok) break;
                    } else if (stop_filter.active()) {
                        std::string piece = tok.decode_stream_piece(next_tok, utf8_carry);
                        if (stop_filter.push(piece, cb, false, full_non_stream, client_ok)) { hit_user_stop = true; break; }
                    }

                    check_think_closed(next_tok);
                    if (in_think &&
                        (st.completion_tokens >= think_budget || detect_thinking_loop(gen_ids, thinking_loop_tokens)) &&
                        st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                        engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                        flush_utf8_on_finish(full_non_stream, client_ok);
                        stop_filter.flush(cb, req.stream, full_non_stream, client_ok);
                        if (!req.stream) {
                            if (!stop_filter.active()) full_non_stream += tok.decode(gen_ids, false);
                            full_non_stream += think_wrap_str;
                            gen_ids.clear();
                        }
                        std::vector<int32_t> dummy_out;
                        next_tok = inject_think_wrap(next_tok, dummy_out, client_ok);
                        continue;
                    }

                    if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                        promoted_out = true;
                        promote_anchor_tok = next_tok;
                        break;
                    }

                    if (st.completion_tokens < max_gen && engine->cur_pos + 1 < engine->max_seq_cap) {
                        // Wave Z4b (W-1 + W-6): Depth-2 Pre-Queued Self-Chained Conditional Decode Graphs + Host Pipeline!
                        const int rem_gen = max_gen - st.completion_tokens;
                        const int rem_ctx = std::max(0, (engine->max_seq_cap - 1) - engine->cur_pos);
                        int rem_think = rem_gen;
                        if (in_think &&
                            st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                            engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                            rem_think = std::max(0, think_budget - st.completion_tokens);
                        }
                        const int chain_steps = std::min({rem_gen, rem_ctx, rem_think});
                        const bool can_self_draft_now = loop_self_draft_ctrl_.config().enabled
                                                     && !req.logprobs
                                                     && !has_fsm
                                                     && !stop_filter.active()
                                                     && (chain_steps >= kLoopSelfDraftMinK)
                                                     && engine->can_run_loop_self_draft_greedy();
                        if (can_self_draft_now) {
                            const int eff_sd_k = loop_self_draft_ctrl_.select_k(chain_steps);
                            if (eff_sd_k >= kLoopSelfDraftMinK) {
                                std::vector<int32_t> sd_emitted;
                                int sd_acc = 0;
                                engine->run_loop_self_draft_round_greedy(
                                    next_tok, eff_sd_k, sd_emitted, sd_acc,
                                    resolved_eos_ids_.data(), static_cast<int>(resolved_eos_ids_.size()));
                                const int n_em = static_cast<int>(sd_emitted.size());
                                loop_self_draft_ctrl_.observe_round(eff_sd_k, sd_acc, n_em);
                                st.spec_rounds   += 1;
                                st.spec_drafted  += eff_sd_k;
                                st.spec_accepted += sd_acc;
                                st.spec_emitted  += n_em;
                                for (int e = 0; e + 1 < n_em; ++e) {
                                    const int32_t tk = sd_emitted[static_cast<size_t>(e)];
                                    ++st.completion_tokens;
                                    hooks_.emit_tokens(1);
                                    gen_ids.push_back(tk);
                                    solo_emitted_ids.push_back(tk);
                                    engine->record_generated_tokens(&tk, 1);
                                    if (req.stream) {
                                        std::string piece = tok.decode_stream_piece(tk, utf8_carry);
                                        if (!piece.empty() && !cb(piece)) { client_ok = false; break; }
                                    }
                                    check_think_closed(tk);
                                }
                                if (n_em > 0) {
                                    next_tok = sd_emitted.back();
                                }
                                continue;
                            } else {
                                loop_self_draft_ctrl_.note_paused_step();
                                next_tok = engine->forward_tokens_all_argmax({next_tok})[0];
                                continue;
                            }
                        }
                        const bool can_chain_now = !req.logprobs
                                                && !has_fsm
                                                && engine->can_run_decode_chain_t1()
                                                && (chain_steps >= 3)
                                                && !stop_filter.active()
                                                && (engine->sample_presence_penalty == 0.0f)
                                                && (engine->sample_frequency_penalty == 0.0f)
                                                && (engine->sample_repetition_penalty <= 0.0f || engine->sample_repetition_penalty == 1.0f);
                        if (can_chain_now) {
                            const int32_t eos0 = eos0_;
                            const int32_t eos1 = eos1_;
                            bool need_loop_wrap = false;
                            auto cres = engine->run_decode_chain_t1(
                                next_tok, chain_steps, eos0, eos1,
                                [&](int32_t tk) -> optc::q4::ChainStepAction {
                                    ++st.completion_tokens;
                                    hooks_.emit_tokens(1);
                                    gen_ids.push_back(tk);
                                    solo_emitted_ids.push_back(tk);
                                    if (req.stream) {
                                        std::string piece = tok.decode_stream_piece(tk, utf8_carry);
                                        if (!piece.empty() && !cb(piece)) {
                                            client_ok = false;
                                            return optc::q4::ChainStepAction::STOP_NOW;
                                        }
                                    }
                                    check_think_closed(tk);
                                    if (in_think &&
                                        detect_thinking_loop(gen_ids, thinking_loop_tokens) &&
                                        st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                                        engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                                        need_loop_wrap = true;
                                        return optc::q4::ChainStepAction::STOP_NOW;
                                    }
                                    if (solo_promote_requested_.load(std::memory_order_acquire) &&
                                        can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                                        return optc::q4::ChainStepAction::PROMOTE_NOW;
                                    }
                                    return optc::q4::ChainStepAction::CONTINUE;
                                },
                                &solo_promote_requested_);
                            if (cres.hit_eos) {
                                next_tok = cres.next_tok;
                                continue;
                            }
                            if (cres.promoted) {
                                next_tok = cres.next_tok;
                                if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                                    promoted_out = true;
                                    promote_anchor_tok = next_tok;
                                    break;
                                }
                                clear_solo_promote_cancel();
                                if (st.completion_tokens >= max_gen || !client_ok) break;
                                if (engine->cur_pos + 1 < engine->max_seq_cap) {
                                    next_tok = engine->forward_tokens_all_argmax({next_tok})[0];
                                    continue;
                                }
                                break;
                            }
                            if (cres.stopped_by_cb) {
                                if (!client_ok) break;
                                if (need_loop_wrap) {
                                    flush_utf8_on_finish(full_non_stream, client_ok);
                                    stop_filter.flush(cb, req.stream, full_non_stream, client_ok);
                                    if (!req.stream) {
                                        if (!stop_filter.active()) full_non_stream += tok.decode(gen_ids, false);
                                        full_non_stream += think_wrap_str;
                                        gen_ids.clear();
                                    }
                                    std::vector<int32_t> dummy_out;
                                    next_tok = inject_think_wrap(cres.cb_ingested_extra ? -1 : cres.next_tok, dummy_out, client_ok);
                                    continue;
                                }
                                break;
                            }
                            // Chain completed all `chain_steps` tokens cleanly (all already emitted via on_token)!
                            next_tok = cres.next_tok;
                            if (st.completion_tokens >= max_gen || !client_ok) break;
                            if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                                promoted_out = true;
                                promote_anchor_tok = next_tok;
                                break;
                            }
                            if (in_think &&
                                (st.completion_tokens >= think_budget || detect_thinking_loop(gen_ids, thinking_loop_tokens)) &&
                                st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) < max_gen &&
                                engine->cur_pos + static_cast<int>(wrap_safe_ids.size()) + 2 < engine->max_seq_cap) {
                                flush_utf8_on_finish(full_non_stream, client_ok);
                                stop_filter.flush(cb, req.stream, full_non_stream, client_ok);
                                if (!req.stream) {
                                    if (!stop_filter.active()) full_non_stream += tok.decode(gen_ids, false);
                                    full_non_stream += think_wrap_str;
                                    gen_ids.clear();
                                }
                                std::vector<int32_t> dummy_out;
                                next_tok = inject_think_wrap(next_tok, dummy_out, client_ok);
                                continue;
                            }
                            if (engine->cur_pos + 1 < engine->max_seq_cap) {
                                next_tok = engine->forward_tokens_all_argmax({next_tok})[0];
                                continue;
                            }
                            break;
                        }
                        // Wave 3B (WT-3B2): Delegate single-token decode through forward_tokens_all_argmax({next_tok})
                        // so Wave 3A mapped-D2H (h_out_mapped), packed-H2D, decode_graphs[1], and LSA cluster updates stay 100% consistent!
                        if (has_fsm) {
                            const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V, engine->st_main);
                            engine->set_solo_token_bitmask(d_mask);
                            try {
                                next_tok = engine->forward_tokens_all_argmax({next_tok}, /*need_logits=*/true)[0];
                            } catch (...) {
                                engine->set_solo_token_bitmask(nullptr);
                                throw;
                            }
                            engine->set_solo_token_bitmask(nullptr);
                        } else {
                            next_tok = engine->forward_tokens_all_argmax({next_tok}, /*need_logits=*/req.logprobs)[0];
                        }
                    } else {
                        break;
                    }
                }
                if (promoted_out) {
                    flush_non_stream_for_promote(stop_filter.active() ? "" : full_non_stream, full_non_stream, gen_ids);
                } else {
                    flush_utf8_on_finish(full_non_stream, client_ok);
                    stop_filter.flush(cb, req.stream, full_non_stream, client_ok);
                    if (!req.stream) {
                        if (!stop_filter.active() && !gen_ids.empty()) full_non_stream += tok.decode(gen_ids, false);
                        if (!full_non_stream.empty()) cb(full_non_stream);
                    }
                }
            }
            (void)wrap_triggered;
            auto t_dec1 = std::chrono::steady_clock::now();
            st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
            if (promoted_out) {
                engine->wait_pending_commit_on(engine->st_main);
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                pending_solo_handoff_                   = SoloPromoteHandoff{};
                pending_solo_handoff_.slot_id           = 0;
                pending_solo_handoff_.committed_pos     = engine->cur_pos;
                pending_solo_handoff_.prompt_tokens     = st.prompt_tokens;
                pending_solo_handoff_.cache_n           = st.cache_n;
                pending_solo_handoff_.emitted_tokens    = st.completion_tokens;
                pending_solo_handoff_.next_anchor_tok   = promote_anchor_tok;
                pending_solo_handoff_.live_tokens       = safe_ids;
                if (solo_emitted_ids.size() > 1) {
                    const size_t need_extra = (engine->cur_pos > static_cast<int>(safe_ids.size()))
                        ? static_cast<size_t>(engine->cur_pos - static_cast<int>(safe_ids.size()))
                        : 0ULL;
                    const size_t avail_extra = std::min(need_extra, solo_emitted_ids.size() - 1);
                    pending_solo_handoff_.live_tokens.insert(
                        pending_solo_handoff_.live_tokens.end(),
                        solo_emitted_ids.begin(),
                        solo_emitted_ids.begin() + static_cast<ptrdiff_t>(avail_extra));
                }
                pending_solo_handoff_.solo_prefill_ms   = st.prefill_ms;
                pending_solo_handoff_.solo_decode_ms    = st.decode_ms;
                pending_solo_handoff_.utf8_carry        = std::move(utf8_carry);
                pending_solo_handoff_.pending_stop_text = std::move(stop_filter.pending);
                pending_solo_ple_history_               = engine->ple_history;

                q4_batch::Qwen4BatchSampleParamsDevice bsp{};
                const float btemp = (req.temperature < 0.0f) ? 0.0f : req.temperature;
                const int   btopk = (btemp <= 0.0f)
                    ? 1 : std::max(1, std::min(req.top_k, q4_batch::kQwen4BatchSamplerMaxTopK));
                const bool  bgreedy = (btemp <= 0.0f || btopk <= 1);
                bsp.temperature        = bgreedy ? 0.0f : btemp;
                bsp.top_k              = bgreedy ? 1 : btopk;
                bsp.top_p              = std::max(0.01f, std::min(1.0f, req.top_p));
                bsp.min_p              = bgreedy ? 0.0f : eff_min_p;
                bsp.presence_penalty   = bgreedy ? 0.0f : eff_pres_pen;
                bsp.frequency_penalty  = bgreedy ? 0.0f : eff_freq_pen;
                bsp.repetition_penalty = bgreedy ? 1.0f : (has_rep_pen ? eff_rep_pen : 1.0f);
                bsp.pos                = engine->cur_pos;
                bsp.seed               = req.seed;

                pending_solo_sp_        = bsp;
                pending_solo_use_pen_   = (!bgreedy) && (bsp.presence_penalty != 0.0f || bsp.frequency_penalty != 0.0f || bsp.repetition_penalty != 1.0f);
                pending_solo_pen_counts_.clear();
                if (pending_solo_use_pen_) {
                    for (int32_t tk : solo_emitted_ids) {
                        if (tk >= 0 && tk < V) {
                            pending_solo_pen_counts_[tk] += 1;
                        }
                    }
                }
                // Preserve `<think>` answer-room reserve & loop-detection state across c=1 -> c=2 promotion!
                pending_solo_think_.reset();
                pending_solo_think_.use_think_wrap  = use_think_wrap;
                pending_solo_think_.in_think        = in_think;
                pending_solo_think_.wrap_triggered  = wrap_triggered;
                pending_solo_think_.max_gen         = max_gen;
                pending_solo_think_.gen_n           = st.completion_tokens;
                pending_solo_think_.think_budget    = think_budget;
                pending_solo_think_.think_tail_text = think_tail_text;
                if (in_think && !solo_emitted_ids.empty()) {
                    const size_t keep = std::min<size_t>(solo_emitted_ids.size(), 1024ULL);
                    pending_solo_think_.think_gen_ids.assign(
                        solo_emitted_ids.end() - static_cast<ptrdiff_t>(keep),
                        solo_emitted_ids.end());
                }
                // P0-5: Record solo DMTP state cleanly; `try_promote_solo` marks `draft_kv_valid = false`
                // so Slot[0] performs a clean 1-step warm-in into `dmtp_kv_slab_` (zero stale solo DMTP KV!).
                pending_solo_used_dmtp_     = used_dmtp;
                pending_solo_dmtp_pos_base_ = 0;
                pending_solo_dmtp_kv_len_   = 0;
                pending_solo_mtp_kv_len_    = 0;
                solo_promoted_pending_ = true;
                st.finish_reason       = "promoted";
                return st;
            }
            st.finish_reason = (hit_eos || hit_user_stop) ? "stop" : "length";
            if (used_solospec) {
                st.spec_rounds    = ss_st.rounds;
                st.spec_drafted   = ss_st.drafted;
                st.spec_accepted  = ss_st.accepted;
                st.spec_emitted   = ss_st.emitted;
                st.sam_rounds     = ss_st.sam_rounds;
                st.t1_tail_rounds = ss_st.t1_tail_rounds;
                printf("[REQ] prompt=%d (%.1fms) gen=%d (%.1fms, %.1f tok/s) finish=%s temp=%.2f seed=%llu | solospec-%s: rounds=%d emit/r=%.2f acc=%d/%d neural=%d sam=%d/%d(rds=%d,acc=%d/%d,%.2fus/q) t1_tail=%d\n",
                       st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms,
                       st.decode_ms > 0.0 ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0,
                       st.finish_reason.c_str(), req.temperature, static_cast<unsigned long long>(req.seed),
                       will_use_solospec_2p ? "2p-t32" : (will_use_supertree ? "supertree16" : "1p-dl"),
                       ss_st.rounds, ss_st.mean_tokens_per_round(),
                       ss_st.accepted, ss_st.drafted,
                       ss_st.neural_rounds,
                       ss_st.sam_hits, ss_st.sam_queries, ss_st.sam_rounds,
                       ss_st.sam_accepted, ss_st.sam_drafted, ss_st.mean_sam_query_us(),
                       ss_st.t1_tail_rounds);
            } else if (used_dmtp) {
                st.spec_rounds    = dmtp_st.rounds;
                st.spec_drafted   = dmtp_st.drafted;
                st.spec_accepted  = dmtp_st.accepted;
                st.spec_emitted   = dmtp_st.emitted;
                st.dmtp_rounds    = dmtp_st.dmtp_rounds;
                st.sam_rounds     = dmtp_st.sam_rounds;
                st.t1_tail_rounds = dmtp_st.t1_tail_rounds;
                const double avg_tree_n = (dmtp_st.dmtp_tree_rounds > 0)
                    ? (static_cast<double>(dmtp_st.dmtp_tree_nodes_sum) / static_cast<double>(dmtp_st.dmtp_tree_rounds)) : 0.0;
                printf("[REQ] prompt=%d (%.1fms) gen=%d (%.1fms, %.1f tok/s) finish=%s temp=%.2f seed=%llu | dmtp: rounds=%d dmtp_rounds=%d sam_rounds=%d avg_verify_T=%.2f avg_accept=%.2f emit/r=%.2f acc=%d/%d dmtp_acc=%d/%d tree=%d(N=%.1f,br=%d) sam=%d/%d(acc=%d/%d,%.2fus/q) tail_ext=%d(acc=%d/%d) t1_tail=%d\n",
                       st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms,
                       st.decode_ms > 0.0 ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0,
                       st.finish_reason.c_str(), req.temperature, static_cast<unsigned long long>(req.seed),
                       dmtp_st.rounds, dmtp_st.dmtp_rounds, dmtp_st.sam_rounds,
                       dmtp_st.avg_verify_T(),
                       dmtp_st.avg_accept(), dmtp_st.mean_tokens_per_round(),
                       dmtp_st.accepted, dmtp_st.drafted,
                       dmtp_st.dmtp_accepted, dmtp_st.dmtp_drafted,
                       dmtp_st.dmtp_tree_rounds, avg_tree_n, dmtp_st.dmtp_tree_branch_wins,
                       dmtp_st.sam_hits, dmtp_st.sam_queries,
                       dmtp_st.sam_accepted, dmtp_st.sam_drafted, dmtp_st.mean_sam_query_us(),
                       dmtp_st.sam_tail_ext_hits, dmtp_st.sam_tail_ext_accepted, dmtp_st.sam_tail_ext_drafted,
                       dmtp_st.t1_tail_rounds);
            } else if (used_v3_spec) {
                st.spec_rounds   = v3_st.rounds;
                st.spec_drafted  = v3_st.drafted;
                st.spec_accepted = v3_st.accepted;
                st.spec_emitted  = v3_st.emitted;
                st.sam_rounds    = v3_st.sam_prefix_rounds + v3_st.sam_tail_rounds;
                const double avg_n = (v3_st.tree_rounds > 0)
                    ? (static_cast<double>(v3_st.tree_nodes_sum) / static_cast<double>(v3_st.tree_rounds)) : 0.0;
                printf("[REQ] prompt=%d (%.1fms) gen=%d (%.1fms, %.1f tok/s) finish=%s temp=%.2f seed=%llu | v3-spec: rounds=%d emit/r=%.2f acc=%d/%d chain=%d(stoch=%d) tree=%d(N=%.1f,ns=%d) sam=%d/%d(pre=%d,tail=%d,%.2fus/q)\n",
                       st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms,
                       st.decode_ms > 0.0 ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0,
                       st.finish_reason.c_str(), req.temperature, static_cast<unsigned long long>(req.seed),
                       v3_st.rounds, v3_st.mean_tokens_per_round(),
                       v3_st.accepted, v3_st.drafted,
                       v3_st.chain_rounds, v3_st.stoch_chain_rounds,
                       v3_st.tree_rounds, avg_n, v3_st.non_spine_wins,
                       v3_st.sam_hits, v3_st.sam_queries,
                       v3_st.sam_prefix_rounds, v3_st.sam_tail_rounds,
                       v3_st.mean_sam_query_us());
            } else if (used_spec) {
                st.spec_rounds   = spec_st.total_rounds;
                st.spec_drafted  = spec_st.total_drafted;
                st.spec_accepted = spec_st.total_accepted;
                st.spec_emitted  = spec_st.total_accepted + spec_st.total_rounds;
                st.sam_rounds    = spec_st.sam_prefix_rounds + spec_st.sam_tail_rounds;
                printf("[REQ] prompt=%d (%.1fms) gen=%d (%.1fms, %.1f tok/s) finish=%s temp=%.2f seed=%llu | spec: rounds=%d tok/r=%.2f neural_acc=%d/%d sam_hits=%d/%d sam_acc=%d/%d (pre=%d tail=%d %.2fus/q)\n",
                       st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms,
                       st.decode_ms > 0.0 ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0,
                       st.finish_reason.c_str(), req.temperature, static_cast<unsigned long long>(req.seed),
                       spec_st.total_rounds, spec_st.mean_tokens_per_round(),
                       spec_st.neural_accepted, spec_st.neural_drafted,
                       spec_st.sam_hits, spec_st.sam_queries,
                       spec_st.sam_accepted, spec_st.sam_drafted,
                       spec_st.sam_prefix_rounds, spec_st.sam_tail_rounds,
                       spec_st.mean_sam_query_us());
            } else {
                printf("[REQ] prompt=%d (%.1fms) gen=%d (%.1fms, %.1f tok/s) finish=%s temp=%.2f seed=%llu\n",
                       st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms,
                       st.decode_ms > 0.0 ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0,
                       st.finish_reason.c_str(), req.temperature, static_cast<unsigned long long>(req.seed));
            }
            if (engine && engine->sticky_router_telemetry_active()) {
                const auto rtel = engine->read_router_telemetry();
                {
                    std::lock_guard<std::mutex> rlk(router_tel_mu_);
                    last_router_telemetry_ = rtel;
                }
                if (rtel.sample_count > 0ULL) {
                    printf("[OPTC-ROUTER-TEL] samples=%llu mean_T=%.2f mean_U=%.2f k_eff=%.2f/%d pruned=%.1f%% jaccard=%.3f hbm_ratio=%.3f\n",
                           static_cast<unsigned long long>(rtel.sample_count),
                           rtel.mean_t(), rtel.mean_u(), rtel.k_eff(), rtel.nominal_top_k,
                           rtel.pruned_pct(), rtel.mean_jaccard(), rtel.mean_hbm_ratio());
                }
            }
            if (engine && engine->loop_gate_enabled()) {
                const auto lgs = engine->loop_gate_stats();
                {
                    std::lock_guard<std::mutex> llk(loop_tel_mu_);
                    last_loop_gate_stats_ = lgs;
                }
            }
            if (loop_self_draft_ctrl_.config().enabled) {
                std::lock_guard<std::mutex> llk(loop_tel_mu_);
                last_loop_self_draft_stats_ = loop_self_draft_ctrl_.stats();
            }
            fflush(stdout);
            return st;
    }

    // =========================================================================
    // Phase 3 Continuous Batching (`c=2..64`) — All 11 `IModelRunner` Overrides
    // =========================================================================
    bool supports_continuous_batching() const noexcept override {
        return batch_ready_;
    }

    BatchCapabilities batch_capabilities() const override {
        return batch_caps_;
    }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        if (!tok_ || !chat_tmpl_ || !engine) {
            err_out = "Qwen4Runner tokenizer, chat template, or engine not initialized";
            return false;
        }
        try {
            const std::string prompt = req.use_raw_prompt
                ? req.raw_prompt
                : chat_tmpl_->format_prompt_with_options(
                      req.messages, req.enable_thinking, req.tools_json, req.reasoning_effort, req.preserve_thinking);
            auto raw_ids = tok_->encode(prompt);
            const int V = engine->rt.shape.vocab_size;
            const bool is_synthetic_mini = (engine->rt.shape.n_layers == 4 && V <= 1024);
            out_tokens.resize(raw_ids.size());
            for (size_t i = 0; i < raw_ids.size(); ++i) {
                const int32_t id = raw_ids[i];
                if (id >= 0 && id < V) {
                    out_tokens[i] = id;
                } else if (is_synthetic_mini) {
                    out_tokens[i] = ((id % V) + V) % V;
                } else {
                    err_out = "Token ID " + std::to_string(id) + " out of range for model vocab_size=" + std::to_string(V);
                    out_tokens.clear();
                    return false;
                }
            }
            if (out_tokens.empty()) {
                out_tokens.push_back(0);
            }
            return true;
        } catch (const std::exception& e) {
            err_out = e.what();
            out_tokens.clear();
            return false;
        }
    }

    bool decode_token_piece(
        int32_t token_id,
        std::string& utf8_carry,
        std::string& out_piece) const override
    {
        if (!tok_ || token_id < 0 || token_id >= shape_.vocab_size) {
            out_piece.clear();
            return false;
        }
        out_piece = tok_->decode_stream_piece(token_id, utf8_carry);
        return true;
    }

    std::string decode_single_token_raw(int32_t token_id) const override {
        if (!tok_ || token_id < 0 || token_id >= shape_.vocab_size) {
            return {};
        }
        return tok_->decode_token(token_id);
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        return is_eos_token(token_id, shape_.vocab_size);
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(eng_mu);
        out_cache_n = 0;
        if (!batch_ready_ || !engine) {
            err_out = "Qwen4Runner continuous batching resources not initialized";
            return false;
        }
        if (mid_edit_active_) engine->mid_edit_clear();
        if (init.slot_id < 0 || init.slot_id >= batch_max_slots_configured_) {
            err_out = "batch_admit_slot: slot_id out of configured range";
            return false;
        }
        const int32_t prompt_n = static_cast<int32_t>(init.prompt_tokens.size());
        if (prompt_n <= 0) {
            err_out = "batch_admit_slot: prompt_tokens must be non-empty";
            return false;
        }
        if (prompt_n >= engine->max_seq_cap) {
            err_out = "batch_admit_slot: prompt length (" + std::to_string(prompt_n) +
                      ") exceeds max_context (" + std::to_string(engine->max_seq_cap) + ")";
            return false;
        }
        if (!engine->thinkingless_loaded() && init.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(init.thinkingless_scale) != 0.0f) {
            err_out = "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>";
            return false;
        }
        const float slot_tl_scale = engine->resolve_thinkingless_request_scale(
            init.has_thinkingless_scale, init.thinkingless_scale,
            init.enable_thinking, init.reasoning_effort, cfg_.reasoning_effort);
        const uint64_t slot_steering_salt = thinkingless_prefix_salt(slot_tl_scale, engine->thinkingless_fingerprint());

        engine->init_batch_engine_scratch();
        const int sid = init.slot_id;
        if (batch_slots_[static_cast<size_t>(sid)].active) {
            release_batch_slot_locked(sid);
        }
        if (engine->cold_kv_enabled) {
            engine->reset_batch_cold_kv_slot(sid);
        }
        // Reclaim solo VMM KV pages before batch growth so solo + batch never stay doubly committed!
        if (sid == 0 || engine->vmm_kv_committed_bytes() > 0) {
            if (engine->st_main) {
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
            }
            engine->invalidate_inplace_prefix();
            (void)engine->trim_solo_vmm_kv_to_zero();
        }

        // Acquire per-slot GDN+PLE+idx_k_raw recurrent state slab (`Slot[0]` aliases solo slab with 0 VMM commits!).
        void* slot_ptr = nullptr;
        if (state_slab_.is_valid()) {
            if (sid > 0) {
                const auto st_slab = state_slab_.stats();
                const int dyn_active = st_slab.active_slots -
                    ((st_slab.slot0_aliased && batch_slots_[0].active) ? 1 : 0);
                if (st_slab.using_vmm && dyn_active >= st_slab.committed_slabs) {
                    const size_t est_extra = paged_kv_align_up_any(
                        st_slab.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                    if (!check_unified_vram_headroom_locked(est_extra) ||
                        (batch_caps_.dynamic_vram_budget_bytes > 0ULL &&
                         (batch_vmm_committed_bytes() + est_extra) > batch_caps_.dynamic_vram_budget_bytes)) {
                        if (engine && engine->st_main) (void)cudaStreamSynchronize(engine->st_main);
                        evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
                        if (state_slab_.is_valid()) {
                            (void)state_slab_.trim_unused_tail();
                        }
                        if (qsa_kv_pool_.is_valid()) {
                            qsa_kv_pool_.evict_all_prefix_cache();
                            (void)qsa_kv_pool_.trim_unused_vmm_tail();
                        }
                        recycle_all_cow_gdn_cache_locked();
                    }
                    if (!check_unified_vram_headroom_locked(est_extra)) {
                        err_out = "batch_admit_slot: unified VRAM budget ceiling reached before state slab commit";
                        return false;
                    }
                }
            }
            if (!state_slab_.acquire_slot(sid, slot_ptr, /*zero_on_acquire=*/false)) {
                err_out = "batch_admit_slot: failed to acquire state slab: " + state_slab_.last_error();
                return false;
            }
            state_slab_ptrs_dirty_ = true;
        }

        // CoW prefix block reuse on full 512-token boundaries strictly < prompt_n:
        // Requires BOTH QSA KV pages in `qsa_kv_pool_` AND matching GDN/PLE boundary slab in `batch_cow_gdn_cache_`!
        int32_t                 cow_blocks_hit  = 0;
        uint64_t                last_hit_hash   = 0ULL;
        const BatchCowGdnEntry* matched_gdn_ent = nullptr;
        const int32_t max_cow_blocks = (prompt_n > 1) ? ((prompt_n - 1) / kKvPageTokens) : 0;
        std::vector<uint64_t> block_hashes;
        if (slab_info_.n_qsa_layers > 0 && max_cow_blocks > 0 && qsa_kv_pool_.is_valid()) {
            block_hashes.resize(static_cast<size_t>(max_cow_blocks));
            uint64_t h = slot_steering_salt;
            for (int32_t b = 0; b < max_cow_blocks; ++b) {
                h = hash_kv_prefix_block(
                    h,
                    init.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens),
                    kKvPageTokens);
                block_hashes[static_cast<size_t>(b)] = h;
            }

            int32_t max_gdn_supported_blocks = 0;
            std::vector<const BatchCowGdnEntry*> gdn_entries(static_cast<size_t>(max_cow_blocks), nullptr);
            for (int32_t b = 1; b <= max_cow_blocks; ++b) {
                const auto* gdn_ent = lookup_cow_gdn_entry_locked(
                    block_hashes[static_cast<size_t>(b - 1)], b * kKvPageTokens);
                if (gdn_ent != nullptr && gdn_ent->slab_buf.ptr != nullptr &&
                    gdn_ent->slab_buf.bytes == slab_info_.total_bytes) {
                    gdn_entries[static_cast<size_t>(b - 1)] = gdn_ent;
                    max_gdn_supported_blocks = b;
                }
            }

            if (max_gdn_supported_blocks > 0) {
                int32_t acquired_blocks = 0;
                for (int32_t b = 0; b < max_gdn_supported_blocks; ++b) {
                    int32_t pid = -1;
                    const int32_t* blk_toks =
                        init.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                    if (!qsa_kv_pool_.try_acquire_prefix_block(
                            sid, block_hashes[static_cast<size_t>(b)], pid, blk_toks, kKvPageTokens)) {
                        break;
                    }
                    ++acquired_blocks;
                }
                if (acquired_blocks > 0) {
                    int32_t best_b = 0;
                    const BatchCowGdnEntry* best_ent = nullptr;
                    for (int32_t b = acquired_blocks; b >= 1; --b) {
                        const auto* gdn_ent = gdn_entries[static_cast<size_t>(b - 1)];
                        if (gdn_ent != nullptr) {
                            best_b   = b;
                            best_ent = gdn_ent;
                            break;
                        }
                    }
                    if (best_b == acquired_blocks && best_ent != nullptr) {
                        cow_blocks_hit  = best_b;
                        last_hit_hash   = block_hashes[static_cast<size_t>(cow_blocks_hit - 1)];
                        matched_gdn_ent = best_ent;
                    } else if (best_b > 0 && best_ent != nullptr) {
                        qsa_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                        int32_t re_acq = 0;
                        for (int32_t b = 0; b < best_b; ++b) {
                            int32_t pid = -1;
                            const int32_t* blk_toks =
                                init.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                            if (!qsa_kv_pool_.try_acquire_prefix_block(
                                    sid, block_hashes[static_cast<size_t>(b)], pid, blk_toks, kKvPageTokens)) {
                                break;
                            }
                            ++re_acq;
                        }
                        if (re_acq == best_b) {
                            cow_blocks_hit  = best_b;
                            last_hit_hash   = block_hashes[static_cast<size_t>(cow_blocks_hit - 1)];
                            matched_gdn_ent = best_ent;
                        } else {
                            qsa_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                            (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
                        }
                    } else {
                        qsa_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
                    }
                }
            }
        }

        // Reserve QSA KV lease for remaining uncached prompt pages BEFORE issuing any slab H2D/memset!
        uint64_t lease_id    = 0ULL;
        int32_t  lease_pages = 0;
        if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
            const int32_t prompt_pages = (prompt_n + kKvPageTokens - 1) / kKvPageTokens;
            lease_pages = std::max<int32_t>(0, prompt_pages - cow_blocks_hit);
            if (!qsa_kv_pool_.try_reserve_lease(sid, lease_pages, lease_id)) {
                if (cow_blocks_hit > 0) {
                    qsa_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                    (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
                }
                if (state_slab_.is_valid()) {
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                }
                err_out = "batch_admit_slot: failed to reserve QSA KV lease: " + qsa_kv_pool_.last_error();
                return false;
            }
            if (cow_blocks_hit > 0) {
                (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
            }
        }

        // Restore CoW GDN+PLE+idx_k_raw slab OR zero fresh slot slab cleanly on st_main!
        if (slot_ptr != nullptr && slab_info_.total_bytes > 0) {
            if (cow_blocks_hit > 0 && matched_gdn_ent != nullptr) {
                const cudaError_t ce = cudaMemcpyAsync(
                    slot_ptr, matched_gdn_ent->slab_buf.ptr, slab_info_.total_bytes,
                    cudaMemcpyHostToDevice, engine->st_main);
                if (ce != cudaSuccess) {
                    if (engine->st_main) (void)cudaStreamSynchronize(engine->st_main);
                    if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
                    }
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                    err_out = std::string("batch_admit_slot: pinned GDN/PLE H2D restore failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                slot_ple_histories_[static_cast<size_t>(sid)] = matched_gdn_ent->ple_history;
                note_cow_gdn_hit_locked(last_hit_hash);
            } else {
                const cudaError_t ce = cudaMemsetAsync(slot_ptr, 0, slab_info_.total_bytes, engine->st_main);
                if (ce != cudaSuccess) {
                    if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
                    }
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                    err_out = std::string("batch_admit_slot: slab cudaMemsetAsync failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                slot_ple_histories_[static_cast<size_t>(sid)] = PleNgramHistory::start(batch_ple_eos_id());
            }
        } else {
            slot_ple_histories_[static_cast<size_t>(sid)] = PleNgramHistory::start(batch_ple_eos_id());
        }

        // Resolve per-slot sampling parameters identically to solo `generate()`
        const float raw_temp    = init.has_temperature        ? init.temperature        : default_temperature;
        const float eff_temp    = (raw_temp < 0.0f) ? 0.0f : raw_temp;
        const float eff_top_p   = init.has_top_p              ? init.top_p              : default_top_p;
        const int   eff_top_k   = init.has_top_k              ? init.top_k              : default_top_k;
        const float eff_min_p   = init.has_min_p
            ? std::max(0.0f, std::min(0.9999f, init.min_p))
            : optc_qwen4_min_p_default();
        const uint64_t eff_seed = init.has_seed               ? init.seed               : 0ULL;
        const float eff_pres    = init.has_presence_penalty   ? init.presence_penalty   : default_presence_penalty;
        const float eff_freq    = init.has_frequency_penalty  ? init.frequency_penalty  : default_frequency_penalty;
        const float eff_rep_raw = init.has_repetition_penalty ? init.repetition_penalty : default_repetition_penalty;
        const float eff_rep     = (eff_rep_raw > 0.0f && eff_rep_raw != 1.0f) ? eff_rep_raw : 1.0f;

        q4_batch::Qwen4BatchSampleParamsDevice sp{};
        const int clamped_topk = (eff_temp <= 0.0f)
            ? 1 : std::max(1, std::min(eff_top_k, q4_batch::kQwen4BatchSamplerMaxTopK));
        const bool is_greedy = (eff_temp <= 0.0f || clamped_topk <= 1);
        sp.temperature        = is_greedy ? 0.0f : eff_temp;
        sp.top_k              = is_greedy ? 1 : clamped_topk;
        sp.top_p              = std::max(0.01f, std::min(1.0f, eff_top_p));
        sp.min_p              = is_greedy ? 0.0f : eff_min_p;
        sp.presence_penalty   = is_greedy ? 0.0f : eff_pres;
        sp.frequency_penalty  = is_greedy ? 0.0f : eff_freq;
        sp.repetition_penalty = is_greedy ? 1.0f : eff_rep;
        sp.pos                = cow_blocks_hit * kKvPageTokens;
        sp.seed               = eff_seed;

        auto& sl = batch_slots_[static_cast<size_t>(sid)];
        sl.reset();
        sl.active             = true;
        sl.slot_id            = sid;
        sl.req_id             = init.req_id;
        sl.prompt_n           = prompt_n;
        sl.cur_pos            = cow_blocks_hit * kKvPageTokens;
        sl.num_qsa_pages      = cow_blocks_hit;
        sl.lease_id           = lease_id;
        sl.lease_reserved     = lease_pages;
        sl.lease_materialized = 0;
        sl.hashed_blocks      = cow_blocks_hit;
        sl.registered_blocks  = cow_blocks_hit;
        sl.last_block_hash    = (cow_blocks_hit > 0) ? last_hit_hash : slot_steering_salt;
        sl.tl_scale           = slot_tl_scale;
        sl.steering_salt      = slot_steering_salt;
        if (init.response_format.active()) {
            std::string fsm_err;
            sl.fsm = create_configured_fsm(
                init.response_format, *tok_, fsm_vcache_, "qwen4_exp",
                init.enable_thinking, init.use_raw_prompt, &fsm_err, &resolved_eos_ids_);
            if (!sl.fsm) {
                sl.reset();
                if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
                    qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                    (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main);
                }
                state_slab_.release_slot(sid);
                state_slab_ptrs_dirty_ = true;
                err_out = fsm_err.empty() ? "batch_admit_slot: invalid response_format schema" : fsm_err;
                return false;
            }
        }
        sl.sample_params      = sp;
        sl.use_pen            = (!is_greedy) &&
                                (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || sp.repetition_penalty != 1.0f);
        sl.prompt_tokens      = init.prompt_tokens;

        // Initialize per-slot `<think>` answer-room reserve & loop-detection state (matches solo `generate()`)
        int slot_max_gen = (init.max_tokens > 0) ? init.max_tokens : 64;
        const int slot_avail_ctx = std::max(1, engine->max_seq_cap - prompt_n - 2);
        if (slot_max_gen > slot_avail_ctx) slot_max_gen = slot_avail_ctx;
        const bool slot_think_wrap = init.enable_thinking && supports_think_ &&
                                     !think_wrap_str.empty() && !think_wrap_raw_ids.empty();
        const int slot_reserve = slot_think_wrap ? compute_answer_room_reserve(slot_max_gen) : 0;
        const int wrap_len     = static_cast<int>(think_wrap_raw_ids.size());
        sl.use_think_wrap      = slot_think_wrap;
        sl.in_think            = slot_think_wrap;
        sl.wrap_triggered      = false;
        sl.max_gen             = slot_max_gen;
        sl.gen_n               = 0;
        sl.think_budget        = (slot_reserve > 0 && slot_max_gen > slot_reserve + wrap_len + 1)
            ? (slot_max_gen - slot_reserve - wrap_len)
            : slot_max_gen;

        out_cache_n = cow_blocks_hit * kKvPageTokens;
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!batch_ready_ || slot_id < 0 || slot_id >= batch_max_slots_configured_) {
            return;
        }
        release_batch_slot_locked(slot_id);
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        std::lock_guard<std::mutex> lk(eng_mu);
        const auto t_step0 = std::chrono::steady_clock::now();
        BatchStepResult res{};
        if (!batch_ready_ || !engine) {
            res.ok = false;
            return res;
        }

        const int n_ops = static_cast<int>(plan.seq_ops.size());
        if (n_ops == 0 || plan.total_rows <= 0) {
            res.ok = true;
            populate_batch_pool_stats(res);
            return res;
        }

        // PR #33 Day-0 Invariant #2: Independent decode_rows & varlen_rows validation (`separate_decode_prefill_budget = true`)!
        const int64_t max_row_cap = static_cast<int64_t>(engine->batch_varlen_max_T());
        int64_t decode_rows = 0;
        int64_t varlen_rows = 0;
        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0) continue;
            if (!op.is_prefill && op.n_tokens == 1 && op.emit_logits) {
                ++decode_rows;
            } else if (op.n_tokens > 0) {
                varlen_rows += static_cast<int64_t>(op.n_tokens);
            }
        }
        if (n_ops > q4_batch::kQwen4BatchMaxSlots ||
            decode_rows > max_row_cap ||
            varlen_rows > max_row_cap) {
            res.ok = false;
            populate_batch_pool_stats(res);
            return res;
        }

        // Step 1: Validate ops and allocate/CoW-guard QSA KV pages.
        std::array<bool, q4_batch::kQwen4BatchMaxSlots> op_failed{};
        std::array<std::string, q4_batch::kQwen4BatchMaxSlots> op_err{};
        std::array<bool, q4_batch::kQwen4BatchMaxSlots> slot_bt_dirty{};
        int valid_ops = 0;

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op.slot_id >= batch_max_slots_configured_ ||
                !batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch slot is not admitted/active";
                continue;
            }
            if (op.n_tokens <= 0 || op.start_pos < 0 || (op.start_pos + op.n_tokens) > engine->max_seq_cap ||
                op.token_offset < 0 ||
                (op.token_offset + op.n_tokens) > static_cast<int32_t>(plan.flat_token_ids.size())) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch step op position or token slice out of bounds";
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
                const int32_t end_pos      = op.start_pos + op.n_tokens;
                const int32_t pages_needed = (end_pos + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed - sl.num_qsa_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        op_failed[static_cast<size_t>(i)] = true;
                        op_err[static_cast<size_t>(i)]    = "QSA KV page commit exceeds unified VRAM budget ceiling";
                        continue;
                    }
                    // Atomic allocation: `alloc_pages_for_slot` consumes unmaterialized lease pages and checks
                    // unleased headroom transactionally under `mu_`, avoiding any leaked `try_extend_lease` delta on failure!
                    std::vector<int32_t> new_pages;
                    if (!qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        op_failed[static_cast<size_t>(i)] = true;
                        op_err[static_cast<size_t>(i)]    = "QSA KV page allocation failed: " + qsa_kv_pool_.last_error();
                        continue;
                    }
                    sl.num_qsa_pages += delta;
                    if (sl.lease_id != 0ULL) {
                        const int32_t covered = std::min(delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                        sl.lease_materialized += covered;
                    }
                    slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                const int32_t first_lp = op.start_pos / kKvPageTokens;
                const int32_t last_lp  = (op.start_pos + op.n_tokens - 1) / kKvPageTokens;
                const int32_t cow_lim  = std::min(last_lp, sl.registered_blocks - 1);
                if (first_lp <= cow_lim) {
                    const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                    bool cow_ok = true;
                    for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                        const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                            ? bt_before[static_cast<size_t>(lp)] : -1;
                        if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                            !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                            op_failed[static_cast<size_t>(i)] = true;
                            op_err[static_cast<size_t>(i)]    = "QSA KV CoW page commit exceeds unified VRAM budget ceiling";
                            cow_ok = false;
                            break;
                        }
                        const int32_t wp = qsa_kv_pool_.ensure_writable_page(op.slot_id, lp, engine->st_main, sl.lease_id);
                        if (wp < 0) {
                            op_failed[static_cast<size_t>(i)] = true;
                            op_err[static_cast<size_t>(i)]    = "QSA KV CoW writable guard failed: " + qsa_kv_pool_.last_error();
                            cow_ok = false;
                            break;
                        }
                        if (wp != old_pid) {
                            if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                                ++sl.lease_materialized;
                            }
                            slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        }
                    }
                    if (!cow_ok) continue;
                }
            }
            ++valid_ops;
        }

        if (valid_ops == 0) {
            res.ok = true;
            res.slot_outputs.reserve(static_cast<size_t>(n_ops));
            for (int i = 0; i < n_ops; ++i) {
                const auto& op = plan.seq_ops[static_cast<size_t>(i)];
                if (op.slot_id < 0) continue;
                BatchStepSlotOutput out{};
                out.slot_id   = op.slot_id;
                out.failed    = op_failed[static_cast<size_t>(i)];
                out.error_msg = op_err[static_cast<size_t>(i)];
                res.slot_outputs.push_back(std::move(out));
            }
            populate_batch_pool_stats(res);
            res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            return res;
        }

        if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
            for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                if (slot_bt_dirty[static_cast<size_t>(sid)]) {
                    OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main) ? cudaSuccess : cudaErrorUnknown);
                }
            }
        }
        if (state_slab_ptrs_dirty_ && state_slab_.is_valid()) {
            OPTC_CK(state_slab_.sync_slot_ptrs_to_device(engine->st_main) ? cudaSuccess : cudaErrorUnknown);
            state_slab_ptrs_dirty_ = false;
        }

        const q4_batch::Qwen4BatchQsaKvDesc kv_desc =
            (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid())
                ? to_qwen4_kv_desc(qsa_kv_pool_.device_view())
                : q4_batch::Qwen4BatchQsaKvDesc{};

        // Step 2: Partition valid ops into pure 1-token decode ops vs varlen prefill ops.
        std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> decode_op_indices{};
        std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> varlen_op_indices{};
        int n_decode_ops = 0;
        int n_varlen_ops = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            if (!op.is_prefill && op.n_tokens == 1 && op.emit_logits) {
                decode_op_indices[static_cast<size_t>(n_decode_ops++)] = i;
            } else {
                varlen_op_indices[static_cast<size_t>(n_varlen_ops++)] = i;
            }
        }

        std::array<int32_t, q4_batch::kQwen4BatchMaxSlots>            op_sampled_tok{};
        std::array<bool, q4_batch::kQwen4BatchMaxSlots>               op_has_sampled_tok{};
        std::array<GpuTokenLogprobPod, q4_batch::kQwen4BatchMaxSlots> op_logprob_pod{};
        std::array<bool, q4_batch::kQwen4BatchMaxSlots>               op_has_logprob{};
        const int V = engine->rt.shape.vocab_size;

        bool any_decode_logprobs = false;
        bool any_decode_rf = false;
        bool any_decode_pen = false;
        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            if (op.logprobs) any_decode_logprobs = true;
            if (batch_slots_[static_cast<size_t>(op.slot_id)].fsm != nullptr) any_decode_rf = true;
            if (batch_slots_[static_cast<size_t>(op.slot_id)].use_pen) any_decode_pen = true;
        }

        // =====================================================================
        // Sub-step 2G: Zero-Sync Parallel Batched Grammar-Collapsed Speculation (`c = 1..8`, `100% TVD = 0`)
        // Out-of-line helper preserves 0.0% overhead & identical codegen on unconstrained batches!
        // =====================================================================
        if (any_decode_rf &&
            !any_decode_logprobs &&
            optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) &&
            plan.spec_draft_k > 0 &&
            n_varlen_ops == 0 &&
            n_decode_ops >= 1 &&
            n_decode_ops <= 8) {
            int live_active_cnt = 0;
            for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                if (batch_slots_[static_cast<size_t>(sid)].active) ++live_active_cnt;
            }
            if (live_active_cnt <= 8 &&
                run_batched_grammar_spec_step_locked(
                    plan, op_failed, op_err, decode_op_indices, n_decode_ops, live_active_cnt,
                    any_decode_pen, kv_desc, t_step0, res)) {
                return res;
            }
        }

        // =====================================================================
        // Sub-step 2S: PR #39 + Track D1b Graphed Batched DMTP Speculation (`c = 2..64`, `T_verify <= 512`)
        // =====================================================================
        const int32_t eff_q4_spec_max_slots = qwen4_effective_batch_spec_max_slots_();
        const bool q4_spec_graph_on =
            optc_env_bool("OPTC_QWEN4_BATCH_SPEC_GRAPH", true) &&
            !optc_env_bool("OPTC_QWEN4_BATCH_NO_GRAPH", false);
        const int max_T_verify = std::max<int>(
            q4::kDmtpBatchMaxDraftT,
            std::min<int>({
                optc_env_int("OPTC_QWEN4_BATCH_SPEC_MAX_T", 256),
                q4::engine_batch_spec_max_T(*engine),
                engine->batch_varlen_max_T()
            }));

        bool run_batch_spec =
            !any_decode_logprobs &&
            !any_decode_rf &&
            (plan.spec_draft_k > 0) &&
            (n_varlen_ops == 0) &&
            (n_decode_ops >= 1) &&
            (n_decode_ops <= eff_q4_spec_max_slots) &&
            batch_caps_.supports_batch_speculation &&
            (drafter_dmtp != nullptr) &&
            (dmtp_kv_slab_.is_valid() || dmtp_kv_slab_configured_) &&
            (max_T_verify >= n_decode_ops) &&
            (engine->batch_varlen_max_T() >= q4::kDmtpBatchMaxDraftT);

        // Count spec-capable & warm-eligible decode slots BEFORE allocating ANY spec scratch or slabs!
        std::array<bool, q4_batch::kQwen4BatchMaxSlots> slot_eligible{};
        int n_spec_capable  = 0;
        int n_spec_eligible = 0;
        if (run_batch_spec) {
            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const bool wrap_active = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());
                const bool can_spec = op.allow_spec && !sl.use_pen && !wrap_active &&
                                      (op.max_emit_tokens > 1) && (op.start_pos + 1 < engine->max_seq_cap);
                if (can_spec) {
                    ++n_spec_capable;
                    if (sl.draft_kv_valid && sl.dmtp_kv_slot >= 0) {
                        slot_eligible[static_cast<size_t>(r)] = true;
                        ++n_spec_eligible;
                    }
                }
            }
            if (n_spec_capable == 0) {
                run_batch_spec = false;
            } else {
                // Atomic combined headroom check BEFORE lazy `dmtp_kv_slab_` init or scratch allocation!
                const int est_k_per_slot   = (n_decode_ops == 1) ? std::min<int>(plan.spec_draft_k, 7) : 3;
                const int est_need_T       = std::min<int>(max_T_verify, std::max<int>(n_decode_ops, n_decode_ops + n_spec_eligible * est_k_per_slot));
                const size_t est_eng_sc    = estimate_engine_batch_spec_scratch_bytes_locked(est_need_T);
                const size_t est_dmtp_sc   = ((drafter_dmtp->batch_scratch_bytes() == 0ULL)
                    ? (drafter_dmtp->estimate_batch_scratch_bytes() + 4096ULL) : 0ULL)
                    + q4::dmtp_wide_batch_estimate_bytes(*drafter_dmtp, qwen4_batch_spec_max_slots_);
                const int    n_cold_cap    = n_spec_capable - n_spec_eligible;
                const int    min_new_slabs = (n_spec_eligible == 0 && n_cold_cap > 0) ? 1 : 0;
                const size_t est_min_slab  = estimate_needed_dmtp_slab_bytes_locked(min_new_slabs);
                const size_t est_entry_tot = est_eng_sc + est_dmtp_sc + est_min_slab;
                const bool entry_over_el   = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                             ((batch_vmm_committed_bytes() + est_entry_tot) > batch_caps_.dynamic_vram_budget_bytes);
                if (entry_over_el || !check_unified_vram_headroom_locked(est_entry_tot) ||
                    !ensure_dmtp_kv_slab_init_locked()) {
                    run_batch_spec = false;
                }
            }
        }

        if (run_batch_spec) {
            const int n_dec = n_decode_ops;
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> slot_k{};
            std::array<std::array<int32_t, 8>, q4_batch::kQwen4BatchMaxSlots> slot_drafts{};

            // 1) Resolve per-slot K_i (mixed-slot CSR: K_i = 0 for ineligible / penalty / wrap / cold slots!)
            //    - c = 1:     K_solo=7, T<=8 (draining batch straggler stays inside BF16-TC MoE T<=16 sweet spot!)
            //    - c = 2..4:  K_low=4, T<=16 (BF16-TC MoE sweet spot: c=2->K=4, c=3->K=4, c=4->K=3)
            //    - c = 5..8:  K_high=3, T<=32 when graphed (Wave 5D Fast-T32 MXF4-N16 decode MoE), else K=1 T<=16
            //    - c = 9..64: K_wide=3 (OPTC_QWEN4_BATCH_SPEC_K_WIDE), T<=OPTC_QWEN4_BATCH_SPEC_MAX_T (default 256; up to 512)
            const int32_t k_low_ov    = optc_batch_spec_k_low_override();
            const int32_t k_high_ov   = optc_batch_spec_k_high_override();
            const int32_t k_wide_env  = std::max<int32_t>(1, optc_env_int("OPTC_QWEN4_BATCH_SPEC_K_WIDE", 3));
            const int32_t active_k_ov = (n_dec <= 4) ? k_low_ov : k_high_ov;
            int32_t eff_step_k = (n_dec > q4::kDmtpBatchMaxSlots && k_high_ov <= 0)
                ? std::min<int32_t>(plan.spec_draft_k, k_wide_env)
                : plan.spec_draft_k;
            const int32_t row_budget_cap = (n_dec <= 4)
                ? 16
                : ((n_dec <= 8) ? (q4_spec_graph_on ? 32 : 16) : max_T_verify);
            const bool bypass_row_clamp =
                (active_k_ov > 0) &&
                (n_spec_eligible > 0) &&
                ((n_dec + n_spec_eligible * active_k_ov) > row_budget_cap);
            if (!bypass_row_clamp && n_spec_eligible > 0 && row_budget_cap < max_T_verify) {
                const int32_t n_ineligible = n_dec - n_spec_eligible;
                const int32_t avail_rows   = std::max<int32_t>(n_spec_eligible * 2, row_budget_cap - n_ineligible);
                const int32_t cap_k        = std::max<int32_t>(1, (avail_rows / n_spec_eligible) - 1);
                eff_step_k = std::min(eff_step_k, cap_k);
            }

            int total_verify_rows = 0;
            for (int r = 0; r < n_dec; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                int32_t k_i = 0;
                if (slot_eligible[static_cast<size_t>(r)]) {
                    const int32_t max_emit_k = std::max<int32_t>(0, op.max_emit_tokens - 1);
                    const int32_t ctx_k      = std::max<int32_t>(0, engine->max_seq_cap - 1 - op.start_pos);
                    k_i = std::min({eff_step_k, max_emit_k, ctx_k, drafter_dmtp->dmtp_total_drafts, 7});
                }
                slot_k[static_cast<size_t>(r)] = k_i;
                total_verify_rows += 1 + k_i;
            }
            const int hard_verify_cap = std::min<int>(max_T_verify, 512);
            while (total_verify_rows > hard_verify_cap) {
                int best_r = -1;
                int best_k = 0;
                for (int r = 0; r < n_dec; ++r) {
                    if (slot_k[static_cast<size_t>(r)] > best_k) {
                        best_k = slot_k[static_cast<size_t>(r)];
                        best_r = r;
                    }
                }
                if (best_r < 0) break;
                --slot_k[static_cast<size_t>(best_r)];
                --total_verify_rows;
            }

            // 2) P0-6 Safe Speculative Lookahead QSA KV Page Allocation (allow_evict_draft=false; clamp K_i on decline, NEVER fail slot or leak lease!)
            if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
                std::array<bool, q4_batch::kQwen4BatchMaxSlots> lookahead_bt_dirty{};
                for (int r = 0; r < n_dec; ++r) {
                    int32_t& k_i = slot_k[static_cast<size_t>(r)];
                    if (k_i <= 0) continue;
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];

                    const int32_t end_pos_spec      = op.start_pos + k_i + 1;
                    const int32_t pages_needed_spec = (end_pos_spec + kKvPageTokens - 1) / kKvPageTokens;
                    if (pages_needed_spec > sl.num_qsa_pages) {
                        const int32_t delta = pages_needed_spec - sl.num_qsa_pages;
                        bool alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                        if (alloc_ok) {
                            // Atomic allocation without pre-extending lease -> zero ghost lease leak on decline!
                            std::vector<int32_t> new_pages;
                            if (!qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                                alloc_ok = false;
                            } else {
                                sl.num_qsa_pages += delta;
                                if (sl.lease_id != 0ULL) {
                                    const int32_t covered = std::min(delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                                    sl.lease_materialized += covered;
                                }
                                lookahead_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                            }
                        }
                        if (!alloc_ok) {
                            const int32_t max_pos_cap = sl.num_qsa_pages * kKvPageTokens;
                            k_i = std::max<int32_t>(0, std::min<int32_t>(k_i, max_pos_cap - op.start_pos - 1));
                        }
                    }

                    if (k_i > 0) {
                        const int32_t first_lp = op.start_pos / kKvPageTokens;
                        const int32_t last_lp  = (op.start_pos + k_i) / kKvPageTokens;
                        const int32_t cow_lim  = std::min(last_lp, sl.registered_blocks - 1);
                        if (first_lp <= cow_lim) {
                            const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                            for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                                const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                    ? bt_before[static_cast<size_t>(lp)] : -1;
                                bool cow_ok = true;
                                if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                                    !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                    cow_ok = false;
                                }
                                if (cow_ok) {
                                    const int32_t wp = qsa_kv_pool_.ensure_writable_page(
                                        op.slot_id, lp, engine->st_main, sl.lease_id);
                                    if (wp < 0) {
                                        cow_ok = false;
                                    } else if (wp != old_pid) {
                                        if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                                            ++sl.lease_materialized;
                                        }
                                        lookahead_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                                    }
                                }
                                if (!cow_ok) {
                                    k_i = std::max<int32_t>(0, lp * kKvPageTokens - op.start_pos - 1);
                                    break;
                                }
                            }
                        }
                    }
                }
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (lookahead_bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main)
                                ? cudaSuccess : cudaErrorUnknown);
                    }
                }
            }

            // 3) Batched DMTP Draft Phase (`n_spec <= 64`, graphed in 8-slot chunks via `dmtp_wide_draft_batched`)
            std::array<q4::DmtpBatchDraftSeq, q4_batch::kQwen4BatchMaxSlots> draft_seqs{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> spec_to_dec{};
            int n_spec = 0;
            for (int r = 0; r < n_dec; ++r) {
                if (slot_k[static_cast<size_t>(r)] <= 0) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                int32_t anc = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (anc < 0 || anc >= V) anc = 0;
                q4::DmtpBatchDraftSeq dsq{};
                dsq.kv_slot       = sl.dmtp_kv_slot;
                dsq.anchor_tok    = anc;
                dsq.frontier      = op.start_pos;
                dsq.dmtp_pos_base = sl.draft_kv_pos_base;
                dsq.mtp_pos_base  = sl.mtp_kv_pos_base;
                dsq.k_draft       = slot_k[static_cast<size_t>(r)];
                draft_seqs[static_cast<size_t>(n_spec)]  = dsq;
                spec_to_dec[static_cast<size_t>(n_spec)] = r;
                ++n_spec;
            }

            if (n_spec > 0) {
                bool sc_ok = true;
                const size_t est_sc = ((drafter_dmtp->batch_scratch_bytes() == 0ULL)
                    ? (drafter_dmtp->estimate_batch_scratch_bytes() + 4096ULL) : 0ULL)
                    + q4::dmtp_wide_batch_estimate_bytes(*drafter_dmtp, qwen4_batch_spec_max_slots_);
                if (est_sc > 0ULL) {
                    const bool over_el = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                         ((batch_vmm_committed_bytes() + est_sc) > batch_caps_.dynamic_vram_budget_bytes);
                    if (over_el || !check_unified_vram_headroom_locked(est_sc)) {
                        sc_ok = false;
                    }
                }
                if (sc_ok) {
                    if (dmtp_kv_slab_ptrs_dirty_) {
                        OPTC_CK(dmtp_kv_slab_.sync_slot_ptrs_to_device(engine->st_main)
                                ? cudaSuccess : cudaErrorUnknown);
                        dmtp_kv_slab_ptrs_dirty_ = false;
                    }
                    std::array<int32_t, q4_batch::kQwen4BatchMaxSlots * 8> h_drafts{};
                    const bool draft_ok = q4::dmtp_wide_draft_batched(
                        *drafter_dmtp, dmtp_kv_desc_, draft_seqs.data(), n_spec, h_drafts.data(), engine->st_main);
                    if (draft_ok) {
                        for (int si = 0; si < n_spec; ++si) {
                            const int r = spec_to_dec[static_cast<size_t>(si)];
                            for (int k = 0; k < slot_k[static_cast<size_t>(r)]; ++k) {
                                int32_t dt = h_drafts[static_cast<size_t>(si * 8 + k)];
                                if (dt < 0 || dt >= V) dt = 0;
                                slot_drafts[static_cast<size_t>(r)][static_cast<size_t>(k)] = dt;
                            }
                        }
                    } else {
                        slot_k.fill(0);
                        n_spec = 0;
                    }
                } else {
                    slot_k.fill(0);
                    n_spec = 0;
                }
            }

            // 4) Pack Mixed-Slot CSR (`T_verify = sum(K_i + 1) <= 512`) & Run 2-Segment Graphed Read-Only Verify + Tap Capture
            q4_batch::Qwen4BatchStepMetaDevice meta{};
            std::memset(&meta, 0, sizeof(meta));
            for (int r = 0; r < q4_batch::kQwen4BatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
            for (int s = 0; s < q4_batch::kQwen4BatchMaxSlots; ++s) {
                meta.seq_slot_id[s]  = -1;
                meta.emit_slot_id[s] = -1;
            }
            constexpr int kMaxSpecVerifyRows = 512;
            std::array<int32_t, kMaxSpecVerifyRows> flat_toks{};
            std::array<q4_batch::Qwen4BatchSampleParamsDevice, kMaxSpecVerifyRows> sp_rows{};
            int row_cur         = 0;
            int max_pos_in_step = 0;
            for (int r = 0; r < n_dec; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int k_i  = slot_k[static_cast<size_t>(r)];
                meta.seq_slot_id[r]   = op.slot_id;
                meta.seq_row_start[r] = row_cur;
                for (int j = 0; j <= k_i && row_cur < kMaxSpecVerifyRows; ++j) {
                    int32_t tk = (j == 0)
                        ? plan.flat_token_ids[static_cast<size_t>(op.token_offset)]
                        : slot_drafts[static_cast<size_t>(r)][static_cast<size_t>(j - 1)];
                    if (tk < 0 || tk >= V) tk = 0;
                    const int32_t pos_j = op.start_pos + j;
                    flat_toks[static_cast<size_t>(row_cur)] = tk;
                    meta.row_to_slot[row_cur]  = op.slot_id;
                    meta.row_pos[row_cur]      = pos_j;
                    if (row_cur < q4_batch::kQwen4BatchMaxSlots) {
                        meta.emit_row_idx[row_cur] = row_cur;
                        meta.emit_slot_id[row_cur] = op.slot_id;
                        meta.emit_pos[row_cur]     = pos_j;
                    }
                    sp_rows[static_cast<size_t>(row_cur)]     = sl.sample_params;
                    sp_rows[static_cast<size_t>(row_cur)].pos = pos_j;
                    if (pos_j > max_pos_in_step) max_pos_in_step = pos_j;
                    ++row_cur;
                }
            }
            meta.seq_row_start[n_dec] = row_cur;
            meta.n_rows = row_cur;
            meta.n_seqs = n_dec;
            meta.n_emit = row_cur;

            std::vector<q4_batch::Qwen4SparsePenaltyEntry> pen_entries;
            std::array<int32_t, kMaxSpecVerifyRows + 1> pen_row_offsets{};
            std::array<int32_t, kMaxSpecVerifyRows> pen_use_pen{};
            if (any_decode_pen) {
                pack_sparse_penalties_to_host(meta.row_to_slot, row_cur, pen_entries, pen_row_offsets, pen_use_pen);
            }

            if (engine->thinkingless_loaded()) {
                std::array<float, kMaxSpecVerifyRows> row_scales{};
                for (int r = 0; r < row_cur; ++r) {
                    const int32_t rsid = meta.row_to_slot[r];
                    row_scales[static_cast<size_t>(r)] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
                }
                engine->upload_batch_thinkingless_scales(row_scales.data(), row_cur);
            }
            std::array<int32_t, kMaxSpecVerifyRows> verify_out{};
            engine->run_batched_spec_verify_step(
                row_cur, n_dec, max_pos_in_step,
                flat_toks.data(), meta, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(),
                kv_desc, slab_desc_, batch_kv_mode_,
                slot_ple_histories_.data(), /*capture_taps=*/true,
                verify_out.data());

            // 5) Protocol A Coupled Acceptance (TVD = 0) + P1 `<think>` Mid-Burst Loop
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> seq_n_commit{};
            std::array<bool, q4_batch::kQwen4BatchMaxSlots>    want_drafter_ingest{};
            std::array<BatchStepSlotOutput, q4_batch::kQwen4BatchMaxSlots> spec_outs{};
            const bool is_synthetic_mini_b = (engine->rt.shape.n_layers == 4 && V <= 1024);
            const int wrap_sz              = static_cast<int>(think_wrap_raw_ids.size());

            for (int r = 0; r < n_dec; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int r0   = meta.seq_row_start[r];
                const int k_i  = slot_k[static_cast<size_t>(r)];

                auto arm_slot_think_wrap = [&]() {
                    sl.pending_wrap_ids.resize(think_wrap_raw_ids.size());
                    for (size_t wi = 0; wi < think_wrap_raw_ids.size(); ++wi) {
                        int32_t wtid = think_wrap_raw_ids[wi];
                        if (wtid < 0 || wtid >= V) {
                            wtid = is_synthetic_mini_b ? (((wtid % V) + V) % V) : 0;
                        }
                        sl.pending_wrap_ids[wi] = wtid;
                    }
                    sl.pending_wrap_pos = 0;
                    sl.wrap_triggered   = true;
                    sl.in_think         = false;
                    sl.think_tail_text.clear();
                    sl.think_gen_ids.clear();
                };
                auto update_slot_think_closed = [&](int32_t tid_chk) {
                    if (!sl.in_think) return;
                    if (think_end_tok >= 0) {
                        if (tid_chk == think_end_tok) {
                            sl.in_think = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        }
                        return;
                    }
                    const std::string piece = tok_->decode_token(tid_chk);
                    if (!piece.empty()) {
                        sl.think_tail_text += piece;
                        if (!think_close_tag_.empty() &&
                            sl.think_tail_text.find(think_close_tag_) != std::string::npos) {
                            sl.in_think = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        } else if (sl.think_tail_text.size() > 64) {
                            sl.think_tail_text.erase(0, sl.think_tail_text.size() - 32);
                        }
                    }
                };

                int32_t raw_toks[8]{};
                int raw_n      = 0;
                int accepted_k = 0;
                for (int j = 0; j < k_i; ++j) {
                    const int32_t pred = verify_out[static_cast<size_t>(r0 + j)];
                    raw_toks[raw_n++] = pred;
                    if (pred == flat_toks[static_cast<size_t>(r0 + 1 + j)]) {
                        ++accepted_k;
                    } else {
                        break;
                    }
                }
                if (accepted_k == k_i) {
                    raw_toks[raw_n++] = verify_out[static_cast<size_t>(r0 + k_i)];
                }
                raw_n = std::min(raw_n, std::max<int>(1, op.max_emit_tokens));

                BatchStepSlotOutput out{};
                out.slot_id = op.slot_id;
                int n_state_commit = 1;
                bool ingest_ok = true;

                if (sl.pending_wrap_pos < sl.pending_wrap_ids.size()) {
                    const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                    if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                        sl.pending_wrap_ids.clear();
                        sl.pending_wrap_pos = 0;
                    }
                    out.n_emitted         = 1;
                    out.emitted_tokens[0] = wtok;
                    out.hit_eos           = false;
                    sl.gen_n             += 1;
                    if (sl.use_pen) sl.pen_counts[wtok] += 1;
                    n_state_commit = 1;
                    ingest_ok      = false;
                    sl.draft_kv_valid = false;
                } else {
                    for (int j = 0; j < raw_n; ++j) {
                        const int32_t tok = raw_toks[j];
                        const bool is_eos = (tok < 0 || tok >= V || is_eos_token(tok, V));
                        const int32_t pos_after = op.start_pos + j + 1;
                        const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                              (wrap_sz > 0) &&
                                              (sl.gen_n + wrap_sz < sl.max_gen) &&
                                              (pos_after + wrap_sz + 2 < engine->max_seq_cap);
                        if (is_eos && can_wrap) {
                            arm_slot_think_wrap();
                            const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                            if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                                sl.pending_wrap_ids.clear();
                                sl.pending_wrap_pos = 0;
                            }
                            out.emitted_tokens[out.n_emitted++] = wtok;
                            out.hit_eos = false;
                            sl.gen_n   += 1;
                            if (sl.use_pen) sl.pen_counts[wtok] += 1;
                            n_state_commit    = j + 1;
                            ingest_ok         = false;
                            sl.draft_kv_valid = false;
                            break;
                        } else if (is_eos) {
                            out.hit_eos       = true;
                            n_state_commit    = j + 1;
                            ingest_ok         = false;
                            sl.draft_kv_valid = false;
                            break;
                        } else {
                            out.emitted_tokens[out.n_emitted++] = tok;
                            sl.gen_n += 1;
                            if (sl.use_pen) sl.pen_counts[tok] += 1;
                            n_state_commit = j + 1;
                            if (sl.in_think) {
                                update_slot_think_closed(tok);
                                if (sl.in_think) {
                                    sl.think_gen_ids.push_back(tok);
                                    if (sl.think_gen_ids.size() > 1024ULL) {
                                        sl.think_gen_ids.erase(
                                            sl.think_gen_ids.begin(),
                                            sl.think_gen_ids.begin() + static_cast<ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                    }
                                    const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                                (wrap_sz > 0) &&
                                                                (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                                (pos_after + wrap_sz + 2 < engine->max_seq_cap);
                                    if (can_wrap_after &&
                                        (sl.gen_n >= sl.think_budget ||
                                         detect_thinking_loop(sl.think_gen_ids, thinking_loop_tokens))) {
                                        arm_slot_think_wrap();
                                        ingest_ok         = false;
                                        sl.draft_kv_valid = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                // If `draft_step_batched` did NOT run for this slot (k_i == 0), reset `draft_kv_valid` so post-verify
                // ingest establishes a fresh contiguous warm-in base (`[op.start_pos ..]`) with zero MTP KV gaps!
                if (k_i == 0) {
                    sl.draft_kv_valid = false;
                }

                sl.cur_pos           = op.start_pos + n_state_commit;
                out.new_pos          = sl.cur_pos;
                out.pages_allocated  = sl.num_qsa_pages;
                res.decode_tokens_emitted += out.n_emitted;
                if (k_i > 0) {
                    res.spec_drafted  += k_i;
                    res.spec_accepted += std::max<int>(0, std::min({accepted_k, k_i, n_state_commit - 1}));
                }

                seq_n_commit[static_cast<size_t>(r)]        = n_state_commit;
                want_drafter_ingest[static_cast<size_t>(r)] = ingest_ok && op.allow_spec && !sl.use_pen && !out.hit_eos &&
                                                              (sl.pending_wrap_pos >= sl.pending_wrap_ids.size());
                spec_outs[static_cast<size_t>(r)]           = std::move(out);
            }

            // 6) Selective Post-Verify Target State Commit (Graphed GDN S+conv, PLE conv+history, QSA idx_k_raw+paged K_idx)
            engine->commit_batched_spec_state(
                n_dec, seq_n_commit.data(), meta, flat_toks.data(),
                kv_desc, slab_desc_, slot_ple_histories_.data());

            // 7) Post-Verify Batched DMTP + MTP-T1 Ingest (`n_ingest <= 64`, including 1-step warm-in for cold slots)
            // Atomic combined headroom check for `(scratch_bytes + 4096ULL + needed_dmtp_slab_bytes)` BEFORE
            // acquiring KV slabs or allocating drafter scratch so their sum can NEVER exceed VRAM budget!
            std::array<q4::DmtpBatchIngestSeq, q4_batch::kQwen4BatchMaxSlots> ingest_seqs{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> ingest_slot_ids{};
            int n_ingest = 0;
            int n_cold_ingest = 0;
            int n_warm_ingest = 0;
            for (int r = 0; r < n_dec; ++r) {
                if (!want_drafter_ingest[static_cast<size_t>(r)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                if (sl.dmtp_kv_slot < 0) ++n_cold_ingest;
                else                     ++n_warm_ingest;
            }
            const size_t needed_sc = ((drafter_dmtp->batch_scratch_bytes() == 0ULL)
                ? (drafter_dmtp->estimate_batch_scratch_bytes() + 4096ULL) : 0ULL)
                + q4::dmtp_wide_batch_estimate_bytes(*drafter_dmtp, qwen4_batch_spec_max_slots_);
            const int min_slabs_needed = (n_warm_ingest == 0 && n_cold_ingest > 0) ? 1 : 0;
            const size_t min_combined  = needed_sc + estimate_needed_dmtp_slab_bytes_locked(min_slabs_needed);
            const bool min_over_el     = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                         ((batch_vmm_committed_bytes() + min_combined) > batch_caps_.dynamic_vram_budget_bytes);
            bool ingest_sc_ok = (n_warm_ingest + n_cold_ingest > 0) &&
                                !min_over_el && check_unified_vram_headroom_locked(min_combined);
            if (ingest_sc_ok) {
                for (int r = 0; r < n_dec; ++r) {
                    if (!want_drafter_ingest[static_cast<size_t>(r)]) continue;
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                    if (!try_acquire_slot_dmtp_kv_locked(sl, needed_sc)) {
                        sl.draft_kv_valid = false;
                        continue;
                    }
                    if (!sl.draft_kv_valid) {
                        sl.draft_kv_pos_base = op.start_pos;
                        sl.draft_kv_len      = 0;
                        sl.mtp_kv_pos_base   = op.start_pos;
                        sl.mtp_kv_len        = 0;
                    }
                    q4::DmtpBatchIngestSeq isq{};
                    isq.kv_slot   = sl.dmtp_kv_slot;
                    isq.row_start = meta.seq_row_start[r];
                    isq.n_commit  = seq_n_commit[static_cast<size_t>(r)];
                    isq.start_pos = op.start_pos;
                    const auto& out_r = spec_outs[static_cast<size_t>(r)];
                    for (int j = 0; j + 1 < isq.n_commit && j < out_r.n_emitted && j < 8; ++j) {
                        isq.emitted_toks[j] = out_r.emitted_tokens[j];
                    }
                    ingest_slot_ids[static_cast<size_t>(n_ingest)] = op.slot_id;
                    ingest_seqs[static_cast<size_t>(n_ingest++)]   = isq;
                }
                if (n_ingest > 0) {
                    if (dmtp_kv_slab_ptrs_dirty_) {
                        OPTC_CK(dmtp_kv_slab_.sync_slot_ptrs_to_device(engine->st_main)
                                ? cudaSuccess : cudaErrorUnknown);
                        dmtp_kv_slab_ptrs_dirty_ = false;
                    }
                    const int tap_T_stride = (engine->last_tap_T >= row_cur) ? engine->last_tap_T : row_cur;
                    const bool ingest_done = q4::dmtp_wide_ingest_batched(
                        *drafter_dmtp, engine->tap_buffer_device(), engine->last_layer_dX(), tap_T_stride,
                        dmtp_kv_desc_, ingest_seqs.data(), n_ingest, engine->st_main);
                    for (int ii = 0; ii < n_ingest; ++ii) {
                        auto& sl = batch_slots_[static_cast<size_t>(ingest_slot_ids[static_cast<size_t>(ii)])];
                        if (ingest_done) {
                            sl.draft_kv_len  += ingest_seqs[static_cast<size_t>(ii)].n_commit;
                            sl.mtp_kv_len    += std::max<int32_t>(0, ingest_seqs[static_cast<size_t>(ii)].n_commit - 1);
                            sl.draft_kv_valid = true;
                        } else {
                            sl.draft_kv_valid = false;
                        }
                    }
                }
            } else {
                for (int r = 0; r < n_dec; ++r) {
                    if (!want_drafter_ingest[static_cast<size_t>(r)]) continue;
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    batch_slots_[static_cast<size_t>(op.slot_id)].draft_kv_valid = false;
                }
            }

            // 8) Assemble `BatchStepResult` in exact `plan.seq_ops` order (preserving any Step-1 failed ops!)
            res.ok          = true;
            res.spec_rounds = (n_spec > 0) ? 1 : 0;
            res.slot_outputs.reserve(static_cast<size_t>(n_ops));
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> op_to_dec{};
            op_to_dec.fill(-1);
            for (int r = 0; r < n_dec; ++r) {
                op_to_dec[static_cast<size_t>(decode_op_indices[static_cast<size_t>(r)])] = r;
            }
            for (int i = 0; i < n_ops; ++i) {
                const auto& op = plan.seq_ops[static_cast<size_t>(i)];
                if (op.slot_id < 0) continue;
                const int dec_r = op_to_dec[static_cast<size_t>(i)];
                if (dec_r >= 0) {
                    res.slot_outputs.push_back(std::move(spec_outs[static_cast<size_t>(dec_r)]));
                } else {
                    BatchStepSlotOutput out{};
                    out.slot_id         = op.slot_id;
                    out.failed          = op_failed[static_cast<size_t>(i)];
                    out.error_msg       = op_err[static_cast<size_t>(i)];
                    if (op.slot_id < batch_max_slots_configured_) {
                        out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                    }
                    res.slot_outputs.push_back(std::move(out));
                }
            }
            populate_batch_pool_stats(res);
            res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            return res;
        }

        // Auto-evict batch-spec VRAM when concurrency exceeds effective spec max slots (0 B spec overhead!)
        if ((n_decode_ops > optc_batch_spec_effective_max_slots(batch_caps_) || n_decode_ops > eff_q4_spec_max_slots) &&
            plan.spec_draft_k == 0 &&
            (dmtp_kv_slot_mask_ != 0ULL || batch_spec_arena_bytes_() > 0ULL)) {
            evict_all_batch_spec_vram_locked(/*stream_already_synced=*/false);
        }

        // Sub-step 2A: Pure batched decode ops (CUDA-Graphed buckets {1,2,4,8,16,24,32,40,48,56,64})
        if (n_decode_ops > 0) {
            const int bucket_b = select_batch_graph_bucket(n_decode_ops);
            const int B = (bucket_b <= static_cast<int>(max_row_cap)) ? bucket_b : n_decode_ops;

            q4_batch::Qwen4BatchStepMetaDevice meta{};
            std::memset(&meta, 0, sizeof(meta));
            for (int r = 0; r < q4_batch::kQwen4BatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
            for (int s = 0; s < q4_batch::kQwen4BatchMaxSlots; ++s) {
                meta.seq_slot_id[s]  = -1;
                meta.emit_slot_id[s] = -1;
            }
            meta.n_rows = B;
            meta.n_seqs = 0;
            meta.n_emit = B;

            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> flat_toks{};
            std::array<q4_batch::Qwen4BatchSampleParamsDevice, q4_batch::kQwen4BatchMaxSlots> sp_rows{};
            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (tk < 0 || tk >= V) tk = 0;
                flat_toks[static_cast<size_t>(r)] = tk;
                meta.row_to_slot[r]  = op.slot_id;
                meta.row_pos[r]      = op.start_pos;
                meta.emit_row_idx[r] = r;
                meta.emit_slot_id[r] = op.slot_id;
                meta.emit_pos[r]     = op.start_pos;
                sp_rows[static_cast<size_t>(r)]     = sl.sample_params;
                sp_rows[static_cast<size_t>(r)].pos = op.start_pos;
            }
            for (int r = n_decode_ops; r < B; ++r) {
                flat_toks[static_cast<size_t>(r)] = 0;
                sp_rows[static_cast<size_t>(r)]   = q4_batch::Qwen4BatchSampleParamsDevice{};
            }

            std::vector<q4_batch::Qwen4SparsePenaltyEntry> pen_entries;
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots + 1> pen_row_offsets{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> pen_use_pen{};
            if (any_decode_pen) {
                pack_sparse_penalties_to_host(meta.emit_slot_id, B, pen_entries, pen_row_offsets, pen_use_pen);
            }

            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> dec_out{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> dec_lp_top_ks{};
            std::array<GpuTokenLogprobPod, q4_batch::kQwen4BatchMaxSlots> dec_lp_pods{};
            if (any_decode_logprobs) {
                dec_lp_top_ks.fill(-1);
                for (int r = 0; r < n_decode_ops; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    if (op.logprobs) {
                        dec_lp_top_ks[static_cast<size_t>(r)] =
                            std::max(0, std::min(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                    }
                }
            }
            FsmGpuMaskBuffer::BatchUpload dec_fsm_up{};
            if (any_decode_rf) {
                std::vector<JsonSchemaFsm*> row_fsms(static_cast<size_t>(B), nullptr);
                for (int r = 0; r < n_decode_ops; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    row_fsms[static_cast<size_t>(r)] = batch_slots_[static_cast<size_t>(op.slot_id)].fsm.get();
                }
                dec_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V, engine->st_main);
            }
            if (engine->thinkingless_loaded()) {
                std::array<float, q4_batch::kQwen4BatchMaxSlots> row_scales{};
                for (int r = 0; r < B; ++r) {
                    const int32_t rsid = meta.row_to_slot[r];
                    row_scales[static_cast<size_t>(r)] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
                }
                engine->upload_batch_thinkingless_scales(row_scales.data(), B);
            }
            engine->run_batched_decode_step(
                B, flat_toks.data(), meta, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(),
                kv_desc, slab_desc_, batch_kv_mode_,
                slot_ple_histories_.data(), dec_out.data(),
                any_decode_logprobs ? dec_lp_top_ks.data() : nullptr,
                any_decode_logprobs ? dec_lp_pods.data()   : nullptr,
                (dec_fsm_up.n_active_rows > 0) ? dec_fsm_up.d_masks : nullptr,
                dec_fsm_up.mask_row_stride,
                (dec_fsm_up.n_active_rows > 0) ? dec_fsm_up.d_active : nullptr);

            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                op_sampled_tok[static_cast<size_t>(op_i)]     = dec_out[static_cast<size_t>(r)];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (any_decode_logprobs && dec_lp_top_ks[static_cast<size_t>(r)] >= 0) {
                    op_logprob_pod[static_cast<size_t>(op_i)] = dec_lp_pods[static_cast<size_t>(r)];
                    op_has_logprob[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Sub-step 2B: Varlen prefill ops (`n_rows <= max_row_cap`)
        if (n_varlen_ops > 0) {
            q4_batch::Qwen4BatchStepMetaDevice meta{};
            std::memset(&meta, 0, sizeof(meta));
            for (int r = 0; r < q4_batch::kQwen4BatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
            for (int s = 0; s < q4_batch::kQwen4BatchMaxSlots; ++s) {
                meta.seq_slot_id[s]  = -1;
                meta.emit_slot_id[s] = -1;
            }

            std::vector<int32_t> flat_toks;
            flat_toks.reserve(static_cast<size_t>(std::max<int64_t>(1, varlen_rows)));
            std::array<q4_batch::Qwen4BatchSampleParamsDevice, q4_batch::kQwen4BatchMaxSlots> sp_rows{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> varlen_emit_op_i{};
            int row_cursor      = 0;
            int seq_cursor      = 0;
            int emit_cursor     = 0;
            int max_pos_in_step = 0;

            for (int vi = 0; vi < n_varlen_ops; ++vi) {
                const int op_i = varlen_op_indices[static_cast<size_t>(vi)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                meta.seq_slot_id[seq_cursor]   = op.slot_id;
                meta.seq_row_start[seq_cursor] = row_cursor;

                for (int k = 0; k < op.n_tokens; ++k) {
                    int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset + k)];
                    if (tk < 0 || tk >= V) tk = 0;
                    flat_toks.push_back(tk);
                    const int32_t p = op.start_pos + k;
                    meta.row_to_slot[row_cursor] = op.slot_id;
                    meta.row_pos[row_cursor]     = p;
                    if (p > max_pos_in_step) max_pos_in_step = p;
                    ++row_cursor;
                }

                if (op.emit_logits) {
                    const int last_row = row_cursor - 1;
                    meta.emit_row_idx[emit_cursor] = last_row;
                    meta.emit_slot_id[emit_cursor] = op.slot_id;
                    meta.emit_pos[emit_cursor]     = meta.row_pos[last_row];
                    sp_rows[static_cast<size_t>(emit_cursor)]     = sl.sample_params;
                    sp_rows[static_cast<size_t>(emit_cursor)].pos = meta.row_pos[last_row];
                    varlen_emit_op_i[static_cast<size_t>(emit_cursor)] = op_i;
                    ++emit_cursor;
                }
                ++seq_cursor;
            }
            meta.seq_row_start[seq_cursor] = row_cursor;
            meta.n_rows = row_cursor;
            meta.n_seqs = seq_cursor;
            meta.n_emit = emit_cursor;

            std::vector<q4_batch::Qwen4SparsePenaltyEntry> pen_entries;
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots + 1> pen_row_offsets{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> pen_use_pen{};
            if (emit_cursor > 0) {
                pack_sparse_penalties_to_host(meta.emit_slot_id, emit_cursor, pen_entries, pen_row_offsets, pen_use_pen);
            }

            void* single_seq_slot_ptr =
                (seq_cursor == 1 && meta.seq_slot_id[0] >= 0 &&
                 meta.seq_row_start[0] == 0 && meta.seq_row_start[1] == row_cursor &&
                 state_slab_.is_valid())
                    ? state_slab_.slot_ptr(meta.seq_slot_id[0])
                    : nullptr;

            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> varlen_out{};
            std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> varlen_lp_top_ks{};
            std::array<GpuTokenLogprobPod, q4_batch::kQwen4BatchMaxSlots> varlen_lp_pods{};
            bool any_varlen_logprobs = false;
            if (emit_cursor > 0) {
                varlen_lp_top_ks.fill(-1);
                for (int e = 0; e < emit_cursor; ++e) {
                    const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    if (op.logprobs) {
                        varlen_lp_top_ks[static_cast<size_t>(e)] =
                            std::max(0, std::min(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                        any_varlen_logprobs = true;
                    }
                }
            }
            FsmGpuMaskBuffer::BatchUpload varlen_fsm_up{};
            if (emit_cursor > 0) {
                bool any_varlen_rf = false;
                for (int e = 0; e < emit_cursor; ++e) {
                    const int32_t esid = meta.emit_slot_id[e];
                    if (esid >= 0 && batch_slots_[static_cast<size_t>(esid)].fsm != nullptr) {
                        any_varlen_rf = true;
                        break;
                    }
                }
                if (any_varlen_rf) {
                    std::vector<JsonSchemaFsm*> row_fsms(static_cast<size_t>(emit_cursor), nullptr);
                    for (int e = 0; e < emit_cursor; ++e) {
                        const int32_t esid = meta.emit_slot_id[e];
                        if (esid >= 0) row_fsms[static_cast<size_t>(e)] = batch_slots_[static_cast<size_t>(esid)].fsm.get();
                    }
                    varlen_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V, engine->st_main);
                }
            }
            if (engine->thinkingless_loaded()) {
                std::vector<float> row_scales(static_cast<size_t>(row_cursor), 0.0f);
                for (int r = 0; r < row_cursor; ++r) {
                    const int32_t rsid = meta.row_to_slot[r];
                    row_scales[static_cast<size_t>(r)] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
                }
                engine->upload_batch_thinkingless_scales(row_scales.data(), row_cursor);
            }
            engine->run_batched_varlen_step(
                row_cursor, seq_cursor, emit_cursor, max_pos_in_step,
                flat_toks.data(), meta, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(),
                kv_desc, slab_desc_, batch_kv_mode_,
                slot_ple_histories_.data(), varlen_out.data(),
                single_seq_slot_ptr,
                any_varlen_logprobs ? varlen_lp_top_ks.data() : nullptr,
                any_varlen_logprobs ? varlen_lp_pods.data()   : nullptr,
                (varlen_fsm_up.n_active_rows > 0) ? varlen_fsm_up.d_masks : nullptr,
                varlen_fsm_up.mask_row_stride,
                (varlen_fsm_up.n_active_rows > 0) ? varlen_fsm_up.d_active : nullptr);

            for (int e = 0; e < emit_cursor; ++e) {
                const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                op_sampled_tok[static_cast<size_t>(op_i)]     = varlen_out[static_cast<size_t>(e)];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (any_varlen_logprobs && varlen_lp_top_ks[static_cast<size_t>(e)] >= 0) {
                    op_logprob_pod[static_cast<size_t>(op_i)] = varlen_lp_pods[static_cast<size_t>(e)];
                    op_has_logprob[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Step 3: Update per-slot state, register newly completed 512-token CoW prefix blocks + GDN/PLE snapshots,
        // and emit raw tokens (NO runner-side stop suppression — BatchScheduler + OptcHttpServer own stop strings!).
        res.ok = true;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;

            BatchStepSlotOutput out{};
            out.slot_id = op.slot_id;
            if (op_failed[static_cast<size_t>(i)]) {
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                if (op.slot_id < batch_max_slots_configured_) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                }
                res.slot_outputs.push_back(std::move(out));
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            // Only invalidate `draft_kv_valid` for ops that actually executed in `plan.seq_ops` (advancing `cur_pos`
            // without tap ingest); parked decode slots NOT in `plan.seq_ops` preserve their warm `draft_kv_valid`!
            sl.draft_kv_valid     = false;
            const int32_t new_pos = op.start_pos + op.n_tokens;
            sl.cur_pos            = new_pos;
            out.new_pos           = new_pos;
            out.pages_allocated   = sl.num_qsa_pages;

            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid() && !sl.prompt_tokens.empty()) {
                    const int32_t max_reg_blocks = (sl.prompt_n > 1) ? ((sl.prompt_n - 1) / kKvPageTokens) : 0;
                    const int32_t done_blocks    = std::min(max_reg_blocks, new_pos / kKvPageTokens);
                    if (done_blocks > sl.hashed_blocks) {
                        const auto bt = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                        uint64_t h    = sl.last_block_hash;
                        int32_t new_hashed_blocks = sl.hashed_blocks;
                        uint64_t new_last_hash    = sl.last_block_hash;
                        for (int32_t b = sl.hashed_blocks; b < done_blocks; ++b) {
                            const int32_t* blk_toks =
                                sl.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                            h = hash_kv_prefix_block(h, blk_toks, kKvPageTokens);
                            const int32_t blk_end = (b + 1) * kKvPageTokens;
                            if (static_cast<size_t>(b) < bt.size() && bt[static_cast<size_t>(b)] >= 0) {
                                // Capture GDN+PLE snapshots every 512 tok up to 4096, then every 4096 tok
                                // while still registering all intermediate 512-tok KV prefix blocks so long
                                // suffixes never stall on redundant D2H copies or self-evict shared prompts.
                                const bool want_gdn = (blk_end <= 4096) || ((blk_end % 4096) == 0);
                                if (want_gdn && new_pos == blk_end &&
                                    lookup_cow_gdn_entry_locked(h, blk_end) == nullptr) {
                                    (void)capture_cow_gdn_entry_locked(
                                        op.slot_id, h, blk_end,
                                        slot_ple_histories_[static_cast<size_t>(op.slot_id)]);
                                }
                                if (qsa_kv_pool_.register_prefix_block(
                                        bt[static_cast<size_t>(b)], h, blk_toks, kKvPageTokens)) {
                                    sl.registered_blocks = std::max(sl.registered_blocks, b + 1);
                                }
                                new_hashed_blocks = b + 1;
                                new_last_hash     = h;
                            }
                        }
                        sl.hashed_blocks   = new_hashed_blocks;
                        sl.last_block_hash = new_last_hash;
                        if (sl.hashed_blocks >= max_reg_blocks) {
                            sl.prompt_tokens.clear();
                            sl.prompt_tokens.shrink_to_fit();
                        }
                    }
                }
            }

            if (op.emit_logits && op_has_sampled_tok[static_cast<size_t>(i)]) {
                const bool is_synthetic_mini_b = (engine->rt.shape.n_layers == 4 && V <= 1024);
                auto arm_slot_think_wrap = [&]() {
                    sl.pending_wrap_ids.resize(think_wrap_raw_ids.size());
                    for (size_t wi = 0; wi < think_wrap_raw_ids.size(); ++wi) {
                        int32_t wtid = think_wrap_raw_ids[wi];
                        if (wtid < 0 || wtid >= V) {
                            wtid = is_synthetic_mini_b ? (((wtid % V) + V) % V) : 0;
                        }
                        sl.pending_wrap_ids[wi] = wtid;
                    }
                    sl.pending_wrap_pos = 0;
                    sl.wrap_triggered   = true;
                    sl.in_think         = false;
                    sl.think_tail_text.clear();
                    sl.think_gen_ids.clear();
                };
                auto update_slot_think_closed = [&](int32_t tid_chk) {
                    if (!sl.in_think) return;
                    if (think_end_tok >= 0) {
                        if (tid_chk == think_end_tok) {
                            sl.in_think = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        }
                        return;
                    }
                    const std::string piece = tok_->decode_token(tid_chk);
                    if (!piece.empty()) {
                        sl.think_tail_text += piece;
                        if (!think_close_tag_.empty() &&
                            sl.think_tail_text.find(think_close_tag_) != std::string::npos) {
                            sl.in_think = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        } else if (sl.think_tail_text.size() > 64) {
                            sl.think_tail_text.erase(0, sl.think_tail_text.size() - 32);
                        }
                    }
                };

                auto append_emitted_logprob = [&](int32_t emitted_tok) {
                    if (!op.logprobs) return;
                    GpuTokenLogprobPod pod{};
                    if (op_has_logprob[static_cast<size_t>(i)]) {
                        pod = op_logprob_pod[static_cast<size_t>(i)];
                        if (pod.chosen_id != emitted_tok) {
                            float found_lp = -100.0f;
                            const int tk = std::max(0, std::min(static_cast<int>(pod.top_k), kMaxTopLogprobs));
                            for (int j = 0; j < tk; ++j) {
                                if (pod.top_ids[j] == emitted_tok) {
                                    found_lp = pod.top_logprobs[j];
                                    break;
                                }
                            }
                            pod.chosen_id      = emitted_tok;
                            pod.chosen_logprob = found_lp;
                        }
                    } else {
                        pod.chosen_id      = emitted_tok;
                        pod.chosen_logprob = -100.0f;
                        pod.top_k          = 0;
                    }
                    out.emitted_logprobs.push_back(pod);
                };

                if (sl.pending_wrap_pos < sl.pending_wrap_ids.size()) {
                    // Drain forced `<think>` wrap-up tokens one per decode step so each token is ingested
                    // through QSA KV, GDN S/conv, and PLE history before resuming real answer sampling!
                    const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                    if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                        sl.pending_wrap_ids.clear();
                        sl.pending_wrap_pos = 0;
                    }
                    out.n_emitted         = 1;
                    out.emitted_tokens[0] = wtok;
                    out.hit_eos           = false;
                    append_emitted_logprob(wtok);
                    sl.gen_n             += 1;
                    res.decode_tokens_emitted += 1;
                    if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                    if (sl.use_pen) {
                        sl.pen_counts[wtok] += 1;
                    }
                } else {
                    const int32_t tok = op_sampled_tok[static_cast<size_t>(i)];
                    const bool is_eos = (tok < 0 || tok >= V || is_eos_token(tok, V));
                    const int wrap_sz = static_cast<int>(think_wrap_raw_ids.size());
                    const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                          (wrap_sz > 0) &&
                                          (sl.gen_n + wrap_sz < sl.max_gen) &&
                                          (new_pos + wrap_sz + 2 < engine->max_seq_cap);
                    if (is_eos && can_wrap) {
                        // Match solo `wrap_from_eos`: force `</think>` wrap instead of returning an empty answer!
                        arm_slot_think_wrap();
                        const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                        if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                            sl.pending_wrap_ids.clear();
                            sl.pending_wrap_pos = 0;
                        }
                        out.n_emitted         = 1;
                        out.emitted_tokens[0] = wtok;
                        out.hit_eos           = false;
                        append_emitted_logprob(wtok);
                        sl.gen_n             += 1;
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                        if (sl.use_pen) {
                            sl.pen_counts[wtok] += 1;
                        }
                    } else if (is_eos) {
                        out.n_emitted = 0;
                        out.hit_eos   = true;
                    } else {
                        out.n_emitted         = 1;
                        out.emitted_tokens[0] = tok;
                        out.hit_eos           = false;
                        append_emitted_logprob(tok);
                        sl.gen_n             += 1;
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) (void)sl.fsm->advance_token(tok);
                        if (sl.use_pen) {
                            sl.pen_counts[tok] += 1;
                        }
                        if (sl.in_think) {
                            update_slot_think_closed(tok);
                            if (sl.in_think) {
                                sl.think_gen_ids.push_back(tok);
                                if (sl.think_gen_ids.size() > 1024ULL) {
                                    sl.think_gen_ids.erase(
                                        sl.think_gen_ids.begin(),
                                        sl.think_gen_ids.begin() + static_cast<ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                }
                                const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                            (wrap_sz > 0) &&
                                                            (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                            (new_pos + wrap_sz + 2 < engine->max_seq_cap);
                                if (can_wrap_after &&
                                    (sl.gen_n >= sl.think_budget ||
                                     detect_thinking_loop(sl.think_gen_ids, thinking_loop_tokens))) {
                                    arm_slot_think_wrap();
                                }
                            }
                        }
                    }
                }
            }
            res.slot_outputs.push_back(std::move(out));
        }

        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return res;
    }

    void signal_solo_promote() noexcept override {
        solo_promote_requested_.store(true, std::memory_order_seq_cst);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // PLE Deadlock Guard: ONLY signal `host_cancel = kCancelPromoteToBatch (2)`; NEVER touch `ple_ready_seq`!
        if (engine) {
            engine->signal_chain_promote_cancel();
        }
        if (dmtp_spec_while.h_io != nullptr) {
            int32_t expected = 0;
            std::atomic_ref<int32_t>(dmtp_spec_while.h_io->host_cancel)
                .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
    }

    bool try_promote_solo(SoloPromoteHandoff& out_handoff) override {
        std::lock_guard<std::mutex> lk(eng_mu);
        clear_solo_promote_cancel();
        if (!batch_ready_ || !engine || !solo_promoted_pending_) {
            return false;
        }

        engine->wait_pending_commit_on(engine->st_main);
        if (engine->st_main) {
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
        }

        const int32_t committed_pos = pending_solo_handoff_.committed_pos;
        const int32_t n_pages = (slab_info_.n_qsa_layers > 0 && committed_pos > 0)
            ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens)
            : 0;

        if (!can_solo_promote_fit(committed_pos)) {
            solo_promoted_pending_ = false;
            return false;
        }
        if (slab_info_.n_qsa_layers > 0 && n_pages > ((engine->max_seq_cap + kKvPageTokens - 1) / kKvPageTokens)) {
            solo_promoted_pending_ = false;
            return false;
        }

        engine->init_batch_engine_scratch();
        if (mid_edit_active_) engine->mid_edit_clear();

        // Acquire Slot[0] in `state_slab_` (zero-copy aliased to `solo_recurrent_slab_base_` -> 0 B copied!).
        if (state_slab_.is_valid()) {
            void* slot0_ptr = nullptr;
            if (!state_slab_.acquire_slot(0, slot0_ptr, /*zero_on_acquire=*/false)) {
                solo_promoted_pending_ = false;
                return false;
            }
            state_slab_ptrs_dirty_ = true;
        }

        uint64_t lease_id = 0ULL;
        if (slab_info_.n_qsa_layers > 0 && n_pages > 0) {
            if (!ensure_kv_commit_headroom_locked(n_pages)) {
                if (state_slab_.is_valid()) {
                    state_slab_.release_slot(0);
                    state_slab_ptrs_dirty_ = true;
                }
                solo_promoted_pending_ = false;
                return false;
            }
            if (!qsa_kv_pool_.try_reserve_lease(0, n_pages, lease_id)) {
                if (state_slab_.is_valid()) {
                    state_slab_.release_slot(0);
                    state_slab_ptrs_dirty_ = true;
                }
                solo_promoted_pending_ = false;
                return false;
            }
            std::vector<int32_t> alloc_pages;
            if (!qsa_kv_pool_.alloc_pages_for_slot(0, n_pages, alloc_pages, lease_id)) {
                qsa_kv_pool_.release_lease(lease_id);
                if (state_slab_.is_valid()) {
                    state_slab_.release_slot(0);
                    state_slab_ptrs_dirty_ = true;
                }
                solo_promoted_pending_ = false;
                return false;
            }
            OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(0, engine->st_main) ? cudaSuccess : cudaErrorUnknown);
        }
        if (state_slab_ptrs_dirty_ && state_slab_.is_valid()) {
            OPTC_CK(state_slab_.sync_slot_ptrs_to_device(engine->st_main) ? cudaSuccess : cudaErrorUnknown);
            state_slab_ptrs_dirty_ = false;
        }

        // Migrate solo QSA KV + Indexer K + K4V4 tail + partial idx_k_raw (and FP16 GDN S + conv + PLE when Q-D1 active) -> Slot[0],
        // then trim solo VMM KV to 0!
        if ((slab_desc_.gdn_s_fp16 != 0) ||
            (slab_info_.n_qsa_layers > 0 && committed_pos > 0 && qsa_kv_pool_.is_valid())) {
            const auto kv_desc = qsa_kv_pool_.is_valid()
                ? to_qwen4_kv_desc(qsa_kv_pool_.device_view())
                : q4_batch::Qwen4BatchQsaKvDesc{};
            engine->migrate_solo_qsa_kv_to_slot0(kv_desc, slab_desc_, batch_kv_mode_, committed_pos);
        } else if (engine->st_main) {
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
        }

        (void)engine->trim_solo_vmm_kv_to_zero();

        auto& sl = batch_slots_[0];
        sl.reset();
        sl.active             = true;
        sl.slot_id            = 0;
        sl.prompt_n           = pending_solo_handoff_.prompt_tokens;
        sl.cur_pos            = committed_pos;
        sl.num_qsa_pages      = n_pages;
        sl.lease_id           = lease_id;
        sl.lease_reserved     = n_pages;
        sl.lease_materialized = n_pages;
        sl.hashed_blocks      = 0;
        sl.registered_blocks  = 0;
        sl.last_block_hash    = engine->active_steering_salt();
        sl.tl_scale           = engine->solo_thinkingless_scale();
        sl.steering_salt      = engine->active_steering_salt();
        sl.sample_params      = pending_solo_sp_;
        sl.use_pen            = pending_solo_use_pen_;
        sl.pen_counts         = std::move(pending_solo_pen_counts_);
        sl.use_think_wrap     = pending_solo_think_.use_think_wrap;
        sl.in_think           = pending_solo_think_.in_think;
        sl.wrap_triggered     = pending_solo_think_.wrap_triggered;
        sl.max_gen            = pending_solo_think_.max_gen;
        sl.gen_n              = pending_solo_think_.gen_n;
        sl.think_budget       = pending_solo_think_.think_budget;
        sl.think_tail_text    = std::move(pending_solo_think_.think_tail_text);
        sl.think_gen_ids      = std::move(pending_solo_think_.think_gen_ids);
        sl.draft_kv_valid     = false;
        pending_solo_think_.reset();
        pending_solo_used_dmtp_     = false;
        pending_solo_dmtp_pos_base_ = 0;
        pending_solo_dmtp_kv_len_   = 0;
        pending_solo_mtp_kv_len_    = 0;
        slot_ple_histories_[0] = pending_solo_ple_history_;

        out_handoff            = std::move(pending_solo_handoff_);
        solo_promoted_pending_ = false;
        return true;
    }

    bool try_demote_to_solo(int32_t surviving_slot) override {
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!batch_ready_ || !engine || surviving_slot < 0 || surviving_slot >= batch_max_slots_configured_) {
            return false;
        }
        if (!batch_slots_[static_cast<size_t>(surviving_slot)].active) {
            return false;
        }
        // Keep `surviving_slot` live for subsequent `submit_batch_step()` while trimming unused VMM tails.
        // Preserve `surviving_slot`'s warm DMTP KV slab when batch speculation stays active for c=1 drain
        // (`release_batch_slot_locked` reclaims all batch-spec VRAM once the last slot completes -> 0 B idle!).
        if (engine->st_main) {
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
        }
        const auto& surv_sl = batch_slots_[static_cast<size_t>(surviving_slot)];
        const bool keep_surv_spec =
            (compute_adaptive_batch_spec_k(batch_caps_, 1, 0, 1) > 0) &&
            (surv_sl.dmtp_kv_slot >= 0) &&
            !surv_sl.use_pen && !surv_sl.fsm;
        if (keep_surv_spec) {
            if (dmtp_kv_slab_.is_valid()) {
                (void)dmtp_kv_slab_.trim_unused_tail();
            }
        } else {
            evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
        }
        if (qsa_kv_pool_.is_valid()) {
            (void)qsa_kv_pool_.trim_unused_vmm_tail();
        }
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        return true;
    }

    size_t batch_committed_slab_bytes() const noexcept override {
        // Exclude evictable DMTP KV slab + batch-spec scratch from scheduler admission accounting
        // (still tracked in `batch_vmm_committed_bytes()` for GPU OOM guards and evicted on KV growth).
        return state_slab_.is_valid() ? state_slab_.committed_bytes() : 0ULL;
    }

    size_t batch_pinned_kv_bytes() const noexcept override {
        return (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid())
            ? qsa_kv_pool_.pinned_active_vmm_bytes()
            : 0ULL;
    }

    bool extract_embed_rows_bf16(
        const std::vector<int32_t>& token_ids,
        int& hidden_size_out,
        std::vector<uint16_t>& out_bf16,
        std::string& err_out) override
    {
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!engine || engine->embed_tokens == nullptr) {
            err_out = "Qwen4Runner: embed_tokens not resident on GPU (disable --vocab-block for tap extraction)";
            return false;
        }
        const int H = engine->rt.shape.hidden_size;
        const int V = engine->rt.shape.vocab_size;
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V) {
                err_out = "Qwen4Runner: token_id out of range in embed-rows";
                return false;
            }
        }
        hidden_size_out = H;
        out_bf16.resize(token_ids.size() * static_cast<size_t>(H));
        for (size_t i = 0; i < token_ids.size(); ++i) {
            const int32_t tid = token_ids[i];
            OPTC_CK(cudaMemcpyAsync(
                out_bf16.data() + i * static_cast<size_t>(H),
                engine->embed_tokens + static_cast<size_t>(tid) * static_cast<size_t>(H),
                static_cast<size_t>(H) * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, engine->st_main));
        }
        OPTC_CK(cudaStreamSynchronize(engine->st_main));
        return true;
    }

    TapExtractResult extract_hidden_taps_bf16(
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& anchor_positions,
        const std::vector<int>& tap_layers_override,
        const std::string& tap_mode_override) override
    {
        TapExtractResult res;
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!engine) {
            res.error = "Qwen4Runner: engine not initialized";
            return res;
        }
        const int T = static_cast<int>(token_ids.size());
        const int H = engine->rt.shape.hidden_size;
        const int V = engine->rt.shape.vocab_size;
        const int L = engine->rt.shape.n_layers;
        if (T <= 0 || T > engine->max_seq_cap) {
            res.error = "Qwen4Runner: token_ids length out of range [1, max_ctx]";
            return res;
        }
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V) { res.error = "Qwen4Runner: token_id out of vocab range"; return res; }
        }
        for (int32_t ap : anchor_positions) {
            if (ap < 0 || ap >= T) { res.error = "Qwen4Runner: anchor_position out of [0, T-1]"; return res; }
        }

        const bool use_custom_all_layer =
            (!tap_layers_override.empty() && tap_layers_override.size() != 5) ||
            (!tap_mode_override.empty() && tap_mode_override != "attn_gr");
        if (use_custom_all_layer) {
            std::vector<int> eff_vec = tap_layers_override;
            if (eff_vec.empty()) {
                eff_vec = {19, 24, 29, 34, 39};
            }
            if (drafter_dmtp) {
                drafter_dmtp->sync_ckpt_host();
            }
            res.n_anchors   = static_cast<int>(anchor_positions.size());
            res.n_taps      = static_cast<int>(eff_vec.size());
            res.hidden_size = H;
            if (!engine->extract_custom_taps_bf16(
                    token_ids, anchor_positions, eff_vec, tap_mode_override,
                    res.anchor_taps_bf16, res.anchor_hidden_bf16, res.error)) {
                res.anchor_taps_bf16.clear();
                res.anchor_hidden_bf16.clear();
            }
            return res;
        }

        std::array<int, 5> eff_layers = {19, 24, 29, 34, 39};
        if (!tap_layers_override.empty()) {
            if (tap_layers_override.size() != 5) {
                res.error = "Qwen4Runner: tap_layers_override must contain exactly 5 layer indices";
                return res;
            }
            for (int i = 0; i < 5; ++i) {
                if (tap_layers_override[static_cast<size_t>(i)] < 0 || tap_layers_override[static_cast<size_t>(i)] >= L) {
                    res.error = "Qwen4Runner: tap_layers_override index out of [0, n_layers-1]";
                    return res;
                }
                eff_layers[static_cast<size_t>(i)] = tap_layers_override[static_cast<size_t>(i)];
            }
        }
        if (!tap_mode_override.empty() && tap_mode_override != "attn_gr") {
            res.error = "Qwen4Runner: only tap_mode='attn_gr' supports full multi-row prefill tap capture";
            return res;
        }

        if (drafter_dmtp) {
            drafter_dmtp->sync_ckpt_host();
        }
        engine->wait_prefix_d2h_host();
        const int chunk_cap = (std::min)(512, (std::max)(1, engine->max_batch_cap));
        if (engine->dTapBuf == nullptr || engine->tap_buf_cap < chunk_cap) {
            engine->enable_drafter_taps(chunk_cap);
        }
        const auto saved_layers = engine->tap_layers;
        const bool saved_all    = engine->tap_capture_all_prefill;
        const int  saved_tail   = engine->tap_capture_tail_n;
        const bool changed_cfg  = (saved_layers != eff_layers);
        struct TapGuard {
            q4::EngineProxy* eng;
            OptcDmtpDrafter* dmtp;
            std::array<int, 5> layers;
            bool all_pf;
            int tail_n;
            bool restore_cfg;
            ~TapGuard() {
                if (dmtp) dmtp->sync_ckpt_host_nothrow();
                if (eng) {
                    eng->wait_prefix_d2h_host_nothrow();
                    (void)cudaStreamSynchronize(eng->st_main);
                    eng->reset_state();
                    eng->tap_capture_all_prefill = all_pf;
                    eng->tap_capture_tail_n = tail_n;
                    if (restore_cfg) {
                        eng->set_tap_config(layers, /*attn_gr=*/true);
                    }
                }
            }
        } guard{engine.get(), drafter_dmtp.get(), saved_layers, saved_all, saved_tail, changed_cfg};

        if (changed_cfg) {
            engine->set_tap_config(eff_layers, /*attn_gr=*/true);
        }
        engine->tap_capture_all_prefill = true;
        engine->tap_capture_tail_n = 0;
        engine->reset_state();
        engine->reset_token_counts();

        const int n_anchors = static_cast<int>(anchor_positions.size());
        res.n_anchors = n_anchors;
        res.n_taps = 5;
        res.hidden_size = H;
        res.anchor_taps_bf16.resize(static_cast<size_t>(n_anchors) * 5ULL * static_cast<size_t>(H));
        res.anchor_hidden_bf16.resize(static_cast<size_t>(n_anchors) * static_cast<size_t>(H));

        const int eff_chunk = (std::min)(chunk_cap, (std::max)(1, engine->tap_buf_cap));
        for (int off = 0; off < T; off += eff_chunk) {
            const int len = (std::min)(eff_chunk, T - off);
            std::vector<int32_t> chunk_ids(token_ids.begin() + off, token_ids.begin() + off + len);
            (void)engine->prefill_tokens(chunk_ids, /*skip_head=*/true);
            const int tap_T = engine->last_tap_T;
            std::vector<int> chunk_anchors;
            for (int ai = 0; ai < n_anchors; ++ai) {
                const int ap = anchor_positions[static_cast<size_t>(ai)];
                if (ap < off || ap >= off + len) continue;
                if ((ap - off) >= tap_T) {
                    res.error = "Qwen4Runner: dTapBuf last_tap_T smaller than chunk anchor row";
                    return res;
                }
                chunk_anchors.push_back(ai);
            }
            if (!chunk_anchors.empty()) {
                for (int ai : chunk_anchors) {
                    const int r = anchor_positions[static_cast<size_t>(ai)] - off;
                    for (int tp = 0; tp < 5; ++tp) {
                        const __nv_bfloat16* src = engine->dTapBuf +
                            (static_cast<size_t>(tp) * static_cast<size_t>(tap_T) + static_cast<size_t>(r)) * static_cast<size_t>(H);
                        uint16_t* dst = res.anchor_taps_bf16.data() +
                            (static_cast<size_t>(ai) * 5ULL + static_cast<size_t>(tp)) * static_cast<size_t>(H);
                        OPTC_CK(cudaMemcpyAsync(dst, src, static_cast<size_t>(H) * sizeof(uint16_t),
                                                cudaMemcpyDeviceToHost, engine->st_main));
                    }
                }
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                for (int ai : chunk_anchors) {
                    const uint16_t* last_tap = res.anchor_taps_bf16.data() +
                        (static_cast<size_t>(ai) * 5ULL + 4ULL) * static_cast<size_t>(H);
                    std::memcpy(
                        res.anchor_hidden_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(H),
                        last_tap,
                        static_cast<size_t>(H) * sizeof(uint16_t));
                }
            }
        }
        return res;
    }

private:
    int32_t batch_ple_eos_id() const noexcept {
        if (engine && engine->host_ple && engine->host_ple->is_loaded()) {
            return engine->host_ple->params().eos;
        }
        return kQwen4EosToken;
    }

    void clear_solo_promote_cancel() noexcept {
        solo_promote_requested_.store(false, std::memory_order_release);
        if (engine) {
            engine->clear_chain_promote_cancel();
        }
        if (dmtp_spec_while.h_io != nullptr) {
            int32_t expected = kCancelPromoteToBatch;
            std::atomic_ref<int32_t>(dmtp_spec_while.h_io->host_cancel)
                .compare_exchange_strong(expected, kCancelNone,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
    }

    int32_t qwen4_effective_batch_spec_max_slots_() const noexcept {
        if (!optc_batch_spec_is_active_for_caps(batch_caps_)) return 0;
        return std::min<int32_t>(qwen4_batch_spec_max_slots_, batch_max_slots_configured_);
    }

    size_t batch_spec_arena_bytes_() const noexcept {
        size_t tot = 0ULL;
        if (drafter_dmtp) {
            tot += drafter_dmtp->batch_scratch_bytes();
            tot += q4::dmtp_wide_batch_scratch_bytes(*drafter_dmtp);
        }
        if (engine) tot += engine->batch_spec_scratch_bytes();
        return tot;
    }

    size_t batch_vmm_committed_bytes() const noexcept {
        size_t tot = 0;
        if (qsa_kv_pool_.is_valid())  tot += qsa_kv_pool_.stats().committed_bytes;
        if (state_slab_.is_valid())   tot += state_slab_.stats().committed_bytes;
        if (dmtp_kv_slab_.is_valid()) tot += dmtp_kv_slab_.stats().committed_bytes;
        tot += batch_spec_arena_bytes_();
        return tot;
    }

    void release_slot_dmtp_kv_locked(Qwen4BatchSlotState& sl) noexcept {
        if (sl.dmtp_kv_slot >= 0 && sl.dmtp_kv_slot < qwen4_batch_spec_max_slots_) {
            if (dmtp_kv_slab_.is_valid()) {
                dmtp_kv_slab_.release_slot(sl.dmtp_kv_slot);
                dmtp_kv_slab_ptrs_dirty_ = true;
            }
            dmtp_kv_slot_mask_ &= ~(1ULL << static_cast<unsigned>(sl.dmtp_kv_slot));
        }
        sl.dmtp_kv_slot      = -1;
        sl.draft_kv_valid    = false;
        sl.draft_kv_pos_base = 0;
        sl.draft_kv_len      = 0;
        sl.mtp_kv_pos_base   = 0;
        sl.mtp_kv_len        = 0;
    }

    size_t estimate_engine_batch_spec_scratch_bytes_locked(int need_T = q4::kDmtpBatchMaxDraftT) const noexcept {
        if (!engine) return 0ULL;
        return q4::engine_estimate_batch_spec_scratch_bytes(*engine, need_T);
    }

    size_t estimate_needed_dmtp_slab_bytes_locked(int n_new_slots) const noexcept {
        if (n_new_slots <= 0 || dmtp_kv_slot_stride_bytes_ == 0ULL) return 0ULL;
        uint64_t sim_mask = dmtp_kv_slot_mask_;
        int max_chosen = -1;
        int assigned = 0;
        for (int k = 0; k < qwen4_batch_spec_max_slots_ && assigned < n_new_slots; ++k) {
            if (((sim_mask >> static_cast<unsigned>(k)) & 1ULL) == 0ULL) {
                sim_mask |= (1ULL << static_cast<unsigned>(k));
                max_chosen = k;
                ++assigned;
            }
        }
        if (max_chosen < 0) return 0ULL;
        const int committed = dmtp_kv_slab_.is_valid() ? dmtp_kv_slab_.stats().committed_slabs : 0;
        if (max_chosen < committed) return 0ULL;
        const size_t need_slabs = static_cast<size_t>(max_chosen - committed + 1);
        return paged_kv_align_up_any(need_slabs * dmtp_kv_slot_stride_bytes_, VmmLazyKvArena::kDefaultChunkBytes);
    }

    bool ensure_dmtp_kv_slab_init_locked() {
        if (dmtp_kv_slab_.is_valid()) return true;
        if (!dmtp_kv_slab_configured_ || !drafter_dmtp) return false;
        if (!dmtp_kv_slab_.init(dmtp_kv_slab_cfg_)) {
            printf("[OPTC-SERVER] Qwen4 Batched DMTP Speculation lazy init failed (%s)\n",
                   dmtp_kv_slab_.last_error().c_str());
            dmtp_kv_slab_configured_ = false;
            return false;
        }
        dmtp_kv_desc_.d_slot_ptrs   = dmtp_kv_slab_.d_slot_ptrs();
        dmtp_kv_desc_.off_dmtp_kv   = 0ULL;
        dmtp_kv_desc_.off_mtp_kv    = dmtp_kv_off_mtp_kv_;
        dmtp_kv_desc_.rcap_dmtp     = q4::kDmtpBatchRingCap;
        dmtp_kv_desc_.w_dmtp        = q4::kDmtpBatchWindow;
        dmtp_kv_desc_.rcap_mtp      = q4::kDmtpBatchMtpRingCap;
        dmtp_kv_desc_.w_mtp         = q4::kDmtpBatchMtpWindow;
        dmtp_kv_desc_.n_dmtp_layers = drafter_dmtp->dmtp_num_layers;
        dmtp_kv_desc_.mtp_kv_dim    = dmtp_kv_mtp_kv_dim_;
        dmtp_kv_desc_.max_slots     = qwen4_batch_spec_max_slots_;
        dmtp_kv_slab_ptrs_dirty_    = false;
        return true;
    }

    bool try_acquire_slot_dmtp_kv_locked(Qwen4BatchSlotState& sl, size_t reserved_extra_bytes = 0ULL) {
        if (sl.dmtp_kv_slot >= 0) return true;
        if (!dmtp_kv_slab_.is_valid()) return false;
        int chosen = -1;
        for (int k = 0; k < qwen4_batch_spec_max_slots_; ++k) {
            if (((dmtp_kv_slot_mask_ >> static_cast<unsigned>(k)) & 1ULL) == 0ULL) {
                chosen = k;
                break;
            }
        }
        if (chosen < 0) return false;
        const auto st = dmtp_kv_slab_.stats();
        if (st.using_vmm && chosen >= st.committed_slabs) {
            const size_t need_slabs = static_cast<size_t>(chosen - st.committed_slabs + 1);
            const size_t est_extra  = paged_kv_align_up_any(
                need_slabs * dmtp_kv_slot_stride_bytes_, VmmLazyKvArena::kDefaultChunkBytes);
            const size_t total_extra = reserved_extra_bytes + est_extra;
            const bool over_elastic = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                      ((batch_vmm_committed_bytes() + total_extra) > batch_caps_.dynamic_vram_budget_bytes);
            if (over_elastic || !check_unified_vram_headroom_locked(total_extra)) {
                return false;
            }
        }
        void* ptr = nullptr;
        if (!dmtp_kv_slab_.acquire_slot(chosen, ptr, /*zero_on_acquire=*/false)) {
            return false;
        }
        dmtp_kv_slot_mask_ |= (1ULL << static_cast<unsigned>(chosen));
        sl.dmtp_kv_slot     = chosen;
        dmtp_kv_slab_ptrs_dirty_ = true;
        return true;
    }

    void evict_all_batch_spec_vram_locked(bool stream_already_synced) noexcept {
        if (!stream_already_synced && engine && engine->st_main) {
            (void)cudaStreamSynchronize(engine->st_main);
        }
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            release_slot_dmtp_kv_locked(batch_slots_[static_cast<size_t>(s)]);
        }
        if (dmtp_kv_slab_.is_valid()) {
            (void)dmtp_kv_slab_.trim_unused_tail();
        }
        if (drafter_dmtp) {
            q4::dmtp_wide_destroy_graphs(*drafter_dmtp);
            q4::dmtp_wide_batch_free(*drafter_dmtp);
            drafter_dmtp->free_batch_scratch();
        }
        if (engine) {
            q4::engine_destroy_batch_spec_graphs(*engine);
            engine->free_batch_spec_scratch();
        }
    }

    size_t unified_vram_committed_bytes() const noexcept {
        return static_vram_base_bytes_ +
               (engine ? engine->vmm_kv_committed_bytes() : 0ULL) +
               batch_vmm_committed_bytes();
    }

    bool check_unified_vram_headroom_locked(size_t est_extra_bytes) const noexcept {
        if (batch_vram_budget_bytes_ == 0ULL) return true;
        const size_t cur = unified_vram_committed_bytes();
        return (cur <= batch_vram_budget_bytes_) &&
               (est_extra_bytes <= (batch_vram_budget_bytes_ - cur));
    }

    bool ensure_kv_commit_headroom_locked(int delta_pages, bool allow_evict_draft = true) {
        if (delta_pages <= 0 || !qsa_kv_pool_.is_valid()) return true;
        auto compute_est_extra = [&](int& out_new_commit) noexcept -> size_t {
            const auto st_p = qsa_kv_pool_.stats();
            if (!st_p.using_vmm) {
                out_new_commit = 0;
                return 0ULL;
            }
            const int occupied = st_p.active_pages + st_p.cached_evictable_pages;
            out_new_commit = std::max(0, (occupied + delta_pages) - st_p.committed_pages);
            if (out_new_commit <= 0) return 0ULL;
            return paged_kv_align_up_any(
                static_cast<size_t>(out_new_commit) * st_p.page_stride_bytes,
                VmmLazyKvArena::kDefaultChunkBytes);
        };

        int new_commit_pages = 0;
        size_t est_extra = compute_est_extra(new_commit_pages);
        if (new_commit_pages <= 0) return true;

        const bool over_elastic = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                  ((batch_vmm_committed_bytes() + est_extra) > batch_caps_.dynamic_vram_budget_bytes);
        if (!over_elastic && check_unified_vram_headroom_locked(est_extra)) {
            return true;
        }

        // Speculative lookahead passes `allow_evict_draft = false` so it NEVER evicts in-use draft scratch/slabs!
        if (!allow_evict_draft) {
            return false;
        }

        if (engine && engine->st_main) {
            (void)cudaStreamSynchronize(engine->st_main);
        }
        evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        qsa_kv_pool_.evict_all_prefix_cache();
        (void)qsa_kv_pool_.trim_unused_vmm_tail();
        recycle_all_cow_gdn_cache_locked();

        est_extra = compute_est_extra(new_commit_pages);
        if (new_commit_pages <= 0) return true;
        return check_unified_vram_headroom_locked(est_extra);
    }

    void populate_batch_pool_stats(BatchStepResult& res) const {
        if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
            const auto st_p        = qsa_kv_pool_.stats();
            res.kv_pages_used      = st_p.active_pages;
            res.kv_pages_total     = st_p.total_pages;
            res.kv_pages_committed = st_p.committed_pages;
        } else {
            res.kv_pages_used      = 0;
            res.kv_pages_total     = batch_caps_.total_kv_pages;
            res.kv_pages_committed = 0;
        }
    }

    bool can_solo_promote_fit(int32_t committed_pos) const noexcept {
        if (!batch_ready_ || batch_max_slots_configured_ < 2) return false;
        if (batch_slots_[0].active) return false;
        size_t est_extra_tot = 0ULL;
        if (state_slab_.is_valid()) {
            const auto st_s = state_slab_.stats();
            if (!st_s.slot0_aliased) {
                if (st_s.active_slots >= st_s.max_slots) return false;
                if (st_s.active_slots >= st_s.committed_slabs && st_s.slot_stride_bytes > 0ULL) {
                    est_extra_tot += paged_kv_align_up_any(
                        st_s.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                }
            }
        }
        if (slab_info_.n_qsa_layers <= 0) {
            return (est_extra_tot == 0ULL) || check_unified_vram_headroom_locked(est_extra_tot);
        }
        if (!qsa_kv_pool_.is_valid()) return false;
        const int32_t n_pages = (committed_pos > 0) ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens) : 0;
        const auto st_p = qsa_kv_pool_.stats();
        const int avail_phys  = st_p.free_pages + st_p.cached_evictable_pages;
        const int avail_lease = st_p.total_pages - st_p.leased_pages;
        if (n_pages > avail_phys || n_pages > avail_lease) return false;
        const int new_commit_pages = std::max(0, (st_p.active_pages + n_pages) - st_p.committed_pages);
        if (st_p.using_vmm && new_commit_pages > 0) {
            est_extra_tot += paged_kv_align_up_any(
                static_cast<size_t>(new_commit_pages) * st_p.page_stride_bytes,
                VmmLazyKvArena::kDefaultChunkBytes);
        }
        if (est_extra_tot > 0ULL && !check_unified_vram_headroom_locked(est_extra_tot)) return false;
        return true;
    }

    const BatchCowGdnEntry* lookup_cow_gdn_entry_locked(uint64_t block_hash, int32_t seq_len) {
        auto it = batch_cow_gdn_cache_.find(block_hash);
        if (it == batch_cow_gdn_cache_.end()) return nullptr;
        if (it->second.seq_len != seq_len) return nullptr;
        it->second.lru_tick = ++batch_cow_gdn_tick_;
        return &it->second;
    }

    void note_cow_gdn_hit_locked(uint64_t block_hash) noexcept {
        auto it = batch_cow_gdn_cache_.find(block_hash);
        if (it == batch_cow_gdn_cache_.end()) return;
        ++it->second.hit_count;
        it->second.lru_tick = ++batch_cow_gdn_tick_;
    }

    void recycle_all_cow_gdn_cache_locked() noexcept {
        for (auto& kv : batch_cow_gdn_cache_) {
            if (kv.second.slab_buf.ptr != nullptr &&
                kv.second.slab_buf.bytes == slab_info_.total_bytes) {
                batch_cow_pinned_pool_.push_back(std::move(kv.second.slab_buf));
            }
        }
        batch_cow_gdn_cache_.clear();
        batch_cow_gdn_bytes_ = 0;
    }

    bool capture_cow_gdn_entry_locked(
        int32_t slot_id, uint64_t block_hash, int32_t seq_len, const PleNgramHistory& ple_hist
    ) {
        if (!engine || slab_info_.total_bytes == 0ULL || max_cow_gdn_bytes_ == 0ULL) return false;
        if (slab_info_.total_bytes > max_cow_gdn_bytes_) return false;
        void* src_ptr = state_slab_.slot_ptr(slot_id);
        if (src_ptr == nullptr) return false;

        if (auto existing = batch_cow_gdn_cache_.find(block_hash); existing != batch_cow_gdn_cache_.end()) {
            if (existing->second.seq_len == seq_len &&
                existing->second.slab_buf.ptr != nullptr &&
                existing->second.slab_buf.bytes == slab_info_.total_bytes) {
                existing->second.lru_tick = ++batch_cow_gdn_tick_;
                return true;
            }
            if (engine->st_main) {
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
            }
            batch_cow_gdn_bytes_ -= std::min(batch_cow_gdn_bytes_, existing->second.slab_buf.bytes);
            if (existing->second.slab_buf.ptr != nullptr &&
                existing->second.slab_buf.bytes == slab_info_.total_bytes) {
                batch_cow_pinned_pool_.push_back(std::move(existing->second.slab_buf));
            }
            batch_cow_gdn_cache_.erase(existing);
        }

        // Synchronize st_main BEFORE recycling any evicted pinned host buffer (zero in-flight H2D UAF!).
        if (!batch_cow_gdn_cache_.empty() &&
            (batch_cow_gdn_bytes_ + slab_info_.total_bytes) > max_cow_gdn_bytes_) {
            if (engine->st_main) {
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
            }
            while (!batch_cow_gdn_cache_.empty() &&
                   (batch_cow_gdn_bytes_ + slab_info_.total_bytes) > max_cow_gdn_bytes_) {
                auto lru_it = batch_cow_gdn_cache_.begin();
                for (auto it = batch_cow_gdn_cache_.begin(); it != batch_cow_gdn_cache_.end(); ++it) {
                    const bool it_unhit  = (it->second.hit_count == 0u);
                    const bool lru_unhit = (lru_it->second.hit_count == 0u);
                    if (it_unhit != lru_unhit) {
                        if (it_unhit) lru_it = it;
                    } else if (it->second.lru_tick < lru_it->second.lru_tick) {
                        lru_it = it;
                    }
                }
                batch_cow_gdn_bytes_ -= std::min(batch_cow_gdn_bytes_, lru_it->second.slab_buf.bytes);
                if (lru_it->second.slab_buf.ptr != nullptr &&
                    lru_it->second.slab_buf.bytes == slab_info_.total_bytes) {
                    batch_cow_pinned_pool_.push_back(std::move(lru_it->second.slab_buf));
                }
                batch_cow_gdn_cache_.erase(lru_it);
            }
        }

        BatchCowGdnEntry ent;
        ent.block_hash  = block_hash;
        ent.seq_len     = seq_len;
        ent.lru_tick    = ++batch_cow_gdn_tick_;
        ent.ple_history = ple_hist;
        while (!batch_cow_pinned_pool_.empty()) {
            PinnedHostBuffer cand = std::move(batch_cow_pinned_pool_.back());
            batch_cow_pinned_pool_.pop_back();
            if (cand.ptr != nullptr && cand.bytes == slab_info_.total_bytes) {
                ent.slab_buf = std::move(cand);
                break;
            }
        }
        if (ent.slab_buf.ptr == nullptr) {
            if (!ent.slab_buf.alloc(slab_info_.total_bytes)) {
                return false;
            }
        }
        const cudaError_t ce = cudaMemcpyAsync(
            ent.slab_buf.ptr, src_ptr, slab_info_.total_bytes, cudaMemcpyDeviceToHost, engine->st_main);
        if (ce != cudaSuccess) {
            batch_cow_pinned_pool_.push_back(std::move(ent.slab_buf));
            (void)cudaGetLastError();
            return false;
        }
        OPTC_CK(cudaStreamSynchronize(engine->st_main));
        batch_cow_gdn_bytes_ += ent.slab_buf.bytes;
        batch_cow_gdn_cache_[block_hash] = std::move(ent);
        return true;
    }

    void release_batch_slot_locked(int32_t slot_id) {
        auto& sl = batch_slots_[static_cast<size_t>(slot_id)];
        if (!sl.active) return;
        release_slot_dmtp_kv_locked(sl);
        if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
            qsa_kv_pool_.release_slot_pages(slot_id, sl.lease_id, /*keep_cow_prefix=*/true);
            (void)qsa_kv_pool_.sync_slot_block_table_to_device(slot_id, engine ? engine->st_main : nullptr);
        }
        if (state_slab_.is_valid()) {
            state_slab_.release_slot(slot_id);
            state_slab_ptrs_dirty_ = true;
        }
        sl.reset();
        if (engine && engine->cold_kv_enabled) {
            engine->reset_batch_cold_kv_slot(slot_id);
        }
        if (slot_id == 0 && engine) {
            engine->invalidate_inplace_prefix();
        }
        bool any_active = false;
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) {
                any_active = true;
                break;
            }
        }
        // Idle VRAM trim when last batch slot releases (guarantees 0 B idle VRAM!), plus eager tail trim on partial release
        // so freed high-index slabs/KV pages immediately return to the elastic VRAM pool!
        if (!any_active) {
            if (engine && engine->st_main) {
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
            }
            evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
            if (state_slab_.is_valid()) {
                (void)state_slab_.trim_unused_tail();
            }
            if (qsa_kv_pool_.is_valid()) {
                (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
        } else {
            const bool trim_slab = state_slab_.is_valid() && state_slab_.has_trimmable_tail();
            const bool trim_kv   = qsa_kv_pool_.is_valid() && qsa_kv_pool_.has_trimmable_vmm_tail();
            const bool trim_dmtp = dmtp_kv_slab_.is_valid() && dmtp_kv_slab_.has_trimmable_tail();
            if (trim_slab || trim_kv || trim_dmtp) {
                if (engine && engine->st_main) {
                    OPTC_CK(cudaStreamSynchronize(engine->st_main));
                }
                if (trim_slab) (void)state_slab_.trim_unused_tail();
                if (trim_kv)   (void)qsa_kv_pool_.trim_unused_vmm_tail();
                if (trim_dmtp) (void)dmtp_kv_slab_.trim_unused_tail();
            }
        }
    }

    template <size_t MaxEmit>
    void pack_sparse_penalties_to_host(
        const int32_t* emit_slot_ids,
        int n_emit,
        std::vector<q4_batch::Qwen4SparsePenaltyEntry>& out_entries,
        std::array<int32_t, MaxEmit + 1>& out_offsets,
        std::array<int32_t, MaxEmit>& out_use_pen
    ) const {
        out_entries.clear();
        out_offsets.fill(0);
        out_use_pen.fill(0);
        const int safe_n_emit = std::min<int>(std::max<int>(0, n_emit), static_cast<int>(MaxEmit));
        for (int e = 0; e < safe_n_emit; ++e) {
            out_offsets[static_cast<size_t>(e)] = static_cast<int32_t>(out_entries.size());
            const int32_t sid = emit_slot_ids[e];
            if (sid < 0 || sid >= batch_max_slots_configured_) continue;
            const auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (!sl.active || !sl.use_pen || sl.pen_counts.empty()) continue;
            size_t added = 0;
            for (const auto& kv : sl.pen_counts) {
                if (kv.second <= 0) continue;
                q4_batch::Qwen4SparsePenaltyEntry ent{};
                ent.token_id = kv.first;
                ent.count    = kv.second;
                out_entries.push_back(ent);
                ++added;
            }
            out_use_pen[static_cast<size_t>(e)] = (added > 0) ? 1 : 0;
        }
        out_offsets[static_cast<size_t>(safe_n_emit)] = static_cast<int32_t>(out_entries.size());
    }

    void init_batch_resources() {
        batch_ready_ = false;
        batch_caps_  = BatchCapabilities{};
        for (auto& sl : batch_slots_) sl.reset();
        for (auto& h : slot_ple_histories_) h = PleNgramHistory::start(batch_ple_eos_id());

        if (!engine) return;
        slab_info_     = engine->solo_recurrent_slab_info();
        batch_kv_mode_ = engine->kv_mode_for_batch();

        auto disable_batching = [&](const char* reason) {
            dmtp_kv_slab_configured_                 = false;
            batch_max_slots_hw_                      = 1;
            batch_max_slots_configured_              = 1;
            batch_caps_.supports_continuous_batching = false;
            batch_caps_.supports_solo_promotion      = false;
            batch_caps_.supports_batch_speculation   = false;
            batch_caps_.supports_batch_logprobs      = false;
            batch_caps_.supports_response_format     = true;
            batch_caps_.separate_decode_prefill_budget = true;
            batch_caps_.max_slots_hardware           = 1;
            batch_caps_.max_slots_configured         = 1;
            batch_caps_.max_context_per_slot         = engine->max_seq_cap;
            batch_caps_.context_pool_tokens          = engine->max_seq_cap;
            batch_caps_.kv_page_tokens               = kKvPageTokens;
            batch_caps_.total_kv_pages               = (engine->max_seq_cap + kKvPageTokens - 1) / kKvPageTokens;
            batch_caps_.vram_weights_and_scratch     = engine->rt.arena.used_bytes();
            batch_ready_                             = false;
            printf("[OPTC-SERVER] Qwen4 continuous batching disabled (%s) -> c=1 solo mode only\n", reason);
        };

        // Feature-flag gating (Contract §2.3 + Track D3b A2 Batched Cold-KV DeepSelect-v2)
        if (engine->cold_kv_enabled && (!engine->cold_kv_v2_active() || engine->defect_only_kv)) {
            disable_batching(engine->defect_only_kv ? "cold_kv_defect_solo_only" : "cold_kv_legacy_non_v2");
            return;
        }
        if (engine->loop_enabled()) { disable_batching("loop_adapter_enabled"); return; }
        if (shape_.lastkv.enabled) { disable_batching("lastkv_solo_only"); return; }
        if (engine->has_causal_ema_router()) { disable_batching("causal_ema_router_enabled"); return; }
        if (engine->use_defect_kidx_z2) { disable_batching("defect_kidx_z2_enabled"); return; }
        if (engine->defect_only_kv) { disable_batching("defect_kv_enabled"); return; }
        if (engine->nvfp4_only_kv)  { disable_batching("nvfp4_kv_enabled"); return; }
        if (engine->k6v4_only_kv)   { disable_batching("k6v4_kv_enabled"); return; }
        if (slab_info_.base_ptr == nullptr || slab_info_.total_bytes == 0ULL) {
            disable_batching("solo_recurrent_slab_unavailable");
            return;
        }
        if (engine->max_batch_cap < 2) {
            disable_batching("max_batch_cap < 2");
            return;
        }

        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        total_vram_bytes_ = total_vram;
        const double vram_gib = static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0);

        const size_t pct95    = static_cast<size_t>(static_cast<double>(total_vram) * 0.95);
        const size_t gib180   = static_cast<size_t>(1.80 * 1024.0 * 1024.0 * 1024.0);
        const size_t minus180 = (total_vram > gib180)
            ? (total_vram - gib180)
            : (total_vram * 85ULL / 100ULL);
        size_t safe_total = std::min(pct95, minus180);
        if (vram_mb_override > 0) {
            safe_total = std::min(safe_total, static_cast<size_t>(vram_mb_override) << 20);
        }
        batch_vram_budget_bytes_ = safe_total;

        const size_t measured_used = (total_vram > free_vram) ? (total_vram - free_vram) : 0ULL;
        const size_t solo_vmm_now  = engine->vmm_kv_committed_bytes();
        const size_t static_floor  = engine->rt.arena.capacity_bytes() +
                                     (drafter_dmtp ? drafter_dmtp->vram_bytes() : 0ULL) +
                                     (solospec ? solospec->vram_bytes() : 0ULL);
        static_vram_base_bytes_ = std::max(
            static_floor,
            (measured_used > solo_vmm_now) ? (measured_used - solo_vmm_now) : 0ULL);

        const size_t static_used   = static_vram_base_bytes_ + solo_vmm_now + (64ULL << 20);
        const size_t avail_dynamic = (safe_total > static_used) ? (safe_total - static_used) : 0ULL;

        const int max_slots_hw   = std::max(1, std::min(q4_batch::kQwen4BatchMaxSlots, engine->max_batch_cap));
        const int max_slots_auto = std::max(1, std::min(default_auto_max_slots("qwen4_exp", vram_gib), max_slots_hw));
        int max_slots_cfg = (cfg_.max_slots > 0)
            ? std::max(1, std::min(cfg_.max_slots, max_slots_hw))
            : max_slots_auto;

        // Exact QSA KV sub-tensor byte sizes per layer per 512-token page.
        // Under Cold-KV DeepSelect-v2 (Track D3b A2), shrink `sub[0..1]` to 256 B placeholders so
        // `VmmPagedBlockPool` holds ONLY VRAM indexer pages (`sub[2..3]`, ~165 KiB/page across 10 QSA layers)
        // while K8V8/K4V4 lives in Host-RAM UVA fronted by the shared GPU Hot-LRU!
        const size_t hkv   = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t d_qsa = static_cast<size_t>(shape_.qsa_head_dim);
        const size_t d_idx = static_cast<size_t>(shape_.idx_head_dim);
        std::array<size_t, kPagedKvMaxSubTensors> sub_bytes{};
        int num_sub = 2;
        if (engine->cold_kv_enabled) {
            sub_bytes[0] = 256ULL;
            sub_bytes[1] = 256ULL;
        } else if (batch_kv_mode_ == q4_batch::QWEN4_KV_BF16) {
            sub_bytes[0] = hkv * 512ULL * d_qsa * sizeof(__nv_bfloat16);
            sub_bytes[1] = hkv * 512ULL * d_qsa * sizeof(__nv_bfloat16);
        } else if (batch_kv_mode_ == q4_batch::QWEN4_KV_K8V8) {
            sub_bytes[0] = hkv * 128ULL * 2048ULL;
            sub_bytes[1] = hkv * 128ULL * 8ULL * sizeof(float);
        } else {
            sub_bytes[0] = hkv * 128ULL * 1024ULL;
            sub_bytes[1] = hkv * 128ULL * 8ULL * sizeof(float);
        }
        if (slab_info_.any_qsa_idx) {
            num_sub = 4;
            sub_bytes[2] = 128ULL * (d_idx / 4ULL) * sizeof(int32_t);
            sub_bytes[3] = 128ULL * sizeof(float);
        }

        size_t qsa_page_stride = 0ULL;
        if (slab_info_.n_qsa_layers > 0) {
            size_t lc = 0ULL;
            for (int s = 0; s < num_sub; ++s) {
                lc += paged_kv_align_up(sub_bytes[static_cast<size_t>(s)], kPagedKvAlignBytes);
            }
            const size_t layer_stride = paged_kv_align_up(lc, kPagedKvAlignBytes);
            qsa_page_stride = static_cast<size_t>(slab_info_.n_qsa_layers) * layer_stride;
        }

        const size_t chunk = VmmLazyKvArena::kDefaultChunkBytes;
        const bool force_malloc_fallback = !optc_env_bool("OPTC_VMM_KV", true);
        const size_t min_qsa_budget = (slab_info_.n_qsa_layers > 0)
            ? std::max(chunk, paged_kv_align_up_any(qsa_page_stride, chunk))
            : 0ULL;

        if (slab_info_.n_qsa_layers > 0 && avail_dynamic < min_qsa_budget) {
            disable_batching("insufficient dynamic VRAM for QSA KV pool");
            return;
        }

        // Batch-isolated FP16 (__half2) GDN recurrent state S (default ON, opt-out `OPTC_QWEN4_BATCH_STATE_FP16=0`):
        // 60 -> 30 MiB/slot (-1.88 GiB @ c=64, 0 solo impact, 1K->1M batched needles PASS).
        const bool batch_gdn_fp16 = optc_env_bool("OPTC_QWEN4_BATCH_STATE_FP16", true)
                                 && (slab_info_.n_gdn_layers > 0)
                                 && (shape_.gdn_head_dim == 128)
                                 && (slab_info_.gdn_s_layer_bytes > 0ULL)
                                 && ((slab_info_.gdn_s_layer_bytes % 512ULL) == 0ULL)
                                 && (slab_info_.off_gdn_conv >= slab_info_.off_gdn_S);
        if (batch_gdn_fp16) {
            const size_t old_gdn_span      = slab_info_.off_gdn_conv - slab_info_.off_gdn_S;
            const size_t new_gdn_s_layer_b = slab_info_.gdn_s_layer_bytes / 2ULL;
            const size_t new_gdn_span      = paged_kv_align_up(
                static_cast<size_t>(slab_info_.n_gdn_layers) * new_gdn_s_layer_b, kPagedKvAlignBytes);
            if (old_gdn_span > new_gdn_span) {
                const size_t delta             = old_gdn_span - new_gdn_span;
                slab_info_.gdn_s_layer_bytes   = new_gdn_s_layer_b;
                slab_info_.off_gdn_conv       -= delta;
                slab_info_.off_ple_conv       -= delta;
                slab_info_.off_idx_k_raw      -= delta;
                slab_info_.total_bytes        -= delta;
            }
            slab_info_.base_ptr = nullptr; // Isolate batch FP16 slots from solo FP32 rt.arena!
        }

        const size_t slab_stride = paged_kv_align_up(slab_info_.total_bytes, kPagedKvAlignBytes);
        auto compute_slab_budget = [&](int slots_n) noexcept -> size_t {
            const int dyn_slots = batch_gdn_fp16 ? slots_n : (slots_n - 1);
            if (dyn_slots <= 0 || slab_stride == 0ULL) return 0ULL;
            const size_t raw = static_cast<size_t>(dyn_slots) * slab_stride;
            return force_malloc_fallback ? raw : std::max(chunk, paged_kv_align_up_any(raw, chunk));
        };
        auto compute_min_qsa_for_slots = [&](int slots_n, int pages_per_slot) noexcept -> size_t {
            if (slab_info_.n_qsa_layers <= 0 || qsa_page_stride == 0ULL) return 0ULL;
            const size_t raw = static_cast<size_t>(std::max(1, slots_n * pages_per_slot)) * qsa_page_stride;
            return force_malloc_fallback ? raw : std::max(chunk, paged_kv_align_up_any(raw, chunk));
        };
        // Guarantee every configured slot has usable QSA KV pages (prefer >=2 pages/slot = 1024 tok when
        // max_ctx > 512, falling back to >=1 page/slot on tight headroom) instead of starving KV to 4 pages!
        const int want_min_pages_per_slot = (engine->max_seq_cap > kKvPageTokens) ? 2 : 1;
        int chosen_slots = max_slots_cfg;
        while (chosen_slots > 1 &&
               (compute_slab_budget(chosen_slots) + compute_min_qsa_for_slots(chosen_slots, want_min_pages_per_slot)) > avail_dynamic) {
            --chosen_slots;
        }
        if (chosen_slots < 2 && want_min_pages_per_slot > 1) {
            chosen_slots = max_slots_cfg;
            while (chosen_slots > 1 &&
                   (compute_slab_budget(chosen_slots) + compute_min_qsa_for_slots(chosen_slots, 1)) > avail_dynamic) {
                --chosen_slots;
            }
        }
        max_slots_cfg = chosen_slots;
        if (max_slots_cfg < 2) {
            disable_batching("VRAM headroom allows < 2 slots");
            return;
        }

        const size_t slab_budget   = compute_slab_budget(max_slots_cfg);
        // Elastic VMM pooling: reserve `qsa_kv_pool_` VA up to `avail_dynamic - slab(2)` (0 B physical commit idle)
        // so low concurrency (`c=2..8`) can share the full elastic pool while `BatchScheduler` + unified VRAM guards
        // smoothly tighten KV headroom as more concurrent slabs commit up to `max_slots_cfg`.
        const size_t min_dyn_slab  = compute_slab_budget(2);
        const size_t qsa_kv_budget = (!force_malloc_fallback && avail_dynamic > min_dyn_slab)
            ? (avail_dynamic - min_dyn_slab)
            : ((avail_dynamic > slab_budget) ? (avail_dynamic - slab_budget) : 0ULL);

        batch_max_slots_hw_         = max_slots_hw;
        batch_max_slots_configured_ = max_slots_cfg;

        // 1. Initialize LazySlotStateSlab (Slot[0] zero-copy aliases `solo_recurrent_slab_base_`!)
        {
            SlotStateSlabConfig scfg{};
            scfg.max_slots                  = batch_max_slots_configured_;
            scfg.slot_bytes                 = slab_info_.total_bytes;
            scfg.solo_slot0_alias           = batch_gdn_fp16 ? nullptr : static_cast<void*>(slab_info_.base_ptr);
            scfg.vram_budget_bytes          = (slab_budget > 0ULL) ? slab_budget : std::max(chunk, slab_stride);
            scfg.vmm_chunk_bytes            = chunk;
            scfg.device                     = 0;
            scfg.force_cuda_malloc_fallback = force_malloc_fallback;
            if (!state_slab_.init(scfg)) {
                disable_batching(("state_slab_.init failed: " + state_slab_.last_error()).c_str());
                return;
            }
            slab_desc_.d_slot_ptrs           = state_slab_.d_slot_ptrs();
            slab_desc_.off_gdn_S             = slab_info_.off_gdn_S;
            slab_desc_.gdn_s_layer_bytes     = slab_info_.gdn_s_layer_bytes;
            slab_desc_.off_gdn_conv          = slab_info_.off_gdn_conv;
            slab_desc_.gdn_conv_layer_bytes  = slab_info_.gdn_conv_layer_bytes;
            slab_desc_.off_ple_conv          = slab_info_.off_ple_conv;
            slab_desc_.off_idx_k_raw         = slab_info_.off_idx_k_raw;
            slab_desc_.idx_k_raw_layer_bytes = slab_info_.idx_k_raw_layer_bytes;
            slab_desc_.n_gdn_layers          = slab_info_.n_gdn_layers;
            slab_desc_.n_qsa_layers          = slab_info_.n_qsa_layers;
            slab_desc_.max_slots             = batch_max_slots_configured_;
            slab_desc_.gdn_s_fp16            = batch_gdn_fp16 ? 1 : 0;
            state_slab_ptrs_dirty_           = false;
        }

        // 2. Initialize single-arena packed 4-sub-tensor (or 2-sub-tensor) `VmmPagedBlockPool`
        int total_pool_pages = 0;
        if (slab_info_.n_qsa_layers > 0 && qsa_page_stride > 0ULL) {
            const int max_pages_per_slot = std::max(1, (engine->max_seq_cap + kKvPageTokens - 1) / kKvPageTokens);
            const size_t aligned_budget  = (!force_malloc_fallback && qsa_kv_budget >= chunk)
                ? ((qsa_kv_budget / chunk) * chunk)
                : qsa_kv_budget;
            const size_t budget_pages_u     = std::max<size_t>(1ULL, aligned_budget / qsa_page_stride);
            const size_t max_useful_pages_u = static_cast<size_t>(batch_max_slots_configured_) * static_cast<size_t>(max_pages_per_slot);
            size_t chosen_pages_u           = std::min(budget_pages_u, max_useful_pages_u);
            if (engine->cold_kv_enabled) {
                // Cap batch Host-RAM UVA slab safely within available host RAM (default 24 GiB or OPTC_COLD_KV_BATCH_HOST_GB)
                const size_t host_gb_cap    = static_cast<size_t>(std::max(1, optc_env_int("OPTC_COLD_KV_BATCH_HOST_GB", 24)));
                const size_t blk_kv_b       = (batch_kv_mode_ == q4_batch::QWEN4_KV_K4V4) ? 1024ULL : 2048ULL;
                const size_t uva_page_bytes = static_cast<size_t>(slab_info_.n_qsa_layers) * 128ULL * hkv * (blk_kv_b + 32ULL);
                const size_t host_pages_cap = (uva_page_bytes > 0ULL)
                    ? std::max<size_t>(1ULL, (host_gb_cap << 30) / uva_page_bytes)
                    : chosen_pages_u;
                chosen_pages_u = std::min(chosen_pages_u, host_pages_cap);
            }
            const int chosen_pages          = static_cast<int>(
                std::min<size_t>(chosen_pages_u, static_cast<size_t>((std::numeric_limits<int>::max)())));

            PagedKvPoolConfig pcfg{};
            pcfg.max_slots                  = batch_max_slots_configured_;
            pcfg.max_pages_per_slot         = max_pages_per_slot;
            pcfg.total_pages                = chosen_pages;
            pcfg.page_tokens                = kKvPageTokens;
            pcfg.num_layers                 = slab_info_.n_qsa_layers;
            pcfg.num_sub_tensors            = num_sub;
            pcfg.sub_tensor_bytes           = sub_bytes;
            pcfg.vram_budget_bytes          = aligned_budget;
            pcfg.vmm_chunk_bytes            = chunk;
            pcfg.device                     = 0;
            pcfg.force_cuda_malloc_fallback = force_malloc_fallback;
            pcfg.enable_cow_prefix_cache    = !engine->cold_kv_enabled;

            if (!qsa_kv_pool_.init(pcfg)) {
                state_slab_.reset();
                disable_batching(("qsa_kv_pool_.init failed: " + qsa_kv_pool_.last_error()).c_str());
                return;
            }
            total_pool_pages = qsa_kv_pool_.stats().total_pages;
        } else {
            total_pool_pages = std::max(1, (engine->max_seq_cap + kKvPageTokens - 1) / kKvPageTokens);
        }
        engine->set_batch_cold_kv_pool_pages(total_pool_pages);

        // 3. Register solo VMM growth guard so solo long-context evicts/trims batch CoW caches before growing!
        // When NO batch slots are active, reclaiming batch VMM to 0 B lets solo reach full `max_ctx` (512K / 1M)
        // identically to solo-only mode; only cap by `batch_vram_budget_bytes_` while batch slots are active!
        engine->set_vmm_growth_guard([this](size_t delta_bytes) -> bool {
            if (!batch_ready_ || batch_vram_budget_bytes_ == 0ULL || delta_bytes == 0ULL) return true;
            bool any_batch_active = false;
            for (int s = 0; s < batch_max_slots_configured_; ++s) {
                if (batch_slots_[static_cast<size_t>(s)].active) {
                    any_batch_active = true;
                    break;
                }
            }
            if (!any_batch_active) {
                if (!check_unified_vram_headroom_locked(delta_bytes) &&
                    (batch_vmm_committed_bytes() > 0 || !batch_cow_gdn_cache_.empty())) {
                    if (engine && engine->st_main) {
                        (void)cudaStreamSynchronize(engine->st_main);
                    }
                    evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
                    if (state_slab_.is_valid()) {
                        (void)state_slab_.trim_unused_tail();
                    }
                    if (qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.evict_all_prefix_cache();
                        (void)qsa_kv_pool_.trim_unused_vmm_tail();
                    }
                    recycle_all_cow_gdn_cache_locked();
                }
                return true;
            }
            if (check_unified_vram_headroom_locked(delta_bytes)) return true;
            if (engine && engine->st_main) {
                (void)cudaStreamSynchronize(engine->st_main);
            }
            evict_all_batch_spec_vram_locked(/*stream_already_synced=*/true);
            if (state_slab_.is_valid()) {
                (void)state_slab_.trim_unused_tail();
            }
            if (qsa_kv_pool_.is_valid()) {
                qsa_kv_pool_.evict_all_prefix_cache();
                (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
            recycle_all_cow_gdn_cache_locked();
            return check_unified_vram_headroom_locked(delta_bytes);
        });

        // 3b. PR #39 + Track D1b Graphed Batched DMTP Speculation (`c=2..64`): deferred lazy VMM `dmtp_kv_slab_` (0 B startup/idle!)
        dmtp_kv_slab_.reset();
        dmtp_kv_desc_                = q4::DmtpBatchKvSlabDesc{};
        dmtp_kv_slab_cfg_            = SlotStateSlabConfig{};
        dmtp_kv_off_mtp_kv_          = 0ULL;
        dmtp_kv_mtp_kv_dim_          = 0;
        dmtp_kv_slab_configured_     = false;
        dmtp_kv_slab_ptrs_dirty_     = false;
        dmtp_kv_slot_mask_           = 0ULL;
        dmtp_kv_slot_stride_bytes_   = 0ULL;
        qwen4_batch_spec_max_slots_  = 0;
        bool batch_spec_enabled      = false;
        const bool q4_spec_graph_on  = optc_env_bool("OPTC_QWEN4_BATCH_SPEC_GRAPH", true) &&
                                       !optc_env_bool("OPTC_QWEN4_BATCH_NO_GRAPH", false);
        if (drafter_dmtp != nullptr &&
            !engine->vocab_block_embed &&
            engine->rt.shape.hidden_size == drafter_dmtp->H &&
            drafter_dmtp->dmtp_num_layers == q4::kDmtpLayers &&
            drafter_dmtp->dmtp_total_drafts >= 1 &&
            batch_max_slots_configured_ >= 2 &&
            optc_batch_spec_env_mode() != BatchSpecEnvMode::ForceOff) {
            if (force_malloc_fallback) {
                printf("[OPTC-SERVER] Qwen4 Batched DMTP Speculation disabled (OPTC_VMM_KV=0 fallback allocator; requires VMM for 0 B idle VRAM)\n");
            } else {
                constexpr int32_t kQwen4BatchSpecHardMaxSlots = 32;
                const int32_t env_q4_max_slots = optc_env_int("OPTC_QWEN4_BATCH_SPEC_MAX_SLOTS", kQwen4BatchSpecHardMaxSlots);
                const int32_t env_bs_max_slots = optc_env_int("OPTC_BATCH_SPEC_MAX_SLOTS", 0);
                const int32_t req_max_slots    = (env_bs_max_slots > 0) ? env_bs_max_slots : env_q4_max_slots;
                qwen4_batch_spec_max_slots_    = std::max<int32_t>(
                    2, std::min<int32_t>({req_max_slots, kQwen4BatchSpecHardMaxSlots, q4_batch::kQwen4BatchMaxSlots, batch_max_slots_configured_}));

                const int32_t mtp_kv_dim = drafter_dmtp->mtp_qsa_kv_heads * drafter_dmtp->mtp_qsa_head_dim;
                size_t off_mtp_kv = 0ULL, dmtp_slot_bytes = 0ULL;
                q4::compute_dmtp_batch_kv_slab_layout(
                    drafter_dmtp->dmtp_num_layers, mtp_kv_dim, off_mtp_kv, dmtp_slot_bytes);
                const size_t dmtp_stride = paged_kv_align_up(dmtp_slot_bytes, kPagedKvAlignBytes);
                const size_t dmtp_budget = std::max(chunk, paged_kv_align_up_any(
                    static_cast<size_t>(qwen4_batch_spec_max_slots_) * dmtp_stride, chunk));

                // Defer `dmtp_kv_slab_.init()` lazily to the first `c >= 2` spec step (guaranteed 0 B at startup/idle!).
                dmtp_kv_slab_cfg_.max_slots                  = qwen4_batch_spec_max_slots_;
                dmtp_kv_slab_cfg_.slot_bytes                 = dmtp_slot_bytes;
                dmtp_kv_slab_cfg_.solo_slot0_alias           = nullptr;
                dmtp_kv_slab_cfg_.vram_budget_bytes          = dmtp_budget;
                dmtp_kv_slab_cfg_.vmm_chunk_bytes            = chunk;
                dmtp_kv_slab_cfg_.device                     = 0;
                dmtp_kv_slab_cfg_.force_cuda_malloc_fallback = false;
                dmtp_kv_off_mtp_kv_                          = off_mtp_kv;
                dmtp_kv_mtp_kv_dim_                          = mtp_kv_dim;
                dmtp_kv_slot_stride_bytes_                   = dmtp_stride;
                dmtp_kv_slab_configured_                     = true;
                batch_spec_enabled                           = true;
            }
        }

        // 4. Populate BatchCapabilities (all PR #33 Day-0, PR #39 & Track D1b invariants locked!)
        batch_caps_.supports_continuous_batching   = true;
        batch_caps_.supports_solo_promotion        = !engine->cold_kv_enabled;
        batch_caps_.supports_batch_speculation     = batch_spec_enabled;
        batch_caps_.supports_batch_logprobs        = true;
        batch_caps_.supports_response_format       = true;
        batch_caps_.batch_spec_default_on          = batch_spec_enabled && q4_spec_graph_on;
        // Track D1b: 2-segment verify + commit + drafter CUDA Graphs (`c=2..32`, `OPTC_QWEN4_BATCH_SPEC_GRAPH=1|0`!)
        // Silicon-verified RTX 5090 A/B (#287): batch-spec beats plain graphed decode through c=8 (+3.3% Steady, +6.1% PerReq)!
        const int32_t q4_auto_spec_cap = std::max<int32_t>(
            2, optc_env_int("OPTC_QWEN4_BATCH_SPEC_AUTO_MAX_SLOTS", 8));
        batch_caps_.batch_spec_auto_max_slots      = std::min<int32_t>(qwen4_batch_spec_max_slots_, q4_auto_spec_cap);
        batch_caps_.batch_spec_max_slots           = qwen4_batch_spec_max_slots_;
        batch_caps_.batch_spec_max_k_low           = batch_spec_enabled ? std::min<int32_t>(4, drafter_dmtp->dmtp_total_drafts) : 0;
        batch_caps_.batch_spec_max_k_high          = batch_spec_enabled ? std::min<int32_t>(q4_spec_graph_on ? 3 : 1, drafter_dmtp->dmtp_total_drafts) : 0;
        batch_caps_.batch_spec_max_k_c1            = batch_spec_enabled ? std::min<int32_t>(7, drafter_dmtp->dmtp_total_drafts) : 0;
        batch_caps_.separate_decode_prefill_budget = true;
        batch_caps_.max_slots_hardware             = batch_max_slots_configured_;
        batch_caps_.max_slots_configured           = batch_max_slots_configured_;
        batch_caps_.kv_page_tokens                 = kKvPageTokens;
        batch_caps_.total_kv_pages                 = total_pool_pages;
        const int64_t pool_tok_64                  = static_cast<int64_t>(total_pool_pages) * static_cast<int64_t>(kKvPageTokens);
        batch_caps_.context_pool_tokens            = (pool_tok_64 > static_cast<int64_t>(INT_MAX))
            ? INT_MAX : static_cast<int>(pool_tok_64);
        batch_caps_.kv_bytes_per_page              = (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid())
            ? qsa_kv_pool_.stats().page_stride_bytes : 0ULL;
        batch_caps_.fixed_state_bytes_per_slot     = slab_stride;
        batch_caps_.vram_budget_bytes              = batch_vram_budget_bytes_;
        batch_caps_.vram_weights_and_scratch       = engine->rt.arena.used_bytes();
        batch_caps_.dynamic_vram_budget_bytes      = force_malloc_fallback ? 0ULL : avail_dynamic;
        const int batch_varlen_cap                 = engine->batch_varlen_max_T();
        batch_caps_.recommended_b_tok              = std::min(512, batch_varlen_cap);
        batch_caps_.max_prefill_b_tok              = batch_varlen_cap;
        batch_caps_.max_spec_slots                 = 16;
        batch_caps_.uses_heavy_drafter             = (drafter_dmtp != nullptr || drafter_v3 != nullptr || solospec != nullptr);
        batch_caps_.max_context_per_slot           = engine->max_seq_cap;
        batch_ready_                               = true;

        printf("[OPTC-SERVER] Qwen4 Continuous Batching: ON (max_slots=%d/%d, kv_pages=%d [%d tok], "
               "slab=%.1f MiB/slot[gdn_s=%s], qsa_page=%.2f MiB, kv_mode=%d, sub=%d, b_tok=%d/%d, cow_gdn_cap=%zu MiB, "
               "batch_spec=%s[auto_c<=%d/wide_c<=%d,K=%d/%d,graph=%s,dmtp_slab=%.1f MiB/slot], 0 MiB idle)\n",
               batch_max_slots_configured_, batch_max_slots_hw_, total_pool_pages,
               batch_caps_.context_pool_tokens,
               static_cast<double>(slab_stride) / (1024.0 * 1024.0),
               batch_gdn_fp16 ? "FP16" : "FP32",
               static_cast<double>(batch_caps_.kv_bytes_per_page) / (1024.0 * 1024.0),
               static_cast<int>(batch_kv_mode_), num_sub,
               batch_caps_.recommended_b_tok, batch_caps_.max_prefill_b_tok,
               max_cow_gdn_bytes_ >> 20,
               batch_spec_enabled ? "ON" : "OFF",
               batch_caps_.batch_spec_auto_max_slots,
               qwen4_batch_spec_max_slots_,
               batch_caps_.batch_spec_max_k_low,
               batch_caps_.batch_spec_max_k_high,
               q4_spec_graph_on ? "2seg" : "OFF",
               static_cast<double>(dmtp_kv_slot_stride_bytes_) / (1024.0 * 1024.0));
    }

    int compute_answer_room_reserve(int max_gen) const {
        if (answer_room_mode == "0" || answer_room_mode == "off" || max_gen < 32) return 0;
        if (answer_room_mode == "auto") {
            return std::min(std::max(512, max_gen / 4), max_gen / 2);
        }
        int n = std::atoi(answer_room_mode.c_str());
        if (n <= 0) return 0;
        return std::min(n, max_gen / 2);
    }

    static bool detect_thinking_loop(const std::vector<int32_t>& ids, int win_toks) {
        if (win_toks <= 0 || static_cast<int>(ids.size()) < win_toks) return false;
        const int n = static_cast<int>(ids.size());
        const int w = std::min(win_toks, 512);
        const int max_p = std::min(128, w / 3);
        for (int p = 1; p <= max_p; ++p) {
            const int need = std::min(w, std::max(48, p * 4));
            if (n < need + p) continue;
            bool match = true;
            for (int k = 1; k <= need; ++k) {
                if (ids[n - k] != ids[n - k - p]) { match = false; break; }
            }
            if (match) return true;
        }
        if (w >= 72) {
            constexpr int P = 24;
            int hits = 1;
            const int start = n - w;
            for (int pos = n - 2 * P; pos >= start; --pos) {
                if (ids[pos] != ids[n - P] || ids[pos + P - 1] != ids[n - 1]) continue;
                bool eq = true;
                for (int k = 1; k < P - 1; ++k) {
                    if (ids[pos + k] != ids[n - P + k]) { eq = false; break; }
                }
                if (eq) {
                    ++hits;
                    pos -= (P - 1);
                    if (hits >= 3) return true;
                }
            }
        }
        {
            constexpr int P16 = 16;
            const int w16 = std::min(n, std::max(w, 512));
            if (w16 >= 4 * P16) {
                int hits = 1;
                const int start = n - w16;
                for (int pos = n - 2 * P16; pos >= start; --pos) {
                    if (ids[pos] != ids[n - P16] || ids[pos + P16 - 1] != ids[n - 1]) continue;
                    bool eq = true;
                    for (int k = 1; k < P16 - 1; ++k) {
                        if (ids[pos + k] != ids[n - P16 + k]) { eq = false; break; }
                    }
                    if (eq) {
                        ++hits;
                        pos -= (P16 - 1);
                        if (hits >= 4) return true;
                    }
                }
            }
        }
        return false;
    }

    bool is_eos_token(int32_t tid, int /*V*/) const noexcept {
        for (int32_t e : resolved_eos_ids_) {
            if (tid == e) return true;
        }
        return false;
    }

    int32_t sample_from_current_logits(const GenerateRequest& req, int pos_offset, float pres_pen, float freq_pen) {
        const int V = engine->rt.shape.vocab_size;
        int32_t tok_out = 0;
        if (req.temperature > 0.0f && req.top_k > 1) {
            const float eff_min_p = req.has_min_p
                ? std::max(0.0f, std::min(0.9999f, req.min_p))
                : optc_qwen4_min_p_default();
            const float eff_rp_raw = req.has_repetition_penalty ? req.repetition_penalty : default_repetition_penalty;
            const float eff_rep_pen = (eff_rp_raw > 0.0f && eff_rp_raw != 1.0f) ? eff_rp_raw : 0.0f;
            if (req.top_k > kernels::kMaxGumbelTopK) {
                const int eff_k64 = std::min(req.top_k, kernels::kSamplerMaxTopK);
                kernels::launch_sample_radix_topk64(
                    engine->rt.scratch.logits,
                    engine->rt.scratch.argmax_blk_val,
                    engine->rt.scratch.argmax_blk_idx,
                    engine->dPosIds + pos_offset,
                    engine->rt.scratch.out_tokens,
                    1, V, eff_k64, req.temperature, req.top_p, eff_min_p, req.seed, engine->st_main,
                    engine->dTokenCounts, nullptr, pres_pen, freq_pen, 0, eff_rep_pen);
            } else {
                const int eff_k = std::min(req.top_k, kernels::kMaxGumbelTopK);
                kernels::launch_sample_top20_gumbel_248k(
                    engine->rt.scratch.logits,
                    engine->rt.scratch.argmax_blk_val,
                    engine->rt.scratch.argmax_blk_idx,
                    engine->dPosIds + pos_offset,
                    engine->rt.scratch.out_tokens,
                    1, V, eff_k, req.temperature, req.top_p, req.seed, engine->st_main,
                    engine->dTokenCounts, nullptr, pres_pen, freq_pen, 0, eff_min_p, eff_rep_pen);
            }
            OPTC_CK(cudaStreamSynchronize(engine->st_main));
            OPTC_CK(cudaMemcpy(&tok_out, engine->rt.scratch.out_tokens, 4, cudaMemcpyDeviceToHost));
        } else if (engine->last_out_was_mapped && engine->h_out_mapped != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            tok_out = engine->h_out_mapped[0];
        } else {
            OPTC_CK(cudaMemcpy(&tok_out, engine->rt.scratch.out_tokens, 4, cudaMemcpyDeviceToHost));
        }
        return tok_out;
    }

    ServerConfig cfg_;
    std::shared_ptr<ITokenizer> tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    ModelShape shape_;
    cudaDeviceProp prop_{};
    RunnerInfo info_;
    std::string health_extra_json_;
    mutable std::mutex router_tel_mu_;
    q4::StickyRouterTelemetrySummary last_router_telemetry_{};
    mutable std::mutex loop_tel_mu_;
    q4::LoopGateStatsProxy last_loop_gate_stats_{};
    LoopSelfDraftController loop_self_draft_ctrl_{};
    LoopSelfDraftStats last_loop_self_draft_stats_{};
    LiveTelemetryHooks hooks_;

    // Config mirrors matching original local names in Qwen4 hot paths
    std::string model_path;
    std::string drafter_path;
    std::string drafter_v3_path;
    std::string drafter_dmtp_path;
    std::string solospec_lora_path;
    std::string solospec_mode;
    bool solospec_mode_explicit = false;
    int solospec_min_ctx = 2048;
    int solospec_attn_mode = 0;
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
    bool ple_int4 = true;
    size_t ple_vram_cache_mb = 0;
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
    bool v3_use_archb_chain = false;
    int prefill_skip_head_override = -1;
    int prefill_idx_group_override = 0;
    bool hc_nvfp4_2t_mask_override_set = false;
    uint64_t hc_nvfp4_2t_mask_override = 0;
    int max_ctx_override = 0;
    int vram_mb_override = 0;
    int prefill_chunk_override = 0;
    bool k8v8_only_kv = false;
    bool k8v8_only_explicit_off = false;
    bool k4v4_only_kv = false;
    bool defect_only_kv = false;
    bool nvfp4_only_kv = false;
    bool k6v4_only_kv = false;
    std::string defect_kv_codebook_path;
    bool cold_kv_enabled = false;
    bool cold_kv_prefetch = false;
    int kv_retrieve_stride = 1;
    bool vocab_block_embed_ = false;
    int cold_kv_hot_blocks = 0;
    bool lsa_indexer_enabled = false;
    std::string defect_kidx_codebook_path;
    bool smoke_test = false;
    int k_draft_override = 0;
    float default_temperature = 0.70f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    float default_presence_penalty = 0.0f;
    float default_frequency_penalty = 0.0f;
    float default_repetition_penalty = 1.0f;
    std::string answer_room_mode = "auto";
    int thinking_loop_tokens = 384;
    std::string loop_dir;
    int loop_depth = 1;
    std::string model_id_override;

    std::vector<int> deferred_spec_verify_buckets;
    std::vector<int> deferred_tree_verify_buckets;

    std::unique_ptr<OptcEngine> engine;
    std::unique_ptr<Stage3Drafter> drafter;
    std::unique_ptr<RollingKvArDrafterV3> drafter_v3;
    std::unique_ptr<OptcDmtpDrafter> drafter_dmtp;
    std::unique_ptr<SoloSpecM3Adapter> solospec;
    DmtpStepIo dmtp_io;
    DmtpSpecWhileState dmtp_spec_while;
    std::unordered_map<uint64_t, std::shared_ptr<DmtpPrefixEntry>> dmtp_prefix_cache;
    std::vector<uint64_t> dmtp_prefix_lru;
    std::vector<std::shared_ptr<DmtpPrefixEntry>> dmtp_prefix_recycle;
    static constexpr size_t kMaxDmtpPrefixCache = 4;
    InplaceDmtpPrefixEntry inplace_dmtp_prefix;
    InplaceDmtpPrefixEntry inplace_dmtp_prethink_prefix;
#if defined(_WIN32)
    std::unique_ptr<q4::FastBootLoaderBox> fast_loader_;
#endif
    MappedTopKDistBuf sampled_topk_buf;
    bool v3_use_sam = false;
    bool dmtp_use_sam = false;
    int dmtp_sam_max_k = 63;
    int dmtp_sam_min_match = 8;
    int dmtp_tail_hook_max_T = 0;
    bool solospec_use_sam = false;
    int solospec_sam_max_k = 0;
    int solospec_sam_min_match = 6;
    bool solospec_use_litetree = false;
    int solospec_bd = 15;
    int solospec_2p_tree_size = 32;
    SessionSam session_sam;
    BayesianSpecController spec_ctrl_{make_qwen4_bayesian_cfg()};
    std::string disk_model_fp_;
    std::string disk_kv_mode_;
    int drafter_eff_k = 0;
    std::mutex eng_mu;
    std::string served_model_id;
    std::string served_arch;

    std::vector<int32_t> resolved_eos_ids_;
    int32_t eos0_ = -1;
    int32_t eos1_ = -1;
    bool supports_think_ = true;
    std::string think_close_tag_;
    std::string think_wrap_str;
    std::vector<int32_t> think_wrap_raw_ids;
    int32_t think_end_tok = -1;
    int32_t think_open_tok = -1;

    std::atomic<bool> deferred_graph_stop_{false};
    std::thread deferred_graph_thread_;

    // Phase 3 Continuous Batching (`c=2..64`) VMM Pools, Lazy GDN/PLE Slabs & Solo Promotion State
    size_t                                                      total_vram_bytes_           = 0;
    size_t                                                      static_vram_base_bytes_     = 0;
    size_t                                                      batch_vram_budget_bytes_    = 0;
    int                                                         batch_max_slots_hw_         = 1;
    int                                                         batch_max_slots_configured_ = 1;
    bool                                                        batch_ready_                = false;
    bool                                                        state_slab_ptrs_dirty_      = false;
    q4_batch::Qwen4BatchKvMode                                  batch_kv_mode_              = q4_batch::QWEN4_KV_K8V8;
    q4::SoloRecurrentSlabInfo                                   slab_info_{};
    q4_batch::Qwen4BatchStateSlabDesc                           slab_desc_{};
    BatchCapabilities                                           batch_caps_{};
    VmmPagedBlockPool                                           qsa_kv_pool_{};
    LazySlotStateSlab                                           state_slab_{};
    LazySlotStateSlab                                           dmtp_kv_slab_{};
    q4::DmtpBatchKvSlabDesc                                     dmtp_kv_desc_{};
    SlotStateSlabConfig                                         dmtp_kv_slab_cfg_{};
    size_t                                                      dmtp_kv_off_mtp_kv_         = 0ULL;
    int32_t                                                     dmtp_kv_mtp_kv_dim_         = 0;
    bool                                                        dmtp_kv_slab_configured_    = false;
    bool                                                        dmtp_kv_slab_ptrs_dirty_    = false;
    uint64_t                                                    dmtp_kv_slot_mask_          = 0ULL;
    int32_t                                                     qwen4_batch_spec_max_slots_ = 0;
    size_t                                                      dmtp_kv_slot_stride_bytes_  = 0ULL;
    std::array<Qwen4BatchSlotState, q4_batch::kQwen4BatchMaxSlots> batch_slots_{};
    std::array<PleNgramHistory, q4_batch::kQwen4BatchMaxSlots>  slot_ple_histories_{};

    // Host-pinned GDN+PLE+idx_k_raw CoW prefix cache (reusable pinned pool, synced before recycling!)
    size_t                                                      max_cow_gdn_bytes_          = 0;
    size_t                                                      batch_cow_gdn_bytes_        = 0;
    uint64_t                                                    batch_cow_gdn_tick_         = 0;
    std::unordered_map<uint64_t, BatchCowGdnEntry>              batch_cow_gdn_cache_;
    std::vector<PinnedHostBuffer>                               batch_cow_pinned_pool_;

    // Solo -> Batch Mid-Generation Promotion Handoff State
    std::atomic<bool>                                           solo_promote_requested_{false};
    bool                                                        solo_promoted_pending_      = false;
    SoloPromoteHandoff                                          pending_solo_handoff_{};
    PleNgramHistory                                             pending_solo_ple_history_{};
    q4_batch::Qwen4BatchSampleParamsDevice                      pending_solo_sp_{};
    bool                                                        pending_solo_use_pen_       = false;
    struct PendingSoloThinkState {
        bool                 use_think_wrap = false;
        bool                 in_think       = false;
        bool                 wrap_triggered = false;
        int32_t              max_gen        = 0;
        int32_t              gen_n          = 0;
        int32_t              think_budget   = 0;
        std::string          think_tail_text;
        std::vector<int32_t> think_gen_ids;
        void reset() {
            use_think_wrap = false;
            in_think       = false;
            wrap_triggered = false;
            max_gen        = 0;
            gen_n          = 0;
            think_budget   = 0;
            think_tail_text.clear();
            think_gen_ids.clear();
        }
    };
    PendingSoloThinkState                                       pending_solo_think_{};
    std::map<int32_t, int32_t>                                  pending_solo_pen_counts_;
    bool                                                        pending_solo_used_dmtp_     = false;
    int32_t                                                     pending_solo_dmtp_pos_base_ = 0;
    int32_t                                                     pending_solo_dmtp_kv_len_   = 0;
    int32_t                                                     pending_solo_mtp_kv_len_    = 0;
    // Batched grammar-collapsed speculation: out-of-line zero-sync parallel verify (`c = 1..8`, `100% TVD = 0`).
    // Supports all-FSM batches (with or without DMTP drafter) and mixed FSM + unconstrained batches.
    // Returns `false` if no slot can speculate/warm (caller falls straight through to `T=1` masked decode).
#ifdef _MSC_VER
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    bool run_batched_grammar_spec_step_locked(
        const BatchStepPlan& plan,
        const std::array<bool, q4_batch::kQwen4BatchMaxSlots>& op_failed,
        const std::array<std::string, q4_batch::kQwen4BatchMaxSlots>& op_err,
        const std::array<int32_t, q4_batch::kQwen4BatchMaxSlots>& decode_op_indices,
        int n_dec,
        int live_active_cnt,
        bool any_decode_pen,
        const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
        std::chrono::steady_clock::time_point t_step0,
        BatchStepResult& res
    ) {
        constexpr int kMaxGrammarVerifyRows = 32;
        if (!engine || n_dec < 1 || n_dec > 8) return false;
        const int V = engine->rt.shape.vocab_size;
        const int varlen_cap = engine->batch_varlen_max_T();
        const int logits_row_cap = std::min<int>(
            (engine->spec_T_cap > 0) ? engine->spec_T_cap : kMaxGrammarVerifyRows,
            (engine->max_batch_cap > 0) ? engine->max_batch_cap : kMaxGrammarVerifyRows);
        const int max_T_verify = std::min<int>({
            kMaxGrammarVerifyRows,
            logits_row_cap,
            q4::engine_batch_spec_max_T(*engine),
            varlen_cap
        });
        if (max_T_verify < n_dec + 1 || varlen_cap < n_dec + 1) {
            return false;
        }

        const int32_t eff_q4_spec_max_slots = std::min<int32_t>(
            qwen4_effective_batch_spec_max_slots_(),
            optc_batch_spec_effective_max_slots(batch_caps_));
        const bool can_use_dmtp =
            batch_caps_.supports_batch_speculation &&
            optc_batch_spec_is_active_for_caps(batch_caps_) &&
            (drafter_dmtp != nullptr) &&
            (dmtp_kv_slab_.is_valid() || dmtp_kv_slab_configured_) &&
            (n_dec <= eff_q4_spec_max_slots) &&
            (live_active_cnt <= eff_q4_spec_max_slots);

        std::array<GrammarSpecPlan, 8> slot_gplans{};
        std::array<int32_t, 8>         slot_k{};
        std::array<int32_t, 8>         slot_max_k{};
        std::array<bool, 8>            slot_used_pure_bridge{};
        std::array<bool, 8>            slot_need_dmtp_draft{};
        std::array<bool, 8>            slot_dmtp_capable{};
        std::array<std::array<int32_t, 16>, 8> slot_drafts{};

        int n_pure_bridge_slots = 0;
        int n_dmtp_draft_slots  = 0;
        int n_dmtp_cold_slots   = 0;

        for (int r = 0; r < n_dec; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            // Continuity guard: invalidate DMTP draft KV if position has a gap.
            if (sl.draft_kv_valid &&
                (sl.dmtp_kv_slot < 0 || op.start_pos != (sl.draft_kv_pos_base + sl.draft_kv_len))) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
                sl.mtp_kv_len     = 0;
            }
            const bool wrap_active = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());
            const int32_t max_emit_k = std::max<int32_t>(0, std::min<int32_t>(16, op.max_emit_tokens) - 1);
            const int32_t ctx_k      = std::max<int32_t>(0, engine->max_seq_cap - 1 - op.start_pos);
            const int32_t max_k_i    = std::min({plan.spec_draft_k, max_emit_k, ctx_k, int32_t{15}});
            slot_max_k[static_cast<size_t>(r)] = max_k_i;

            if (sl.fsm != nullptr) {
                const bool fsm_ok = op.allow_spec && !sl.use_pen && !wrap_active &&
                                    (max_k_i >= 1) && !sl.fsm->is_dead() && !sl.fsm->is_finished();
                if (!fsm_ok) continue;
                const bool dmtp_warm = can_use_dmtp && sl.draft_kv_valid && (sl.dmtp_kv_slot >= 0);
                if (can_use_dmtp) slot_dmtp_capable[static_cast<size_t>(r)] = true;
                if (try_build_pure_bridge_plan(*sl.fsm, max_k_i, dmtp_warm, slot_gplans[static_cast<size_t>(r)])) {
                    slot_used_pure_bridge[static_cast<size_t>(r)] = true;
                    slot_k[static_cast<size_t>(r)] = static_cast<int32_t>(slot_gplans[static_cast<size_t>(r)].draft_tokens.size());
                    ++n_pure_bridge_slots;
                } else if (dmtp_warm) {
                    slot_need_dmtp_draft[static_cast<size_t>(r)] = true;
                    ++n_dmtp_draft_slots;
                } else if (can_use_dmtp) {
                    ++n_dmtp_cold_slots;
                }
            } else {
                const bool unc_ok = can_use_dmtp && op.allow_spec && !sl.use_pen && !wrap_active && (max_k_i >= 1);
                if (!unc_ok) continue;
                slot_dmtp_capable[static_cast<size_t>(r)] = true;
                if (sl.draft_kv_valid && sl.dmtp_kv_slot >= 0) {
                    slot_need_dmtp_draft[static_cast<size_t>(r)] = true;
                    ++n_dmtp_draft_slots;
                } else {
                    ++n_dmtp_cold_slots;
                }
            }
        }

        if (n_pure_bridge_slots == 0 && n_dmtp_draft_slots == 0 && n_dmtp_cold_slots == 0) {
            return false;
        }

        // Check combined VRAM headroom BEFORE touching engine batch spec scratch or DMTP slabs.
        bool dmtp_ready = false;
        {
            const int est_need_T = std::min<int>(max_T_verify, kMaxGrammarVerifyRows);
            const size_t est_eng_sc = estimate_engine_batch_spec_scratch_bytes_locked(est_need_T);
            const bool over_el = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                 ((batch_vmm_committed_bytes() + est_eng_sc) > batch_caps_.dynamic_vram_budget_bytes);
            if (over_el || !check_unified_vram_headroom_locked(est_eng_sc)) {
                return false;
            }
            if (can_use_dmtp && (n_dmtp_draft_slots > 0 || n_dmtp_cold_slots > 0)) {
                const size_t est_dmtp_sc = ((drafter_dmtp->batch_scratch_bytes() == 0ULL)
                    ? (drafter_dmtp->estimate_batch_scratch_bytes() + 4096ULL) : 0ULL)
                    + q4::dmtp_wide_batch_estimate_bytes(*drafter_dmtp, qwen4_batch_spec_max_slots_);
                const int min_new_slabs = (n_dmtp_draft_slots == 0 && n_dmtp_cold_slots > 0) ? 1 : 0;
                const size_t est_tot = est_eng_sc + est_dmtp_sc + estimate_needed_dmtp_slab_bytes_locked(min_new_slabs);
                const bool dmtp_over = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                       ((batch_vmm_committed_bytes() + est_tot) > batch_caps_.dynamic_vram_budget_bytes);
                if (!dmtp_over && check_unified_vram_headroom_locked(est_tot) && ensure_dmtp_kv_slab_init_locked()) {
                    dmtp_ready = true;
                }
            }
        }
        if (!dmtp_ready) {
            slot_need_dmtp_draft.fill(false);
            n_dmtp_draft_slots = 0;
            n_dmtp_cold_slots  = 0;
            if (n_pure_bridge_slots == 0) {
                return false;
            }
        }

        // Batched DMTP Draft ONLY for non-bridge slots that want neural proposals
        if (dmtp_ready && n_dmtp_draft_slots > 0) {
            std::array<q4::DmtpBatchDraftSeq, 8> draft_seqs{};
            std::array<int32_t, 8>               draft_to_dec{};
            int n_dr = 0;
            const int neural_k_cap = std::min<int>({
                (n_dec <= 4) ? optc_batch_spec_k_low(batch_caps_.batch_spec_max_k_low)
                             : optc_batch_spec_k_high(batch_caps_.batch_spec_max_k_high),
                drafter_dmtp->dmtp_total_drafts,
                7
            });
            for (int r = 0; r < n_dec; ++r) {
                if (!slot_need_dmtp_draft[static_cast<size_t>(r)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t kd = std::min<int32_t>(slot_max_k[static_cast<size_t>(r)], neural_k_cap);
                if (kd <= 0) continue;
                int32_t anc = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (anc < 0 || anc >= V) anc = 0;
                q4::DmtpBatchDraftSeq dsq{};
                dsq.kv_slot       = sl.dmtp_kv_slot;
                dsq.anchor_tok    = anc;
                dsq.frontier      = op.start_pos;
                dsq.dmtp_pos_base = sl.draft_kv_pos_base;
                dsq.mtp_pos_base  = sl.mtp_kv_pos_base;
                dsq.k_draft       = kd;
                draft_seqs[static_cast<size_t>(n_dr)]   = dsq;
                draft_to_dec[static_cast<size_t>(n_dr)] = r;
                ++n_dr;
            }
            if (n_dr > 0) {
                if (dmtp_kv_slab_ptrs_dirty_) {
                    OPTC_CK(dmtp_kv_slab_.sync_slot_ptrs_to_device(engine->st_main)
                            ? cudaSuccess : cudaErrorUnknown);
                    dmtp_kv_slab_ptrs_dirty_ = false;
                }
                std::array<int32_t, 8 * 8> h_drafts{};
                if (q4::dmtp_wide_draft_batched(
                        *drafter_dmtp, dmtp_kv_desc_, draft_seqs.data(), n_dr, h_drafts.data(), engine->st_main)) {
                    for (int si = 0; si < n_dr; ++si) {
                        const int r = draft_to_dec[static_cast<size_t>(si)];
                        const int kd = draft_seqs[static_cast<size_t>(si)].k_draft;
                        const int op_i = decode_op_indices[static_cast<size_t>(r)];
                        const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                        int32_t raw_d[8]{};
                        for (int k = 0; k < kd; ++k) {
                            int32_t dt = h_drafts[static_cast<size_t>(si * 8 + k)];
                            if (dt < 0 || dt >= V) dt = 0;
                            raw_d[k] = dt;
                        }
                        if (sl.fsm != nullptr) {
                            slot_gplans[static_cast<size_t>(r)] = sl.fsm->build_spec_plan(
                                raw_d, kd, slot_max_k[static_cast<size_t>(r)], nullptr,
                                /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
                            slot_k[static_cast<size_t>(r)] = static_cast<int32_t>(
                                slot_gplans[static_cast<size_t>(r)].draft_tokens.size());
                        } else {
                            slot_k[static_cast<size_t>(r)] = kd;
                            for (int k = 0; k < kd; ++k) {
                                slot_drafts[static_cast<size_t>(r)][static_cast<size_t>(k)] = raw_d[k];
                            }
                        }
                    }
                }
            }
        }

        // Fairly clamp total verify rows <= max_T_verify (<= 32 -> single rt.scratch.logits chunk!).
        (void)clamp_batch_grammar_verify_rows(n_dec, slot_k.data(), max_T_verify, slot_gplans.data());

        // Safe speculative lookahead QSA KV page allocation (`allow_evict_draft=false`; trim `K_i` on decline).
        if (slab_info_.n_qsa_layers > 0 && qsa_kv_pool_.is_valid()) {
            std::array<bool, q4_batch::kQwen4BatchMaxSlots> lookahead_bt_dirty{};
            for (int r = 0; r < n_dec; ++r) {
                int32_t& k_i = slot_k[static_cast<size_t>(r)];
                if (k_i <= 0) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];

                const int32_t end_pos_spec      = op.start_pos + k_i + 1;
                const int32_t pages_needed_spec = (end_pos_spec + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed_spec > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed_spec - sl.num_qsa_pages;
                    bool alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (alloc_ok) {
                        std::vector<int32_t> new_pages;
                        if (!qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                            alloc_ok = false;
                        } else {
                            sl.num_qsa_pages += delta;
                            if (sl.lease_id != 0ULL) {
                                const int32_t covered = std::min(delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                                sl.lease_materialized += covered;
                            }
                            lookahead_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        }
                    }
                    if (!alloc_ok) {
                        const int32_t max_pos_cap = sl.num_qsa_pages * kKvPageTokens;
                        k_i = std::max<int32_t>(0, std::min<int32_t>(k_i, max_pos_cap - op.start_pos - 1));
                    }
                }
                if (k_i > 0) {
                    const int32_t first_lp = op.start_pos / kKvPageTokens;
                    const int32_t last_lp  = (op.start_pos + k_i) / kKvPageTokens;
                    const int32_t cow_lim  = std::min(last_lp, sl.registered_blocks - 1);
                    if (first_lp <= cow_lim) {
                        const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                        for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            bool cow_ok = true;
                            if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                cow_ok = false;
                            }
                            if (cow_ok) {
                                const int32_t wp = qsa_kv_pool_.ensure_writable_page(
                                    op.slot_id, lp, engine->st_main, sl.lease_id);
                                if (wp < 0) {
                                    cow_ok = false;
                                } else if (wp != old_pid) {
                                    if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                                        ++sl.lease_materialized;
                                    }
                                    lookahead_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                                }
                            }
                            if (!cow_ok) {
                                k_i = std::max<int32_t>(0, lp * kKvPageTokens - op.start_pos - 1);
                                break;
                            }
                        }
                    }
                }
                if (!slot_gplans[static_cast<size_t>(r)].draft_tokens.empty()) {
                    trim_grammar_spec_plan(slot_gplans[static_cast<size_t>(r)], k_i);
                }
            }
            for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                if (lookahead_bt_dirty[static_cast<size_t>(sid)]) {
                    OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, engine->st_main)
                            ? cudaSuccess : cudaErrorUnknown);
                }
            }
        }

        int total_k = 0;
        for (int r = 0; r < n_dec; ++r) total_k += slot_k[static_cast<size_t>(r)];
        if (total_k == 0 && (!dmtp_ready || n_dmtp_cold_slots == 0)) {
            return false;
        }

        // Pack Mixed-Slot CSR (`T_verify <= 32`) + Per-Row FSM Mask Descriptors
        q4_batch::Qwen4BatchStepMetaDevice meta{};
        std::memset(&meta, 0, sizeof(meta));
        for (int r = 0; r < q4_batch::kQwen4BatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
        for (int s = 0; s < q4_batch::kQwen4BatchMaxSlots; ++s) {
            meta.seq_slot_id[s]  = -1;
            meta.emit_slot_id[s] = -1;
        }
        std::array<int32_t, kMaxGrammarVerifyRows> flat_toks{};
        std::array<q4_batch::Qwen4BatchSampleParamsDevice, kMaxGrammarVerifyRows> sp_rows{};
        std::vector<FsmGpuMaskBuffer::BatchSpecRowMaskEntry> mask_entries;
        mask_entries.reserve(kMaxGrammarVerifyRows);

        int row_cur         = 0;
        int max_pos_in_step = 0;
        bool any_sampled_fsm = false;
        for (int r = 0; r < n_dec; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int k_i  = slot_k[static_cast<size_t>(r)];
            const auto& gp = slot_gplans[static_cast<size_t>(r)];
            if (sl.fsm != nullptr && sl.sample_params.temperature > 0.0f && sl.sample_params.top_k > 1) {
                any_sampled_fsm = true;
            }
            meta.seq_slot_id[r]   = op.slot_id;
            meta.seq_row_start[r] = row_cur;
            for (int j = 0; j <= k_i && row_cur < kMaxGrammarVerifyRows; ++j) {
                int32_t tk = 0;
                if (j == 0) {
                    tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                } else if (sl.fsm != nullptr && static_cast<size_t>(j - 1) < gp.draft_tokens.size()) {
                    tk = gp.draft_tokens[static_cast<size_t>(j - 1)];
                } else {
                    tk = slot_drafts[static_cast<size_t>(r)][static_cast<size_t>(j - 1)];
                }
                if (tk < 0 || tk >= V) tk = 0;
                const int32_t pos_j = op.start_pos + j;
                flat_toks[static_cast<size_t>(row_cur)] = tk;
                meta.row_to_slot[row_cur]  = op.slot_id;
                meta.row_pos[row_cur]      = pos_j;
                meta.emit_row_idx[row_cur] = row_cur;
                meta.emit_slot_id[row_cur] = op.slot_id;
                meta.emit_pos[row_cur]     = pos_j;
                sp_rows[static_cast<size_t>(row_cur)]     = sl.sample_params;
                sp_rows[static_cast<size_t>(row_cur)].pos = pos_j;
                if (pos_j > max_pos_in_step) max_pos_in_step = pos_j;

                FsmGpuMaskBuffer::BatchSpecRowMaskEntry me{};
                if (sl.fsm != nullptr) {
                    me.fsm = sl.fsm.get();
                    if (static_cast<size_t>(j) < gp.row_states.size()) {
                        me.snapshot = &gp.row_states[static_cast<size_t>(j)];
                    }
                    me.allow_finished_inactive = (j > 0);
                }
                mask_entries.push_back(me);
                ++row_cur;
            }
        }
        meta.seq_row_start[n_dec] = row_cur;
        meta.n_rows = row_cur;
        meta.n_seqs = n_dec;
        meta.n_emit = row_cur;

        // Mixed-slot sparse penalties: disable ONLY for speculated (`slot_k[r] > 0`) rows so penalized `K_i == 0`
        // slots (both unconstrained and FSM) preserve exact presence/frequency/repetition penalties!
        std::vector<q4_batch::Qwen4SparsePenaltyEntry> pen_entries;
        std::array<int32_t, kMaxGrammarVerifyRows + 1> pen_row_offsets{};
        std::array<int32_t, kMaxGrammarVerifyRows>     pen_use_pen{};
        if (any_decode_pen) {
            pack_sparse_penalties_to_host(meta.row_to_slot, row_cur, pen_entries, pen_row_offsets, pen_use_pen);
            for (int r = 0; r < n_dec; ++r) {
                if (slot_k[static_cast<size_t>(r)] > 0) {
                    for (int rr = meta.seq_row_start[r]; rr < meta.seq_row_start[r + 1]; ++rr) {
                        pen_use_pen[static_cast<size_t>(rr)] = 0;
                    }
                }
            }
        }

        if (engine->thinkingless_loaded()) {
            std::array<float, kMaxGrammarVerifyRows> row_scales{};
            for (int rr = 0; rr < row_cur; ++rr) {
                const int32_t rsid = meta.row_to_slot[rr];
                row_scales[static_cast<size_t>(rr)] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
            }
            engine->upload_batch_thinkingless_scales(row_scales.data(), row_cur);
        }

        const bool want_taps = dmtp_ready && (n_dmtp_draft_slots > 0 || n_dmtp_cold_slots > 0);
        std::array<int32_t, kMaxGrammarVerifyRows> verify_out{};
        engine->run_batched_spec_verify_step(
            row_cur, n_dec, max_pos_in_step,
            flat_toks.data(), meta, sp_rows.data(),
            pen_entries.data(), pen_entries.size(),
            pen_row_offsets.data(), pen_use_pen.data(),
            kv_desc, slab_desc_, batch_kv_mode_,
            slot_ple_histories_.data(), /*capture_taps=*/want_taps,
            verify_out.data());

        // Apply exact FSM bitmasks onto `engine->rt.scratch.logits[0..row_cur-1]` and re-sample FSM rows (TVD = 0!).
        const FsmGpuMaskBuffer::BatchUpload fsm_up = fsm_mask_buf_.upload_batch_spec_rows(
            mask_entries, V, engine->st_main);
        if (fsm_up.n_active_rows > 0) {
            const std::vector<int32_t> masked_greedy = engine->finish_spec_verify_masked_greedy(
                row_cur, fsm_up.d_masks, fsm_up.d_active, fsm_up.mask_row_stride);
            for (int r = 0; r < n_dec; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                if (sl.fsm == nullptr) continue;
                const bool is_greedy = (sl.sample_params.temperature <= 0.0f || sl.sample_params.top_k <= 1);
                if (is_greedy) {
                    const int r0 = meta.seq_row_start[r];
                    const int r1 = meta.seq_row_start[r + 1];
                    for (int rr = r0; rr < r1; ++rr) {
                        verify_out[static_cast<size_t>(rr)] = masked_greedy[static_cast<size_t>(rr)];
                    }
                }
            }
            if (any_sampled_fsm) {
                if (d_fsm_sample_pos_ == nullptr) {
                    OPTC_CK(cudaMalloc(&d_fsm_sample_pos_, kMaxGrammarVerifyRows * sizeof(int32_t)));
                }
                OPTC_CK(cudaMemcpyAsync(
                    d_fsm_sample_pos_, meta.row_pos,
                    static_cast<size_t>(row_cur) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, engine->st_main));
                for (int r = 0; r < n_dec; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                    if (sl.fsm == nullptr || sl.sample_params.temperature <= 0.0f || sl.sample_params.top_k <= 1) {
                        continue;
                    }
                    const int r0  = meta.seq_row_start[r];
                    const int b_i = meta.seq_row_start[r + 1] - r0;
                    q4::launch_sample_radix_topk64(
                        engine->rt.scratch.logits + static_cast<size_t>(r0) * static_cast<size_t>(V),
                        engine->rt.scratch.argmax_blk_val,
                        engine->rt.scratch.argmax_blk_idx,
                        d_fsm_sample_pos_ + r0,
                        engine->rt.scratch.out_tokens + r0,
                        b_i, V,
                        sl.sample_params.top_k,
                        sl.sample_params.temperature,
                        sl.sample_params.top_p,
                        sl.sample_params.min_p,
                        sl.sample_params.seed,
                        engine->st_main,
                        nullptr, nullptr, 0.0f, 0.0f, 0, 1.0f);
                }
                OPTC_CK(cudaStreamSynchronize(engine->st_main));
                std::array<int32_t, kMaxGrammarVerifyRows> h_samp_out{};
                OPTC_CK(cudaMemcpy(
                    h_samp_out.data(), engine->rt.scratch.out_tokens,
                    static_cast<size_t>(row_cur) * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int r = 0; r < n_dec; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                    if (sl.fsm == nullptr || sl.sample_params.temperature <= 0.0f || sl.sample_params.top_k <= 1) {
                        continue;
                    }
                    const int r0 = meta.seq_row_start[r];
                    const int r1 = meta.seq_row_start[r + 1];
                    for (int rr = r0; rr < r1; ++rr) {
                        verify_out[static_cast<size_t>(rr)] = h_samp_out[static_cast<size_t>(rr)];
                    }
                }
            }
        }

        // Protocol A Coupled Acceptance (TVD = 0) + `<think>` Mid-Burst + `sl.fsm->advance_token`
        std::array<int32_t, 8>             seq_n_commit{};
        std::array<bool, 8>                want_drafter_ingest{};
        std::array<BatchStepSlotOutput, 8> spec_outs{};
        const bool is_synthetic_mini_b = (engine->rt.shape.n_layers == 4 && V <= 1024);
        const int wrap_sz              = static_cast<int>(think_wrap_raw_ids.size());

        for (int r = 0; r < n_dec; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int r0   = meta.seq_row_start[r];
            const int k_i  = slot_k[static_cast<size_t>(r)];

            auto arm_slot_think_wrap = [&]() {
                sl.pending_wrap_ids.resize(think_wrap_raw_ids.size());
                for (size_t wi = 0; wi < think_wrap_raw_ids.size(); ++wi) {
                    int32_t wtid = think_wrap_raw_ids[wi];
                    if (wtid < 0 || wtid >= V) {
                        wtid = is_synthetic_mini_b ? (((wtid % V) + V) % V) : 0;
                    }
                    sl.pending_wrap_ids[wi] = wtid;
                }
                sl.pending_wrap_pos = 0;
                sl.wrap_triggered   = true;
                sl.in_think         = false;
                sl.think_tail_text.clear();
                sl.think_gen_ids.clear();
            };
            auto update_slot_think_closed = [&](int32_t tid_chk) {
                if (!sl.in_think) return;
                if (think_end_tok >= 0) {
                    if (tid_chk == think_end_tok) {
                        sl.in_think = false;
                        sl.think_tail_text.clear();
                        sl.think_gen_ids.clear();
                    }
                    return;
                }
                const std::string piece = tok_->decode_token(tid_chk);
                if (!piece.empty()) {
                    sl.think_tail_text += piece;
                    if (!think_close_tag_.empty() &&
                        sl.think_tail_text.find(think_close_tag_) != std::string::npos) {
                        sl.in_think = false;
                        sl.think_tail_text.clear();
                        sl.think_gen_ids.clear();
                    } else if (sl.think_tail_text.size() > 64) {
                        sl.think_tail_text.erase(0, sl.think_tail_text.size() - 32);
                    }
                }
            };

            int32_t raw_toks[16]{};
            int raw_n      = 0;
            int accepted_k = 0;
            for (int j = 0; j < k_i; ++j) {
                const int32_t pred = verify_out[static_cast<size_t>(r0 + j)];
                raw_toks[raw_n++] = pred;
                if (pred == flat_toks[static_cast<size_t>(r0 + 1 + j)]) {
                    ++accepted_k;
                    if (is_eos_token(pred, V)) break;
                } else {
                    break;
                }
            }
            if (accepted_k == k_i && (raw_n == 0 || !is_eos_token(raw_toks[raw_n - 1], V))) {
                raw_toks[raw_n++] = verify_out[static_cast<size_t>(r0 + k_i)];
            }
            raw_n = std::min(raw_n, std::max<int>(1, std::min<int>(16, op.max_emit_tokens)));

            BatchStepSlotOutput out{};
            out.slot_id = op.slot_id;
            int n_state_commit = 1;
            bool ingest_ok = true;

            if (sl.pending_wrap_pos < sl.pending_wrap_ids.size()) {
                const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                    sl.pending_wrap_ids.clear();
                    sl.pending_wrap_pos = 0;
                }
                out.n_emitted         = 1;
                out.emitted_tokens[0] = wtok;
                out.hit_eos           = false;
                sl.gen_n             += 1;
                if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                if (sl.use_pen) sl.pen_counts[wtok] += 1;
                n_state_commit = 1;
                ingest_ok      = false;
                sl.draft_kv_valid = false;
            } else {
                for (int j = 0; j < raw_n; ++j) {
                    const int32_t tok = raw_toks[j];
                    const bool is_eos = (tok < 0 || tok >= V || is_eos_token(tok, V));
                    const int32_t pos_after = op.start_pos + j + 1;
                    const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                          (wrap_sz > 0) &&
                                          (sl.gen_n + wrap_sz < sl.max_gen) &&
                                          (pos_after + wrap_sz + 2 < engine->max_seq_cap);
                    if (is_eos && can_wrap) {
                        arm_slot_think_wrap();
                        const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                        if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                            sl.pending_wrap_ids.clear();
                            sl.pending_wrap_pos = 0;
                        }
                        out.emitted_tokens[out.n_emitted++] = wtok;
                        out.hit_eos = false;
                        sl.gen_n   += 1;
                        if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                        if (sl.use_pen) sl.pen_counts[wtok] += 1;
                        n_state_commit    = j + 1;
                        ingest_ok         = false;
                        sl.draft_kv_valid = false;
                        break;
                    } else if (is_eos) {
                        out.hit_eos       = true;
                        if (sl.fsm) (void)sl.fsm->advance_token(tok);
                        n_state_commit    = j + 1;
                        ingest_ok         = false;
                        sl.draft_kv_valid = false;
                        break;
                    } else {
                        out.emitted_tokens[out.n_emitted++] = tok;
                        sl.gen_n += 1;
                        if (sl.fsm) (void)sl.fsm->advance_token(tok);
                        if (sl.use_pen) sl.pen_counts[tok] += 1;
                        n_state_commit = j + 1;
                        if (sl.in_think) {
                            update_slot_think_closed(tok);
                            if (sl.in_think) {
                                sl.think_gen_ids.push_back(tok);
                                if (sl.think_gen_ids.size() > 1024ULL) {
                                    sl.think_gen_ids.erase(
                                        sl.think_gen_ids.begin(),
                                        sl.think_gen_ids.begin() + static_cast<ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                }
                                const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                            (wrap_sz > 0) &&
                                                            (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                            (pos_after + wrap_sz + 2 < engine->max_seq_cap);
                                if (can_wrap_after &&
                                    (sl.gen_n >= sl.think_budget ||
                                     detect_thinking_loop(sl.think_gen_ids, thinking_loop_tokens))) {
                                    arm_slot_think_wrap();
                                    ingest_ok         = false;
                                    sl.draft_kv_valid = false;
                                    break;
                                }
                            }
                        }
                        if (sl.fsm && (sl.fsm->is_dead() || sl.fsm->is_finished())) {
                            ingest_ok         = false;
                            sl.draft_kv_valid = false;
                            break;
                        }
                    }
                }
            }

            if (slot_used_pure_bridge[static_cast<size_t>(r)] || !slot_need_dmtp_draft[static_cast<size_t>(r)]) {
                sl.draft_kv_valid = false;
            }

            sl.cur_pos           = op.start_pos + n_state_commit;
            out.new_pos          = sl.cur_pos;
            out.pages_allocated  = sl.num_qsa_pages;
            res.decode_tokens_emitted += out.n_emitted;
            if (k_i > 0) {
                res.spec_drafted  += k_i;
                res.spec_accepted += std::max<int>(0, std::min({accepted_k, k_i, n_state_commit - 1}));
            }

            seq_n_commit[static_cast<size_t>(r)]        = n_state_commit;
            want_drafter_ingest[static_cast<size_t>(r)] =
                want_taps && ingest_ok && slot_dmtp_capable[static_cast<size_t>(r)] && !out.hit_eos &&
                (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) && (n_state_commit <= 8);
            if (!want_drafter_ingest[static_cast<size_t>(r)]) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
                sl.mtp_kv_len     = 0;
            }
            spec_outs[static_cast<size_t>(r)]           = std::move(out);
        }

        // Selective Post-Verify Target State Commit
        engine->commit_batched_spec_state(
            n_dec, seq_n_commit.data(), meta, flat_toks.data(),
            kv_desc, slab_desc_, slot_ple_histories_.data());

        // Optional Post-Verify Batched DMTP Ingest (when DMTP is active & taps were captured)
        if (want_taps) {
            std::array<q4::DmtpBatchIngestSeq, 8> ingest_seqs{};
            std::array<int32_t, 8>                ingest_slot_ids{};
            int n_ingest = 0;
            const size_t needed_sc = ((drafter_dmtp->batch_scratch_bytes() == 0ULL)
                ? (drafter_dmtp->estimate_batch_scratch_bytes() + 4096ULL) : 0ULL)
                + q4::dmtp_wide_batch_estimate_bytes(*drafter_dmtp, qwen4_batch_spec_max_slots_);
            for (int r = 0; r < n_dec; ++r) {
                if (!want_drafter_ingest[static_cast<size_t>(r)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                if (!try_acquire_slot_dmtp_kv_locked(sl, needed_sc)) {
                    sl.draft_kv_valid = false;
                    continue;
                }
                if (!sl.draft_kv_valid) {
                    sl.draft_kv_pos_base = op.start_pos;
                    sl.draft_kv_len      = 0;
                    sl.mtp_kv_pos_base   = op.start_pos;
                    sl.mtp_kv_len        = 0;
                }
                q4::DmtpBatchIngestSeq isq{};
                isq.kv_slot   = sl.dmtp_kv_slot;
                isq.row_start = meta.seq_row_start[r];
                isq.n_commit  = seq_n_commit[static_cast<size_t>(r)];
                isq.start_pos = op.start_pos;
                const auto& out_r = spec_outs[static_cast<size_t>(r)];
                for (int j = 0; j + 1 < isq.n_commit && j < out_r.n_emitted && j < 8; ++j) {
                    isq.emitted_toks[j] = out_r.emitted_tokens[j];
                }
                ingest_slot_ids[static_cast<size_t>(n_ingest)] = op.slot_id;
                ingest_seqs[static_cast<size_t>(n_ingest++)]   = isq;
            }
            if (n_ingest > 0) {
                if (dmtp_kv_slab_ptrs_dirty_) {
                    OPTC_CK(dmtp_kv_slab_.sync_slot_ptrs_to_device(engine->st_main)
                            ? cudaSuccess : cudaErrorUnknown);
                    dmtp_kv_slab_ptrs_dirty_ = false;
                }
                const int tap_T_stride = (engine->last_tap_T >= row_cur) ? engine->last_tap_T : row_cur;
                const bool ingest_done = q4::dmtp_wide_ingest_batched(
                    *drafter_dmtp, engine->tap_buffer_device(), engine->last_layer_dX(), tap_T_stride,
                    dmtp_kv_desc_, ingest_seqs.data(), n_ingest, engine->st_main);
                for (int ii = 0; ii < n_ingest; ++ii) {
                    auto& sl = batch_slots_[static_cast<size_t>(ingest_slot_ids[static_cast<size_t>(ii)])];
                    if (ingest_done) {
                        sl.draft_kv_len  += ingest_seqs[static_cast<size_t>(ii)].n_commit;
                        sl.mtp_kv_len    += std::max<int32_t>(0, ingest_seqs[static_cast<size_t>(ii)].n_commit - 1);
                        sl.draft_kv_valid = true;
                    } else {
                        sl.draft_kv_valid = false;
                    }
                }
            }
        }

        // Assemble `BatchStepResult` in exact `plan.seq_ops` order
        const int n_ops = static_cast<int>(plan.seq_ops.size());
        res.ok          = true;
        res.spec_rounds = (total_k > 0) ? 1 : 0;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));
        std::array<int32_t, q4_batch::kQwen4BatchMaxSlots> op_to_dec{};
        op_to_dec.fill(-1);
        for (int r = 0; r < n_dec; ++r) {
            op_to_dec[static_cast<size_t>(decode_op_indices[static_cast<size_t>(r)])] = r;
        }
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            const int dec_r = op_to_dec[static_cast<size_t>(i)];
            if (dec_r >= 0) {
                res.slot_outputs.push_back(std::move(spec_outs[static_cast<size_t>(dec_r)]));
            } else {
                BatchStepSlotOutput out{};
                out.slot_id         = op.slot_id;
                out.failed          = op_failed[static_cast<size_t>(i)];
                out.error_msg       = op_err[static_cast<size_t>(i)];
                if (op.slot_id < batch_max_slots_configured_) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                }
                res.slot_outputs.push_back(std::move(out));
            }
        }
        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return true;
    }

    FsmVocabCache                                               fsm_vcache_;
    FsmGpuMaskBuffer                                            fsm_mask_buf_;
    int32_t*                                                    d_fsm_sample_pos_ = nullptr;

    mid_edit::MidEditHealConfig                                 mid_edit_cfg_{};
    bool                                                        mid_edit_active_ = false;
    mutable std::atomic<uint64_t>                               mid_edit_hits_{0};
    mutable std::atomic<uint64_t>                               mid_edit_fallbacks_{0};
    mutable std::atomic<uint64_t>                               mid_edit_tokens_saved_{0};
    mutable std::atomic<uint64_t>                               mid_edit_tokens_recomputed_{0};
};

} // namespace

std::unique_ptr<IModelRunner> create_qwen4_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<Qwen4Runner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

} // namespace optc
