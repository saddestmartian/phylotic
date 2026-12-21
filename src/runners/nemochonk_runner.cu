// NemoChonk-Nano-95B-A7B Blackwell CUDA Runner (`src/runners/nemochonk_runner.cu`, sm_120a, -rdc=false)
// Isolated TU implementing `IModelRunner` for `ArchFamily::NEMOCHONK_LATENT_MOE`:
//   - 3-stream Wide Residual trunk (`ExpandStreams` broadcast -> 40L hybrid -> `wide_residual_readout` + `final_norm` -> EXL3 `lm_head`)
//   - 32 Gated DeltaProduct (GDP P=3 Householder, K_conv=4, H=24, Dk=128, Dv=64) layers with O(1) rollback snapshots
//   - 8 NoPE Sparse MQA (16Q/1KV, HD=256, 512-tok paged KV: K8V8 default, K4V4, FP16) + DSA Lightning Indexer (4H, HD=128, topk=2048)
//   - 28 Shortcut Latent-MoE (512E top-10, L=768, I=4096, DS3 router, pre-attn shortcut read + post-attn shared expert) + 4 Dense + 8 None
//   - EXL3 `mul1` 2.0/2.5/3.0 bpw linear & CSR MoE kernels (`kernels/exl3_mul1_gemm.cuh`)
//   - Optional DFlash-2 speculative drafter (5L: 4x SWA W=4096 + 1x FULL NoPE, K_conv=4, top_k=32, B=16, mask=999)
//   - Persistent T=1 `WHILE` & T=B `SPEC_WHILE` CUDA Graphs + live/host prefix reuse + `answer_room` wrap-up.
//
// Zero edits to `qwen4_runner.cu`, `dense_hybrid_runner.cu`, or any Qwen4/Muse kernels!

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "optc/arena.hpp"
#include "optc/chat_template.hpp"
#include "optc/container.hpp"
#include "optc/http_server.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/model_shape.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/runner_factory.hpp"
#include "optc/session_sam.hpp"
#include "optc/tokenizer.hpp"

#include "dflash2_drafter.cuh"
#include "exl3_mul1_gemm.cuh"
#include "nemochonk_ops.cuh"
#include "nvfp4_dense_gemm.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NEMO_CPU_PAUSE() _mm_pause()
#else
#define NEMO_CPU_PAUSE() ((void)0)
#endif

namespace optc {
namespace {

inline bool optc_nemo_env_flag(const char* key, bool def_val) noexcept {
    const char* v = std::getenv(key);
    if (!v || !*v) return def_val;
    if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

inline bool optc_nemo_prefill_chunk_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_NEMOCHONK_PREFILL_CHUNK");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_nemo_prefill_chunk_default() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NEMOCHONK_PREFILL_CHUNK");
        if (!v || !*v) return 2048;
        const int parsed = std::atoi(v);
        if (parsed < 32) return 32;
        if (parsed > 2048) return 2048;
        return parsed;
    }();
    return val;
}

inline int optc_nemo_dflash_full_window_override() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_DFLASH_FULL_WINDOW");
        if (!v || !*v) return 0; // 0 = auto (exact max_ctx <= 68K; 16K @ <=256K; 8K @ >256K)
        const int parsed = std::atoi(v);
        if (parsed < 512) return 512;
        return parsed;
    }();
    return val;
}

inline bool optc_nemo_sam_env() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_SAM", true);
    return enabled;
}

inline int optc_nemo_sam_max_k_env() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_SAM_MAX_K");
        if (!v || !*v) return 63;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 63) return 63;
        return parsed;
    }();
    return val;
}

inline int optc_nemo_sam_min_match_env() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_SAM_MIN_MATCH");
        if (!v || !*v) return 6;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

inline bool optc_nemo_sam_graphs_enabled() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_SAM_GRAPHS", true);
    return enabled;
}

inline bool optc_nemo_fp8_dsa() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_FP8_DSA", true);
    return enabled;
}

inline bool optc_nemo_draft_head_48k() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_DRAFT_HEAD_48K", true);
    return enabled;
}

inline bool optc_nemo_batched_proj() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_BATCHED_PROJ", true);
    return enabled;
}

// Bitmask for 2-stream Shortcut-MoE || Attention overlap:
//   bit 0 (1): T == 1 decode
//   bit 1 (2): 2 <= T <= 8 (DFlash-2 B=4)
//   bit 2 (4): 9 <= T <= 16 (DFlash-2 B=16)
//   bit 3 (8): T > 16 prefill
inline int optc_nemo_moe_2stream_mask() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_MOE_2STREAM");
        if (!v || !*v) return 15; // all regimes ON by default (ablate & tune!)
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        if ((v[0] == '1' && v[1] == '\0') || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
            std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 || std::strcmp(v, "all") == 0) {
            return 15;
        }
        return std::atoi(v) & 15;
    }();
    return val;
}

inline int optc_nemo_moe_fused_w2_had_t_min() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_MOE_FUSED_W2_HAD_T_MIN");
        // Wave N5 RTX 5090 paired verification: prefetched POST_HAD W1->W2 wins on BOTH B=8 (-213..-276 us/rd)
        // and B=16 (-31..-62 us/rd) while eliminating 28 input_had launches/rd and saving VRAM.
        if (!v || !*v) return 8;
        const int parsed = std::atoi(v);
        return (parsed <= 0) ? 1000000 : parsed;
    }();
    return val;
}

inline bool optc_nemo_batched_proj_prefill() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_BATCHED_PROJ_PREFILL", true);
    return enabled;
}

inline bool optc_nemo_async_tree_commit() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_ASYNC_TREE_COMMIT", true);
    return enabled;
}

// Bitmask for 8x QSA DSA on st_dsa_ || QSA QKV + kv_scatter:
//   bit 0 (1): T == 1, bit 1 (2): 2 <= T <= 8, bit 2 (4): 9 <= T <= 16, bit 3 (8): T > 16 prefill
inline int optc_nemo_async_dsa_mask() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_ASYNC_DSA_MASK");
        // Live 95B paired ablation (Wave N5): bits 0|1|2 (T<=16 decode/tree) win -117 us/tok (T=1) & -62 us/rd (B=8);
        // bit 3 (T>16 prefill) adds 3rd-stream SM contention (+66 ms @ 64K) -> default 7!
        if (!v || !*v) return 7;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        if ((v[0] == '1' && v[1] == '\0') || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
            std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 || std::strcmp(v, "all") == 0) {
            return 15;
        }
        return std::atoi(v) & 15;
    }();
    return val;
}

inline bool optc_nemo_dsa_graph_if() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_DSA_GRAPH_IF", true);
    return enabled;
}

// Bitmask for Branch B router_topk_csr (st_rtr_) || latent_down (st_moe_):
//   bit 0 (1): T == 1, bit 1 (2): 2 <= T <= 8, bit 2 (4): 9 <= T <= 16, bit 3 (8): T > 16 prefill
inline int optc_nemo_async_router_mask() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_ASYNC_ROUTER_MASK");
        // Live 95B paired ablation (Wave N5): bits 0|1|2 (T<=16 decode/tree) win -11..-12 us/rd (B=8);
        // bit 3 (T>16 prefill) adds 3rd-stream SM contention (+85.5 ms @ 64K) -> default 7!
        if (!v || !*v) return 7;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        if ((v[0] == '1' && v[1] == '\0') || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
            std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 || std::strcmp(v, "all") == 0) {
            return 15;
        }
        return std::atoi(v) & 15;
    }();
    return val;
}

inline bool optc_nemo_snap_phase2_defer() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_SNAP_PHASE2_DEFER", true);
    return enabled;
}

inline size_t optc_nemo_moe_ws_bytes(int H) noexcept {
    static const int mb_ovr = []() -> int {
        const char* v = std::getenv("OPTC_NANO_MOE_WS_MB");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 8) return 8;
        if (parsed > 256) return 256;
        return parsed;
    }();
    if (mb_ovr > 0) return static_cast<size_t>(mb_ovr) << 20;
    return (H >= 2048) ? (24ULL << 20) : (8ULL << 20);
}

inline int optc_nemo_moe_prerot_w2_t_min() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_MOE_PREROT_W2_T_MIN");
        if (!v || !*v) return 4;
        const int parsed = std::atoi(v);
        return (parsed < 1) ? 1 : parsed;
    }();
    return val;
}

inline bool optc_nemo_spec_graph() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NEMOCHONK_SPEC_GRAPH", true);
    return enabled;
}

inline bool optc_nemo_while_decode() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NEMOCHONK_WHILE_DECODE", true);
    return enabled;
}

inline bool optc_nemo_while_chunk_steps_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_NEMOCHONK_WHILE_CHUNK_STEPS");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_nemo_while_chunk_steps() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NEMOCHONK_WHILE_CHUNK_STEPS");
        if (!v || !*v) return 128;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 128) return 128;
        return parsed;
    }();
    return val;
}

inline bool optc_nemo_spec_while() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NEMOCHONK_SPEC_WHILE", true);
    return enabled;
}

inline bool optc_nemo_spec_while_chunk_rounds_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_NEMOCHONK_SPEC_WHILE_CHUNK_ROUNDS");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_nemo_spec_while_chunk_rounds() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NEMOCHONK_SPEC_WHILE_CHUNK_ROUNDS");
        if (!v || !*v) return 128;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 128) return 128;
        return parsed;
    }();
    return val;
}

inline bool optc_nemo_verify_checksum() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NEMOCHONK_VERIFY_CHECKSUM", false);
    return enabled;
}

inline int optc_nemo_dflash_block_size_override() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NEMOCHONK_DFLASH_BLOCK_SIZE");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

// Tree-DFlash2 activation control:
//   -1 = auto (ON when CandidateSelector weights loaded, FP8 DSA active, and B_verify >= 8)
//    0 = force linear chain (Wave N3 baseline)
//    1 = force Tree-DFlash2 (allows B=4 sanity ablation as well)
inline int optc_nemo_dflash_tree_mode() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE");
        if (!v || !*v) return -1;
        if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return -1;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        if ((v[0] == '1' && v[1] == '\0') || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
            std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) {
            return 1;
        }
        const int parsed = std::atoi(v);
        if (parsed < 0) return -1;
        return (parsed > 0) ? 1 : 0;
    }();
    return val;
}

inline int optc_nemo_dflash_tree_size_override() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE_SIZE");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

inline int optc_nemo_dflash_tree_max_depth() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE_MAX_DEPTH");
        if (!v || !*v) return 0; // 0 = auto min(S, B_verify - 1)
        const int parsed = std::atoi(v);
        if (parsed <= 0) return 0;
        if (parsed > 31) return 31;
        return parsed;
    }();
    return val;
}

inline int optc_nemo_dflash_tree_max_width() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE_MAX_WIDTH");
        if (!v || !*v) return 6;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 8) return 8;
        return parsed;
    }();
    return val;
}

inline bool optc_nemo_dflash_tree_tau_is_set() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE_TAU");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline float optc_nemo_dflash_tree_tau() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE_TAU");
        if (!v || !*v) return 1.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 1.0f;
        if (parsed < 0.01f) return 0.01f;
        if (parsed > 100.0f) return 100.0f;
        return parsed;
    }();
    return val;
}

inline float optc_nemo_dflash_tree_tau_stoch_override() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_NANO_DFLASH_TREE_TAU_STOCH");
        if (!v || !*v) return 0.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 0.0f;
        if (parsed < 0.01f) return 0.01f;
        if (parsed > 100.0f) return 100.0f;
        return parsed;
    }();
    return val;
}

inline float optc_nemo_min_p_default() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_NANO_MIN_P");
        if (!v || !*v) return 0.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 0.0f;
        if (parsed >= 1.0f) return 0.9999f;
        return parsed;
    }();
    return val;
}

enum class NemoTapMode : int {
    READOUT     = 0, // wide_residual_readout(streams) — matches upstream "block_readout"
    MEAN        = 1, // streams.mean(dim=stream)
    NEXT_READER = 2, // next layer's attention_connection.reader(streams), readout on last layer
};

inline NemoTapMode optc_nemo_tap_mode() noexcept {
    static const NemoTapMode mode = []() -> NemoTapMode {
        const char* v = std::getenv("OPTC_NEMOCHONK_TAP_MODE");
        if (!v || !*v) return NemoTapMode::NEXT_READER;
        std::string s(v);
        if (s == "mean") return NemoTapMode::MEAN;
        if (s == "readout") return NemoTapMode::READOUT;
        return NemoTapMode::NEXT_READER;
    }();
    return mode;
}

inline size_t optc_nemo_prefix_snap_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const char* v = std::getenv("OPTC_NEMOCHONK_PREFIX_SNAP_MAX_MB");
        if (!v || !*v) return 1024ULL << 20;
        const long long mb = std::strtoll(v, nullptr, 10);
        if (mb <= 0) return 0ULL;
        if (mb > 16384) return 16384ULL << 20;
        return static_cast<size_t>(mb) << 20;
    }();
    return val;
}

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

    // Returns true if a stop sequence matched; appends safe emitted text to `emit_out`.
    bool feed(const std::string& piece, std::string& emit_out) {
        if (matched) return true;
        if (!active()) {
            emit_out += piece;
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
            if (best_pos > 0) emit_out.append(pending, 0, best_pos);
            pending.clear();
            matched = true;
            return true;
        }
        const size_t keep = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
        if (pending.size() > keep) {
            const size_t emit_n = pending.size() - keep;
            emit_out.append(pending, 0, emit_n);
            pending.erase(0, emit_n);
        }
        return false;
    }

    void flush(std::string& emit_out) {
        if (!matched && !pending.empty()) {
            emit_out += pending;
        }
        pending.clear();
    }
};

inline size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// ============================================================================
// Section 2: Self-Contained 0B-Spill Sampler & CUDA-Graph Control Kernels
// ============================================================================
namespace nemo_sampler {

static constexpr int kMaxTopK            = 64;
static constexpr int kStage1Blocks       = 256;
static constexpr int kTopkStage1Blocks   = 64;
static constexpr int kWhileRingCap       = 128;
static constexpr int kMaxWhileEos        = 8;
static constexpr int kSpecWhileMaxRounds = 128;
static constexpr int kMaxDsaCondHandles  = 16;
static constexpr int kSamBuckets         = 4;
static constexpr int kMaxSamTokens       = 64;
static constexpr int kRunnerMaxSpecBlock =
    (kernels::kDFlash2MaxBlockSize > 32) ? kernels::kDFlash2MaxBlockSize : 32;

struct SampleParamsDevice {
    int32_t  top_k;
    float    temperature;
    float    top_p;
    float    min_p;
    uint64_t seed;
    float    presence_penalty;
    float    frequency_penalty;
};

struct alignas(64) WhileControlDevice {
    uint32_t steps_executed;
    uint32_t max_steps;
    int32_t  vocab_size;
    int32_t  use_pen;
    int32_t  num_eos;
    int32_t  pad0;
    int32_t  eos_ids[kMaxWhileEos];
};

struct alignas(64) WhileIoMapped {
    alignas(64) int32_t host_cancel;
    alignas(64) int32_t out_ring[kWhileRingCap];
};

struct alignas(64) SpecWhileControlDevice {
    uint32_t rounds_executed;
    uint32_t max_rounds;
    int32_t  emitted_tokens;
    int32_t  max_emit_tokens;
    int32_t  max_ctx;
    int32_t  B;
    int32_t  vocab_size;
    int32_t  use_pen;
    int32_t  num_eos;
    int32_t  last_n_commit;
    int32_t  last_accepted;
    int32_t  hit_eos_or_stop;
    int32_t  next_anchor_tok;
    int32_t  next_anchor_pos;
    int32_t  eos_ids[kMaxWhileEos];
};

struct alignas(64) SpecWhileRoundRecord {
    int32_t draft_tok[kRunnerMaxSpecBlock];
    int32_t pred_tok[kRunnerMaxSpecBlock];
    int32_t start_pos;
    int32_t accepted_draft;
    alignas(64) int32_t n_commit_ready; // 0 = pending, >0 = n_commit ready (st.release.sys LAST!)
};

struct alignas(64) SpecWhileIoMapped {
    alignas(64) int32_t host_cancel;
    alignas(64) uint32_t rounds_executed;
    int32_t next_anchor_tok;
    int32_t next_anchor_pos;
    int32_t pad_summary;
    alignas(64) SpecWhileRoundRecord rounds[kSpecWhileMaxRounds];
};

struct alignas(64) MappedIoBlock {
    int32_t  tok_in[kRunnerMaxSpecBlock];
    int32_t  pos_ids[kRunnerMaxSpecBlock];
    int32_t  anchor_tok;
    int32_t  anchor_pos;
    int32_t  use_pen;
    int32_t  pad0;
    float    draft_temperature;
    uint32_t pad1;
    uint64_t draft_seed;
    SampleParamsDevice sample_params;
    alignas(64) int32_t draft_tok[kRunnerMaxSpecBlock];
    alignas(64) int32_t out_tok[kMaxSamTokens];
};

__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ int32_t load_acquire_sys_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    int32_t v = *reinterpret_cast<const volatile int32_t*>(ptr);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ float philox4x32_10_u01(uint64_t seed, uint32_t pos, uint32_t salt) {
    uint32_t c0 = pos;
    uint32_t c1 = salt;
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    const float u = static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ float penalized_logit(
    float v, int32_t id,
    const int32_t* __restrict__ token_counts,
    int32_t use_pen, float pres_pen, float freq_pen
) {
    if (use_pen != 0 && token_counts != nullptr) {
        const int32_t c = token_counts[id];
        if (c > 0) {
            v -= pres_pen + freq_pen * static_cast<float>(c);
        }
    }
    return v;
}

__device__ __forceinline__ uint32_t samp_f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f so sortable key matches float == tie-breaking
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Warp-accelerated 256-element descending bitonic sort on shared arrays (key desc, idx asc tie-break).
// Only 9 __syncthreads() across the entire 256-element sort (0B spills, 0B stack)!
__device__ __forceinline__ void samp_bitonic_sort_256_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    uint32_t my_k = sh_k[tid];
    float    my_v = sh_v[tid];
    int32_t  my_i = sh_i[tid];

    auto warp_bitonic = [&](int size, int start_step) {
        const bool dir_desc = ((tid & size) == 0);
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            if (step <= start_step) {
                const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                const int partner = tid ^ step;
                const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                if (my_better != keep_better) {
                    my_k = pk;
                    my_v = pv;
                    my_i = pi;
                }
            }
        }
    };

    // Stages size = 2, 4, 8, 16, 32: pure warp shuffle (0 __syncthreads()!)
    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

    // Stages size = 64, 128, 256: SMEM for step >= 32, then warp shuffle for step <= 16
    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int size = 64 << stage;
        const bool dir_desc = ((tid & size) == 0);
        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
        __syncthreads();
        for (int step = size >> 1; step >= 32; step >>= 1) {
            const int partner = tid ^ step;
            if (partner > tid) {
                const uint32_t ka = sh_k[tid], kb = sh_k[partner];
                const int32_t  ia = sh_i[tid], ib = sh_i[partner];
                const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
                if (dir_desc ? (!a_gt_b) : a_gt_b) {
                    const float va = sh_v[tid], vb = sh_v[partner];
                    sh_k[tid] = kb; sh_k[partner] = ka;
                    sh_v[tid] = vb; sh_v[partner] = va;
                    sh_i[tid] = ib; sh_i[partner] = ia;
                }
            }
            __syncthreads();
        }
        my_k = sh_k[tid];
        my_v = sh_v[tid];
        my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k;
    sh_v[tid] = my_v;
    sh_i[tid] = my_i;
    __syncthreads();
}

// Find exact cutoff bin in reverse over 2048-bin SMEM histogram where count(bin > cut) < target <= count(bin >= cut).
__device__ __forceinline__ void samp_find_hist_cutoff(
    const uint32_t* sh_hist, uint32_t* sh_warp_sum,
    uint32_t& sh_cut_bin, uint32_t& sh_gt_cnt, uint32_t& sh_eq_cnt,
    int n_bins, int target, int tid
) {
    const int wp = tid >> 5;
    const int ln = tid & 31;
    const int bins_per_warp = n_bins >> 3; // 256 for 2048, 128 for 1024
    const int w_hi = n_bins - 1 - wp * bins_per_warp;
    const int w_lo = w_hi - bins_per_warp + 1;

    uint32_t s = 0u;
    for (int b = w_lo + ln; b <= w_hi; b += 32) s += sh_hist[b];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (ln == 0) sh_warp_sum[wp] = s;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int hit_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (acc + sh_warp_sum[w] >= static_cast<uint32_t>(target)) {
                hit_w = w;
                break;
            }
            acc += sh_warp_sum[w];
        }
        const int hi = n_bins - 1 - hit_w * bins_per_warp;
        const int lo = hi - bins_per_warp + 1;
        uint32_t cut = static_cast<uint32_t>(lo);
        uint32_t eq  = 0u;
        for (int b = hi; b >= lo; --b) {
            const uint32_t c = sh_hist[b];
            if (acc + c >= static_cast<uint32_t>(target)) {
                cut = static_cast<uint32_t>(b);
                eq  = c;
                break;
            }
            acc += c;
        }
        sh_cut_bin = cut;
        sh_gt_cnt  = acc;
        sh_eq_cnt  = eq;
    }
    __syncthreads();
}

static __global__ __launch_bounds__(256, 4)
void nemo_argmax_stage1_kernel(
    const float* __restrict__ logits,     // [T, V]
    const int32_t* __restrict__ counts,   // optional [V]
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t* __restrict__ d_use_pen,
    float* __restrict__ blk_val,          // [T, 256]
    int32_t* __restrict__ blk_idx,        // [T, 256]
    int V
) {
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    const int32_t use_pen = (d_use_pen != nullptr) ? *d_use_pen : 0;
    const float pres_pen = (d_sp != nullptr) ? d_sp->presence_penalty : 0.0f;
    const float freq_pen = (d_sp != nullptr) ? d_sp->frequency_penalty : 0.0f;

    const float* row = logits + static_cast<size_t>(t) * V;
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        auto check_one = [&](float v, int32_t idx) {
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, idx, counts, use_pen, pres_pen, freq_pen);
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        };
        for (int i4 = b * 256 + tid; i4 < v4; i4 += kStage1Blocks * 256) {
            const float4 f = row4[i4];
            const int32_t base = i4 << 2;
            check_one(f.x, base + 0);
            check_one(f.y, base + 1);
            check_one(f.z, base + 2);
            check_one(f.w, base + 3);
        }
    } else {
        for (int i = b * 256 + tid; i < V; i += kStage1Blocks * 256) {
            float v = row[i];
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, i, counts, use_pen, pres_pen, freq_pen);
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            blk_val[static_cast<size_t>(t) * kStage1Blocks + b] = vv;
            blk_idx[static_cast<size_t>(t) * kStage1Blocks + b] = (ii == 0x7fffffff) ? 0 : ii;
        }
    }
}

static __global__ __launch_bounds__(256, 4)
void nemo_argmax_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_tok_mapped
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    float bv = blk_val[static_cast<size_t>(t) * kStage1Blocks + tid];
    int32_t bi = blk_idx[static_cast<size_t>(t) * kStage1Blocks + tid];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            const int32_t tok = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tok != nullptr) out_tok[t] = tok;
            if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, tok);
        }
    }
}

// Wave N5 Vectorized `float4` + 11-bit SMEM Radix + 256-Elem Warp-Bitonic Top-K Sampler (0B spills, 0B stack!)
// Replaces 128-barrier K=64 scalar loop (~121 us @ B=8) with ~12-16 us exact 1-pass float4 scan!
static __global__ __launch_bounds__(256, 2)
void nemo_sample_topk_stage1_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ counts,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t* __restrict__ d_use_pen,
    float* __restrict__ blk_val,          // [T, kTopkStage1Blocks, kMaxTopK]
    int32_t* __restrict__ blk_idx,        // [T, kTopkStage1Blocks, kMaxTopK]
    int V
) {
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));
    const int32_t use_pen = (d_use_pen != nullptr) ? *d_use_pen : 0;

    const float* row = logits + static_cast<size_t>(t) * V;
    const size_t out_base = (static_cast<size_t>(t) * kTopkStage1Blocks + b) * kMaxTopK;

    // Partition [0, V) into kTopkStage1Blocks (64) contiguous 4-aligned slices (~4,096 elems @ V=262,144)
    const int chunk = (((V + kTopkStage1Blocks - 1) / kTopkStage1Blocks) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -1e30f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        return;
    }

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;

    auto clean_val = [&](float v, int32_t idx) -> float {
        if (!isfinite(v)) return -1e30f;
        v = penalized_logit(v, idx, counts, use_pen, sp.presence_penalty, sp.frequency_penalty);
        return (v < -1e30f) ? -1e30f : v;
    };

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

    // Fast path for V <= 262,144 (chunk <= 4096): load all <= 4 float4s per thread into registers ONCE!
    if (chunk <= 4096) {
        float4 fv0 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv1 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv2 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv3 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        const int32_t i0 = s_beg + (tid << 2);
        const int32_t i1 = i0 + 1024;
        const int32_t i2 = i0 + 2048;
        const int32_t i3 = i0 + 3072;

        auto load4 = [&](int32_t base_i) -> float4 {
            if (base_i >= s_end) return make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            float4 f;
            if (vec4_ok && base_i + 4 <= s_end) {
                f = *reinterpret_cast<const float4*>(row + base_i);
            } else {
                f.x = (base_i + 0 < s_end) ? row[base_i + 0] : -1e30f;
                f.y = (base_i + 1 < s_end) ? row[base_i + 1] : -1e30f;
                f.z = (base_i + 2 < s_end) ? row[base_i + 2] : -1e30f;
                f.w = (base_i + 3 < s_end) ? row[base_i + 3] : -1e30f;
            }
            if (base_i + 0 < s_end) f.x = clean_val(f.x, base_i + 0);
            if (base_i + 1 < s_end) f.y = clean_val(f.y, base_i + 1);
            if (base_i + 2 < s_end) f.z = clean_val(f.z, base_i + 2);
            if (base_i + 3 < s_end) f.w = clean_val(f.w, base_i + 3);
            return f;
        };

        fv0 = load4(i0);
        fv1 = load4(i1);
        fv2 = load4(i2);
        fv3 = load4(i3);

        if (K == 1) {
            float bv = -1e30f;
            int32_t bi = 0x7fffffff;
            auto upd4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
                if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
                if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
                if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
            };
            upd4(fv0, i0); upd4(fv1, i1); upd4(fv2, i2); upd4(fv3, i3);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
            __syncthreads();
            if (tid < 32) {
                float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
                int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                    if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                }
                if (tid == 0) {
                    blk_val[out_base] = vv;
                    blk_idx[out_base] = (ii == 0x7fffffff) ? 0 : ii;
                }
            }
            return;
        }

        // Pass 1: 11-bit top-of-sortable-float SMEM histogram (2048 bins)
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        if (tid == 0) sh_cand_cnt = 0;
        __syncthreads();

        auto hist_one = [&](float v, int32_t idx) {
            if (idx < s_end) atomicAdd(&sh_hist[samp_f32_to_sortable(v) >> 21], 1u);
        };
        auto hist4 = [&](float4 f, int32_t base_i) {
            hist_one(f.x, base_i + 0); hist_one(f.y, base_i + 1);
            hist_one(f.z, base_i + 2); hist_one(f.w, base_i + 3);
        };
        hist4(fv0, i0); hist4(fv1, i1); hist4(fv2, i2); hist4(fv3, i3);
        __syncthreads();

        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, eff_k, tid);
        const uint32_t cut1 = sh_cut_bin;
        const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

        auto push_cand = [&](float v, int32_t idx, uint32_t key) {
            const int pos = atomicAdd(&sh_cand_cnt, 1);
            if (pos < 256) {
                sh_cand_k[pos] = key;
                sh_cand_v[pos] = v;
                sh_cand_i[pos] = idx;
            }
        };

        if (tot1 <= 256u) {
            // 99.999% fast path: compact all elements with (key >> 21) >= cut1 and bitonic-sort!
            auto emit4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) >= cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) >= cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) >= cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) >= cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit4(fv0, i0); emit4(fv1, i1); emit4(fv2, i2); emit4(fv3, i3);
            __syncthreads();
        } else {
            // Exact multi-pass refinement for heavy ties in cut1 (e.g. uniform/zero logits)
            auto emit_gt1 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) > cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) > cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) > cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) > cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit_gt1(fv0, i0); emit_gt1(fv1, i1); emit_gt1(fv2, i2); emit_gt1(fv3, i3);
            for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
            __syncthreads();

            const int rem1 = eff_k - sh_cand_cnt;
            auto hist2_4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
            };
            hist2_4(fv0, i0); hist2_4(fv1, i1); hist2_4(fv2, i2); hist2_4(fv3, i3);
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
            const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

            if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
                auto emit_ge2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_ge2(fv0, i0); emit_ge2(fv1, i1); emit_ge2(fv2, i2); emit_ge2(fv3, i3);
                __syncthreads();
            } else {
                auto emit_gt2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt2(fv0, i0); emit_gt2(fv1, i1); emit_gt2(fv2, i2); emit_gt2(fv3, i3);
                for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
                __syncthreads();

                const int rem2 = eff_k - sh_cand_cnt;
                auto hist3_4 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                };
                hist3_4(fv0, i0); hist3_4(fv1, i1); hist3_4(fv2, i2); hist3_4(fv3, i3);
                __syncthreads();
                samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
                const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

                auto emit_gt3 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt3(fv0, i0); emit_gt3(fv1, i1); emit_gt3(fv2, i2); emit_gt3(fv3, i3);
                __syncthreads();

                // Exact lowest-index tie break for `key == cut_key` in ascending index order!
                auto emit_eq_slice = [&](float4 f, int32_t base_i) {
                    const int need = eff_k - sh_cand_cnt;
                    if (need <= 0) return;
                    const bool m0 = (base_i + 0 < s_end) && (samp_f32_to_sortable(f.x) == cut_key);
                    const bool m1 = (base_i + 1 < s_end) && (samp_f32_to_sortable(f.y) == cut_key);
                    const bool m2 = (base_i + 2 < s_end) && (samp_f32_to_sortable(f.z) == cut_key);
                    const bool m3 = (base_i + 3 < s_end) && (samp_f32_to_sortable(f.w) == cut_key);
                    int tc = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0) + (m3 ? 1 : 0);
                    int wp_exc = tc;
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, wp_exc, o);
                        if (ln >= o) wp_exc += up;
                    }
                    if (ln == 31) sh_warp_sum[wp] = static_cast<uint32_t>(wp_exc);
                    wp_exc -= tc;
                    __syncthreads();
                    int blk_off = 0;
                    for (int w = 0; w < wp; ++w) blk_off += static_cast<int>(sh_warp_sum[w]);
                    int cur_base = sh_cand_cnt;
                    int pos = cur_base + blk_off + wp_exc;
                    if (m0 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.x; sh_cand_i[pos] = base_i + 0; ++pos; }
                    if (m1 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.y; sh_cand_i[pos] = base_i + 1; ++pos; }
                    if (m2 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.z; sh_cand_i[pos] = base_i + 2; ++pos; }
                    if (m3 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.w; sh_cand_i[pos] = base_i + 3; ++pos; }
                    __syncthreads();
                    if (tid == 0) {
                        int tot_eq = 0;
                        for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                        sh_cand_cnt = min(eff_k, cur_base + tot_eq);
                    }
                    __syncthreads();
                };
                emit_eq_slice(fv0, i0);
                emit_eq_slice(fv1, i1);
                emit_eq_slice(fv2, i2);
                emit_eq_slice(fv3, i3);
            }
        }

        const int cnt = min(sh_cand_cnt, 256);
        if (tid >= cnt) {
            sh_cand_k[tid] = 0u;
            sh_cand_v[tid] = -1e30f;
            sh_cand_i[tid] = 0x7fffffff;
        }
        __syncthreads();
        samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

        if (tid < K) {
            blk_val[out_base + tid] = sh_cand_v[tid];
            blk_idx[out_base + tid] = (sh_cand_i[tid] == 0x7fffffff) ? 0x7fffffff : sh_cand_i[tid];
        }
        return;
    }

    // General fallback for V > 262,144
    __shared__ int32_t sh_win[kMaxTopK];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        for (int i = s_beg + tid; i < s_end; i += 256) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (sh_win[p] == i) { taken = true; break; }
            }
            if (taken) continue;
            const float v = clean_val(row[i], i);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = vv;
                blk_idx[out_base + k] = ii;
                sh_win[k] = ii;
            }
        }
        __syncthreads();
    }
}

static __global__ __launch_bounds__(256, 2)
void nemo_sample_topk_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_tok_mapped
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;
    __shared__ float    sh_probs[kMaxTopK];

    // Fast path for K == 1: 64-element reduction
    if (K == 1) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        if (tid < kTopkStage1Blocks) {
            const size_t base = (static_cast<size_t>(t) * kTopkStage1Blocks + tid) * kMaxTopK;
            bv = blk_val[base];
            bi = blk_idx[base];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float vv = sh_cand_v[0];
            int32_t ii = sh_cand_i[0];
            for (int w = 1; w < 2; ++w) {
                if (sh_cand_v[w] > vv || (sh_cand_v[w] == vv && sh_cand_i[w] < ii)) {
                    vv = sh_cand_v[w];
                    ii = sh_cand_i[w];
                }
            }
            const int32_t chosen = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tok != nullptr) out_tok[t] = chosen;
            if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, chosen);
        }
        return;
    }

    // Load up to 64 * K (<= 4096) stage-1 outputs into registers (16 slots/thread across 256 threads)
    // Each thread `tid` owns block `blk = tid >> 2` (0..63), offsets `lane4 + 4*j` (`j=0..3`, <= 16 elems)
    const int blk   = tid >> 2;
    const int lane4 = tid & 3;
    const size_t blk_base = (static_cast<size_t>(t) * kTopkStage1Blocks + blk) * kMaxTopK;

    float   rv[16];
    int32_t ri[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int kk = (j << 2) + lane4;
        if (kk < K) {
            rv[j] = blk_val[blk_base + kk];
            ri[j] = blk_idx[blk_base + kk];
        } else {
            rv[j] = -1e30f;
            ri[j] = 0x7fffffff;
        }
    }

    // 11-bit SMEM histogram across all 64 * K valid entries
    for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
    if (tid == 0) sh_cand_cnt = 0;
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (ri[j] != 0x7fffffff) {
            atomicAdd(&sh_hist[samp_f32_to_sortable(rv[j]) >> 21], 1u);
        }
    }
    __syncthreads();

    samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, K, tid);
    const uint32_t cut1 = sh_cut_bin;
    const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

    auto push_cand = [&](float v, int32_t idx, uint32_t key) {
        const int pos = atomicAdd(&sh_cand_cnt, 1);
        if (pos < 256) {
            sh_cand_k[pos] = key;
            sh_cand_v[pos] = v;
            sh_cand_i[pos] = idx;
        }
    };

    if (tot1 <= 256u) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) >= cut1) push_cand(rv[j], ri[j], k);
            }
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) > cut1) push_cand(rv[j], ri[j], k);
            }
        }
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        __syncthreads();
        const int rem1 = K - sh_cand_cnt;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
        const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

        if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
            __syncthreads();
            const int rem2 = K - sh_cand_cnt;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
            const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2 && k > cut_key) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();

            // Exact lowest-index tie-break across blocks (blocks are monotonically ordered in token index!)
            const int need_eq = K - sh_cand_cnt;
            if (need_eq > 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool m = (ri[j] != 0x7fffffff) && (samp_f32_to_sortable(rv[j]) == cut_key);
                    const uint32_t mask = __ballot_sync(0xffffffffu, m);
                    const int lc = __popc(mask & ((1u << ln) - 1u));
                    if (ln == 0) sh_warp_sum[wp] = static_cast<uint32_t>(__popc(mask));
                    __syncthreads();
                    int boff = 0;
                    for (int w = 0; w < wp; ++w) boff += static_cast<int>(sh_warp_sum[w]);
                    const int cur_base = sh_cand_cnt;
                    if (m) {
                        const int pos = cur_base + boff + lc;
                        if (pos < K) {
                            sh_cand_k[pos] = cut_key;
                            sh_cand_v[pos] = rv[j];
                            sh_cand_i[pos] = ri[j];
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int tot_eq = 0;
                        for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                        sh_cand_cnt = min(K, cur_base + tot_eq);
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int cnt = min(sh_cand_cnt, 256);
    if (tid >= cnt) {
        sh_cand_k[tid] = 0u;
        sh_cand_v[tid] = -1e30f;
        sh_cand_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    if (tid == 0) {
        int32_t chosen = (sh_cand_i[0] == 0x7fffffff) ? 0 : sh_cand_i[0];
        if (sp.temperature > 0.0f && K > 1) {
            const float inv_t = 1.0f / fmaxf(sp.temperature, 1e-5f);
            const float m0 = sh_cand_v[0] * inv_t;
            float sum_p = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float p = expf(sh_cand_v[k] * inv_t - m0);
                sh_probs[k] = p;
                sum_p += p;
            }
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
            int eff_k = K;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                const float thresh = sp.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_probs[k] >= thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    cum += sh_probs[k] * inv_sum;
                    pk = k + 1;
                    if (cum >= sp.top_p) break;
                }
                eff_k = pk;
            }
            const uint32_t pos_u = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
            float u = philox4x32_10_u01(sp.seed, pos_u, 0xA511E9B3u);
            float norm_p = 0.0f;
            for (int k = 0; k < eff_k; ++k) norm_p += sh_probs[k];
            float target = u * norm_p;
            float run = 0.0f;
            chosen = (sh_cand_i[eff_k - 1] == 0x7fffffff) ? 0 : sh_cand_i[eff_k - 1];
            for (int k = 0; k < eff_k; ++k) {
                run += sh_probs[k];
                if (run >= target) {
                    chosen = (sh_cand_i[k] == 0x7fffffff) ? 0 : sh_cand_i[k];
                    break;
                }
            }
        }
        if (out_tok != nullptr) out_tok[t] = chosen;
        if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, chosen);
    }
}

inline void launch_sample_logits(
    const float* logits, const int32_t* counts,
    const SampleParamsDevice* d_sp, const int32_t* d_use_pen,
    const int32_t* pos_ids,
    float* blk_val, int32_t* blk_idx,
    int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V, bool greedy_only, cudaStream_t stream
) {
    if (greedy_only) {
        nemo_argmax_stage1_kernel<<<dim3(kStage1Blocks, T), 256, 0, stream>>>(
            logits, counts, d_sp, d_use_pen, blk_val, blk_idx, V);
        nemo_argmax_stage2_kernel<<<T, 256, 0, stream>>>(
            blk_val, blk_idx, out_tok, out_tok_mapped);
    } else {
        nemo_sample_topk_stage1_kernel<<<dim3(kTopkStage1Blocks, T), 256, 0, stream>>>(
            logits, counts, d_sp, d_use_pen, blk_val, blk_idx, V);
        nemo_sample_topk_stage2_kernel<<<T, 256, 0, stream>>>(
            blk_val, blk_idx, d_sp, pos_ids, out_tok, out_tok_mapped);
    }
}

static __global__ __launch_bounds__(32, 1)
void nemo_while_init_kernel(
    WhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    int32_t* __restrict__ d_token_counts,
    SampleParamsDevice sp_val,
    WhileControlDevice ctrl_init,
    int32_t first_tok,
    int32_t first_pos
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl = ctrl_init;
    *d_sp = sp_val;
    d_tok_in[0] = first_tok;
    d_pos_ids[0] = first_pos;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        first_tok >= 0 && first_tok < ctrl_init.vocab_size) {
        d_token_counts[first_tok] += 1;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
static __global__ __launch_bounds__(32, 1)
void nemo_while_epilogue_kernel(
    const int32_t* __restrict__ d_out_tok,
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    int32_t* __restrict__ d_token_counts,
    WhileControlDevice* __restrict__ d_ctrl,
    int32_t* __restrict__ d_out_ring_mapped,
    const int32_t* __restrict__ d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t tok = d_out_tok[0];
    const uint32_t step = d_ctrl->steps_executed;
    const uint32_t nexts = step + 1u;
    const int32_t V = d_ctrl->vocab_size;
    bool is_eos = (tok < 0 || tok >= V);
    const int32_t n_eos = d_ctrl->num_eos;
    for (int i = 0; i < n_eos; ++i) {
        if (d_ctrl->eos_ids[i] == tok) is_eos = true;
    }
    if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && tok >= 0 && tok < V) {
        d_token_counts[tok] += 1;
    }
    d_tok_in[0] = tok;
    d_pos_ids[0] += 1;
    d_ctrl->steps_executed = nexts;

    const int32_t cancel = (d_host_cancel_mapped != nullptr) ? load_acquire_sys_s32(d_host_cancel_mapped) : 0;
    const uint32_t keep = (!is_eos && cancel == 0 && nexts < d_ctrl->max_steps) ? 1u : 0u;
    cudaGraphSetConditional(while_handle, keep);
    store_release_sys_s32(d_out_ring_mapped + step, tok);
}

static __global__ __launch_bounds__(32, 1)
void nemo_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t* __restrict__ d_anchor_tok,
    int32_t* __restrict__ d_anchor_pos,
    int32_t* __restrict__ d_use_pen,
    float* __restrict__ d_draft_temp,
    uint64_t* __restrict__ d_draft_seed,
    float* __restrict__ d_tree_tau,
    int32_t* __restrict__ d_token_counts,
    SampleParamsDevice sp_val,
    SpecWhileControlDevice ctrl_init,
    float draft_temp,
    uint64_t draft_seed,
    float tree_tau
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl = ctrl_init;
    *d_sp = sp_val;
    *d_anchor_tok = ctrl_init.next_anchor_tok;
    *d_anchor_pos = ctrl_init.next_anchor_pos;
    *d_use_pen = ctrl_init.use_pen;
    *d_draft_temp = draft_temp;
    *d_draft_seed = draft_seed;
    if (d_tree_tau != nullptr) *d_tree_tau = tree_tau;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        ctrl_init.next_anchor_tok >= 0 && ctrl_init.next_anchor_tok < ctrl_init.vocab_size) {
        d_token_counts[ctrl_init.next_anchor_tok] += 1;
    }
}

struct DsaCondHandleArray {
    cudaGraphConditionalHandle h[kMaxDsaCondHandles];
    int count = 0;
};

static __global__ __launch_bounds__(32, 1)
void nemo_set_dsa_cond_handles_kernel(
    const int32_t* __restrict__ d_pos_ptr, // d_pos_ids_ or d_tree_plan_->abs_pos
    const int32_t* __restrict__ d_tree_sz, // nullptr for non-tree
    int T_cap,
    int idx_budget,
    DsaCondHandleArray handles
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    int n_eff = (d_tree_sz != nullptr) ? __ldg(d_tree_sz) : T_cap;
    if (n_eff > T_cap) n_eff = T_cap;
    bool over = false;
    for (int i = tid; i < n_eff; i += 32) {
        if (__ldg(d_pos_ptr + i) + 1 > idx_budget) over = true;
    }
    const uint32_t need = __any_sync(0xffffffffu, over) ? 1u : 0u;
    if (tid < handles.count) {
        cudaGraphSetConditional(handles.h[tid], need);
    }
}

static __global__ __launch_bounds__(32, 1)
void nemo_spec_while_epilogue_kernel(
    const int32_t* __restrict__ d_draft_tok,   // [B]
    const int32_t* __restrict__ d_pred_tok,    // [B]
    int32_t* __restrict__ d_anchor_tok,        // [1]
    int32_t* __restrict__ d_anchor_pos,        // [1]
    int32_t* __restrict__ d_token_counts,      // [V]
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SpecWhileIoMapped* __restrict__ d_io_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const uint32_t r = d_ctrl->rounds_executed;
    const int32_t B = d_ctrl->B;
    const int32_t V = d_ctrl->vocab_size;
    const int32_t start_pos = *d_anchor_pos;
    const int32_t rem_emit = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
    const int32_t rem_ctx  = d_ctrl->max_ctx - start_pos - 2;
    int32_t max_take = B;
    if (rem_emit < max_take) max_take = rem_emit;
    if (rem_ctx  < max_take) max_take = rem_ctx;
    if (max_take < 1) max_take = 1;

    int32_t accepted = 0;
    for (int k = 0; k < B - 1 && (k + 1) < max_take; ++k) {
        const int32_t pt = d_pred_tok[k];
        bool is_eos = (pt < 0 || pt >= V);
        for (int e = 0; e < d_ctrl->num_eos; ++e) {
            if (d_ctrl->eos_ids[e] == pt) is_eos = true;
        }
        if (is_eos) break;
        if (pt == d_draft_tok[k + 1]) {
            accepted += 1;
        } else {
            break;
        }
    }

    const int32_t n_commit = accepted + 1;
    const int32_t bonus_tok = d_pred_tok[accepted];
    bool hit_eos = (bonus_tok < 0 || bonus_tok >= V);
    for (int e = 0; e < d_ctrl->num_eos; ++e) {
        if (d_ctrl->eos_ids[e] == bonus_tok) hit_eos = true;
    }

    if (d_ctrl->use_pen != 0 && d_token_counts != nullptr) {
        for (int i = 0; i < n_commit; ++i) {
            const int32_t tk = d_pred_tok[i];
            if (tk >= 0 && tk < V) d_token_counts[tk] += 1;
        }
    }

    d_ctrl->last_accepted = accepted;
    d_ctrl->last_n_commit = n_commit;
    d_ctrl->emitted_tokens += n_commit;
    const int32_t next_pos = start_pos + n_commit;
    d_ctrl->next_anchor_tok = bonus_tok;
    d_ctrl->next_anchor_pos = next_pos;
    *d_anchor_tok = bonus_tok;
    *d_anchor_pos = next_pos;
    if (hit_eos) d_ctrl->hit_eos_or_stop = 1;

    const uint32_t next_r = r + 1u;
    d_ctrl->rounds_executed = next_r;

    if (d_io_mapped != nullptr && r < kSpecWhileMaxRounds) {
        SpecWhileRoundRecord& rec = d_io_mapped->rounds[r];
        for (int i = 0; i < B; ++i) {
            rec.draft_tok[i] = d_draft_tok[i];
            rec.pred_tok[i]  = d_pred_tok[i];
        }
        rec.start_pos = start_pos;
        rec.accepted_draft = accepted;
        d_io_mapped->rounds_executed = next_r;
        d_io_mapped->next_anchor_tok = bonus_tok;
        d_io_mapped->next_anchor_pos = next_pos;
        store_release_sys_s32(&rec.n_commit_ready, n_commit);
    }

    const int32_t cancel = (d_io_mapped != nullptr) ? load_acquire_sys_s32(&d_io_mapped->host_cancel) : 0;
    const bool keep = !hit_eos && (cancel == 0) &&
                      (next_r < d_ctrl->max_rounds) &&
                      (d_ctrl->emitted_tokens < d_ctrl->max_emit_tokens) &&
                      (next_pos + B + 2 <= d_ctrl->max_ctx);
    cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
}

// Wave N5 Fused 1-Launch Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish + Conditional Gate (PDL, 0B spills!):
// Combines `nemochonk_tree_verify_commit_and_clamp_plan` + `nemo_tree_spec_while_clamp_publish_kernel` into ONE
// 1-CTA PDL kernel, and optionally drives `if_draft_handle` for Async #1 phase-rotated SPEC_WHILE!
template <bool USE_WHILE_HANDLE, bool USE_IF_DRAFT_HANDLE = false>
static __global__ __launch_bounds__(32, 1)
void nemo_tree_spec_while_verify_clamp_publish_kernel(
    const int32_t* __restrict__ d_out_tok,
    const kernels::DFlash2TreePlanDevice* __restrict__ d_plan,
    int32_t* __restrict__ d_win_path,
    int32_t* __restrict__ d_emit_tokens,
    int32_t* __restrict__ d_n_commit,
    int32_t* __restrict__ d_pre_anchor_pos,
    int32_t* __restrict__ d_anchor_tok,
    int32_t* __restrict__ d_anchor_pos,
    int32_t* __restrict__ d_token_counts,
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SpecWhileIoMapped* __restrict__ d_io_mapped,
    cudaGraphConditionalHandle while_handle,
    cudaGraphConditionalHandle if_draft_handle
) {
    kernels::nemochonk::nemo_pdl_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int sz = __ldg(&d_plan->size);
        if (sz < 1) sz = 1;
        if (sz > kernels::nemochonk::kTreeDFlashMaxNodes) sz = kernels::nemochonk::kTreeDFlashMaxNodes;

        // 1) CSR tree walk matching `nemochonk_tree_verify_commit_and_clamp_kernel` bit-for-bit
        int u = 0;
        int raw_nc = 0;
        for (int step = 0; step < kernels::nemochonk::kTreeDFlashMaxNodes; ++step) {
            d_win_path[raw_nc] = u;
            const int32_t sampled = d_out_tok[u];
            if (d_emit_tokens != nullptr) d_emit_tokens[raw_nc] = sampled;
            ++raw_nc;

            const int cbeg = __ldg(&d_plan->child_offsets[u]);
            const int cend = __ldg(&d_plan->child_offsets[u + 1]);
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = __ldg(&d_plan->children[ci]);
                if (c > u && c < sz && __ldg(&d_plan->token_ids[c]) == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        const uint32_t r         = d_ctrl->rounds_executed;
        const int32_t  B         = d_ctrl->B;
        const int32_t  V         = d_ctrl->vocab_size;
        const int32_t  start_pos = *d_anchor_pos;
        if (d_pre_anchor_pos != nullptr) *d_pre_anchor_pos = start_pos;

        const int32_t rem_emit = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
        const int32_t rem_ctx  = d_ctrl->max_ctx - start_pos - 2;
        int32_t max_take = raw_nc;
        if (rem_emit < max_take) max_take = rem_emit;
        if (rem_ctx  < max_take) max_take = rem_ctx;
        if (max_take < 1) max_take = 1;

        int32_t n_commit = max_take;
        bool hit_eos = false;
        for (int k = 0; k < max_take; ++k) {
            const int32_t pt = d_emit_tokens[k];
            bool is_eos = (pt < 0 || pt >= V);
            for (int e = 0; e < d_ctrl->num_eos; ++e) {
                if (d_ctrl->eos_ids[e] == pt) is_eos = true;
            }
            if (is_eos) {
                n_commit = k + 1;
                hit_eos = true;
                break;
            }
        }

        const int32_t accepted  = n_commit - 1;
        const int32_t bonus_tok = d_emit_tokens[accepted];
        const int32_t next_pos  = start_pos + n_commit;

        *d_n_commit   = n_commit;
        *d_anchor_tok = bonus_tok;
        *d_anchor_pos = next_pos;

        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr) {
            for (int i = 0; i < n_commit; ++i) {
                const int32_t tk = d_emit_tokens[i];
                if (tk >= 0 && tk < V) d_token_counts[tk] += 1;
            }
        }

        d_ctrl->last_accepted   = accepted;
        d_ctrl->last_n_commit   = n_commit;
        d_ctrl->emitted_tokens += n_commit;
        d_ctrl->next_anchor_tok = bonus_tok;
        d_ctrl->next_anchor_pos = next_pos;
        if (hit_eos) d_ctrl->hit_eos_or_stop = 1;

        const uint32_t next_r   = r + 1u;
        d_ctrl->rounds_executed = next_r;

        if (d_io_mapped != nullptr && r < kSpecWhileMaxRounds) {
            SpecWhileRoundRecord& rec = d_io_mapped->rounds[r];
            for (int k = 0; k < n_commit; ++k) {
                const int32_t node = d_win_path[k];
                rec.draft_tok[k] = __ldg(&d_plan->token_ids[node]);
                rec.pred_tok[k]  = d_emit_tokens[k];
            }
            rec.start_pos      = start_pos;
            rec.accepted_draft = accepted;
            d_io_mapped->rounds_executed = next_r;
            d_io_mapped->next_anchor_tok = bonus_tok;
            d_io_mapped->next_anchor_pos = next_pos;
            store_release_sys_s32(&rec.n_commit_ready, n_commit);
        }

        if constexpr (USE_WHILE_HANDLE || USE_IF_DRAFT_HANDLE) {
            const int32_t cancel = (d_io_mapped != nullptr) ? load_acquire_sys_s32(&d_io_mapped->host_cancel) : 0;
            const bool keep = !hit_eos && (cancel == 0) &&
                              (next_r < d_ctrl->max_rounds) &&
                              (d_ctrl->emitted_tokens < d_ctrl->max_emit_tokens) &&
                              (next_pos + B + 2 <= d_ctrl->max_ctx);
            if constexpr (USE_WHILE_HANDLE) {
                cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
            }
            if constexpr (USE_IF_DRAFT_HANDLE) {
                cudaGraphSetConditional(if_draft_handle, keep ? 1u : 0u);
            }
        }
    }
    kernels::nemochonk::nemo_pdl_trigger();
}
#endif

static __global__ __launch_bounds__(32, 1)
void nemo_set_verify_pos_kernel(
    const int32_t* __restrict__ d_anchor_pos,
    int32_t* __restrict__ d_pos_ids,
    int B
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < B) {
        d_pos_ids[i] = d_anchor_pos[0] + i;
    }
}

static __global__ __launch_bounds__(32, 1)
void nemo_record_tokens_kernel(
    const int32_t* __restrict__ toks,
    int32_t* __restrict__ counts,
    int n, int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        const int32_t tk = toks[i];
        if (tk >= 0 && tk < V) counts[tk] += 1;
    }
}

// Single-launch O(1) GDP P=3 rollback across ALL GDP layers from post-token-`acc` snapshots!
// Grid: (num_blocks_per_layer, num_gdp_layers), Block: 256. 0B spills, 0B SMEM!
static __global__ __launch_bounds__(256, 4)
void nemo_gdp_rollback_all_layers_kernel(
    float* const* __restrict__ S_live_ptrs,
    const float* const* __restrict__ S_snap_ptrs,
    __nv_bfloat16* const* __restrict__ conv_live_ptrs,
    const __nv_bfloat16* const* __restrict__ conv_snap_ptrs,
    const int32_t* __restrict__ d_acc_idx, // index in [0..B-1]
    size_t S_elems_per_layer,              // H * 64 * 128
    size_t conv_elems_per_layer,           // 3 * d_tot
    int num_gdp_layers
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= num_gdp_layers) return;
    const int acc = *d_acc_idx;
    if (acc < 0) return;

    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;

    // 1) Copy S_snap[acc] -> S_live (vectorized float4)
    float* s_dst = S_live_ptrs[g];
    const float* s_src = S_snap_ptrs[g] + static_cast<size_t>(acc) * S_elems_per_layer;
    const size_t s_vec4 = S_elems_per_layer >> 2;
    for (size_t i = tid; i < s_vec4; i += stride) {
        reinterpret_cast<float4*>(s_dst)[i] = reinterpret_cast<const float4*>(s_src)[i];
    }

    // 2) Copy conv_snap[acc] -> conv_live (vectorized uint4 = 8 BF16)
    __nv_bfloat16* c_dst = conv_live_ptrs[g];
    const __nv_bfloat16* c_src = conv_snap_ptrs[g] + static_cast<size_t>(acc) * conv_elems_per_layer;
    const size_t c_vec8 = conv_elems_per_layer >> 3;
    for (size_t i = tid; i < c_vec8; i += stride) {
        reinterpret_cast<uint4*>(c_dst)[i] = reinterpret_cast<const uint4*>(c_src)[i];
    }
    const size_t c_tail = c_vec8 << 3;
    if (tid + c_tail < conv_elems_per_layer) {
        c_dst[c_tail + tid] = c_src[c_tail + tid];
    }
}

} // namespace nemo_sampler

// ============================================================================
// Section 3: Local NemoChonk Helper Kernels (0B Spills, <=16 KB SMEM)
// ============================================================================
namespace nemo_local {

static __global__ __launch_bounds__(256, 4)
void nemo_fill_iota_kernel(int32_t* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = i;
}

// Fused BF16 token embedding lookup + 3-stream Wide Residual FP32 broadcast (`[T, 3, H]`)
static __global__ __launch_bounds__(256, 4)
void nemo_embed_expand_3stream_kernel(
    const __nv_bfloat16* __restrict__ embed_w, // [V, H] BF16
    const int32_t* __restrict__ tok_ids,       // [T]
    float* __restrict__ streams,               // [T, 3, H] FP32
    int T, int H, int V
) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= T || d >= H) return;
    int32_t tid = tok_ids[t];
    if (tid < 0 || tid >= V) tid = 0;
    const float v = __bfloat162float(embed_w[static_cast<size_t>(tid) * H + d]);
    const size_t base = static_cast<size_t>(t) * 3ULL * H;
    streams[base + static_cast<size_t>(0) * H + d] = v;
    streams[base + static_cast<size_t>(1) * H + d] = v;
    streams[base + static_cast<size_t>(2) * H + d] = v;
}

// Persistent Graph-Safe DSA Lightning Indexer Scorer reading `pos_ids[t]` directly on device!
// Grid: (num_k_ctas, T), Block: 256. Immediately returns if `pos_ids[t] + 1 <= topk`!
static __global__ __launch_bounds__(256, 4)
void nemo_dsa_score_dev_pos_kernel(
    const __half* __restrict__ q_idx,       // [T, 4, 128]
    const __half* __restrict__ w_idx,       // [T, 4]
    const __half* __restrict__ K_idx_pages, // [num_pages, 512, 128]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    float* __restrict__ scores,             // [T, score_stride]
    int T, int score_stride, int topk, float weight_scale
) {
    constexpr int HI = 4;
    constexpr int DI = 128;

    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int pos_q = pos_ids[t];
    const int causal_len = pos_q + 1;
    if (causal_len <= topk) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    __shared__ float sh_q[HI][DI]; // 2,048 B
    __shared__ float sh_w[HI];     // 16 B

    const __half* qbase = q_idx + static_cast<size_t>(t) * HI * DI;
    sh_q[tid >> 7][tid & 127]                 = __half2float(qbase[tid]);
    sh_q[(tid + 256) >> 7][(tid + 256) & 127] = __half2float(qbase[tid + 256]);
    if (tid < HI) {
        sh_w[tid] = __half2float(w_idx[static_cast<size_t>(t) * HI + tid]) * weight_scale;
    }
    __syncthreads();

    const int k_local = tid >> 2; // 0..63
    const int grp     = tid & 3;  // 0..3 (32 dims/thread)
    const int step_k  = static_cast<int>(gridDim.x) * 64;
    float* srow = scores + static_cast<size_t>(t) * score_stride;

    for (int k_beg = static_cast<int>(blockIdx.x) * 64; k_beg < causal_len; k_beg += step_k) {
        const int s = k_beg + k_local;
        if (s >= causal_len) continue;

        const int page_id = __ldg(page_table + (s >> 9));
        const int slot    = s & 511;
        const __half* kptr = K_idx_pages + (static_cast<size_t>(page_id) * 512 + slot) * DI + grp * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const uint4 kraw = *reinterpret_cast<const uint4*>(kptr + i);
            const __half2* kv = reinterpret_cast<const __half2*>(&kraw);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 kf = __half22float2(kv[u]);
                const int c = grp * 32 + i + u * 2;
                d0 = fmaf(kf.x, sh_q[0][c], fmaf(kf.y, sh_q[0][c + 1], d0));
                d1 = fmaf(kf.x, sh_q[1][c], fmaf(kf.y, sh_q[1][c + 1], d1));
                d2 = fmaf(kf.x, sh_q[2][c], fmaf(kf.y, sh_q[2][c + 1], d2));
                d3 = fmaf(kf.x, sh_q[3][c], fmaf(kf.y, sh_q[3][c + 1], d3));
            }
        }

        d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);

        if (grp == 0) {
            srow[s] = fmaf(sh_w[0], fmaxf(d0, 0.0f),
                      fmaf(sh_w[1], fmaxf(d1, 0.0f),
                      fmaf(sh_w[2], fmaxf(d2, 0.0f),
                           sh_w[3] * fmaxf(d3, 0.0f))));
        }
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable(float v) {
    if (isnan(v)) return 0u;
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Persistent Graph-Safe DSA Radix Top-K reading `pos_ids[t]` directly on device!
static __global__ __launch_bounds__(256)
void nemo_dsa_topk_dev_pos_kernel(
    const float* __restrict__ scores,    // [T, score_stride]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk]
    int T, int score_stride, int topk
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int causal_len = pos_ids[t] + 1;
    if (causal_len <= topk) return; // nope_mqa_decode/prefill takes exact dense causal path!

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;
    const float* srow = scores + static_cast<size_t>(t) * score_stride;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_gt_base;
    __shared__ int32_t  sh_eq_base;
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];

    if (tid == 0) { sh_prefix = 0u; sh_rem = topk; }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_hist[tid] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = sh_prefix;
        for (int s = tid; s < causal_len; s += 256) {
            const uint32_t key = f32_to_sortable(srow[s]);
            if (pass == 0 || (key >> (shift + 8)) == cur_prefix) {
                atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = sh_rem;
            uint32_t chosen_bin = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sh_hist[b]);
                if (c >= rem) { chosen_bin = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            sh_prefix = (cur_prefix << 8) | chosen_bin;
            sh_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;
    const int32_t  rem_eq = sh_rem;
    const int32_t  gt_cnt = topk - rem_eq;
    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    for (int s0 = 0; s0 < causal_len; s0 += 256) {
        const int s = s0 + tid;
        bool is_gt = false, is_eq = false;
        if (s < causal_len) {
            const uint32_t key = f32_to_sortable(srow[s]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
        const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
        if (lane == 0) { sh_warp_gt[warp] = __popc(m_gt); sh_warp_eq[warp] = __popc(m_eq); }
        __syncthreads();

        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) { sh_warp_gt[lane] = sg - wg; sh_warp_eq[lane] = se - we; }
        }
        __syncthreads();

        const int32_t base_gt = sh_gt_base;
        const int32_t base_eq = sh_eq_base;
        if (is_gt) {
            const int32_t dst = base_gt + sh_warp_gt[warp] + l_gt;
            if (dst < gt_cnt) out_row[dst] = s;
        } else if (is_eq) {
            const int32_t eq_pos = base_eq + sh_warp_eq[warp] + l_eq;
            if (eq_pos < rem_eq) out_row[gt_cnt + eq_pos] = s;
        }
        __syncthreads();
        if (tid == 255) {
            sh_gt_base = base_gt + sh_warp_gt[7] + __popc(m_gt);
            sh_eq_base = base_eq + sh_warp_eq[7] + __popc(m_eq);
        }
        __syncthreads();
    }
}

// Adapter for mini models with `qsa_q_heads < 16` (e.g., `nemochonk_mini` has `Hq=2`).
static __global__ __launch_bounds__(256, 4)
void nemo_pad_q_to16_kernel(
    const __half* __restrict__ Q_in, // [T, Hq, 256]
    __half* __restrict__ Q_pad,      // [T, 16, 256]
    int T, int Hq
) {
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x); // 0..15
    const int d = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T || h >= 16) return;
    Q_pad[(static_cast<size_t>(t) * 16 + h) * 256 + d] =
        (h < Hq) ? Q_in[(static_cast<size_t>(t) * Hq + h) * 256 + d] : __float2half_rn(0.0f);
}

static __global__ __launch_bounds__(256, 4)
void nemo_unpad_o_from16_kernel(
    const __half* __restrict__ O_pad, // [T, 16, 256]
    __half* __restrict__ O_out,       // [T, Hq, 256]
    int T, int Hq
) {
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x); // 0..Hq-1
    const int d = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T || h >= Hq) return;
    O_out[(static_cast<size_t>(t) * Hq + h) * 256 + d] =
        O_pad[(static_cast<size_t>(t) * 16 + h) * 256 + d];
}

} // namespace nemo_local

// ============================================================================
// Section 4: Weight & State Structures
// ============================================================================
enum class KvMode : int {
    FP16 = 0,
    K8V8 = 1,
    K4V4 = 2,
};

enum class MixerKind : int {
    GDP        = 0,
    SPARSE_MQA = 1,
};

enum class FfnKind : int {
    NONE  = 0,
    DENSE = 1,
    MOE   = 2,
};

struct Exl3LinearW {
    const uint16_t* trellis = nullptr;
    const __half*   suh     = nullptr;
    const __half*   svh     = nullptr;
    int K       = 0;
    int N       = 0;
    int bits_x2 = 0;
};

struct Exl3ExpertBankW {
    const uint16_t* trellis = nullptr; // [E, K/16, N/16, 8*bits_x2]
    const __half*   suh     = nullptr; // [E, K]
    const __half*   svh     = nullptr; // [E, N]
    int E       = 0;
    int K       = 0;
    int N       = 0;
    int bits_x2 = 0;
    size_t trellis_expert_stride_u16 = 0;
};

struct NemoChonkLayerW {
    MixerKind mixer = MixerKind::GDP;
    FfnKind   ffn   = FfnKind::NONE;
    int gdp_idx = -1;
    int qsa_idx = -1;
    int tap_slot = -1;

    // Attention / Mixer WideResidual + RMSNorm
    const float* attn_read_logit      = nullptr; // [3]
    const float* attn_write_logit     = nullptr; // [3]
    const float* attn_retention_logit = nullptr; // [3]
    const float* attn_norm_w          = nullptr; // [H]

    // GDP Mixer weights
    Exl3LinearW          q_proj;
    Exl3LinearW          k_proj;
    Exl3LinearW          v_proj;
    Exl3LinearW          o_gate_proj;
    Exl3LinearW          o_proj;
    const __half*        beta_proj  = nullptr; // [H_gdp * P, H] FP16
    const __half*        decay_proj = nullptr; // [H_gdp, H] FP16
    const __nv_bfloat16* conv1d_w   = nullptr; // [d_tot, 4] BF16
    const float*         A_log      = nullptr; // [H_gdp] FP32
    const float*         dt_bias    = nullptr; // [H_gdp] FP32
    const float*         o_norm_w   = nullptr; // [H_gdp * Dv] FP32

    // Sparse MQA + DSA Indexer weights (reuses q_proj, k_proj, v_proj, o_proj above!)
    const __half* idx_wq_b       = nullptr; // [HI * DI, H] FP16
    const __half* idx_wk         = nullptr; // [DI, H] FP16
    const __half* idx_weights_w  = nullptr; // [HI, H] FP16
    const float*  idx_q_in_norm_w = nullptr; // [H] FP32
    const float*  idx_q_in_norm_b = nullptr; // [H] FP32
    const float*  idx_k_norm_w   = nullptr; // [DI] FP32
    const float*  idx_k_norm_b   = nullptr; // [DI] FP32

    // FFN WideResidual + RMSNorm (when ffn != NONE)
    const float* ffn_read_logit      = nullptr; // [3]
    const float* ffn_write_logit     = nullptr; // [3]
    const float* ffn_retention_logit = nullptr; // [3]
    const float* ffn_norm_w          = nullptr; // [H]

    // Dense FFN (when ffn == DENSE)
    Exl3LinearW ffn_w1;
    Exl3LinearW ffn_w2;

    // Shortcut Latent-MoE FFN (when ffn == MOE)
    const float*    shortcut_moe_read_logit = nullptr; // [3]
    const float*    shortcut_moe_pre_norm_w = nullptr; // [H]
    const float*    routed_expert_norm_w    = nullptr; // [L_dim]
    const float*    router_biases           = nullptr; // [E]
    const __half*   router_gate             = nullptr; // [E, H] FP16
    Exl3LinearW     shared_w1;
    Exl3LinearW     shared_w2;
    Exl3LinearW     latent_down;
    Exl3LinearW     latent_up;
    Exl3ExpertBankW experts_w1;
    Exl3ExpertBankW experts_w2;
};

struct GdpLayerState {
    float*         S_live    = nullptr; // [H_gdp, Dv, Dk] FP32
    float*         S_snap    = nullptr; // optional [B, H_gdp, Dv, Dk] FP32
    __nv_bfloat16* conv_live = nullptr; // [3, d_tot] BF16
    __nv_bfloat16* conv_snap = nullptr; // optional [B, 3, d_tot] BF16
};

struct QsaKvLayerState {
    __half*  K_pages_f16 = nullptr; // [P, 512, 256] (FP16 mode only)
    __half*  V_pages_f16 = nullptr; // [P, 512, 256] (FP16 mode only)
    int8_t*  K_pages_i8  = nullptr; // [P, 512, 256] (K8V8 mode only)
    int8_t*  V_pages_i8  = nullptr; // [P, 512, 256] (K8V8 mode only)
    uint8_t* K_pages_u4  = nullptr; // [P, 512, 128] (K4V4 mode only)
    uint8_t* V_pages_u4  = nullptr; // [P, 512, 128] (K4V4 mode only)
    float*   K_scales    = nullptr; // [P, 512] (K8V8 or K4V4)
    float*   V_scales    = nullptr; // [P, 512] (K8V8 or K4V4)
    __half*  K_idx_pages        = nullptr; // [P, 512, 128] FP16 (legacy fallback when OPTC_NANO_FP8_DSA=0)
    uint8_t* K_idx_pages_fp8    = nullptr; // [P, 512, 128] FP8 E4M3 (default OPTC_NANO_FP8_DSA=1)
    uint8_t* K_idx_scales_ue8m0 = nullptr; // [P, 512] UE8M0 (default OPTC_NANO_FP8_DSA=1)
};

// DFlash-2 Drafter Weight & Config Structures (supports NVFP4 AND BF16!)
struct DFlash2LinearW {
    bool is_nvfp4 = false;
    int  N        = 0;
    int  K        = 0;
    const __nv_bfloat16* bf16_w = nullptr;
    const uint8_t*       q4     = nullptr;
    const uint8_t*       s1     = nullptr;
    const float*         s2     = nullptr;
};

struct DFlash2LayerW {
    bool is_full_attn = false;
    bool apply_rope   = true;
    int  window       = 4096;
    int  ring_cap     = 4112;

    const float*         input_norm_w     = nullptr;
    const float*         post_attn_norm_w = nullptr;
    const float*         q_norm_w         = nullptr;
    const float*         k_norm_w         = nullptr;
    DFlash2LinearW       qkv;
    DFlash2LinearW       o_proj;
    DFlash2LinearW       gate_up;
    DFlash2LinearW       down_proj;
    const __nv_bfloat16* attn_conv_base   = nullptr; // [2, K_conv, H]
    const __nv_bfloat16* attn_conv_proj   = nullptr; // [2*K_conv*G, H]
    const __nv_bfloat16* mlp_conv_base    = nullptr; // [2, K_conv, H]
    const __nv_bfloat16* mlp_conv_proj    = nullptr; // [2*K_conv*G, H]
};

struct DFlash2Config {
    int   n_layers        = 0;
    int   H               = 0;
    int   I               = 0;
    int   V               = 0;
    int   Hq              = 0;
    int   Hkv             = 0;
    int   D               = 128;
    int   swa_window      = 4096;
    float rope_theta      = 10000.0f;
    float rms_norm_eps    = 1e-6f;
    int   block_size      = 16;
    int   mask_token_id   = 999;
    int   conv_kernel_size = 4;
    int   conv_group_size = 16;
    int   selector_rank   = 256;
    int   selector_top_k  = 32;
    bool  has_draft_head        = false;
    int   draft_head_vocab_size = 0;
    std::vector<int>  target_layer_ids;
    std::vector<bool> layer_is_full;
    std::vector<bool> layer_apply_rope;
};

struct PinnedHostBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    PinnedHostBuf() = default;
    ~PinnedHostBuf() { reset(); }
    PinnedHostBuf(const PinnedHostBuf&) = delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;
    PinnedHostBuf(PinnedHostBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    PinnedHostBuf& operator=(PinnedHostBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    bool alloc(size_t nbytes) {
        reset();
        if (nbytes == 0) return true;
        cudaError_t err = cudaHostAlloc(&ptr, nbytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            ptr = nullptr;
            bytes = 0;
            (void)cudaGetLastError();
            return false;
        }
        bytes = nbytes;
        return true;
    }
    void reset() noexcept {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    uint8_t* raw() noexcept { return static_cast<uint8_t*>(ptr); }
    const uint8_t* raw() const noexcept { return static_cast<const uint8_t*>(ptr); }
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    int                  prefix_len = 0;
    int32_t              greedy_next_tok = 0;
    bool                 has_greedy_next_tok = false;
    bool                 has_drafter = false;
    bool                 fp8_dsa = true;
    KvMode               kv_mode = KvMode::K8V8;
    size_t               host_bytes = 0;

    // Single contiguous pinned host buffer for full PCIe Gen5 async DMA D2H/H2D!
    PinnedHostBuf        buf;

    // Byte offsets into `buf` (all 256B-aligned)
    size_t               off_last_logits = 0;
    std::vector<size_t>  off_gdp_S;
    std::vector<size_t>  off_gdp_conv;
    std::vector<size_t>  off_qsa_k_data;
    std::vector<size_t>  off_qsa_v_data;
    std::vector<size_t>  off_qsa_k_sc;
    std::vector<size_t>  off_qsa_v_sc;
    std::vector<size_t>  off_qsa_k_idx;      // FP16 or FP8
    std::vector<size_t>  off_qsa_k_idx_sc;   // UE8M0 (FP8 only)
    size_t               qsa_kv_bytes_per_layer = 0;
    size_t               qsa_idx_bytes_per_layer = 0;

    // DFlash-2 ctx KV rings (when drafter attached):
    //   - SWA layers store full [Hkv, ring_cap, D]
    //   - FULL layers store compact [Hkv, min(prefix_len, ring_cap), D]
    std::vector<size_t>  off_dflash_k;
    std::vector<size_t>  off_dflash_v;
    std::vector<int>     dflash_saved_slots;
};

// ============================================================================
// Section 5: NemoChonkRunner
// ============================================================================
class NemoChonkRunner final : public IModelRunner {
public:
    NemoChonkRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta)
        : cfg_(cfg),
          tok_(std::move(tok)),
          chat_tmpl_(std::move(chat_tmpl)),
          meta_(parsed_meta),
          shape_(parsed_meta.shape)
    {
        auto t_boot0 = std::chrono::steady_clock::now();

        if (cfg_.k4v4_only_kv) {
            kv_mode_ = KvMode::K4V4;
        } else if (cfg_.k8v8_only_explicit_off) {
            kv_mode_ = KvMode::FP16;
        } else {
            kv_mode_ = KvMode::K8V8;
        }
        use_fp8_dsa_ = optc_nemo_fp8_dsa();

        // Extract exact NemoChonk dimensions from ParsedModelMeta
        n_layers_          = shape_.n_layers;
        H_                 = shape_.hidden_size;
        V_                 = shape_.vocab_size;
        hc_count_          = (shape_.hc_count > 0) ? shape_.hc_count : 3;
        wide_max_forget_   = (shape_.wide_residual_max_forget > 0.0f) ? shape_.wide_residual_max_forget : 0.1f;
        relu2_clamp_scale_ = (shape_.relu2_clamp_scale > 0.0f) ? shape_.relu2_clamp_scale : 16.0f;
        rms_norm_eps_      = (shape_.rms_norm_eps > 0.0f) ? shape_.rms_norm_eps : 1e-5f;
        dsa_norm_eps_      = (shape_.post_norm_eps > 0.0f) ? shape_.post_norm_eps : 1e-6f;

        gdp_h_             = (shape_.gdn_v_heads > 0) ? shape_.gdn_v_heads : 24;
        gdp_dk_            = (shape_.gdn_head_dim > 0) ? shape_.gdn_head_dim : 128;
        gdp_dv_            = (shape_.gdp_v_head_dim > 0) ? shape_.gdp_v_head_dim : 64;
        gdp_p_             = (shape_.gdp_num_householder > 0) ? shape_.gdp_num_householder : 3;
        gdp_dq_            = gdp_h_ * gdp_dk_;
        gdp_dk_tot_        = gdp_h_ * gdp_p_ * gdp_dk_;
        gdp_dv_tot_        = gdp_h_ * gdp_p_ * gdp_dv_;
        gdp_d_tot_         = gdp_dq_ + gdp_dk_tot_ + gdp_dv_tot_;

        qsa_hq_            = (shape_.qsa_q_heads > 0) ? shape_.qsa_q_heads : 16;
        qsa_hkv_           = (shape_.qsa_kv_heads > 0) ? shape_.qsa_kv_heads : 1;
        qsa_d_             = (shape_.qsa_head_dim > 0) ? shape_.qsa_head_dim : 256;
        idx_h_             = (shape_.idx_n_heads > 0) ? shape_.idx_n_heads : 4;
        idx_d_             = (shape_.idx_head_dim > 0) ? shape_.idx_head_dim : 128;
        idx_budget_        = (shape_.idx_budget > 0) ? shape_.idx_budget : 2048;

        E_                 = (shape_.n_experts > 0) ? shape_.n_experts : 512;
        top_k_             = 10;
        for (int tk : shape_.layer_top_k) {
            if (tk > 0) { top_k_ = tk; break; }
        }
        latent_dim_        = (shape_.moe_latent_dim > 0) ? shape_.moe_latent_dim : 768;
        moe_inter_         = (shape_.moe_intermediate > 0) ? shape_.moe_intermediate : 4096;
        shared_inter_      = (shape_.shared_intermediate > 0) ? shape_.shared_intermediate : 4096;
        dense_inter_       = (shape_.dense_intermediate > 0) ? shape_.dense_intermediate : 12288;
        moe_routed_scale_  = (shape_.moe_routed_scale > 0.0f) ? shape_.moe_routed_scale : 3.16f;

        if (hc_count_ != 3 || gdp_dk_ != 128 || gdp_dv_ != 64 || gdp_p_ != 3 ||
            qsa_hkv_ != 1 || qsa_d_ != 256 || idx_h_ != 4 || idx_d_ != 128) {
            throw std::runtime_error("NemoChonkRunner: unsupported kernel geometry in container metadata");
        }

        // Max context, prefill chunk, & SessionSam K=63 config (ALWAYS sized to max_ctx_, never capped at 256K!)
        int default_ctx = (meta_.default_max_ctx > 0) ? meta_.default_max_ctx : 65536;
        max_ctx_ = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : default_ctx;
        if (max_ctx_ < 128) max_ctx_ = 128;
        num_kv_pages_ = (max_ctx_ + kernels::nemochonk::kKvPageSize - 1) / kernels::nemochonk::kKvPageSize;

        prefill_chunk_explicit_ = (cfg_.prefill_chunk_override > 0) || optc_nemo_prefill_chunk_explicit();
        prefill_chunk_ = (cfg_.prefill_chunk_override > 0)
            ? std::max(32, std::min(cfg_.prefill_chunk_override, 2048))
            : optc_nemo_prefill_chunk_default();
        if (prefill_chunk_ > max_ctx_) prefill_chunk_ = max_ctx_;

        sam_enabled_ = !cfg_.no_sam && optc_nemo_sam_env();
        const int env_sam_k = optc_nemo_sam_max_k_env();
        sam_max_k_ = cfg_.sam_max_k_explicit
            ? std::max(1, std::min(cfg_.sam_max_k, 63))
            : (cfg_.sam_k_explicit ? std::max(1, std::min(cfg_.sam_k, 63))
                                   : std::max(1, std::min(env_sam_k, 63)));
        sam_min_match_ = cfg_.sam_min_match_explicit
            ? std::max(2, std::min(cfg_.sam_min_match, 32))
            : optc_nemo_sam_min_match_env();
        if (sam_enabled_) {
            session_sam_ = std::make_unique<SessionSam>(max_ctx_);
        }

        // ====================================================================
        // Wave N3 Fast Overlapped Boot Pipeline:
        //   0) Pure CPU: open target (+ optional drafter) headers & verify
        //      contiguous 1:1 file-to-VRAM layout, then IMMEDIATELY launch
        //      async Windows Direct IOCP pre-read BEFORE CUDA init / cudaMalloc!
        //   1) Main thread (100% overlapped with NVMe pre-read!): initialize
        //      CUDA context, streams/events, allocate weight + drafter + runtime
        //      VRAM arenas & mapped host I/O, bind 1:1 file-offset tensor pointers.
        //   2) Seamlessly transition the SAME open IOCP handle into a unified
        //      pinned staging ring + async H2D copy stream (draining pre-read
        //      prefix concurrently on a second copy stream) across target+drafter.
        //   Fallback: automatically uses legacy OptcCudaBulkUploader on
        //   non-Windows, small mock files (<4 MiB), checksum verification, or
        //   non-contiguous layouts.
        // ====================================================================
        auto ms_since = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        auto t_open0 = std::chrono::steady_clock::now();
        OptcReader target_rd(cfg_.model_path);
        std::unique_ptr<OptcReader> draft_rd;
        if (!cfg_.drafter_path.empty()) {
            draft_rd = std::make_unique<OptcReader>(cfg_.drafter_path);
        }

        uint64_t tgt_fstart = 0, tgt_fend = 0;
        uint64_t drf_fstart = 0, drf_fend = 0;
        const bool tgt_contig = fast_boot::can_map_contiguous(target_rd, tgt_fstart, tgt_fend);
        const bool drf_contig = (!draft_rd) || fast_boot::can_map_contiguous(*draft_rd, drf_fstart, drf_fend);
        const uint64_t tgt_payload = tgt_contig ? (tgt_fend - tgt_fstart) : 0ULL;
        const uint64_t drf_payload = (draft_rd && drf_contig) ? (drf_fend - drf_fstart) : 0ULL;

#if defined(_WIN32)
        const bool use_fast_boot =
            fast_boot::fast_boot_enabled() &&
            !optc_nemo_verify_checksum() &&
            fast_boot::parse_boot_io_mode() != fast_boot::BootIoMode::LEGACY &&
            tgt_contig && drf_contig &&
            (tgt_payload >= (4ULL << 20));
        fast_boot::OverlappedJaneBootLoader fast_loader;
#else
        const bool use_fast_boot = false;
#endif
        auto t_open1 = std::chrono::steady_clock::now();

        auto t_pre0 = std::chrono::steady_clock::now();
#if defined(_WIN32)
        if (use_fast_boot) {
            std::vector<fast_boot::FastLoadSegment> segs;
            segs.push_back(fast_boot::FastLoadSegment{cfg_.model_path, tgt_fstart, tgt_fend, nullptr});
            if (draft_rd) {
                segs.push_back(fast_boot::FastLoadSegment{cfg_.drafter_path, drf_fstart, drf_fend, nullptr});
            }
            fast_loader.start_preread(std::move(segs));
        }
#endif
        auto t_pre1 = std::chrono::steady_clock::now();

        // CUDA device info & streams (overlapped with NVMe pre-read when use_fast_boot!)
        auto t_cu0 = std::chrono::steady_clock::now();
        cudaDeviceProp prop{};
        OPTC_CK(cudaGetDeviceProperties(&prop, 0));
        gpu_name_ = prop.name;
        OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_moe_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_dsa_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_rtr_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_snap_,   cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_done_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_fork_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_join_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_dsa_fork_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_dsa_join_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_rtr_fork_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_rtr_join_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_join_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_start_,    cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_gdp_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_all_done_, cudaEventDisableTiming));
        auto t_cu1 = std::chrono::steady_clock::now();

        double vram_alloc_ms   = 0.0;
        double runtime_init_ms = 0.0;
        double weight_io_ms    = 0.0;
        fast_boot::FastBootStats fb_stats{};

#if defined(_WIN32)
        if (use_fast_boot) {
            // Allocate weight (+ drafter) VRAM arenas and bind 1:1 file-offset tensor pointers
            auto t_va0 = std::chrono::steady_clock::now();
            weight_arena_ = std::make_unique<StaticVramArena>(static_cast<size_t>(tgt_payload) + 4096ULL);
            uint8_t* d_tgt_base = weight_arena_->alloc_typed<uint8_t>(static_cast<size_t>(tgt_payload));
            load_target_weights(target_rd, d_tgt_base, tgt_fstart);

            std::vector<uint8_t*> d_dsts;
            d_dsts.push_back(d_tgt_base);
            if (draft_rd) {
                drafter_weight_arena_ = std::make_unique<StaticVramArena>(static_cast<size_t>(drf_payload) + 4096ULL);
                uint8_t* d_drf_base = drafter_weight_arena_->alloc_typed<uint8_t>(static_cast<size_t>(drf_payload));
                load_drafter_weights(*draft_rd, d_drf_base, drf_fstart);
                d_dsts.push_back(d_drf_base);
            }
            auto t_va1 = std::chrono::steady_clock::now();
            vram_alloc_ms = ms_since(t_va0, t_va1);

            // Immediately start async H2D consumer on `copy_stream_` so `allocate_runtime_arena()`
            // (`cudaMalloc`, `cuLibraryLoadData`, `cudaMemsetAsync`) + `allocate_mapped_io()` +
            // tokenizer join ALL execute 100% IN PARALLEL with the 28 GB weight upload!
            fast_loader.start_streaming_async(d_dsts);

            auto t_rt0 = std::chrono::steady_clock::now();
            allocate_runtime_arena();
            allocate_mapped_io();
            preallocate_snapshot_pool();
            auto t_rt1 = std::chrono::steady_clock::now();
            runtime_init_ms = ms_since(t_rt0, t_rt1);
        } else
#endif
        {
            // Legacy fallback path (non-Windows, small mock files <4 MiB, verify_checksum, or LEGACY override)
            auto t_io0 = std::chrono::steady_clock::now();
            load_target_weights(target_rd, nullptr, 0ULL);
            if (draft_rd) {
                load_drafter_weights(*draft_rd, nullptr, 0ULL);
            }
            auto t_io1 = std::chrono::steady_clock::now();
            weight_io_ms = ms_since(t_io0, t_io1);

            auto t_rt0 = std::chrono::steady_clock::now();
            allocate_runtime_arena();
            allocate_mapped_io();
            preallocate_snapshot_pool();
            auto t_rt1 = std::chrono::steady_clock::now();
            runtime_init_ms = ms_since(t_rt0, t_rt1);
        }

        // 3) Finish tokenizer loading (already overlapped on background CPU thread!)
        auto t_tok0 = std::chrono::steady_clock::now();
        if (finish_tok_load) finish_tok_load();
        if (!tok_) throw std::runtime_error("NemoChonkRunner requires a valid ITokenizer");
        if (!chat_tmpl_) {
            chat_tmpl_ = create_chat_template(
                shape_.chat_template.empty() ? "mistral_tekken" : shape_.chat_template);
        }

        // 4) Resolve EOS & thinking / answer_room wrap-up tokens
        eos_ids_.clear();
        for (int id : shape_.eos_token_ids) {
            if (id >= 0 && id < V_) eos_ids_.push_back(id);
        }
        if (eos_ids_.empty()) eos_ids_.push_back(2);

        const ChatTemplateTags tags = chat_tmpl_->tags();
        supports_think_   = tags.supports_thinking;
        think_close_tag_  = tags.think_close;
        answer_room_mode_ = cfg_.answer_room_mode;
        if (!tags.think_close.empty()) {
            const auto ids = tok_->encode(tags.think_close);
            if (ids.size() == 1 && ids[0] >= 0 && ids[0] < V_) {
                think_end_tok_ = ids[0];
            }
        }
        if (supports_think_ && !tags.answer_room_wrap_phrase.empty()) {
            think_wrap_str_     = tags.answer_room_wrap_phrase;
            think_wrap_raw_ids_ = tok_->encode(think_wrap_str_);
        }
        auto t_tok1 = std::chrono::steady_clock::now();

#if defined(_WIN32)
        if (use_fast_boot) {
            auto t_io0 = std::chrono::steady_clock::now();
            fb_stats = fast_loader.wait_streaming();
            auto t_io1 = std::chrono::steady_clock::now();
            weight_io_ms = ms_since(t_io0, t_io1);
        }
#endif

        // 7) Populate RunnerInfo
        info_.model_id      = cfg_.model_id_override.empty() ? shape_.name : cfg_.model_id_override;
        info_.arch_family   = "nemochonk_latent_moe";
        info_.max_context   = max_ctx_;
        info_.vocab_size    = V_;
        info_.is_gpu_engine = true;
        info_.gpu_label     = gpu_name_;
        const char* dsa_tag = use_fp8_dsa_ ? "FP8-DSA" : "FP16-DSA";
        info_.kv_label      = (kv_mode_ == KvMode::K8V8)
                                ? (std::string("K8V8-only (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                            : (kv_mode_ == KvMode::K4V4)
                                ? (std::string("K4V4-only (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                                : (std::string("FP16 (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)");
        info_.drafter_label = drafter_enabled_
            ? ((use_tree_dflash_ ? "DFlash-2 Tree (" : "DFlash-2 (") +
               std::to_string(dflash_cfg_.n_layers) + "L, B=" +
               std::to_string(use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) +
               (use_tree_dflash_
                   ? (", D=" + std::to_string(dflash_tree_ingest_cap_ - 1) +
                      ", W=" + std::to_string(dflash_tree_max_width_) +
                      ", tau=" + ([&]() {
                          char buf[16];
                          std::snprintf(buf, sizeof(buf), "%.2f", dflash_tree_tau_);
                          return std::string(buf);
                      }()))
                   : "") +
               ", K=" + std::to_string(dflash_cfg_.conv_kernel_size) +
               ", topk=" + std::to_string(dflash_cfg_.selector_top_k) +
               (dflash_cfg_.has_draft_head
                   ? (", head=" + std::to_string(dflash_cfg_.draft_head_vocab_size) + "-NVFP4")
                   : ", head=full-EXL3") +
               (sam_enabled_ ? (" + SAM K=" + std::to_string(sam_max_k_)) : "") + ")")
            : (sam_enabled_ ? ("SessionSam K=" + std::to_string(sam_max_k_)) : "OFF");

        auto t_boot1 = std::chrono::steady_clock::now();
        boot_ms_ = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

        if (fast_boot::boot_profile_enabled()) {
            const double tot_gb = static_cast<double>(tgt_payload + drf_payload) / 1e9;
            const double eff_gbps = (boot_ms_ > 0.0) ? (tot_gb / (boot_ms_ * 1e-3)) : 0.0;
            std::fprintf(stderr,
                "[nemochonk-boot] fast=%d mode=%s va=%d chunk=%zuMiB qd=%zu slots=%zu | "
                "open=%.1fms pre=%.1fms(probe=%.2fms) cuda_init=%.1fms vram_alloc=%.1fms "
                "runtime_init=%.1fms tok_wait=%.1fms io_wait=%.1fms | "
                "iocp=%.1fms preread=%.1fMiB pin_alloc=%.1fms h2d_tail=%.1fms cleanup=%.1fms dma=%zu | "
                "total=%.1fms (%.2f GB/s)\n",
                use_fast_boot ? 1 : 0,
                use_fast_boot ? fast_boot::boot_io_mode_name(fb_stats.chosen_mode) : "LEGACY",
                fb_stats.stage_va ? 1 : 0,
                fb_stats.chunk_bytes >> 20, fb_stats.qd, fb_stats.n_slots,
                ms_since(t_open0, t_open1), ms_since(t_pre0, t_pre1), fb_stats.probe_ms,
                ms_since(t_cu0, t_cu1), vram_alloc_ms, runtime_init_ms,
                ms_since(t_tok0, t_tok1), weight_io_ms,
                fb_stats.iocp_ms, static_cast<double>(fb_stats.preread_bytes) / 1048576.0,
                fb_stats.pin_alloc_ms, fb_stats.h2d_tail_ms, fb_stats.cleanup_ms, fb_stats.dma_copies,
                boot_ms_, eff_gbps);
        }

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        std::fprintf(stderr,
            "[nemochonk] Loaded %s (%dL: %d GDP + %d SparseMQA, %d MoE %dE top-%d, H=%d, V=%d) in %.1f ms | "
            "KV=%s/%s max_ctx=%d pf_chunk=%d | Drafter=%s | VRAM %.2f / %.2f GiB\n",
            info_.model_id.c_str(), n_layers_, n_gdp_layers_, n_qsa_layers_,
            n_moe_layers_, E_, top_k_, H_, V_, boot_ms_,
            (kv_mode_ == KvMode::K8V8 ? "K8V8" : (kv_mode_ == KvMode::K4V4 ? "K4V4" : "FP16")),
            dsa_tag, max_ctx_, prefill_chunk_, info_.drafter_label.c_str(),
            static_cast<double>(tot_b - free_b) / 1073741824.0,
            static_cast<double>(tot_b) / 1073741824.0);
    }

    ~NemoChonkRunner() override {
        stop_background_warmup();
        sync_pending_snapshot_locked();
        prefix_snaps_.clear();
        prefix_snaps_bytes_ = 0;
        snap_pool_buf_.reset();
        snap_small_pool_buf_.reset();
        destroy_graphs();
        if (h_mapped_io_) cudaFreeHost(h_mapped_io_);
        if (h_while_io_) cudaFreeHost(h_while_io_);
        if (h_spec_while_io_) cudaFreeHost(h_spec_while_io_);
        if (ev_snap_all_done_) cudaEventDestroy(ev_snap_all_done_);
        if (ev_snap_gdp_done_) cudaEventDestroy(ev_snap_gdp_done_);
        if (ev_snap_start_) cudaEventDestroy(ev_snap_start_);
        if (ev_commit_join_) cudaEventDestroy(ev_commit_join_);
        if (ev_commit_fork_) cudaEventDestroy(ev_commit_fork_);
        if (ev_rtr_join_) cudaEventDestroy(ev_rtr_join_);
        if (ev_rtr_fork_) cudaEventDestroy(ev_rtr_fork_);
        if (ev_dsa_join_) cudaEventDestroy(ev_dsa_join_);
        if (ev_dsa_fork_) cudaEventDestroy(ev_dsa_fork_);
        if (ev_join_) cudaEventDestroy(ev_join_);
        if (ev_fork_) cudaEventDestroy(ev_fork_);
        if (ev_done_) cudaEventDestroy(ev_done_);
        if (st_snap_) cudaStreamDestroy(st_snap_);
        if (st_if_cap_) cudaStreamDestroy(st_if_cap_);
        if (st_rtr_) cudaStreamDestroy(st_rtr_);
        if (st_dsa_) cudaStreamDestroy(st_dsa_);
        if (st_moe_) cudaStreamDestroy(st_moe_);
        if (st_main_) cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    std::string health_extra_json() const override {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "\"solospec_lora\":false,\"solospec_mode\":\"off\",\"solospec_attn_mode\":0,"
            "\"solospec_attn_mode_name\":\"row0_only\",\"solospec_litetree\":false,\"solospec_min_ctx\":2048,"
            "\"solospec_supertree\":false,\"solospec_supertree_depth\":3,"
            "\"drafter_v3\":false,\"drafter_dmtp\":false,\"drafter_dflash2\":%s,\"drafter_arch\":\"%s\","
            "\"spec_tree_size\":%d,\"sam_max_k\":%d,\"prefill_skip_head\":true,\"prefill_idx_group\":1,"
            "\"hc_nvfp4_2t_mask\":\"0x0\",\"loop_depth\":1,\"boot_ms\":%.1f",
            drafter_enabled_ ? "true" : "false",
            drafter_enabled_ ? "nemochonk_dflash2" : "none",
            drafter_enabled_ ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) : 1,
            sam_enabled_ ? sam_max_k_ : 0,
            boot_ms_);
        return std::string(buf);
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const double used_mib = static_cast<double>(tot_b - free_b) / 1048576.0;
        const double tot_mib  = static_cast<double>(tot_b) / 1048576.0;
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"boot_ms\":%.1f",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            max_ctx_, used_mib, tot_mib, boot_ms_);
        return std::string(buf);
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_pending_snapshot_locked();
        prefix_snaps_.clear();
        prefix_snaps_bytes_ = 0;
        live_tokens_.clear();
        live_valid_ = false;
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        if (session_sam_) session_sam_->reset();
        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
    }

    RunnerDiagnostics diagnostics() override {
        RunnerDiagnostics d{};
        d.k8v8_or_k4v4_only = (kv_mode_ != KvMode::FP16);
        d.leaked_bf16_snapshot_bytes = 0;
        return d;
    }

    void start_background_warmup() override {
        stop_background_warmup();
        if (!sam_enabled_ || !optc_nemo_sam_graphs_enabled() || max_ctx_ > 131072) return;
        bg_warmup_stop_.store(false, std::memory_order_relaxed);
        bg_warmup_thread_ = std::thread([this]() {
            if (cudaSetDevice(0) != cudaSuccess) return;
            for (int b = 0; b < nemo_sampler::kSamBuckets; ++b) {
                if (bg_warmup_stop_.load(std::memory_order_acquire)) break;
                std::lock_guard<std::mutex> lk(mu_);
                if (bg_warmup_stop_.load(std::memory_order_acquire)) break;
                size_t free_b = 0, tot_b = 0;
                if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < (512ULL << 20)) break;
                try {
                    (void)ensure_sam_graph(b, /*greedy=*/true);
                } catch (...) {
                    break;
                }
            }
        });
    }

    void stop_background_warmup() override {
        bg_warmup_stop_.store(true, std::memory_order_release);
        if (bg_warmup_thread_.joinable()) {
            bg_warmup_thread_.join();
        }
    }

private:
    static int infer_exl3_bits_x2(const OptcTensorEntry& e) {
        if (e.ndim == 3) {
            const int b = static_cast<int>(e.shape[2]) / 8;
            if (b > 0) return b;
        } else if (e.ndim == 4) {
            const int b = static_cast<int>(e.shape[3]) / 8;
            if (b > 0) return b;
        }
        throw std::runtime_error(std::string("Cannot infer EXL3 bits_x2 for tensor: ") + e.name);
    }

    template <typename T>
    T* queue_tensor(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<OptcTensorUploadJob>& jobs,
        const std::string& name, bool optional = false,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        if (!rd.has(name)) {
            if (optional) return nullptr;
            throw std::runtime_error("NemoChonkRunner: missing required tensor: " + name);
        }
        const OptcTensorEntry& e = rd.entry(name);
        if (contiguous_base != nullptr) {
            return reinterpret_cast<T*>(contiguous_base + (e.data_offset - contiguous_fstart));
        }
        void* dst = arena.alloc(static_cast<size_t>(e.nbytes));
        jobs.push_back(OptcTensorUploadJob{e.data_offset, e.nbytes, dst, e.fnv1a_64, name});
        return static_cast<T*>(dst);
    }

    Exl3LinearW queue_exl3_linear(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<OptcTensorUploadJob>& jobs,
        const std::string& prefix, int K, int N,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        Exl3LinearW w{};
        w.K = K;
        w.N = N;
        const std::string t_name = prefix + ".trellis";
        const OptcTensorEntry& te = rd.entry(t_name);
        w.bits_x2 = infer_exl3_bits_x2(te);
        w.trellis = queue_tensor<uint16_t>(rd, arena, jobs, t_name, false, contiguous_base, contiguous_fstart);
        w.suh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".suh", /*optional=*/true, contiguous_base, contiguous_fstart);
        w.svh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".svh", /*optional=*/true, contiguous_base, contiguous_fstart);
        return w;
    }

    Exl3ExpertBankW queue_exl3_bank(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<OptcTensorUploadJob>& jobs,
        const std::string& prefix, int E, int K, int N,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        Exl3ExpertBankW w{};
        w.E = E;
        w.K = K;
        w.N = N;
        const std::string t_name = prefix + ".trellis";
        const OptcTensorEntry& te = rd.entry(t_name);
        w.bits_x2 = infer_exl3_bits_x2(te);
        w.trellis = queue_tensor<uint16_t>(rd, arena, jobs, t_name, false, contiguous_base, contiguous_fstart);
        w.suh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".suh", /*optional=*/true, contiguous_base, contiguous_fstart);
        w.svh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".svh", /*optional=*/true, contiguous_base, contiguous_fstart);
        w.trellis_expert_stride_u16 =
            static_cast<size_t>(K >> 4) * static_cast<size_t>(N >> 4) * static_cast<size_t>(8 * w.bits_x2);
        return w;
    }

    DFlash2LinearW queue_dflash2_linear(
        const OptcReader& drd, StaticVramArena& arena,
        std::vector<OptcTensorUploadJob>& jobs,
        const std::string& prefix, int N, int K,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        DFlash2LinearW w{};
        w.N = N;
        w.K = K;
        if (drd.has(prefix + ".q4")) {
            w.is_nvfp4 = true;
            w.q4 = queue_tensor<uint8_t>(drd, arena, jobs, prefix + ".q4", false, contiguous_base, contiguous_fstart);
            w.s1 = queue_tensor<uint8_t>(drd, arena, jobs, prefix + ".s1", false, contiguous_base, contiguous_fstart);
            w.s2 = queue_tensor<float>(drd, arena, jobs, prefix + ".s2", false, contiguous_base, contiguous_fstart);
        } else {
            w.is_nvfp4 = false;
            w.bf16_w = queue_tensor<__nv_bfloat16>(drd, arena, jobs, prefix + ".weight", false, contiguous_base, contiguous_fstart);
        }
        return w;
    }

    void load_target_weights(const OptcReader& rd, uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL) {
        if (contiguous_base == nullptr) {
            // Compute exact aligned VRAM requirement for all target tensors
            size_t total_vram = 0;
            for (const auto& e : rd.entries()) {
                total_vram += align256(static_cast<size_t>(e.nbytes));
            }
            total_vram += (2ULL << 20);
            weight_arena_ = std::make_unique<StaticVramArena>(total_vram);
        }

        std::vector<OptcTensorUploadJob> jobs;
        if (contiguous_base == nullptr) jobs.reserve(rd.entries().size());

        auto qt = [&]<typename T>(const std::string& name, bool opt = false) -> T* {
            return queue_tensor<T>(rd, *weight_arena_, jobs, name, opt, contiguous_base, contiguous_fstart);
        };
        auto ql = [&](const std::string& pfx, int K, int N) -> Exl3LinearW {
            return queue_exl3_linear(rd, *weight_arena_, jobs, pfx, K, N, contiguous_base, contiguous_fstart);
        };
        auto qb = [&](const std::string& pfx, int E, int K, int N) -> Exl3ExpertBankW {
            return queue_exl3_bank(rd, *weight_arena_, jobs, pfx, E, K, N, contiguous_base, contiguous_fstart);
        };

        d_embed_w_       = qt.template operator()<__nv_bfloat16>("embed_tokens.weight");
        d_readout_logit_ = qt.template operator()<float>("wide_residual_readout.read_logit");
        d_final_norm_w_  = qt.template operator()<float>("final_norm.weight");
        lm_head_         = ql("lm_head", H_, V_);

        layers_.resize(static_cast<size_t>(n_layers_));
        n_gdp_layers_ = 0;
        n_qsa_layers_ = 0;
        n_moe_layers_ = 0;

        for (int l = 0; l < n_layers_; ++l) {
            NemoChonkLayerW& L = layers_[static_cast<size_t>(l)];
            const std::string pfx = "layers." + std::to_string(l) + ".";

            const bool is_qsa = (static_cast<size_t>(l) < shape_.layer_types.size() &&
                                 shape_.layer_types[static_cast<size_t>(l)] == LayerType::QSA);
            L.mixer = is_qsa ? MixerKind::SPARSE_MQA : MixerKind::GDP;
            if (is_qsa) {
                L.qsa_idx = n_qsa_layers_++;
            } else {
                L.gdp_idx = n_gdp_layers_++;
            }

            const LayerFfnType ft = shape_.effective_ffn_type(l);
            if (ft == LayerFfnType::MOE) {
                L.ffn = FfnKind::MOE;
                n_moe_layers_++;
            } else if (ft == LayerFfnType::DENSE) {
                L.ffn = FfnKind::DENSE;
            } else {
                L.ffn = FfnKind::NONE;
            }

            L.attn_read_logit      = qt.template operator()<float>(pfx + "attention_connection.reader.read_logit");
            L.attn_write_logit     = qt.template operator()<float>(pfx + "attention_connection.writer.write_logit");
            L.attn_retention_logit = qt.template operator()<float>(pfx + "attention_connection.writer.retention_logit");
            L.attn_norm_w          = qt.template operator()<float>(pfx + "attention_norm.weight");

            if (L.mixer == MixerKind::GDP) {
                L.q_proj      = ql(pfx + "mixer.q_proj", H_, gdp_dq_);
                L.k_proj      = ql(pfx + "mixer.k_proj", H_, gdp_dk_tot_);
                L.v_proj      = ql(pfx + "mixer.v_proj", H_, gdp_dv_tot_);
                L.o_gate_proj = ql(pfx + "mixer.o_gate_proj", H_, gdp_h_ * gdp_dv_);
                L.o_proj      = ql(pfx + "mixer.o_proj", gdp_h_ * gdp_dv_, H_);
                L.beta_proj   = qt.template operator()<__half>(pfx + "mixer.beta_proj.weight");
                L.decay_proj  = qt.template operator()<__half>(pfx + "mixer.decay_proj.weight");
                L.conv1d_w    = qt.template operator()<__nv_bfloat16>(pfx + "mixer.conv1d.weight");
                L.A_log       = qt.template operator()<float>(pfx + "mixer.A_log");
                L.dt_bias     = qt.template operator()<float>(pfx + "mixer.dt_bias");
                L.o_norm_w    = qt.template operator()<float>(pfx + "mixer.o_norm.weight");
            } else {
                L.q_proj          = ql(pfx + "mixer.q_proj", H_, qsa_hq_ * qsa_d_);
                L.k_proj          = ql(pfx + "mixer.k_proj", H_, qsa_hkv_ * qsa_d_);
                L.v_proj          = ql(pfx + "mixer.v_proj", H_, qsa_hkv_ * qsa_d_);
                L.o_proj          = ql(pfx + "mixer.o_proj", qsa_hq_ * qsa_d_, H_);
                L.idx_wq_b        = qt.template operator()<__half>(pfx + "mixer.indexer_wq_b.weight");
                L.idx_wk          = qt.template operator()<__half>(pfx + "mixer.indexer_wk.weight");
                L.idx_weights_w   = qt.template operator()<__half>(pfx + "mixer.indexer_weights_proj.weight");
                L.idx_q_in_norm_w = qt.template operator()<float>(pfx + "mixer.indexer_q_input_norm.weight");
                L.idx_q_in_norm_b = qt.template operator()<float>(pfx + "mixer.indexer_q_input_norm.bias");
                L.idx_k_norm_w    = qt.template operator()<float>(pfx + "mixer.indexer_k_norm.weight");
                L.idx_k_norm_b    = qt.template operator()<float>(pfx + "mixer.indexer_k_norm.bias");
            }

            if (L.ffn != FfnKind::NONE) {
                L.ffn_read_logit      = qt.template operator()<float>(pfx + "ffn_connection.reader.read_logit");
                L.ffn_write_logit     = qt.template operator()<float>(pfx + "ffn_connection.writer.write_logit");
                L.ffn_retention_logit = qt.template operator()<float>(pfx + "ffn_connection.writer.retention_logit");
                L.ffn_norm_w          = qt.template operator()<float>(pfx + "ffn_norm.weight");
            }

            if (L.ffn == FfnKind::DENSE) {
                L.ffn_w1 = ql(pfx + "ffn.w1", H_, dense_inter_);
                L.ffn_w2 = ql(pfx + "ffn.w2", dense_inter_, H_);
            } else if (L.ffn == FfnKind::MOE) {
                L.shortcut_moe_read_logit = qt.template operator()<float>(pfx + "ffn.shortcut_moe_reader.read_logit");
                L.shortcut_moe_pre_norm_w = qt.template operator()<float>(pfx + "ffn.shortcut_moe_pre_norm.weight");
                L.routed_expert_norm_w    = qt.template operator()<float>(pfx + "ffn.routed_expert_norm.weight");
                L.router_biases           = qt.template operator()<float>(pfx + "ffn.router_biases");
                L.router_gate             = qt.template operator()<__half>(pfx + "ffn.gate.weight");
                L.shared_w1               = ql(pfx + "ffn.shared_w1", H_, shared_inter_);
                L.shared_w2               = ql(pfx + "ffn.shared_w2", shared_inter_, H_);
                L.latent_down             = ql(pfx + "ffn.routed_expert_down_proj", H_, latent_dim_);
                L.latent_up               = ql(pfx + "ffn.routed_expert_up_proj", latent_dim_, H_);
                L.experts_w1              = qb(pfx + "ffn.experts_w1", E_, latent_dim_, moe_inter_);
                L.experts_w2              = qb(pfx + "ffn.experts_w2", E_, moe_inter_, latent_dim_);
            }
        }

        if (contiguous_base == nullptr) {
            OptcCudaBulkUploader::upload_all(rd, std::move(jobs), optc_nemo_verify_checksum(), st_main_);
        }
    }

    void load_drafter_weights(const OptcReader& drd, uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL) {
        JsonVal root;
        if (!parse_json_root_public(drd.metadata_json(), root) || root.kind != JsonVal::JObj) {
            throw std::runtime_error("NemoChonkRunner: invalid DFlash-2 drafter metadata JSON");
        }
        const auto* af = root.get("arch_family");
        if (!af || af->kind != JsonVal::JStr ||
            (af->str != "nemochonk_dflash2" && af->str != "muse_dflash2")) {
            throw std::runtime_error("NemoChonkRunner: unsupported drafter arch_family");
        }

        auto get_int = [&](const char* k, int def_v) -> int {
            const auto* v = root.get(k);
            return (v && v->kind == JsonVal::JNum) ? static_cast<int>(v->num) : def_v;
        };
        auto get_flt = [&](const char* k, float def_v) -> float {
            const auto* v = root.get(k);
            return (v && v->kind == JsonVal::JNum) ? static_cast<float>(v->num) : def_v;
        };

        dflash_cfg_.n_layers         = get_int("n_layers", 5);
        dflash_cfg_.H                = get_int("hidden_size", H_);
        dflash_cfg_.I                = get_int("intermediate_size", H_ * 4);
        dflash_cfg_.V                = get_int("vocab_size", V_);
        dflash_cfg_.Hq               = get_int("q_heads", 24);
        dflash_cfg_.Hkv              = get_int("kv_heads", 8);
        dflash_cfg_.D                = get_int("head_dim", 128);
        dflash_cfg_.swa_window       = get_int("swa_window", 4096);
        dflash_cfg_.rope_theta       = get_flt("rope_theta", 10000.0f);
        dflash_cfg_.rms_norm_eps     = get_flt("rms_norm_eps", 1e-6f);
        dflash_cfg_.block_size       = get_int("block_size", 16);
        dflash_cfg_.mask_token_id    = get_int("mask_token_id", 999);
        dflash_cfg_.conv_kernel_size = get_int("conv_kernel_size", 4);
        dflash_cfg_.conv_group_size  = get_int("conv_group_size", 16);
        dflash_cfg_.selector_rank    = get_int("selector_rank", 256);
        dflash_cfg_.selector_top_k   = get_int("selector_top_k", 32);

        const int bs_ovr = optc_nemo_dflash_block_size_override();
        if (bs_ovr > 0) dflash_cfg_.block_size = bs_ovr;
        if (cfg_.k_draft_override > 0 && cfg_.k_draft_override < dflash_cfg_.block_size) {
            dflash_cfg_.block_size = std::max(2, cfg_.k_draft_override + 1);
        }

        const int tree_sz_ovr = optc_nemo_dflash_tree_size_override();
        if (tree_sz_ovr > 0) {
            dflash_tree_verify_size_ = tree_sz_ovr;
        } else if (bs_ovr == 0 && cfg_.k_draft_override == 0 && E_ >= 256 && dflash_cfg_.block_size >= 16) {
            // Wave N4 RTX 5090 paired ablation winner (2.12bpw & H2-Uncensored @ 68K):
            // B_draft=16 + B_verify=8 Tree-DFlash2 wins 12/12 QS (512.8 vs 447.5 tok/s, +14.6%),
            // greedy (557.0 vs 507.5 tok/s), stoch T=1.0 min_p=0.005 (478.5 vs 421.5 tok/s),
            // and H2-Uncensored (437.4 vs 401.2 tok/s) while saving -410 MiB VRAM vs linear B=16!
            dflash_tree_verify_size_ = 8;
        } else {
            dflash_tree_verify_size_ = dflash_cfg_.block_size;
        }
        const int ring_pad = std::max(
            std::max(dflash_cfg_.block_size, dflash_tree_verify_size_),
            sam_enabled_ ? (sam_max_k_ + 1) : 16);

        if (dflash_cfg_.H != H_ || dflash_cfg_.V != V_ || dflash_cfg_.D != 128 ||
            dflash_cfg_.block_size < 2 || dflash_cfg_.block_size > kernels::kDFlash2MaxBlockSize ||
            dflash_cfg_.selector_top_k < 1 || dflash_cfg_.selector_top_k > kernels::kDFlash2MaxTopK32) {
            throw std::runtime_error("NemoChonkRunner: DFlash-2 drafter shape mismatch with target");
        }

        dflash_cfg_.target_layer_ids.clear();
        if (const auto* tids = root.get("target_layer_ids"); tids && tids->kind == JsonVal::JArr) {
            for (const auto& item : tids->arr) {
                if (item.kind == JsonVal::JNum) {
                    dflash_cfg_.target_layer_ids.push_back(static_cast<int>(item.num));
                }
            }
        }
        if (dflash_cfg_.target_layer_ids.empty()) {
            throw std::runtime_error("NemoChonkRunner: DFlash-2 missing target_layer_ids");
        }
        for (size_t i = 0; i < dflash_cfg_.target_layer_ids.size(); ++i) {
            const int lid = dflash_cfg_.target_layer_ids[i];
            if (lid < 0 || lid >= n_layers_) {
                throw std::runtime_error("NemoChonkRunner: DFlash-2 target_layer_id out of range");
            }
            layers_[static_cast<size_t>(lid)].tap_slot = static_cast<int>(i);
        }

        dflash_cfg_.layer_is_full.assign(static_cast<size_t>(dflash_cfg_.n_layers), false);
        if (const auto* lts = root.get("layer_types"); lts && lts->kind == JsonVal::JArr) {
            for (size_t i = 0; i < lts->arr.size() && i < dflash_cfg_.layer_is_full.size(); ++i) {
                if (lts->arr[i].kind == JsonVal::JStr &&
                    (lts->arr[i].str == "FULL" || lts->arr[i].str == "full_attention")) {
                    dflash_cfg_.layer_is_full[i] = true;
                }
            }
        }

        dflash_cfg_.layer_apply_rope.assign(static_cast<size_t>(dflash_cfg_.n_layers), true);
        if (const auto* nrl = root.get("no_rope_layers"); nrl && nrl->kind == JsonVal::JArr) {
            for (const auto& item : nrl->arr) {
                if (item.kind == JsonVal::JNum) {
                    const int idx = static_cast<int>(item.num);
                    if (idx >= 0 && idx < dflash_cfg_.n_layers) {
                        dflash_cfg_.layer_apply_rope[static_cast<size_t>(idx)] = false;
                    }
                }
            }
        }

        // Allocate drafter weight arena & bulk-upload (or bind directly into contiguous_base!)
        if (contiguous_base == nullptr) {
            size_t total_vram = 0;
            for (const auto& e : drd.entries()) {
                total_vram += align256(static_cast<size_t>(e.nbytes));
            }
            total_vram += (2ULL << 20);
            drafter_weight_arena_ = std::make_unique<StaticVramArena>(total_vram);
        }

        std::vector<OptcTensorUploadJob> jobs;
        if (contiguous_base == nullptr) jobs.reserve(drd.entries().size());

        auto dqt = [&]<typename T>(const std::string& name, bool opt = false) -> T* {
            return queue_tensor<T>(drd, *drafter_weight_arena_, jobs, name, opt, contiguous_base, contiguous_fstart);
        };
        auto dql = [&](const std::string& pfx, int N, int K) -> DFlash2LinearW {
            return queue_dflash2_linear(drd, *drafter_weight_arena_, jobs, pfx, N, K, contiguous_base, contiguous_fstart);
        };

        const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
        const int c_qkv = (dflash_cfg_.Hq + 2 * dflash_cfg_.Hkv) * dflash_cfg_.D;
        const int c_q   = dflash_cfg_.Hq * dflash_cfg_.D;

        dflash_fc_          = dql("fc", H_, n_taps * H_);
        dflash_hidden_norm_ = dqt.template operator()<float>("hidden_norm.weight");
        dflash_final_norm_  = dqt.template operator()<float>("final_norm.weight");

        dflash_layers_.resize(static_cast<size_t>(dflash_cfg_.n_layers));
        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
            const std::string pfx = "layers." + std::to_string(l) + ".";
            DL.is_full_attn     = dflash_cfg_.layer_is_full[static_cast<size_t>(l)];
            DL.apply_rope       = dflash_cfg_.layer_apply_rope[static_cast<size_t>(l)];
            if (DL.is_full_attn) {
                const int full_ovr = optc_nemo_dflash_full_window_override();
                if (full_ovr > 0) {
                    DL.window = std::min(max_ctx_, full_ovr);
                } else if (max_ctx_ <= 69632) {
                    DL.window = max_ctx_; // 100% identical to Wave N5 at <= 68K!
                } else if (max_ctx_ <= 262144) {
                    DL.window = std::min(max_ctx_, 16384);
                } else {
                    DL.window = std::min(max_ctx_, 8192);
                }
            } else {
                DL.window = dflash_cfg_.swa_window;
            }
            DL.ring_cap         = DL.window + ring_pad;

            DL.input_norm_w     = dqt.template operator()<float>(pfx + "input_layernorm.weight");
            DL.post_attn_norm_w = dqt.template operator()<float>(pfx + "post_attention_layernorm.weight");
            DL.q_norm_w         = dqt.template operator()<float>(pfx + "self_attn.q_norm.weight");
            DL.k_norm_w         = dqt.template operator()<float>(pfx + "self_attn.k_norm.weight");
            DL.qkv              = dql(pfx + "self_attn.qkv", c_qkv, H_);
            DL.o_proj           = dql(pfx + "self_attn.o_proj", H_, c_q);
            DL.gate_up          = dql(pfx + "mlp.gate_up", 2 * dflash_cfg_.I, H_);
            DL.down_proj        = dql(pfx + "mlp.down_proj", H_, dflash_cfg_.I);
            DL.attn_conv_base   = dqt.template operator()<__nv_bfloat16>(pfx + "attention_conv.base_kernel");
            DL.attn_conv_proj   = dqt.template operator()<__nv_bfloat16>(pfx + "attention_conv.kernel_projection");
            DL.mlp_conv_base    = dqt.template operator()<__nv_bfloat16>(pfx + "mlp_conv.base_kernel");
            DL.mlp_conv_proj    = dqt.template operator()<__nv_bfloat16>(pfx + "mlp_conv.kernel_projection");
        }

        dflash_sel_hidden_proj_ = dqt.template operator()<__nv_bfloat16>("candidate_selector.hidden_projection");
        dflash_sel_pred_cb_     = dqt.template operator()<__nv_bfloat16>("candidate_selector.predecessor_codebook");
        dflash_sel_succ_cb_     = dqt.template operator()<__nv_bfloat16>("candidate_selector.successor_codebook");

        // Optional Top-48K NVFP4 Draft Head (`draft_head.{q4,s1,s2,vocab_ids}`)
        dflash_cfg_.has_draft_head        = false;
        dflash_cfg_.draft_head_vocab_size = 0;
        if (optc_nemo_draft_head_48k() &&
            drd.has("draft_head.q4") && drd.has("draft_head.s1") &&
            drd.has("draft_head.s2") && drd.has("draft_head.vocab_ids")) {
            const OptcTensorEntry& ve = drd.entry("draft_head.vocab_ids");
            const int v_dh = (ve.ndim >= 1 && ve.shape[0] > 0)
                ? static_cast<int>(ve.shape[0])
                : get_int("draft_head_vocab_size", 0);
            if (v_dh > 0 && v_dh <= V_) {
                dflash_draft_head_q4_        = dqt.template operator()<uint64_t>("draft_head.q4");
                dflash_draft_head_s1_        = dqt.template operator()<uint8_t>("draft_head.s1");
                dflash_draft_head_s2_        = dqt.template operator()<float>("draft_head.s2");
                dflash_draft_head_vocab_ids_ = dqt.template operator()<int32_t>("draft_head.vocab_ids");
                dflash_cfg_.has_draft_head        = true;
                dflash_cfg_.draft_head_vocab_size = v_dh;
            }
        }

        if (contiguous_base == nullptr) {
            OptcCudaBulkUploader::upload_all(drd, std::move(jobs), optc_nemo_verify_checksum(), st_main_);
        }
        drafter_enabled_ = true;

        // Wave N4 Tree-DFlash2 activation control (`OPTC_NANO_DFLASH_TREE`: -1=auto, 0=linear, 1=tree)
        const bool has_selector = (dflash_sel_hidden_proj_ != nullptr &&
                                   dflash_sel_pred_cb_ != nullptr &&
                                   dflash_sel_succ_cb_ != nullptr);
        const int tree_mode = optc_nemo_dflash_tree_mode();
        const bool tree_geom_ok = has_selector && use_fp8_dsa_ &&
                                  (dflash_tree_verify_size_ >= 2) &&
                                  (dflash_tree_verify_size_ <= kernels::nemochonk::kTreeDFlashMaxNodes);
        if (tree_mode == 1) {
            use_tree_dflash_ = tree_geom_ok;
        } else if (tree_mode < 0) {
            use_tree_dflash_ = tree_geom_ok && (dflash_tree_verify_size_ >= 8);
        } else {
            use_tree_dflash_ = false;
        }
        if (use_tree_dflash_) {
            dflash_tree_max_depth_ = optc_nemo_dflash_tree_max_depth();
            dflash_tree_max_width_ = optc_nemo_dflash_tree_max_width();
            dflash_tree_tau_       = optc_nemo_dflash_tree_tau();
            const int S_draft = dflash_cfg_.block_size - 1;
            int D_eff = (dflash_tree_max_depth_ > 0 && dflash_tree_max_depth_ < S_draft)
                ? dflash_tree_max_depth_ : S_draft;
            D_eff = std::min(D_eff, dflash_tree_verify_size_ - 1);
            dflash_tree_ingest_cap_ = std::max(1, D_eff + 1);
        } else {
            dflash_tree_verify_size_ = dflash_cfg_.block_size;
            dflash_tree_ingest_cap_  = dflash_cfg_.block_size;
        }
    }

    void allocate_runtime_arena() {
        const int B_verify_cfg = drafter_enabled_
            ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size)
            : 16;
        const int B_spec = drafter_enabled_
            ? std::max(dflash_cfg_.block_size, B_verify_cfg)
            : 16;
        const int sam_cap = sam_enabled_ ? (sam_max_k_ + 1) : 0;
        const bool need_tree_gdp_commit = (n_gdp_layers_ > 0) && drafter_enabled_ && use_tree_dflash_;
        const bool need_sam_gdp_commit  = (n_gdp_layers_ > 0) && sam_enabled_;
        const size_t kv_slots = static_cast<size_t>(num_kv_pages_) * kernels::nemochonk::kKvPageSize;

        // Compute exact runtime VRAM budget for a given `pf_chunk`, auto-shrinking `prefill_chunk_`
        // (`2048 -> 1024 -> 512 -> 256`) at high context (`256K-1M`) to keep peak VRAM <= 30.8 GiB!
        auto compute_arena_need = [&](int pf_chunk, int& out_T_max, int& out_dsa_batch,
                                      size_t& out_dsa_floats, size_t& out_gdp_ws,
                                      size_t& out_qsa_dec, size_t& out_rtr_ws,
                                      int& out_w2_xhad_slots, size_t& out_exl3_ws,
                                      size_t& out_exl3_ws_moe, int& out_logits_rows) -> size_t {
            const int T_max = std::max(pf_chunk, std::max(B_spec, sam_cap));
            out_T_max = T_max;
            size_t need = 0;
            auto add_sz = [&](size_t b) { need += align256(b); };

            const size_t s_layer_bytes    = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
            const size_t conv_layer_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
            for (int g = 0; g < n_gdp_layers_; ++g) {
                add_sz(s_layer_bytes);
                add_sz(conv_layer_bytes);
                if (drafter_enabled_ && !use_tree_dflash_) {
                    add_sz(static_cast<size_t>(B_spec) * s_layer_bytes);
                    add_sz(static_cast<size_t>(B_spec) * conv_layer_bytes);
                }
            }
            if ((drafter_enabled_ || sam_enabled_) && n_gdp_layers_ > 0) {
                add_sz(static_cast<size_t>(n_gdp_layers_) * sizeof(float*));
                add_sz(static_cast<size_t>(n_gdp_layers_) * sizeof(__nv_bfloat16*));
                if (drafter_enabled_ && use_tree_dflash_) {
                    add_sz(kernels::nemochonk::gdp_tree_fork_stack_bytes(B_verify_cfg, gdp_h_, gdp_dv_, gdp_dk_));
                }
                if (need_tree_gdp_commit) {
                    add_sz(kernels::nemochonk::gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(
                        n_gdp_layers_, B_verify_cfg, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_));
                }
                if (need_sam_gdp_commit) {
                    add_sz(kernels::nemochonk::gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(
                        n_gdp_layers_, sam_cap, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_));
                }
                if (drafter_enabled_ && !use_tree_dflash_) {
                    add_sz(static_cast<size_t>(n_gdp_layers_) * sizeof(float*));
                    add_sz(static_cast<size_t>(n_gdp_layers_) * sizeof(__nv_bfloat16*));
                }
            }

            // 2) Sparse MQA Paged KV + DSA K_idx_pages
            for (int q = 0; q < n_qsa_layers_; ++q) {
                if (kv_mode_ == KvMode::FP16) {
                    add_sz(kv_slots * qsa_d_ * sizeof(__half));
                    add_sz(kv_slots * qsa_d_ * sizeof(__half));
                } else if (kv_mode_ == KvMode::K8V8) {
                    add_sz(kv_slots * qsa_d_ * sizeof(int8_t));
                    add_sz(kv_slots * qsa_d_ * sizeof(int8_t));
                    add_sz(kv_slots * sizeof(float));
                    add_sz(kv_slots * sizeof(float));
                } else {
                    add_sz(kv_slots * (qsa_d_ / 2) * sizeof(uint8_t));
                    add_sz(kv_slots * (qsa_d_ / 2) * sizeof(uint8_t));
                    add_sz(kv_slots * sizeof(float));
                    add_sz(kv_slots * sizeof(float));
                }
                if (use_fp8_dsa_) {
                    add_sz(kv_slots * idx_d_ * sizeof(uint8_t));
                    add_sz(kv_slots * sizeof(uint8_t));
                } else {
                    add_sz(kv_slots * idx_d_ * sizeof(__half));
                }
            }
            add_sz(static_cast<size_t>(num_kv_pages_) * sizeof(int32_t));
            if (drafter_enabled_ && use_tree_dflash_ && n_qsa_layers_ > 0) {
                add_sz(static_cast<size_t>(n_qsa_layers_) * sizeof(void*) * 8);
            }

            // 3) Target activation & kernel workspaces
            add_sz(static_cast<size_t>(T_max) * sizeof(int32_t));
            add_sz(static_cast<size_t>(T_max) * sizeof(int32_t));
            add_sz(static_cast<size_t>(T_max) * 3 * H_ * sizeof(float));
            add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));

            // GDP scratch
            add_sz(static_cast<size_t>(T_max) * gdp_dq_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * gdp_dk_tot_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * gdp_dv_tot_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * gdp_dq_ * sizeof(float));
            add_sz(static_cast<size_t>(T_max) * gdp_dk_tot_ * sizeof(float));
            add_sz(static_cast<size_t>(T_max) * gdp_dv_tot_ * sizeof(float));
            add_sz(static_cast<size_t>(T_max) * gdp_h_ * gdp_dv_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * gdp_h_ * gdp_p_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * gdp_h_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * gdp_h_ * gdp_dv_ * sizeof(__half));
            out_gdp_ws = kernels::nemochonk::gdp_prefill_workspace_bytes(T_max, gdp_h_, gdp_dk_, gdp_dv_, gdp_p_);
            add_sz(out_gdp_ws);

            // Sparse MQA & DSA scratch
            add_sz(static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * qsa_d_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * qsa_d_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_ * sizeof(__half));
            if (qsa_hq_ != 16) {
                add_sz(static_cast<size_t>(T_max) * 16 * qsa_d_ * sizeof(__half));
                add_sz(static_cast<size_t>(T_max) * 16 * qsa_d_ * sizeof(__half));
            }
            {
                const int eff_splits_hi = std::min(64, kernels::nemochonk::kNopeMqaDecodeSplits);
                out_qsa_dec = std::max(
                    kernels::nemochonk::nope_mqa_decode_scratch_bytes(
                        4, 16, qsa_d_, kernels::nemochonk::kNopeMqaDecodeSplits),
                    kernels::nemochonk::nope_mqa_decode_scratch_bytes(
                        std::max(16, B_spec), 16, qsa_d_, eff_splits_hi));
            }
            add_sz(out_qsa_dec);
            add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * idx_h_ * idx_d_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * idx_d_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * idx_h_ * sizeof(__half));
            {
                const size_t max_score_bytes = (max_ctx_ > 131072) ? (32ULL << 20) : (64ULL << 20);
                const size_t row_bytes = static_cast<size_t>(max_ctx_) * sizeof(float);
                int batch_fit = (row_bytes > 0) ? static_cast<int>(max_score_bytes / row_bytes) : T_max;
                if (batch_fit >= 32) batch_fit &= ~31;
                const int min_batch = (drafter_enabled_ && use_tree_dflash_) ? B_verify_cfg : 1;
                out_dsa_batch = std::max(min_batch, std::min(T_max, std::max(1, batch_fit)));
                out_dsa_floats = static_cast<size_t>(out_dsa_batch) * static_cast<size_t>(max_ctx_);
            }
            add_sz(out_dsa_floats * sizeof(float));
            add_sz(static_cast<size_t>(T_max) * idx_budget_ * sizeof(int32_t));

            // Dense / MoE scratch
            const int max_slots = T_max * top_k_;
            add_sz(static_cast<size_t>(T_max) * std::max(dense_inter_, shared_inter_) * sizeof(__half));
            out_rtr_ws = kernels::nemochonk::nemochonk_router_workspace_bytes(T_max, E_);
            add_sz(out_rtr_ws);
            add_sz(static_cast<size_t>(max_slots) * sizeof(int32_t));
            add_sz(static_cast<size_t>(max_slots) * sizeof(float));
            add_sz(sizeof(int32_t));
            add_sz(static_cast<size_t>(E_) * sizeof(int32_t));
            add_sz(static_cast<size_t>(E_ + 1) * sizeof(int32_t));
            add_sz(static_cast<size_t>(max_slots) * sizeof(int32_t));
            add_sz(static_cast<size_t>(max_slots) * sizeof(float));
            add_sz(static_cast<size_t>(max_slots) * sizeof(int32_t));
            add_sz(static_cast<size_t>(max_slots) * sizeof(int32_t));
            add_sz(static_cast<size_t>(T_max) * latent_dim_ * sizeof(__half));
            add_sz(static_cast<size_t>(T_max) * latent_dim_ * sizeof(__half));
            out_w2_xhad_slots = (optc_nemo_moe_fused_w2_had_t_min() <= optc_nemo_moe_prerot_w2_t_min())
                ? 0
                : std::min(max_slots, 256);
            if (out_w2_xhad_slots > 0) {
                add_sz(static_cast<size_t>(out_w2_xhad_slots) * moe_inter_ * sizeof(__half));
            }
            add_sz(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half));
            add_sz(static_cast<size_t>(max_slots) * latent_dim_ * sizeof(__half));
            add_sz(static_cast<size_t>(max_slots) * sizeof(float));

            out_exl3_ws     = (H_ >= 2048) ? (64ULL << 20) : (16ULL << 20);
            out_exl3_ws_moe = optc_nemo_moe_ws_bytes(H_);
            if (optc_nemo_moe_fused_w2_had_t_min() > T_max) {
                const size_t min_moe_w2_ws =
                    align256(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half)) + (16ULL << 20);
                out_exl3_ws_moe = std::max(out_exl3_ws_moe, min_moe_w2_ws);
            }
            add_sz(out_exl3_ws);
            add_sz(out_exl3_ws_moe);

            // Logits & sampler scratch (covers SAM K=63 -> 64 rows!)
            out_logits_rows = std::max(std::max(16, B_spec), sam_cap);
            add_sz(static_cast<size_t>(out_logits_rows) * V_ * sizeof(float));
            add_sz(static_cast<size_t>(out_logits_rows) * nemo_sampler::kStage1Blocks * nemo_sampler::kMaxTopK * sizeof(float));
            add_sz(static_cast<size_t>(out_logits_rows) * nemo_sampler::kStage1Blocks * nemo_sampler::kMaxTopK * sizeof(int32_t));
            add_sz(static_cast<size_t>(out_logits_rows) * sizeof(int32_t));
            add_sz(static_cast<size_t>(V_) * sizeof(int32_t));
            add_sz(sizeof(nemo_sampler::SampleParamsDevice));
            add_sz(sizeof(nemo_sampler::WhileControlDevice));
            add_sz(sizeof(nemo_sampler::SpecWhileControlDevice));
            add_sz(sizeof(int32_t) * 4);
            add_sz(sizeof(float));
            add_sz(sizeof(uint64_t));
            add_sz(sizeof(float));

            if (drafter_enabled_) {
                const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
                const int B = dflash_cfg_.block_size;
                const int c_qkv = (dflash_cfg_.Hq + 2 * dflash_cfg_.Hkv) * dflash_cfg_.D;
                const int c_q   = dflash_cfg_.Hq * dflash_cfg_.D;
                const int c_kv  = 2 * dflash_cfg_.Hkv * dflash_cfg_.D;
                const int G_d   = dflash_cfg_.H / dflash_cfg_.conv_group_size;
                const int K_conv = dflash_cfg_.conv_kernel_size;

                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const size_t ring_elems = static_cast<size_t>(dflash_cfg_.Hkv) *
                                              dflash_layers_[static_cast<size_t>(l)].ring_cap * dflash_cfg_.D;
                    add_sz(ring_elems * sizeof(__nv_bfloat16));
                    add_sz(ring_elems * sizeof(__nv_bfloat16));
                }
                add_sz(static_cast<size_t>(T_max) * n_taps * H_ * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__nv_bfloat16));
                const size_t ctx_kv_rows = std::max(
                    static_cast<size_t>(T_max),
                    static_cast<size_t>(dflash_cfg_.n_layers) * static_cast<size_t>(B_spec));
                add_sz(ctx_kv_rows * c_kv * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * sizeof(int32_t));
                add_sz(static_cast<size_t>(B) * sizeof(int32_t));
                add_sz(static_cast<size_t>(B_spec) * sizeof(int32_t));
                add_sz(static_cast<size_t>(B) * H_ * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * H_ * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * H_ * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * 2 * K_conv * G_d * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * c_qkv * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * c_q * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * dflash_cfg_.Hkv * dflash_cfg_.D * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * dflash_cfg_.Hkv * dflash_cfg_.D * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * c_q * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * 2 * dflash_cfg_.I * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * dflash_cfg_.I * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * H_ * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * dflash_cfg_.selector_rank * sizeof(__nv_bfloat16));
                add_sz(static_cast<size_t>(B) * kernels::kDFlash2TopKBlocks * kernels::kDFlash2MaxTopK32 * sizeof(float));
                add_sz(static_cast<size_t>(B) * kernels::kDFlash2TopKBlocks * kernels::kDFlash2MaxTopK32 * sizeof(int32_t));
                add_sz(static_cast<size_t>(B) * kernels::kDFlash2MaxTopK32 * sizeof(float));
                add_sz(static_cast<size_t>(B) * kernels::kDFlash2MaxTopK32 * sizeof(int32_t));
                if (use_tree_dflash_) {
                    add_sz(sizeof(kernels::DFlash2TreePlanDevice));
                    add_sz(static_cast<size_t>(kernels::nemochonk::kTreeDFlashMaxNodes) * sizeof(int32_t));
                    add_sz(static_cast<size_t>(kernels::nemochonk::kTreeDFlashMaxNodes) * sizeof(int32_t));
                    add_sz(sizeof(int32_t) * 2);
                    add_sz(static_cast<size_t>(dflash_tree_ingest_cap_) * n_taps * H_ * sizeof(__nv_bfloat16));
                }
            }
            need += (8ULL << 20);
            return need;
        };

        int T_max = 0;
        int logits_rows = 16;
        size_t need = compute_arena_need(
            prefill_chunk_, T_max, dsa_score_batch_, dsa_score_buf_floats_,
            gdp_ws_bytes_, qsa_dec_scratch_bytes_, router_ws_bytes_,
            moe_w2_xhad_slots_, exl3_ws_bytes_, exl3_ws_moe_bytes_, logits_rows);

        if (!prefill_chunk_explicit_ && prefill_chunk_ > 256) {
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                // Keep >= 1.15 GiB reserve on >=24 GiB GPUs (for CUDA graphs + WDDM headroom, target <= 30.8 GiB!)
                const size_t vram_reserve = (tot_b >= (20ULL << 30)) ? (1180ULL << 20) : (256ULL << 20);
                while (prefill_chunk_ > 256 && (need + vram_reserve > free_b)) {
                    prefill_chunk_ /= 2;
                    need = compute_arena_need(
                        prefill_chunk_, T_max, dsa_score_batch_, dsa_score_buf_floats_,
                        gdp_ws_bytes_, qsa_dec_scratch_bytes_, router_ws_bytes_,
                        moe_w2_xhad_slots_, exl3_ws_bytes_, exl3_ws_moe_bytes_, logits_rows);
                }
            }
        }
        const int max_slots = T_max * top_k_;
        runtime_arena_ = std::make_unique<StaticVramArena>(need);

        // Bind pointers
        gdp_state_.resize(static_cast<size_t>(n_gdp_layers_));
        for (int g = 0; g < n_gdp_layers_; ++g) {
            gdp_state_[static_cast<size_t>(g)].S_live =
                runtime_arena_->alloc_typed<float>(static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_);
            gdp_state_[static_cast<size_t>(g)].conv_live =
                runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(3) * gdp_d_tot_);
            if (drafter_enabled_ && !use_tree_dflash_) {
                gdp_state_[static_cast<size_t>(g)].S_snap =
                    runtime_arena_->alloc_typed<float>(static_cast<size_t>(B_spec) * gdp_h_ * gdp_dv_ * gdp_dk_);
                gdp_state_[static_cast<size_t>(g)].conv_snap =
                    runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_spec) * 3 * gdp_d_tot_);
            }
        }
        if ((drafter_enabled_ || sam_enabled_) && n_gdp_layers_ > 0) {
            d_gdp_S_live_ptrs_    = runtime_arena_->alloc_typed<float*>(static_cast<size_t>(n_gdp_layers_));
            d_gdp_conv_live_ptrs_ = runtime_arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_gdp_layers_));
            std::vector<float*> hs_live(n_gdp_layers_);
            std::vector<__nv_bfloat16*> hc_live(n_gdp_layers_);
            for (int g = 0; g < n_gdp_layers_; ++g) {
                hs_live[g] = gdp_state_[g].S_live;
                hc_live[g] = gdp_state_[g].conv_live;
            }
            OPTC_CK(cudaMemcpyAsync(d_gdp_S_live_ptrs_, hs_live.data(), hs_live.size() * sizeof(float*), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_gdp_conv_live_ptrs_, hc_live.data(), hc_live.size() * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
            if (drafter_enabled_ && use_tree_dflash_) {
                const size_t fork_bytes = kernels::nemochonk::gdp_tree_fork_stack_bytes(B_verify_cfg, gdp_h_, gdp_dv_, gdp_dk_);
                d_gdp_fork_stack_ = reinterpret_cast<float*>(runtime_arena_->alloc(fork_bytes));
            }
            if (need_tree_gdp_commit) {
                const size_t cc_bytes = kernels::nemochonk::gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(
                    n_gdp_layers_, B_verify_cfg, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
                d_gdp_commit_cache_raw_ = runtime_arena_->alloc(cc_bytes);
                gdp_commit_cache_ = kernels::nemochonk::gdp_tree_bind_commit_cache<float, __nv_bfloat16>(
                    d_gdp_commit_cache_raw_, n_gdp_layers_, B_verify_cfg, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
            }
            if (drafter_enabled_ && !use_tree_dflash_) {
                d_gdp_S_snap_ptrs_    = runtime_arena_->alloc_typed<float*>(static_cast<size_t>(n_gdp_layers_));
                d_gdp_conv_snap_ptrs_ = runtime_arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_gdp_layers_));
                std::vector<float*> hs_snap(n_gdp_layers_);
                std::vector<__nv_bfloat16*> hc_snap(n_gdp_layers_);
                for (int g = 0; g < n_gdp_layers_; ++g) {
                    hs_snap[g] = gdp_state_[g].S_snap;
                    hc_snap[g] = gdp_state_[g].conv_snap;
                }
                OPTC_CK(cudaMemcpyAsync(d_gdp_S_snap_ptrs_, hs_snap.data(), hs_snap.size() * sizeof(float*), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_gdp_conv_snap_ptrs_, hc_snap.data(), hc_snap.size() * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
            }
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        qsa_kv_.resize(static_cast<size_t>(n_qsa_layers_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(q)];
            if (kv_mode_ == KvMode::FP16) {
                kv.K_pages_f16 = runtime_arena_->alloc_typed<__half>(kv_slots * qsa_d_);
                kv.V_pages_f16 = runtime_arena_->alloc_typed<__half>(kv_slots * qsa_d_);
            } else if (kv_mode_ == KvMode::K8V8) {
                kv.K_pages_i8 = runtime_arena_->alloc_typed<int8_t>(kv_slots * qsa_d_);
                kv.V_pages_i8 = runtime_arena_->alloc_typed<int8_t>(kv_slots * qsa_d_);
                kv.K_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
                kv.V_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
            } else {
                kv.K_pages_u4 = runtime_arena_->alloc_typed<uint8_t>(kv_slots * (qsa_d_ / 2));
                kv.V_pages_u4 = runtime_arena_->alloc_typed<uint8_t>(kv_slots * (qsa_d_ / 2));
                kv.K_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
                kv.V_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
            }
            if (use_fp8_dsa_) {
                kv.K_idx_pages_fp8    = runtime_arena_->alloc_typed<uint8_t>(kv_slots * idx_d_);
                kv.K_idx_scales_ue8m0 = runtime_arena_->alloc_typed<uint8_t>(kv_slots);
                kv.K_idx_pages        = nullptr;
            } else {
                kv.K_idx_pages        = runtime_arena_->alloc_typed<__half>(kv_slots * idx_d_);
                kv.K_idx_pages_fp8    = nullptr;
                kv.K_idx_scales_ue8m0 = nullptr;
            }
        }

        d_page_table_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(num_kv_pages_));
        {
            std::vector<int32_t> pt(static_cast<size_t>(num_kv_pages_));
            for (int i = 0; i < num_kv_pages_; ++i) pt[static_cast<size_t>(i)] = i;
            OPTC_CK(cudaMemcpyAsync(d_page_table_, pt.data(), pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        if (drafter_enabled_ && use_tree_dflash_ && n_qsa_layers_ > 0) {
            auto upload_ptrs = [&]<typename T>(T**& d_dst, const std::vector<T*>& h_src) {
                d_dst = runtime_arena_->alloc_typed<T*>(h_src.size());
                OPTC_CK(cudaMemcpyAsync(d_dst, h_src.data(), h_src.size() * sizeof(T*), cudaMemcpyHostToDevice, st_main_));
            };
            if (kv_mode_ == KvMode::FP16) {
                std::vector<__half*> hk(n_qsa_layers_), hv(n_qsa_layers_);
                for (int q = 0; q < n_qsa_layers_; ++q) { hk[q] = qsa_kv_[q].K_pages_f16; hv[q] = qsa_kv_[q].V_pages_f16; }
                upload_ptrs(d_qsa_K_f16_ptrs_, hk);
                upload_ptrs(d_qsa_V_f16_ptrs_, hv);
            } else if (kv_mode_ == KvMode::K8V8) {
                std::vector<int8_t*> hk(n_qsa_layers_), hv(n_qsa_layers_);
                std::vector<float*>  hks(n_qsa_layers_), hvs(n_qsa_layers_);
                for (int q = 0; q < n_qsa_layers_; ++q) {
                    hk[q] = qsa_kv_[q].K_pages_i8; hv[q] = qsa_kv_[q].V_pages_i8;
                    hks[q] = qsa_kv_[q].K_scales;  hvs[q] = qsa_kv_[q].V_scales;
                }
                upload_ptrs(d_qsa_K_i8_ptrs_, hk);
                upload_ptrs(d_qsa_V_i8_ptrs_, hv);
                upload_ptrs(d_qsa_K_sc_ptrs_, hks);
                upload_ptrs(d_qsa_V_sc_ptrs_, hvs);
            } else {
                std::vector<uint8_t*> hk(n_qsa_layers_), hv(n_qsa_layers_);
                std::vector<float*>   hks(n_qsa_layers_), hvs(n_qsa_layers_);
                for (int q = 0; q < n_qsa_layers_; ++q) {
                    hk[q] = qsa_kv_[q].K_pages_u4; hv[q] = qsa_kv_[q].V_pages_u4;
                    hks[q] = qsa_kv_[q].K_scales;  hvs[q] = qsa_kv_[q].V_scales;
                }
                upload_ptrs(d_qsa_K_u4_ptrs_, hk);
                upload_ptrs(d_qsa_V_u4_ptrs_, hv);
                upload_ptrs(d_qsa_K_sc_ptrs_, hks);
                upload_ptrs(d_qsa_V_sc_ptrs_, hvs);
            }
            if (use_fp8_dsa_) {
                std::vector<uint8_t*> hi(n_qsa_layers_), hs(n_qsa_layers_);
                for (int q = 0; q < n_qsa_layers_; ++q) {
                    hi[q] = qsa_kv_[q].K_idx_pages_fp8;
                    hs[q] = qsa_kv_[q].K_idx_scales_ue8m0;
                }
                upload_ptrs(d_qsa_K_idx_fp8_ptrs_, hi);
                upload_ptrs(d_qsa_K_idx_ue8_ptrs_, hs);
            } else {
                std::vector<__half*> hi(n_qsa_layers_);
                for (int q = 0; q < n_qsa_layers_; ++q) hi[q] = qsa_kv_[q].K_idx_pages;
                upload_ptrs(d_qsa_K_idx_f16_ptrs_, hi);
            }
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        d_tok_in_     = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(T_max));
        d_pos_ids_    = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(T_max));
        d_streams_    = runtime_arena_->alloc_typed<float>(static_cast<size_t>(T_max) * 3 * H_);
        d_x_norm_     = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);
        d_alt_resid_  = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);
        d_attn_out_   = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);
        d_ffn_out_    = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);
        d_shared_out_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);

        d_gdp_q_raw_  = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_dq_);
        d_gdp_k_raw_  = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_dk_tot_);
        d_gdp_v_raw_  = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_dv_tot_);
        d_gdp_q_conv_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(T_max) * gdp_dq_);
        d_gdp_k_conv_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(T_max) * gdp_dk_tot_);
        d_gdp_v_conv_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(T_max) * gdp_dv_tot_);
        d_gdp_z_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_h_ * gdp_dv_);
        d_gdp_b_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_h_ * gdp_p_);
        d_gdp_a_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_h_);
        d_gdp_o_in_   = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * gdp_h_ * gdp_dv_);
        d_gdp_ws_     = runtime_arena_->alloc(gdp_ws_bytes_);

        d_qsa_q_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_);
        d_qsa_k_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * qsa_d_);
        d_qsa_v_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * qsa_d_);
        d_qsa_o_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_);
        if (qsa_hq_ != 16) {
            d_qsa_q_pad_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * 16 * qsa_d_);
            d_qsa_o_pad_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * 16 * qsa_d_);
        }
        d_qsa_dec_scratch_ = runtime_arena_->alloc(qsa_dec_scratch_bytes_);
        d_idx_x_           = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);
        d_idx_q_           = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * idx_h_ * idx_d_);
        d_idx_k_raw_       = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * idx_d_);
        d_idx_w_           = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * idx_h_);
        d_dsa_scores_      = runtime_arena_->alloc_typed<float>(static_cast<size_t>(dsa_score_batch_) * max_ctx_);
        d_dsa_topk_        = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(T_max) * idx_budget_);

        d_dense_inter_     = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * std::max(dense_inter_, shared_inter_));
        d_router_ws_       = runtime_arena_->alloc(router_ws_bytes_);
        d_moe_raw_exp_     = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(max_slots));
        d_moe_raw_w_       = runtime_arena_->alloc_typed<float>(static_cast<size_t>(max_slots));
        d_moe_U_active_    = runtime_arena_->alloc_typed<int32_t>(1);
        d_moe_active_exp_  = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(E_));
        d_moe_tok_offsets_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(E_ + 1));
        d_moe_tok_ids_     = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(max_slots));
        d_moe_tok_w_       = runtime_arena_->alloc_typed<float>(static_cast<size_t>(max_slots));
        d_moe_tok_slot_map_= runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(max_slots));
        d_iota_slots_      = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(max_slots));
        nemo_local::nemo_fill_iota_kernel<<<(max_slots + 255) / 256, 256, 0, st_main_>>>(d_iota_slots_, max_slots);

        d_moe_lat_in_  = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * latent_dim_);
        d_moe_lat_out_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * latent_dim_);
        d_moe_w2_xhad_ = (moe_w2_xhad_slots_ > 0)
            ? runtime_arena_->alloc_typed<__half>(static_cast<size_t>(moe_w2_xhad_slots_) * moe_inter_)
            : nullptr;
        d_moe_w1_out_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(max_slots) * moe_inter_);
        d_moe_w2_out_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(max_slots) * latent_dim_);
        d_moe_w1_row_amax_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(max_slots));

        d_exl3_ws_     = runtime_arena_->alloc(exl3_ws_bytes_);
        d_exl3_ws_moe_ = runtime_arena_->alloc(exl3_ws_moe_bytes_);

        d_logits_       = runtime_arena_->alloc_typed<float>(static_cast<size_t>(logits_rows) * V_);
        d_samp_blk_val_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(logits_rows) * nemo_sampler::kStage1Blocks * nemo_sampler::kMaxTopK);
        d_samp_blk_idx_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(logits_rows) * nemo_sampler::kStage1Blocks * nemo_sampler::kMaxTopK);
        d_out_tok_      = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(logits_rows));
        d_token_counts_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(V_));
        d_sp_           = runtime_arena_->alloc_typed<nemo_sampler::SampleParamsDevice>(1);
        d_while_ctrl_   = runtime_arena_->alloc_typed<nemo_sampler::WhileControlDevice>(1);
        d_spec_ctrl_    = runtime_arena_->alloc_typed<nemo_sampler::SpecWhileControlDevice>(1);
        d_use_pen_      = runtime_arena_->alloc_typed<int32_t>(1);
        d_anchor_tok_   = runtime_arena_->alloc_typed<int32_t>(1);
        d_anchor_pos_   = runtime_arena_->alloc_typed<int32_t>(1);
        d_acc_idx_      = runtime_arena_->alloc_typed<int32_t>(1);
        d_draft_temp_   = runtime_arena_->alloc_typed<float>(1);
        d_draft_seed_   = runtime_arena_->alloc_typed<uint64_t>(1);
        d_tree_tau_     = runtime_arena_->alloc_typed<float>(1);

        if (drafter_enabled_) {
            const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
            const int B = dflash_cfg_.block_size;
            const int c_qkv = (dflash_cfg_.Hq + 2 * dflash_cfg_.Hkv) * dflash_cfg_.D;
            const int c_q   = dflash_cfg_.Hq * dflash_cfg_.D;
            const int c_kv  = 2 * dflash_cfg_.Hkv * dflash_cfg_.D;
            const int G_d   = dflash_cfg_.H / dflash_cfg_.conv_group_size;
            const int K_conv = dflash_cfg_.conv_kernel_size;

            dflash_k_rings_.resize(static_cast<size_t>(dflash_cfg_.n_layers), nullptr);
            dflash_v_rings_.resize(static_cast<size_t>(dflash_cfg_.n_layers), nullptr);
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const size_t ring_elems = static_cast<size_t>(dflash_cfg_.Hkv) *
                                          dflash_layers_[static_cast<size_t>(l)].ring_cap * dflash_cfg_.D;
                dflash_k_rings_[static_cast<size_t>(l)] = runtime_arena_->alloc_typed<__nv_bfloat16>(ring_elems);
                dflash_v_rings_[static_cast<size_t>(l)] = runtime_arena_->alloc_typed<__nv_bfloat16>(ring_elems);
            }
            d_tap_buf_       = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(T_max) * n_taps * H_);
            d_ctx_proj_      = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(T_max) * H_);
            const size_t ctx_kv_rows = std::max(
                static_cast<size_t>(T_max),
                static_cast<size_t>(dflash_cfg_.n_layers) * static_cast<size_t>(B_spec));
            d_ctx_kv_        = runtime_arena_->alloc_typed<__nv_bfloat16>(ctx_kv_rows * c_kv);
            d_draft_in_tok_  = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B));
            d_draft_pos_ids_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B));
            d_draft_out_tok_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B_spec));
            d_draft_h_       = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * H_);
            d_draft_norm_    = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * H_);
            d_draft_conv_out_= runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * H_);
            d_draft_delta_   = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * 2 * K_conv * G_d);
            d_draft_qkv_     = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * c_qkv);
            d_draft_q_       = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * c_q);
            d_draft_k_       = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * dflash_cfg_.Hkv * dflash_cfg_.D);
            d_draft_v_       = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * dflash_cfg_.Hkv * dflash_cfg_.D);
            d_draft_attn_out_= runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * c_q);
            d_draft_gu_      = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * 2 * dflash_cfg_.I);
            d_draft_act_     = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * dflash_cfg_.I);
            d_draft_sub_out_ = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * H_);
            d_sel_z_         = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * dflash_cfg_.selector_rank);
            d_sel_blk_val_   = runtime_arena_->alloc_typed<float>(static_cast<size_t>(B) * kernels::kDFlash2TopKBlocks * kernels::kDFlash2MaxTopK32);
            d_sel_blk_idx_   = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B) * kernels::kDFlash2TopKBlocks * kernels::kDFlash2MaxTopK32);
            d_sel_cand_unary_= runtime_arena_->alloc_typed<float>(static_cast<size_t>(B) * kernels::kDFlash2MaxTopK32);
            d_sel_cand_ids_  = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B) * kernels::kDFlash2MaxTopK32);
            if (use_tree_dflash_) {
                d_tree_plan_           = runtime_arena_->alloc_typed<kernels::DFlash2TreePlanDevice>(1);
                d_tree_win_path_       = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(kernels::nemochonk::kTreeDFlashMaxNodes));
                d_tree_emit_tokens_    = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(kernels::nemochonk::kTreeDFlashMaxNodes));
                d_tree_n_commit_       = runtime_arena_->alloc_typed<int32_t>(1);
                d_tree_pre_anchor_pos_ = runtime_arena_->alloc_typed<int32_t>(1);
                d_tap_compact_         = runtime_arena_->alloc_typed<__nv_bfloat16>(
                    static_cast<size_t>(dflash_tree_ingest_cap_) * n_taps * H_);

                // Pre-bind descriptor for one-call post-epilogue `launch_dflash2_ingest_ctx_kv_tree`
                dflash_ingest_tree_desc_ = kernels::DFlash2IngestTreeDesc{};
                dflash_ingest_tree_desc_.n_layers      = dflash_cfg_.n_layers;
                dflash_ingest_tree_desc_.H             = dflash_cfg_.H;
                dflash_ingest_tree_desc_.Hkv           = dflash_cfg_.Hkv;
                dflash_ingest_tree_desc_.n_taps        = n_taps;
                dflash_ingest_tree_desc_.rope_theta    = dflash_cfg_.rope_theta;
                dflash_ingest_tree_desc_.rms_norm_eps  = dflash_cfg_.rms_norm_eps;
                dflash_ingest_tree_desc_.fc_is_nvfp4   = dflash_fc_.is_nvfp4;
                dflash_ingest_tree_desc_.fc_q4         = reinterpret_cast<const uint64_t*>(dflash_fc_.q4);
                dflash_ingest_tree_desc_.fc_s1         = dflash_fc_.s1;
                dflash_ingest_tree_desc_.fc_s2         = dflash_fc_.s2;
                dflash_ingest_tree_desc_.fc_bf16       = dflash_fc_.bf16_w;
                dflash_ingest_tree_desc_.hidden_norm_w = dflash_hidden_norm_;

                bool all_nvfp4 = true;
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    if (!dflash_layers_[static_cast<size_t>(l)].qkv.is_nvfp4) { all_nvfp4 = false; break; }
                }
                dflash_ingest_tree_desc_.kv_is_nvfp4       = all_nvfp4;
                dflash_ingest_tree_desc_.kv_nvfp4.n_layers = dflash_cfg_.n_layers;
                dflash_ingest_tree_desc_.rings.n_layers    = dflash_cfg_.n_layers;
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                    if (all_nvfp4) {
                        dflash_ingest_tree_desc_.kv_nvfp4.W_q4[l] = reinterpret_cast<const uint64_t*>(
                            DL.qkv.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(DL.qkv.K >> 1));
                        dflash_ingest_tree_desc_.kv_nvfp4.W_s1[l] =
                            DL.qkv.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(DL.qkv.K >> 4);
                        dflash_ingest_tree_desc_.kv_nvfp4.W_s2[l] = DL.qkv.s2;
                    } else {
                        dflash_ingest_tree_desc_.kv_bf16[l] =
                            DL.qkv.bf16_w + static_cast<size_t>(c_q) * static_cast<size_t>(DL.qkv.K);
                    }
                    dflash_ingest_tree_desc_.rings.k_norm_w[l]   = DL.k_norm_w;
                    dflash_ingest_tree_desc_.rings.K_ring[l]     = dflash_k_rings_[static_cast<size_t>(l)];
                    dflash_ingest_tree_desc_.rings.V_ring[l]     = dflash_v_rings_[static_cast<size_t>(l)];
                    dflash_ingest_tree_desc_.rings.rcap[l]       = DL.ring_cap;
                    dflash_ingest_tree_desc_.rings.apply_rope[l] = DL.apply_rope ? 1u : 0u;
                }
            }
        }

        // Place SAM 64-slot GDP commit cache at the VERY END of runtime_arena_ so Tree-DFlash2 B=8's
        // 9.6 MiB `gdp_commit_cache_` stays 100% L2-hot and bit-identical to `--no-sam`!
        if (need_sam_gdp_commit) {
            const size_t sam_cc_bytes = kernels::nemochonk::gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(
                n_gdp_layers_, sam_cap, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
            d_gdp_sam_commit_cache_raw_ = runtime_arena_->alloc(sam_cc_bytes);
            gdp_sam_commit_cache_ = kernels::nemochonk::gdp_tree_bind_commit_cache<float, __nv_bfloat16>(
                d_gdp_sam_commit_cache_raw_, n_gdp_layers_, sam_cap, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
        }

        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
    }

    void allocate_mapped_io() {
        OPTC_CK(cudaHostAlloc(&h_mapped_io_, sizeof(nemo_sampler::MappedIoBlock), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_mapped_io_, h_mapped_io_, 0));
        std::memset(h_mapped_io_, 0, sizeof(nemo_sampler::MappedIoBlock));

        OPTC_CK(cudaHostAlloc(&h_while_io_, sizeof(nemo_sampler::WhileIoMapped), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_while_io_, h_while_io_, 0));
        std::memset(h_while_io_, 0, sizeof(nemo_sampler::WhileIoMapped));

        OPTC_CK(cudaHostAlloc(&h_spec_while_io_, sizeof(nemo_sampler::SpecWhileIoMapped), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_spec_while_io_, h_spec_while_io_, 0));
        std::memset(h_spec_while_io_, 0, sizeof(nemo_sampler::SpecWhileIoMapped));
    }

    void reset_live_state_locked() {
        const size_t s_layer_bytes    = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t conv_layer_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
        for (int g = 0; g < n_gdp_layers_; ++g) {
            OPTC_CK(cudaMemsetAsync(gdp_state_[g].S_live, 0, s_layer_bytes, st_main_));
            OPTC_CK(cudaMemsetAsync(gdp_state_[g].conv_live, 0, conv_layer_bytes, st_main_));
        }
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        if (d_tap_compact_ != nullptr) {
            const size_t n_taps = dflash_cfg_.target_layer_ids.size();
            OPTC_CK(cudaMemsetAsync(
                d_tap_compact_, 0,
                static_cast<size_t>(dflash_tree_ingest_cap_) * n_taps * H_ * sizeof(__nv_bfloat16), st_main_));
        }
        cur_pos_ = 0;
    }

    void destroy_graphs() {
        auto free_g = [](cudaGraphExec_t& ge, cudaGraph_t& g) {
            if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
            if (g)  { cudaGraphDestroy(g); g = nullptr; }
        };
        free_g(g_dec_greedy_exec_, g_dec_greedy_);
        free_g(g_dec_sample_exec_, g_dec_sample_);
        free_g(g_while_greedy_exec_, g_while_greedy_);
        free_g(g_while_sample_exec_, g_while_sample_);
        free_g(g_spec_greedy_exec_, g_spec_greedy_);
        free_g(g_spec_sample_exec_, g_spec_sample_);
        free_g(g_spec_while_greedy_exec_, g_spec_while_greedy_);
        free_g(g_spec_while_sample_exec_, g_spec_while_sample_);
        for (int b = 0; b < nemo_sampler::kSamBuckets; ++b) {
            free_g(g_sam_greedy_exec_[b], g_sam_greedy_[b]);
            free_g(g_sam_sample_exec_[b], g_sam_sample_[b]);
        }
    }

    // ========================================================================
    // Core Forward Pass Helpers (Target EXL3 + DFlash-2 Drafter)
    // ========================================================================
    void run_exl3_linear_ws(
        const __half* X, const Exl3LinearW& W, __half* Y, int T,
        void* ws, size_t ws_bytes, cudaStream_t stream,
        kernels::exl3::Exl3Epilogue epilogue = kernels::exl3::Exl3Epilogue::NONE,
        float epilogue_param = 16.0f,
        bool force_decode_t64 = false
    ) {
        cudaError_t err = (force_decode_t64 && T <= 64)
            ? kernels::exl3::exl3_mul1_gemm_decode<__half, __half>(
                X, W.trellis, W.suh, W.svh, Y, T, W.K, W.N, W.bits_x2,
                ws, ws_bytes, stream, nullptr, false, epilogue, epilogue_param)
            : kernels::exl3::exl3_mul1_gemm<__half, __half>(
                X, W.trellis, W.suh, W.svh, Y, T, W.K, W.N, W.bits_x2,
                ws, ws_bytes, stream,
                nullptr, kernels::exl3::PrefillMode::AUTO, epilogue, epilogue_param);
        OPTC_CK(err);
    }

    void run_exl3_linear(
        const __half* X, const Exl3LinearW& W, __half* Y, int T, cudaStream_t stream,
        kernels::exl3::Exl3Epilogue epilogue = kernels::exl3::Exl3Epilogue::NONE,
        float epilogue_param = 16.0f,
        bool force_decode_t64 = false
    ) {
        run_exl3_linear_ws(X, W, Y, T, d_exl3_ws_, exl3_ws_bytes_, stream, epilogue, epilogue_param, force_decode_t64);
    }

    struct PendingDsaIfCapture {
        cudaGraph_t body_graph = nullptr;
        int         layer_idx  = 0;
    };

    float effective_tree_tau(float req_temp) const noexcept {
        if (optc_nemo_dflash_tree_tau_is_set()) return dflash_tree_tau_;
        if (req_temp <= 0.0f) return dflash_tree_tau_;
        const float stoch_ovr = optc_nemo_dflash_tree_tau_stoch_override();
        if (stoch_ovr > 0.0f) return stoch_ovr;
        return std::max(0.25f, std::min(4.0f, req_temp));
    }

    // Disjoint Shortcut Routed-MoE Branch (reads ONLY `d_alt_resid_`, writes `d_ffn_out_`,
    // uses ONLY `d_exl3_ws_moe_` + MoE scratch -> 100% safe to overlap on `st_moe_` || Attention!)
    void run_routed_moe_branch(const NemoChonkLayerW& L, int T, cudaStream_t moe_stream) {
        using namespace kernels::nemochonk;
        using namespace kernels::exl3;

        const int  rtr_bit = (T == 1) ? 1 : (T <= 8 ? 2 : (T <= 16 ? 4 : 8));
        const bool use_async_router = ((optc_nemo_async_router_mask() & rtr_bit) != 0);

        if (use_async_router) {
            // Wave N5 Async #3: Overlap router_topk_csr (st_rtr_) || latent_down (moe_stream)
            // Both read ONLY d_alt_resid_ with completely disjoint scratch!
            OPTC_CK(cudaEventRecord(ev_rtr_fork_, moe_stream));
            OPTC_CK(cudaStreamWaitEvent(st_rtr_, ev_rtr_fork_, 0));
            nemochonk_router_topk_csr<__half, __half>(
                d_alt_resid_, L.router_gate, L.router_biases, d_router_ws_,
                d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_,
                d_moe_active_exp_, d_moe_tok_offsets_, d_moe_tok_ids_,
                d_moe_tok_w_, d_moe_tok_slot_map_,
                T, H_, E_, top_k_, RouterMode::DS3_SIGMOID_SCORE_BIAS, moe_routed_scale_, st_rtr_);
            OPTC_CK(cudaEventRecord(ev_rtr_join_, st_rtr_));

            run_exl3_linear_ws(d_alt_resid_, L.latent_down, d_moe_lat_in_, T,
                               d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream);
            OPTC_CK(cudaStreamWaitEvent(moe_stream, ev_rtr_join_, 0));
        } else {
            nemochonk_router_topk_csr<__half, __half>(
                d_alt_resid_, L.router_gate, L.router_biases, d_router_ws_,
                d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_,
                d_moe_active_exp_, d_moe_tok_offsets_, d_moe_tok_ids_,
                d_moe_tok_w_, d_moe_tok_slot_map_,
                T, H_, E_, top_k_, RouterMode::DS3_SIGMOID_SCORE_BIAS, moe_routed_scale_, moe_stream);

            run_exl3_linear_ws(d_alt_resid_, L.latent_down, d_moe_lat_in_, T,
                               d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream);
        }

        const int max_slots_cur  = T * top_k_;
        const int max_active_cur = std::min(E_, max_slots_cur);

        Exl3ExpertWeights w1_desc{};
        w1_desc.trellis_base              = L.experts_w1.trellis;
        w1_desc.suh_base                  = L.experts_w1.suh;
        w1_desc.svh_base                  = L.experts_w1.svh;
        w1_desc.trellis_expert_stride_u16 = L.experts_w1.trellis_expert_stride_u16;

        Exl3ExpertWeights w2_desc{};
        w2_desc.trellis_base              = L.experts_w2.trellis;
        w2_desc.suh_base                  = L.experts_w2.suh;
        w2_desc.svh_base                  = L.experts_w2.svh;
        w2_desc.trellis_expert_stride_u16 = L.experts_w2.trellis_expert_stride_u16;

        Exl3MoeCsrDesc csr_w1{};
        csr_w1.d_u_active  = d_moe_U_active_;
        csr_w1.active_exp  = d_moe_active_exp_;
        csr_w1.tok_offsets = d_moe_tok_offsets_;
        csr_w1.tok_ids     = d_moe_tok_ids_;
        csr_w1.out_row_ids = nullptr;
        csr_w1.max_active  = max_active_cur;

        // Wave N5: Default OPTC_NANO_MOE_FUSED_W2_HAD_T_MIN=8 fuses W2.suh into W1 across B=8, B=16, and Prefill!
        const bool use_fused_w1_w2_had = (T >= optc_nemo_moe_fused_w2_had_t_min());
        const Exl3ExpertWeights* w1_next_suh = use_fused_w1_w2_had ? &w2_desc : nullptr;

        // Wave N5 Zero-VRAM / 1-Pass MoE W2 row_amax handoff (prefill T > 16 when W1 fits i8tc_bm64 PREQUANT_A):
        const size_t w1_pq_need =
            align256(static_cast<size_t>(max_slots_cur) * static_cast<size_t>(latent_dim_)) +
            align256(static_cast<size_t>(max_slots_cur) * sizeof(float)) + (1ULL << 20);
        const bool w1_emits_row_amax =
            (T > 16) && use_fused_w1_w2_had && (d_moe_w1_row_amax_ != nullptr) && (exl3_ws_moe_bytes_ >= w1_pq_need);
        float* const w1_out_amax = w1_emits_row_amax ? d_moe_w1_row_amax_ : nullptr;
        const float* const w2_in_amax = w1_emits_row_amax ? d_moe_w1_row_amax_ : nullptr;

        {
            cudaError_t err = exl3_mul1_moe_csr_gemm<__half, __half>(
                d_moe_lat_in_, w1_desc, csr_w1, d_moe_w1_out_,
                max_slots_cur, latent_dim_, moe_inter_, L.experts_w1.bits_x2,
                d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_, /*x_is_pre_rotated=*/false,
                w1_next_suh, w1_out_amax, nullptr);
            OPTC_CK(err);
        }

        Exl3MoeCsrDesc csr_w2 = csr_w1;
        csr_w2.tok_ids = d_iota_slots_; // d_moe_w1_out_ is already in CSR slot order!

        {
            if (use_fused_w1_w2_had) {
                // d_moe_w1_out_ is already post-rotated by W1 with w2_desc.suh!
                cudaError_t err = exl3_mul1_moe_csr_gemm<__half, __half>(
                    d_moe_w1_out_, w2_desc, csr_w2, d_moe_w2_out_,
                    max_slots_cur, moe_inter_, latent_dim_, L.experts_w2.bits_x2,
                    d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                    Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true,
                    nullptr, nullptr, w2_in_amax);
                OPTC_CK(err);
            } else {
                const bool use_prerot_w2 =
                    (T >= optc_nemo_moe_prerot_w2_t_min()) && (max_slots_cur <= moe_w2_xhad_slots_);
                if (use_prerot_w2) {
                    cudaError_t e0 = exl3_moe_csr_input_had<__half>(
                        d_moe_w1_out_, w2_desc, csr_w2, d_moe_w2_xhad_, moe_inter_, moe_stream);
                    OPTC_CK(e0);
                    cudaError_t err = exl3_mul1_moe_csr_gemm<__half, __half>(
                        d_moe_w2_xhad_, w2_desc, csr_w2, d_moe_w2_out_,
                        max_slots_cur, moe_inter_, latent_dim_, L.experts_w2.bits_x2,
                        d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                        Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true);
                    OPTC_CK(err);
                } else {
                    cudaError_t err = exl3_mul1_moe_csr_gemm<__half, __half>(
                        d_moe_w1_out_, w2_desc, csr_w2, d_moe_w2_out_,
                        max_slots_cur, moe_inter_, latent_dim_, L.experts_w2.bits_x2,
                        d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream);
                    OPTC_CK(err);
                }
            }
        }

        latent_moe_reduce_rmsnorm<__half, __half>(
            d_moe_w2_out_, d_moe_raw_w_, d_moe_tok_slot_map_,
            L.routed_expert_norm_w, d_moe_lat_out_,
            T, top_k_, latent_dim_, rms_norm_eps_, moe_stream);

        run_exl3_linear_ws(d_moe_lat_out_, L.latent_up, d_ffn_out_, T,
                           d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream);
    }

    void run_dflash2_linear(const __nv_bfloat16* X, const DFlash2LinearW& W, __nv_bfloat16* Y, int T, cudaStream_t stream) {
        if (W.is_nvfp4) {
            if (T <= kernels::kDFlash2MaxBlockSize) {
                kernels::launch_dflash2_nvfp4_linear(
                    X, reinterpret_cast<const uint64_t*>(W.q4), W.s1, W.s2, Y, T, W.N, W.K, stream);
            } else {
                kernels::launch_nvfp4_dense_linear(
                    X, reinterpret_cast<const uint64_t*>(W.q4), W.s1, W.s2, Y, T, W.N, W.K, stream,
                    nullptr, nullptr, nullptr, nullptr, /*bf16_act_prefill=*/true);
            }
        } else if (T <= kernels::kDFlash2MaxBlockSize) {
            kernels::launch_dflash2_bf16_linear_b16(X, W.bf16_w, Y, T, W.N, W.K, stream);
        } else {
            kernels::launch_bf16_dense_linear(X, W.bf16_w, Y, T, W.N, W.K, stream);
        }
    }

    void run_dflash2_linear_kv_slice(const __nv_bfloat16* X, const DFlash2LinearW& qkv_W, __nv_bfloat16* Y, int T, cudaStream_t stream) {
        const int c_q  = dflash_cfg_.Hq * dflash_cfg_.D;
        const int c_kv = 2 * dflash_cfg_.Hkv * dflash_cfg_.D;
        if (qkv_W.is_nvfp4) {
            const uint8_t* q4_kv = qkv_W.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv_W.K >> 1);
            const uint8_t* s1_kv = qkv_W.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv_W.K >> 4);
            if (T <= kernels::kDFlash2MaxBlockSize) {
                kernels::launch_dflash2_nvfp4_linear(
                    X, reinterpret_cast<const uint64_t*>(q4_kv), s1_kv, qkv_W.s2, Y, T, c_kv, qkv_W.K, stream);
            } else {
                kernels::launch_nvfp4_dense_linear(
                    X, reinterpret_cast<const uint64_t*>(q4_kv), s1_kv, qkv_W.s2, Y, T, c_kv, qkv_W.K, stream,
                    nullptr, nullptr, nullptr, nullptr, /*bf16_act_prefill=*/true);
            }
        } else {
            const __nv_bfloat16* w_kv = qkv_W.bf16_w + static_cast<size_t>(c_q) * static_cast<size_t>(qkv_W.K);
            if (T <= kernels::kDFlash2MaxBlockSize) {
                kernels::launch_dflash2_bf16_linear_b16(X, w_kv, Y, T, c_kv, qkv_W.K, stream);
            } else {
                kernels::launch_bf16_dense_linear(X, w_kv, Y, T, c_kv, qkv_W.K, stream);
            }
        }
    }

    void launch_gdp_rollback(const int32_t* d_acc_idx, cudaStream_t stream) {
        if (n_gdp_layers_ <= 0) return;
        const size_t s_elems = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_;
        const size_t c_elems = static_cast<size_t>(3) * gdp_d_tot_;
        const int blocks_x = 16; // 16 * 32 = 512 CTAs across 170 SMs on RTX 5090
        nemo_sampler::nemo_gdp_rollback_all_layers_kernel<<<dim3(blocks_x, n_gdp_layers_), 256, 0, stream>>>(
            d_gdp_S_live_ptrs_, d_gdp_S_snap_ptrs_,
            d_gdp_conv_live_ptrs_, d_gdp_conv_snap_ptrs_,
            d_acc_idx, s_elems, c_elems, n_gdp_layers_);
    }

    // Unified Target Forward Pass (`T=1` decode, `T=B` spec verify, OR `T <= prefill_chunk_` prefill!)
    // Reads tokens from `d_tok_in_[0..T-1]` and absolute positions from `d_pos_ids_[0..T-1]`.
    // Writes logits to `d_logits_[0..T_lm-1, V]` when `compute_logits=true`, where `T_lm = compute_all_logits ? T : 1`.
    void forward_target(
        int T,
        bool is_spec_verify,
        bool compute_all_logits,
        bool capture_taps,
        cudaStream_t stream,
        int prefill_kv_len = 0,
        bool compute_logits = true,
        bool is_tree_verify = false,
        const nemo_sampler::DsaCondHandleArray* dsa_cond_handles = nullptr,
        std::vector<PendingDsaIfCapture>* pending_dsa_ifs = nullptr,
        bool is_sam_verify = false
    ) {
        using namespace kernels::nemochonk;
        using namespace kernels::exl3;

        const bool sam_exact_fp16 = is_sam_verify && (T <= 64);
        const PrefillMode proj_pf_mode = (sam_exact_fp16 && T > 32) ? PrefillMode::FP16_TC : PrefillMode::AUTO;

        const bool use_taps = capture_taps && drafter_enabled_;
        const int  n_taps   = use_taps ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        const NemoTapMode tap_mode = optc_nemo_tap_mode();
        const bool use_batched_proj = optc_nemo_batched_proj() && (T <= 16 || optc_nemo_batched_proj_prefill());
        const int  m2s_bit = (T == 1) ? 1 : (T <= 8 ? 2 : (T <= 16 ? 4 : 8));
        const bool use_moe_2stream = (n_moe_layers_ > 0) && ((optc_nemo_moe_2stream_mask() & m2s_bit) != 0);
        const bool use_async_dsa   = ((optc_nemo_async_dsa_mask() & m2s_bit) != 0);
        const int32_t* scatter_pos_ptr = is_tree_verify ? d_tree_plan_->kv_slot : d_pos_ids_;

        // 0) Wide Residual ExpandStreams: broadcast BF16 embed_tokens[tok] -> [T, 3, H] FP32
        const int32_t* tok_in_ptr = is_tree_verify ? d_tree_plan_->token_ids : d_tok_in_;
        nemo_local::nemo_embed_expand_3stream_kernel<<<dim3((H_ + 255) / 256, T), 256, 0, stream>>>(
            d_embed_w_, tok_in_ptr, d_streams_, T, H_, V_);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave N5 Async #2: Evaluate `pos + 1 > idx_budget_` ONCE per step to gate all 8 QSA DSA score+topk If-nodes!
        if (dsa_cond_handles != nullptr && dsa_cond_handles->count > 0 && use_fp8_dsa_ && prefill_kv_len == 0) {
            nemo_sampler::nemo_set_dsa_cond_handles_kernel<<<1, 32, 0, stream>>>(
                is_tree_verify ? d_tree_plan_->abs_pos : d_pos_ids_,
                is_tree_verify ? &d_tree_plan_->size : nullptr,
                T, idx_budget_, *dsa_cond_handles);
        }
#endif

        // 0b) Layer-0 Pre-Attention Read (+ Shortcut-MoE Dual Read if Layer 0 is MoE)
        if (n_layers_ > 0) {
            const NemoChonkLayerW& L0 = layers_[0];
            if (L0.ffn == FfnKind::MOE) {
                wide_residual_dual_read_rmsnorm<__half>(
                    d_streams_,
                    L0.attn_read_logit, L0.attn_norm_w, d_x_norm_,
                    L0.shortcut_moe_read_logit, L0.shortcut_moe_pre_norm_w, d_alt_resid_,
                    T, H_, rms_norm_eps_, stream);
            } else {
                wide_residual_read_rmsnorm<__half>(
                    d_streams_, L0.attn_read_logit, L0.attn_norm_w, d_x_norm_, T, H_, rms_norm_eps_, stream);
            }
        }

        bool final_norm_done = false;

        // 1) 40-Layer Hybrid Trunk (Fused WideResidual + Horizontal Batched EXL3 + 2-Stream MoE)
        for (int l = 0; l < n_layers_; ++l) {
            const NemoChonkLayerW& L = layers_[static_cast<size_t>(l)];

            // 1a) Lever #2: On Shortcut-MoE layers, fork `st_moe_` right after pre-layer dual read
            //     so Routed-MoE overlaps with Mixer + Shared FFN (100% CUDA-Graph capture safe!).
            if (L.ffn == FfnKind::MOE && use_moe_2stream) {
                OPTC_CK(cudaEventRecord(ev_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_moe_, ev_fork_, 0));
                run_routed_moe_branch(L, T, st_moe_);
                OPTC_CK(cudaEventRecord(ev_join_, st_moe_));
            }

            // 1b) Mixer (`GDP` or `SPARSE_MQA`) on `stream` (reads `d_x_norm_` -> writes `d_attn_out_`)
            if (L.mixer == MixerKind::GDP) {
                GdpLayerState& gs = gdp_state_[static_cast<size_t>(L.gdp_idx)];

                if (use_batched_proj) {
                    Exl3BatchedProjItem<__half> items[4] = {
                        {L.q_proj.trellis,      L.q_proj.suh,      L.q_proj.svh,      nullptr, d_gdp_q_raw_, L.q_proj.N,      L.q_proj.bits_x2},
                        {L.k_proj.trellis,      L.k_proj.suh,      L.k_proj.svh,      nullptr, d_gdp_k_raw_, L.k_proj.N,      L.k_proj.bits_x2},
                        {L.v_proj.trellis,      L.v_proj.suh,      L.v_proj.svh,      nullptr, d_gdp_v_raw_, L.v_proj.N,      L.v_proj.bits_x2},
                        {L.o_gate_proj.trellis, L.o_gate_proj.suh, L.o_gate_proj.svh, nullptr, d_gdp_z_,     L.o_gate_proj.N, L.o_gate_proj.bits_x2},
                    };
                    cudaError_t err = exl3_mul1_gemm_batched_proj<__half, __half>(
                        d_x_norm_, items, 4, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode);
                    OPTC_CK(err);
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj,      d_gdp_q_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.k_proj,      d_gdp_k_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.v_proj,      d_gdp_v_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.o_gate_proj, d_gdp_z_,     T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                }

                // Lever #5: Fused dual small_proj (`beta + decay` in 1 launch!)
                small_fp16_proj_dual<__half, __half, __half>(
                    d_x_norm_,
                    L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                    L.decay_proj, d_gdp_a_, gdp_h_,
                    T, H_, stream);

                if (is_tree_verify) {
                    gdp_causal_conv1d_silu_tree_plan<kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        gs.conv_live, gdp_commit_cache_.conv_layer(L.gdp_idx),
                        d_tree_plan_,
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        T, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    gdp_decode_fused_tree_plan<kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        d_gdp_z_, d_gdp_b_, d_gdp_a_,
                        L.A_log, L.dt_bias, L.o_norm_w,
                        gs.S_live, d_gdp_fork_stack_,
                        gdp_commit_cache_.k_layer(L.gdp_idx),
                        gdp_commit_cache_.v_layer(L.gdp_idx),
                        gdp_commit_cache_.bd_layer(L.gdp_idx),
                        d_tree_plan_,
                        d_gdp_o_in_, T, gdp_h_, rms_norm_eps_, false, 0.0f, stream, /*use_cluster=*/false);
                } else if (is_sam_verify) {
                    gdp_causal_conv1d_silu_sam_ro<__half, __nv_bfloat16, __nv_bfloat16, float>(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        gs.conv_live, gdp_sam_commit_cache_.conv_layer(L.gdp_idx),
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        T, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    gdp_decode_fused_sam_ro<float, __half, __half, float>(
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        d_gdp_z_, d_gdp_b_, d_gdp_a_,
                        L.A_log, L.dt_bias, L.o_norm_w,
                        gs.S_live,
                        gdp_sam_commit_cache_.k_layer(L.gdp_idx),
                        gdp_sam_commit_cache_.v_layer(L.gdp_idx),
                        gdp_sam_commit_cache_.bd_layer(L.gdp_idx),
                        d_gdp_o_in_, T, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                } else {
                    __nv_bfloat16* conv_snap = is_spec_verify ? gs.conv_snap : nullptr;
                    float*         S_snap    = is_spec_verify ? gs.S_snap    : nullptr;

                    gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        gs.conv_live, gs.conv_live, conv_snap,
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        T, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    if (T <= 16) {
                        gdp_decode_fused<float, __half, __half>(
                            d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                            d_gdp_z_, d_gdp_b_, d_gdp_a_,
                            L.A_log, L.dt_bias, L.o_norm_w,
                            gs.S_live, gs.S_live, S_snap,
                            d_gdp_o_in_, T, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                    } else {
                        gdp_prefill_chunked<float, __half, __half>(
                            d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                            d_gdp_z_, d_gdp_b_, d_gdp_a_,
                            L.A_log, L.dt_bias, L.o_norm_w,
                            gs.S_live, gs.S_live,
                            d_gdp_o_in_, d_gdp_ws_, T, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                    }
                }

                run_exl3_linear(d_gdp_o_in_, L.o_proj, d_attn_out_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
            } else {
                QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(L.qsa_idx)];
                cudaStream_t dsa_st = use_async_dsa ? st_dsa_ : stream;

                if (use_async_dsa) {
                    // Wave N5 Async #2: Fork 5-step DSA chain onto st_dsa_ || QSA QKV + kv_scatter on stream!
                    OPTC_CK(cudaEventRecord(ev_dsa_fork_, stream));
                    OPTC_CK(cudaStreamWaitEvent(st_dsa_, ev_dsa_fork_, 0));
                }

                // DSA Lightning Indexer: LayerNorm -> fused triple (`wq_b + wk + weights`) -> K_idx scatter (UNCONDITIONAL!)
                dsa_layernorm<__half, __half>(
                    d_x_norm_, L.idx_q_in_norm_w, L.idx_q_in_norm_b, d_idx_x_, T, H_, dsa_norm_eps_, dsa_st);
                small_fp16_proj_triple<__half, __half, __half>(
                    d_idx_x_,
                    L.idx_wq_b,      d_idx_q_,     idx_h_ * idx_d_,
                    L.idx_wk,        d_idx_k_raw_, idx_d_,
                    L.idx_weights_w, d_idx_w_,     idx_h_,
                    T, H_, dsa_st);
                if (use_fp8_dsa_) {
                    dsa_k_ln_quant_scatter_fp8<__half>(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                        d_page_table_, scatter_pos_ptr, T, dsa_norm_eps_, dsa_st);
                } else {
                    dsa_knorm_scatter<__half>(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv.K_idx_pages, d_page_table_, scatter_pos_ptr, T, dsa_norm_eps_, dsa_st);
                }

                // DSA scoring + Top-K (chunk-0 skip on prefill; cudaGraphCondTypeIf(pos+1>2048) on decode/tree graphs!)
                const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_h_ * idx_d_));
                if (use_fp8_dsa_) {
                    if (prefill_kv_len > 0) {
                        if (prefill_kv_len > idx_budget_) {
                            const int stride_even = (prefill_kv_len + 1) & ~1;
                            const int score_stride_pf =
                                (static_cast<size_t>(stride_even) <= dsa_score_buf_floats_) ? stride_even : prefill_kv_len;
                            int batch_pf = static_cast<int>(dsa_score_buf_floats_ / static_cast<size_t>(score_stride_pf));
                            if (batch_pf >= 32) batch_pf &= ~31;
                            batch_pf = std::max(1, std::min(T, batch_pf));
                            for (int t0 = 0; t0 < T; t0 += batch_pf) {
                                const int nt = std::min(batch_pf, T - t0);
                                dsa_indexer_score_and_topk_fp8<__half, __half>(
                                    d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                                    d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                                    kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                                    d_page_table_, d_pos_ids_ + t0,
                                    d_dsa_scores_, d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                                    nt, prefill_kv_len, score_stride_pf, idx_budget_, idx_scale, dsa_st);
                            }
                        }
                        // else prefill_kv_len <= idx_budget_: skip dead dsa_identity_topk (-128 MiB)!
                    } else if (
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        dsa_cond_handles != nullptr && L.qsa_idx < dsa_cond_handles->count && pending_dsa_ifs != nullptr
#else
                        false
#endif
                    ) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        cudaStreamCaptureStatus cap_st{};
                        cudaGraph_t cap_graph = nullptr;
                        const cudaGraphNode_t* deps = nullptr;
                        const cudaGraphEdgeData* edge_data = nullptr;
                        size_t num_deps = 0;
                        OPTC_CK(cudaStreamGetCaptureInfo(dsa_st, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                        cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                        OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                        cudaGraphNodeParams if_np{};
                        if_np.type               = cudaGraphNodeTypeConditional;
                        if_np.conditional.handle = dsa_cond_handles->h[L.qsa_idx];
                        if_np.conditional.type   = cudaGraphCondTypeIf;
                        if_np.conditional.size   = 1;
                        cudaGraphNode_t if_node = nullptr;
                        OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
                        OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                        OPTC_CK(cudaStreamUpdateCaptureDependencies(
                            dsa_st, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                        pending_dsa_ifs->push_back(PendingDsaIfCapture{if_np.conditional.phGraph_out[0], l});
#endif
                    } else if (is_tree_verify) {
                        dsa_indexer_score_fp8_tree_plan<kernels::DFlash2TreePlanDevice, __half, __half>(
                            d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                            d_page_table_, d_tree_plan_, d_dsa_scores_,
                            T, max_ctx_, max_ctx_, idx_budget_, idx_scale, dsa_st);
                        dsa_topk_select_tree_plan<kernels::DFlash2TreePlanDevice>(
                            d_dsa_scores_, d_tree_plan_, d_dsa_topk_,
                            T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, dsa_st);
                    } else {
                        for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                            const int nt = std::min(dsa_score_batch_, T - t0);
                            dsa_indexer_score_fp8_dev_pos<__half, __half>(
                                d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                                d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                                kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                                d_page_table_, d_pos_ids_ + t0, d_dsa_scores_,
                                nt, max_ctx_, max_ctx_, idx_budget_, idx_scale, dsa_st);
                            dsa_topk_select_dev_pos(
                                d_dsa_scores_, d_pos_ids_ + t0,
                                d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                                nt, max_ctx_, idx_budget_, dsa_st);
                        }
                    }
                } else {
                    const int score_ctas = std::min(170, std::max(1, (max_ctx_ + 63) / 64));
                    for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                        const int nt = std::min(dsa_score_batch_, T - t0);
                        nemo_local::nemo_dsa_score_dev_pos_kernel<<<dim3(score_ctas, nt), 256, 0, dsa_st>>>(
                            d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                            d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                            kv.K_idx_pages, d_page_table_, d_pos_ids_ + t0,
                            d_dsa_scores_, nt, max_ctx_, idx_budget_, idx_scale);
                        nemo_local::nemo_dsa_topk_dev_pos_kernel<<<nt, 256, 0, dsa_st>>>(
                            d_dsa_scores_, d_pos_ids_ + t0,
                            d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                            nt, max_ctx_, idx_budget_);
                    }
                }

                if (use_async_dsa) {
                    OPTC_CK(cudaEventRecord(ev_dsa_join_, st_dsa_));
                }

                // QSA QKV projection + Paged KV scatter on `stream` (100% overlapped with `st_dsa_`!)
                if (use_batched_proj) {
                    Exl3BatchedProjItem<__half> items[3] = {
                        {L.q_proj.trellis, L.q_proj.suh, L.q_proj.svh, nullptr, d_qsa_q_, L.q_proj.N, L.q_proj.bits_x2},
                        {L.k_proj.trellis, L.k_proj.suh, L.k_proj.svh, nullptr, d_qsa_k_, L.k_proj.N, L.k_proj.bits_x2},
                        {L.v_proj.trellis, L.v_proj.suh, L.v_proj.svh, nullptr, d_qsa_v_, L.v_proj.N, L.v_proj.bits_x2},
                    };
                    cudaError_t err = exl3_mul1_gemm_batched_proj<__half, __half>(
                        d_x_norm_, items, 3, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode);
                    OPTC_CK(err);
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj, d_qsa_q_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.k_proj, d_qsa_k_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.v_proj, d_qsa_v_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                }

                if (kv_mode_ == KvMode::FP16) {
                    nope_mqa_kv_scatter<__half>(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr, nullptr, nullptr,
                        d_page_table_, scatter_pos_ptr, T, stream);
                } else if (kv_mode_ == KvMode::K8V8) {
                    nope_mqa_kv_scatter<__half>(
                        d_qsa_k_, d_qsa_v_,
                        nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream);
                } else {
                    nope_mqa_kv_scatter_k4v4<__half>(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream);
                }

                if (use_async_dsa) {
                    OPTC_CK(cudaStreamWaitEvent(stream, ev_dsa_join_, 0));
                }

                // NoPE Sparse MQA Attention (scale = 256^-0.5 = 0.0625)
                const float attn_scale = 0.0625f;
                const bool use_mqa_decode_path = (T <= 16) || (is_sam_verify && T <= 64);
                const int  mqa_dec_splits = (T <= 16)
                    ? kNopeMqaDecodeSplits
                    : std::max(8, std::min(64, 1024 / T));
                if (kv_mode_ == KvMode::K4V4) {
                    if (is_tree_verify) {
                        nope_mqa_decode_k4v4_tree_plan<kernels::DFlash2TreePlanDevice, __half, __half>(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_tree_plan_, d_dsa_topk_, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream);
                    } else if (use_mqa_decode_path) {
                        // Wave N3 Lever N3-G: 128-split BK=16 K4V4 decode + SMEM combine + PDL (exact FP32 for SAM <=64!)
                        nope_mqa_decode_k4v4<__half, __half>(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_dsa_topk_, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, mqa_dec_splits, attn_scale, stream);
                    } else {
                        // Lever #9: Tensor-Core K4V4 prefill (supports arbitrary 1 <= Hq <= 16, zero scratch!)
                        nope_mqa_prefill_k4v4<__half, __half>(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_dsa_topk_, idx_budget_,
                            d_qsa_o_, T, qsa_hq_, attn_scale, stream);
                    }
                } else {
                    const __half* q_use = d_qsa_q_;
                    __half*       o_use = d_qsa_o_;
                    if (qsa_hq_ != 16) {
                        nemo_local::nemo_pad_q_to16_kernel<<<dim3(16, T), 256, 0, stream>>>(
                            d_qsa_q_, d_qsa_q_pad_, T, qsa_hq_);
                        q_use = d_qsa_q_pad_;
                        o_use = d_qsa_o_pad_;
                    }
                    if (is_tree_verify) {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_decode_tree_plan<kernels::DFlash2TreePlanDevice, true, __half, __half>(
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_tree_plan_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, kNopeMqaDecodeSplits, attn_scale, stream);
                        } else {
                            nope_mqa_decode_tree_plan<kernels::DFlash2TreePlanDevice, false, __half, __half>(
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_tree_plan_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, kNopeMqaDecodeSplits, attn_scale, stream);
                        }
                    } else if (use_mqa_decode_path) {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_decode<true, __half, __half>(
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, mqa_dec_splits, attn_scale, stream);
                        } else {
                            nope_mqa_decode<false, __half, __half>(
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, mqa_dec_splits, attn_scale, stream);
                        }
                    } else {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_prefill<true, __half, __half>(
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, o_use, T, attn_scale, stream);
                        } else {
                            nope_mqa_prefill<false, __half, __half>(
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, o_use, T, attn_scale, stream);
                        }
                    }
                    if (qsa_hq_ != 16) {
                        nemo_local::nemo_unpad_o_from16_kernel<<<dim3(qsa_hq_, T), 256, 0, stream>>>(
                            d_qsa_o_pad_, d_qsa_o_, T, qsa_hq_);
                    }
                }

                run_exl3_linear(d_qsa_o_, L.o_proj, d_attn_out_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
            }

            // 1c) Post-Mixer WideResidual Write + FFN (`NONE`, `DENSE`, or `Shortcut Latent-MoE`)
            //     Lever #8a: Fuses Attn-Write -> FFN-Read, and Layer-End Write -> Next-Layer Read(s)!
            if (L.ffn != FfnKind::NONE) {
                wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                    d_streams_, d_streams_, d_attn_out_,
                    L.attn_write_logit, L.attn_retention_logit,
                    L.ffn_read_logit, L.ffn_norm_w, d_x_norm_,
                    T, H_, wide_max_forget_, rms_norm_eps_, nullptr, stream);

                if (L.ffn == FfnKind::DENSE) {
                    run_exl3_linear(d_x_norm_, L.ffn_w1, d_dense_inter_, T, stream,
                                    Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_, sam_exact_fp16);
                    run_exl3_linear(d_dense_inter_, L.ffn_w2, d_ffn_out_, T, stream,
                                    Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                } else {
                    // Shared expert reads POST-ATTENTION streams via `d_x_norm_`
                    run_exl3_linear(d_x_norm_, L.shared_w1, d_dense_inter_, T, stream,
                                    Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_, sam_exact_fp16);
                    run_exl3_linear(d_dense_inter_, L.shared_w2, d_shared_out_, T, stream,
                                    Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);

                    // Join Shortcut Routed-MoE branch (`d_ffn_out_`) before fused FFN write
                    if (use_moe_2stream) {
                        OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
                    } else {
                        run_routed_moe_branch(L, T, stream);
                    }
                }
            }

            // 1d) Layer-End WideResidual Write fused with Next-Layer Pre-Attn Read(s) + DFlash-2 FUSE_TAP!
            const __half* end_upd     = (L.ffn == FfnKind::NONE) ? d_attn_out_  : d_ffn_out_;
            const __half* end_upd_add = (L.ffn == FfnKind::MOE)  ? d_shared_out_: nullptr;
            const float*  end_w_logit = (L.ffn == FfnKind::NONE) ? L.attn_write_logit     : L.ffn_write_logit;
            const float*  end_r_logit = (L.ffn == FfnKind::NONE) ? L.attn_retention_logit : L.ffn_retention_logit;

            __nv_bfloat16* tap_out_ptr = nullptr;
            const float*   tap_logit   = nullptr;
            int            tap_slot_w  = 0;
            int            tap_nt_w    = 0;
            if (use_taps && L.tap_slot >= 0) {
                tap_out_ptr = d_tap_buf_;
                tap_slot_w  = L.tap_slot;
                tap_nt_w    = n_taps;
                if (tap_mode == NemoTapMode::READOUT) {
                    tap_logit = d_readout_logit_;
                } else if (tap_mode == NemoTapMode::NEXT_READER) {
                    tap_logit = (l + 1 < n_layers_)
                        ? layers_[static_cast<size_t>(l + 1)].attn_read_logit
                        : d_readout_logit_;
                }
            }

            if (l + 1 < n_layers_) {
                const NemoChonkLayerW& NL = layers_[static_cast<size_t>(l + 1)];
                if (NL.ffn == FfnKind::MOE) {
                    wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        NL.shortcut_moe_read_logit, NL.shortcut_moe_pre_norm_w, d_alt_resid_,
                        T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                } else {
                    wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                }
            } else if (compute_logits && compute_all_logits) {
                wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                    d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                    d_readout_logit_, d_final_norm_w_, d_x_norm_,
                    T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                    tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                final_norm_done = true;
            } else {
                wide_residual_write<__half, __half>(
                    d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                    T, H_, wide_max_forget_, end_upd_add, stream,
                    tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
            }
        }

        // 2) Lever #8c: Final Readout + Final RMSNorm + EXL3 lm_head (SKIPPED on non-final prefill chunks!)
        if (compute_logits) {
            const int T_lm    = compute_all_logits ? T : 1;
            const int row_off = compute_all_logits ? 0 : (T - 1);
            if (!final_norm_done) {
                const float* streams_lm = d_streams_ + static_cast<size_t>(row_off) * 3ULL * H_;
                wide_residual_read_rmsnorm<__half>(
                    streams_lm, d_readout_logit_, d_final_norm_w_, d_x_norm_, T_lm, H_, rms_norm_eps_, stream);
            }

            cudaError_t err = exl3_mul1_gemm_decode<__half, float>(
                d_x_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                T_lm, H_, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream);
            OPTC_CK(err);
        }
    }

    // Ingest `T` target tap rows (already in `d_tap_buf_[0..T-1]`) at positions `pos_ids_dev[0..T-1]`
    // into all DFlash-2 drafter KV rings (`4x SWA` + `1x FULL NoPE`)!
    void dflash2_ingest_ctx_kv(int T, const int32_t* pos_ids_dev, cudaStream_t stream) {
        if (!drafter_enabled_ || T <= 0) return;
        const int H_d   = dflash_cfg_.H;
        const int Hkv_d = dflash_cfg_.Hkv;
        const int c_q   = dflash_cfg_.Hq * dflash_cfg_.D;
        const int c_kv  = 2 * Hkv_d * dflash_cfg_.D;

        run_dflash2_linear(d_tap_buf_, dflash_fc_, d_ctx_proj_, T, stream);
        kernels::launch_dflash2_rmsnorm_bf16_f32w(
            d_ctx_proj_, dflash_hidden_norm_, d_ctx_proj_,
            T, H_d, dflash_cfg_.rms_norm_eps, stream);

        const bool can_batch = (T <= dflash_cfg_.block_size) &&
                               (dflash_cfg_.n_layers > 0) &&
                               (dflash_cfg_.n_layers <= kernels::kDFlash2MaxLayers);
        if (can_batch) {
            bool all_nvfp4 = true;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (!dflash_layers_[static_cast<size_t>(l)].qkv.is_nvfp4) {
                    all_nvfp4 = false;
                    break;
                }
            }
            if (all_nvfp4) {
                kernels::DFlash2Nvfp4KvSliceBatchDesc kv_desc{};
                kv_desc.n_layers = dflash_cfg_.n_layers;
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LinearW& qkv = dflash_layers_[static_cast<size_t>(l)].qkv;
                    kv_desc.W_q4[l] = reinterpret_cast<const uint64_t*>(
                        qkv.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 1));
                    kv_desc.W_s1[l] = qkv.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 4);
                    kv_desc.W_s2[l] = qkv.s2;
                }
                kernels::launch_dflash2_nvfp4_batched_kv_slice(
                    d_ctx_proj_, kv_desc, d_ctx_kv_, T, c_kv, H_d, stream);
            } else {
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                    __nv_bfloat16* y_l = d_ctx_kv_ + static_cast<size_t>(l) * static_cast<size_t>(T) * c_kv;
                    run_dflash2_linear_kv_slice(d_ctx_proj_, DL.qkv, y_l, T, stream);
                }
            }

            kernels::DFlash2CtxKvRingBatchDesc ring_desc{};
            ring_desc.n_layers = dflash_cfg_.n_layers;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                ring_desc.k_norm_w[l]   = DL.k_norm_w;
                ring_desc.K_ring[l]     = dflash_k_rings_[static_cast<size_t>(l)];
                ring_desc.V_ring[l]     = dflash_v_rings_[static_cast<size_t>(l)];
                ring_desc.rcap[l]       = DL.ring_cap;
                ring_desc.apply_rope[l] = DL.apply_rope ? 1u : 0u;
            }
            kernels::launch_dflash2_ctx_kv_prep_ring_batched(
                d_ctx_kv_, ring_desc, pos_ids_dev,
                T, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps, stream);
        } else {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                run_dflash2_linear_kv_slice(d_ctx_proj_, DL.qkv, d_ctx_kv_, T, stream);
                kernels::launch_dflash2_ctx_kv_prep_ring(
                    d_ctx_kv_, DL.k_norm_w, pos_ids_dev,
                    dflash_k_rings_[static_cast<size_t>(l)],
                    dflash_v_rings_[static_cast<size_t>(l)],
                    T, Hkv_d, DL.window, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                    stream, DL.ring_cap, DL.apply_rope);
            }
        }
    }

    // 100% CUDA-Graphable DFlash-2 Draft Block Forward (`[anchor, mask x (B-1)]` -> `d_draft_out_tok_[0..B-1]`)
    void dflash2_run_draft_block(
        int B, float temperature, uint64_t seed,
        const float* d_temp_override, const uint64_t* d_seed_override,
        cudaStream_t stream
    ) {
        const int H_d    = dflash_cfg_.H;
        const int I_d    = dflash_cfg_.I;
        const int Hq_d   = dflash_cfg_.Hq;
        const int Hkv_d  = dflash_cfg_.Hkv;
        const int G_d    = H_d / dflash_cfg_.conv_group_size;
        const int K_conv = dflash_cfg_.conv_kernel_size;
        const int S      = B - 1;

        // 1) Wave N5 1-Launch Fused Prepare [anchor_tok, mask x (B-1)] + Embed Lookup + Layer-0 RMSNorm!
        const float* norm0_w = (dflash_cfg_.n_layers > 0) ? dflash_layers_[0].input_norm_w : nullptr;
        __nv_bfloat16* x_norm0 = (dflash_cfg_.n_layers > 0) ? d_draft_norm_ : nullptr;
        kernels::launch_dflash2_prepare_embed_norm0(
            d_embed_w_, norm0_w, d_anchor_tok_, d_anchor_pos_,
            d_draft_h_, x_norm0, B, H_d, V_, dflash_cfg_.mask_token_id, dflash_cfg_.rms_norm_eps,
            stream, /*out_block_tok=*/nullptr, /*out_block_pos=*/nullptr);

        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];

            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, DL.attn_conv_proj, d_draft_delta_, B, 2 * K_conv * G_d, H_d, stream);
            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_norm_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/0, stream, K_conv);

            run_dflash2_linear(d_draft_conv_out_, DL.qkv, d_draft_qkv_, B, stream);
            kernels::launch_dflash2_qkv_prep_block(
                d_draft_qkv_, DL.q_norm_w, DL.k_norm_w, d_anchor_pos_,
                d_draft_q_, d_draft_k_, d_draft_v_,
                B, Hq_d, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                stream, DL.apply_rope);
            kernels::launch_dflash2_noncausal_swa_attn(
                d_draft_q_,
                dflash_k_rings_[static_cast<size_t>(l)],
                dflash_v_rings_[static_cast<size_t>(l)],
                d_draft_k_, d_draft_v_, d_draft_attn_out_,
                d_anchor_pos_, B, Hq_d, Hkv_d, DL.window, stream, DL.ring_cap);
            run_dflash2_linear(d_draft_attn_out_, DL.o_proj, d_draft_sub_out_, B, stream);

            kernels::launch_dflash2_conv_res_norm_bf16(
                d_draft_sub_out_, DL.attn_conv_base, d_draft_delta_, d_draft_h_,
                DL.post_attn_norm_w, d_draft_norm_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps,
                stream, /*norm_row_offset=*/0, K_conv);

            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, DL.mlp_conv_proj, d_draft_delta_, B, 2 * K_conv * G_d, H_d, stream);
            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_norm_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/0, stream, K_conv);

            if (DL.gate_up.is_nvfp4 && H_d >= 256 && ((H_d & 255) == 0)) {
                kernels::launch_dflash2_nvfp4_gate_up_swiglu(
                    d_draft_conv_out_,
                    reinterpret_cast<const uint64_t*>(DL.gate_up.q4), DL.gate_up.s1, DL.gate_up.s2,
                    d_draft_act_, B, I_d, H_d, stream);
            } else {
                run_dflash2_linear(d_draft_conv_out_, DL.gate_up, d_draft_gu_, B, stream);
                kernels::launch_swiglu_packed_bf16(d_draft_gu_, d_draft_act_, B, I_d, stream);
            }
            run_dflash2_linear(d_draft_act_, DL.down_proj, d_draft_sub_out_, B, stream);

            const bool is_last = (l + 1 == dflash_cfg_.n_layers);
            const float* next_norm_w = is_last
                ? dflash_final_norm_
                : dflash_layers_[static_cast<size_t>(l + 1)].input_norm_w;
            kernels::launch_dflash2_conv_res_norm_bf16(
                d_draft_sub_out_, DL.mlp_conv_base, d_draft_delta_, d_draft_h_,
                next_norm_w, d_draft_norm_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps,
                stream, /*norm_row_offset=*/is_last ? 1 : 0, K_conv);
        }

        if (dflash_cfg_.n_layers == 0) {
            kernels::launch_dflash2_rmsnorm_bf16_f32w(
                d_draft_h_ + H_d, dflash_final_norm_, d_draft_norm_,
                S, H_d, dflash_cfg_.rms_norm_eps, stream);
        }

        // 3) Draft Head + Bilinear CandidateSelector (Wave N5: S_head dead-row fix + Fused NVFP4 Top-48K Selector!)
        const bool use_dh48k = dflash_cfg_.has_draft_head && (dflash_draft_head_q4_ != nullptr);
        const int  V_draft_eff = use_dh48k ? dflash_cfg_.draft_head_vocab_size : V_;
        const int32_t* draft_vocab_ids = use_dh48k ? dflash_draft_head_vocab_ids_ : nullptr;

        if (use_tree_dflash_) {
            const int S_head = kernels::dflash2_tree_effective_steps(
                S, dflash_tree_verify_size_, dflash_tree_max_depth_);
            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, dflash_sel_hidden_proj_, d_sel_z_, S_head, dflash_cfg_.selector_rank, H_d, stream);

            if (use_dh48k) {
                kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
                    d_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                    d_sel_blk_val_, d_sel_blk_idx_, d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_tree_plan_,
                    S_head, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_draft_eff, H_d, dflash_tree_verify_size_,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    /*output_multiplier=*/1.0f, stream, draft_vocab_ids, V_,
                    /*out_block_toks=*/d_draft_out_tok_,
                    /*d_tau_tree=*/d_tree_tau_,
                    /*logits_fallback=*/d_logits_);
            } else {
                cudaError_t err = kernels::exl3::exl3_mul1_gemm_decode<__nv_bfloat16, float>(
                    d_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                    S_head, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream);
                OPTC_CK(err);
                kernels::launch_dflash2_candidate_selector_tree(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_,
                    d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_,
                    d_tree_plan_,
                    S_head, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_draft_eff, dflash_tree_verify_size_,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    stream, draft_vocab_ids, V_,
                    /*out_block_toks=*/d_draft_out_tok_,
                    /*d_tau_tree=*/d_tree_tau_);
            }
        } else {
            if (use_dh48k) {
                kernels::launch_dflash2_nvfp4_draft_head_logits(
                    d_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                    d_logits_, S, V_draft_eff, H_d, /*output_multiplier=*/1.0f, stream);
            } else {
                cudaError_t err = kernels::exl3::exl3_mul1_gemm_decode<__nv_bfloat16, float>(
                    d_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                    S, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream);
                OPTC_CK(err);
            }

            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, dflash_sel_hidden_proj_, d_sel_z_, S, dflash_cfg_.selector_rank, H_d, stream);

            if (d_temp_override != nullptr && d_seed_override != nullptr) {
                kernels::launch_dflash2_candidate_selector_dev(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_,
                    d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_temp_override, d_seed_override,
                    d_draft_out_tok_, S, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_draft_eff, stream, draft_vocab_ids, V_);
            } else {
                kernels::launch_dflash2_candidate_selector(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_,
                    d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_draft_out_tok_,
                    S, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_draft_eff, temperature, seed, stream, draft_vocab_ids, V_);
            }
        }
    }

    // ========================================================================
    // CUDA Graph Capture (T=1 Plain, T=1 WHILE, T=B Spec, T=B SPEC_WHILE)
    // ========================================================================
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    nemo_sampler::DsaCondHandleArray create_dsa_cond_handles(cudaGraph_t root_gr) {
        nemo_sampler::DsaCondHandleArray arr{};
        if (optc_nemo_dsa_graph_if() && use_fp8_dsa_ &&
            n_qsa_layers_ > 0 && n_qsa_layers_ <= nemo_sampler::kMaxDsaCondHandles) {
            arr.count = n_qsa_layers_;
            for (int q = 0; q < arr.count; ++q) {
                OPTC_CK(cudaGraphConditionalHandleCreate(&arr.h[q], root_gr, 0u, cudaGraphCondAssignDefault));
            }
        }
        return arr;
    }

    void populate_pending_dsa_ifs(
        const std::vector<PendingDsaIfCapture>& pending,
        int T,
        bool is_tree_verify
    ) {
        using namespace kernels::nemochonk;
        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_h_ * idx_d_));
        for (const auto& item : pending) {
            const NemoChonkLayerW& L = layers_[static_cast<size_t>(item.layer_idx)];
            QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(L.qsa_idx)];
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, item.body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            if (is_tree_verify) {
                dsa_indexer_score_fp8_tree_plan<kernels::DFlash2TreePlanDevice, __half, __half>(
                    d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                    d_page_table_, d_tree_plan_, d_dsa_scores_,
                    T, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_if_cap_);
                dsa_topk_select_tree_plan<kernels::DFlash2TreePlanDevice>(
                    d_dsa_scores_, d_tree_plan_, d_dsa_topk_,
                    T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, st_if_cap_);
            } else {
                for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                    const int nt = std::min(dsa_score_batch_, T - t0);
                    dsa_indexer_score_fp8_dev_pos<__half, __half>(
                        d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                        d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                        d_page_table_, d_pos_ids_ + t0, d_dsa_scores_,
                        nt, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_if_cap_);
                    dsa_topk_select_dev_pos(
                        d_dsa_scores_, d_pos_ids_ + t0,
                        d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                        nt, max_ctx_, idx_budget_, st_if_cap_);
                }
            }
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_out));
        }
    }
#endif

    void ensure_decode_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_;
        cudaGraph_t&     gr   = greedy ? g_dec_greedy_      : g_dec_sample_;
        if (exec != nullptr) return;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto dsa_handles = create_dsa_cond_handles(gr);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false,
                       (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);
        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);
        }
        nemo_sampler::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            /*T=*/1, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_dsa_ifs(pending_dsa_ifs, /*T=*/1, /*is_tree_verify=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#else
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_);
        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);
        }
        nemo_sampler::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            /*T=*/1, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#endif
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    void ensure_while_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_while_greedy_exec_ : g_while_sample_exec_;
        cudaGraph_t&     gr   = greedy ? g_while_greedy_      : g_while_sample_;
        if (exec != nullptr) return;

        OPTC_CK(cudaGraphCreate(&gr, 0));
        cudaGraphConditionalHandle handle{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr, 1, cudaGraphCondAssignDefault));
        const auto dsa_handles = create_dsa_cond_handles(gr);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;

        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = handle;
        cond_params.conditional.type   = cudaGraphCondTypeWhile;
        cond_params.conditional.size   = 1;
        cudaGraphNode_t cond_node = nullptr;
        OPTC_CK(cudaGraphAddNode(&cond_node, gr, nullptr, nullptr, 0, &cond_params));

        cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        cudaGraph_t captured_body = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(cap_stream, body_graph, nullptr, nullptr, 0,
                                              cudaStreamCaptureModeThreadLocal));
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/false, cap_stream, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false,
                       (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);
        nemo_sampler::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
            /*T=*/1, V_, greedy, cap_stream);
        nemo_sampler::nemo_while_epilogue_kernel<<<1, 32, 0, cap_stream>>>(
            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_,
            d_while_ctrl_, &d_while_io_->out_ring[0], &d_while_io_->host_cancel, handle);
        OPTC_CK(cudaStreamEndCapture(cap_stream, &captured_body));
        OPTC_CK(cudaStreamDestroy(cap_stream));
        populate_pending_dsa_ifs(pending_dsa_ifs, /*T=*/1, /*is_tree_verify=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    }

    void launch_tree_target_commits_only(cudaStream_t stream) {
        if (n_gdp_layers_ > 0) {
            kernels::nemochonk::gdp_commit_tree_path_all_layers<float, __nv_bfloat16>(
                d_gdp_S_live_ptrs_, d_gdp_conv_live_ptrs_,
                gdp_commit_cache_,
                d_tree_win_path_, d_tree_n_commit_,
                /*host_n_commit=*/0, stream);
        }
        if (n_qsa_layers_ > 0) {
            kernels::nemochonk::nope_mqa_compact_tree_kv_all_layers(
                d_qsa_K_f16_ptrs_, d_qsa_V_f16_ptrs_,
                d_qsa_K_i8_ptrs_,  d_qsa_V_i8_ptrs_,
                d_qsa_K_u4_ptrs_,  d_qsa_V_u4_ptrs_,
                d_qsa_K_sc_ptrs_,  d_qsa_V_sc_ptrs_,
                d_qsa_K_idx_fp8_ptrs_, d_qsa_K_idx_ue8_ptrs_, d_qsa_K_idx_f16_ptrs_,
                d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                n_qsa_layers_, /*host_n_commit=*/0, /*host_anchor_pos=*/0, stream);
        }
    }

    void launch_tree_post_commit(cudaStream_t stream, bool async_overlap = true) {
        if (async_overlap && (n_gdp_layers_ > 0 || n_qsa_layers_ > 0)) {
            OPTC_CK(cudaEventRecord(ev_commit_fork_, stream));
            OPTC_CK(cudaStreamWaitEvent(st_moe_, ev_commit_fork_, 0));
            launch_tree_target_commits_only(st_moe_);
            OPTC_CK(cudaEventRecord(ev_commit_join_, st_moe_));

            kernels::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
                dflash_tree_ingest_cap_,
                /*pos_is_post_commit=*/false, stream);

            OPTC_CK(cudaStreamWaitEvent(stream, ev_commit_join_, 0));
        } else {
            launch_tree_target_commits_only(stream);
            kernels::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
                dflash_tree_ingest_cap_,
                /*pos_is_post_commit=*/false, stream);
        }
    }

    void ensure_spec_while_graph(bool greedy) {
        if (!drafter_enabled_) return;
        cudaGraphExec_t& exec = greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_;
        cudaGraph_t&     gr   = greedy ? g_spec_while_greedy_      : g_spec_while_sample_;
        if (exec != nullptr) return;

        const int B_draft  = dflash_cfg_.block_size;
        const int B_verify = use_tree_dflash_ ? dflash_tree_verify_size_ : B_draft;
        const bool use_async_commit = use_tree_dflash_ && optc_nemo_async_tree_commit();

        OPTC_CK(cudaGraphCreate(&gr, 0));
        cudaGraphConditionalHandle handle{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr, 1, cudaGraphCondAssignDefault));
        cudaGraphConditionalHandle if_draft_handle{};
        if (use_async_commit) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&if_draft_handle, gr, 0, cudaGraphCondAssignDefault));
        }
        const auto dsa_handles = create_dsa_cond_handles(gr);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        cudaGraphNode_t pre_draft_node = nullptr;
        if (use_async_commit) {
            // Wave N5 Async #1 Phase Rotation: Draft round-0 tree once BEFORE WHILE starts!
            cudaGraph_t pre_draft_g = nullptr;
            OPTC_CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream);
            OPTC_CK(cudaStreamEndCapture(cap_stream, &pre_draft_g));
            OPTC_CK(cudaGraphAddChildGraphNode(&pre_draft_node, gr, nullptr, 0, pre_draft_g));
            OPTC_CK(cudaGraphDestroy(pre_draft_g));
        }

        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = handle;
        cond_params.conditional.type   = cudaGraphCondTypeWhile;
        cond_params.conditional.size   = 1;
        cudaGraphNode_t cond_node = nullptr;
        OPTC_CK(cudaGraphAddNode(&cond_node, gr,
                                 (pre_draft_node != nullptr) ? &pre_draft_node : nullptr,
                                 nullptr,
                                 (pre_draft_node != nullptr) ? 1 : 0,
                                 &cond_params));

        cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
        cudaGraph_t if_draft_body = nullptr;
        cudaGraph_t captured_body = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(cap_stream, body_graph, nullptr, nullptr, 0,
                                              cudaStreamCaptureModeThreadLocal));

        if (!use_async_commit) {
            // 1) DFlash-2 Draft [anchor, mask x (B_draft-1)] -> d_tree_plan_ (tree) or d_draft_out_tok_ (linear)
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream);
        }

        if (use_tree_dflash_) {
            // 2) Target T=B_verify Tree Verify (uses d_tree_plan_->kv_slot directly — drops nemo_set_verify_pos!)
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);

            // 3) Lossless per-node target sampling keyed by exact `abs_pos[u] = anchor_pos + depth[u]`!
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_verify, V_, greedy, cap_stream);

            // 4) Wave N5 1-Launch Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish (PDL!)
            if (use_async_commit) {
                kernels::nemochonk::nemo_launch_pdl(
                    dim3(1), dim3(32), 0, cap_stream,
                    nemo_sampler::nemo_tree_spec_while_verify_clamp_publish_kernel<true, true>,
                    d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                    d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle, if_draft_handle);

                // 5) Wave N5 Async #1: Overlap {gdp_commit, nope_compact} on st_moe_ ||
                //    {ingest_ctx_kv_tree, If(keep): next_draft} on cap_stream, joining cleanly before next iter & exit!
                OPTC_CK(cudaEventRecord(ev_commit_fork_, cap_stream));
                OPTC_CK(cudaStreamWaitEvent(st_moe_, ev_commit_fork_, 0));
                launch_tree_target_commits_only(st_moe_);
                OPTC_CK(cudaEventRecord(ev_commit_join_, st_moe_));

                kernels::launch_dflash2_ingest_ctx_kv_tree(
                    dflash_ingest_tree_desc_,
                    d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                    d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
                    dflash_tree_ingest_cap_,
                    /*pos_is_post_commit=*/false, cap_stream);

                // Insert `If(if_draft_handle)` node on cap_stream (body populated right after EndCapture!)
                cudaStreamCaptureStatus cap_st{};
                cudaGraph_t cap_graph = nullptr;
                const cudaGraphNode_t* deps = nullptr;
                const cudaGraphEdgeData* edge_data = nullptr;
                size_t num_deps = 0;
                OPTC_CK(cudaStreamGetCaptureInfo(cap_stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                cudaGraphNodeParams if_np{};
                if_np.type               = cudaGraphNodeTypeConditional;
                if_np.conditional.handle = if_draft_handle;
                if_np.conditional.type   = cudaGraphCondTypeIf;
                if_np.conditional.size   = 1;
                cudaGraphNode_t if_node = nullptr;
                OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
                OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                OPTC_CK(cudaStreamUpdateCaptureDependencies(
                    cap_stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                if_draft_body = if_np.conditional.phGraph_out[0];

                OPTC_CK(cudaStreamWaitEvent(cap_stream, ev_commit_join_, 0));
            } else {
                kernels::nemochonk::nemo_launch_pdl(
                    dim3(1), dim3(32), 0, cap_stream,
                    nemo_sampler::nemo_tree_spec_while_verify_clamp_publish_kernel<true, false>,
                    d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                    d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle, cudaGraphConditionalHandle{});

                launch_tree_post_commit(cap_stream, /*async_overlap=*/false);
            }
        } else {
            // 2) Copy draft tokens into d_tok_in_[0..B-1] and set d_pos_ids_[0..B-1] = anchor_pos + i
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, cap_stream));
            nemo_sampler::nemo_set_verify_pos_kernel<<<1, 32, 0, cap_stream>>>(d_anchor_pos_, d_pos_ids_, B_draft);

            // 3) Target T=B Verify (records GDP S_snap/conv_snap[0..B-1] & captures DFlash-2 taps!)
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);

            // 4) Ingest all B tap rows into zero-rollback DFlash-2 rings (rcap = window + B!)
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, cap_stream);

            // 5) Sample target logits[0..B-1] -> d_out_tok_[0..B-1]
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_draft, V_, greedy, cap_stream);

            // 6) On-device verify epilogue: computes `last_accepted`, advances anchor_tok/pos, publishes round
            nemo_sampler::nemo_spec_while_epilogue_kernel<<<1, 32, 0, cap_stream>>>(
                d_draft_out_tok_, d_out_tok_, d_anchor_tok_, d_anchor_pos_,
                d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle);

            // 7) Single-launch O(1) GDP P=3 state + conv rollback from post-`last_accepted` snapshots!
            launch_gdp_rollback(&d_spec_ctrl_->last_accepted, cap_stream);
        }

        OPTC_CK(cudaStreamEndCapture(cap_stream, &captured_body));
        OPTC_CK(cudaStreamDestroy(cap_stream));

        populate_pending_dsa_ifs(pending_dsa_ifs, B_verify, use_tree_dflash_);
        if (if_draft_body != nullptr) {
            cudaGraph_t cap_if_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, if_draft_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_if_cap_);
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_if_out));
        }

        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    }
#endif

    // Single-round captured spec graph (used when SPEC_WHILE is disabled or for determinism check)
    void ensure_spec_graph(bool greedy) {
        if (!drafter_enabled_) return;
        cudaGraphExec_t& exec = greedy ? g_spec_greedy_exec_ : g_spec_sample_exec_;
        cudaGraph_t&     gr   = greedy ? g_spec_greedy_      : g_spec_sample_;
        if (exec != nullptr) return;

        const int B_draft  = dflash_cfg_.block_size;
        const int B_verify = use_tree_dflash_ ? dflash_tree_verify_size_ : B_draft;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto dsa_handles = create_dsa_cond_handles(gr);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_main_);
        if (use_tree_dflash_) {
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_tree_plan_->token_ids,
                                    static_cast<size_t>(B_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_verify, V_, greedy, st_main_);
            kernels::nemochonk::nemo_launch_pdl(
                dim3(1), dim3(32), 0, st_main_,
                nemo_sampler::nemo_tree_spec_while_verify_clamp_publish_kernel<false, false>,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                d_token_counts_, d_spec_ctrl_, d_spec_while_io_,
                cudaGraphConditionalHandle{}, cudaGraphConditionalHandle{});
            launch_tree_post_commit(st_main_, optc_nemo_async_tree_commit());
        } else {
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_draft_out_tok_,
                                    static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            nemo_sampler::nemo_set_verify_pos_kernel<<<1, 32, 0, st_main_>>>(d_anchor_pos_, d_pos_ids_, B_draft);
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, st_main_);
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_draft, V_, greedy, st_main_);
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_dsa_ifs(pending_dsa_ifs, B_verify, use_tree_dflash_);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#else
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_main_);
        if (use_tree_dflash_) {
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_tree_plan_->token_ids,
                                    static_cast<size_t>(B_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true);
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_verify, V_, greedy, st_main_);
            kernels::nemochonk::nemochonk_tree_verify_commit_and_clamp_plan<kernels::DFlash2TreePlanDevice>(
                d_out_tok_, d_tree_plan_,
                d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_anchor_tok_, d_anchor_pos_, d_tree_pre_anchor_pos_,
                nullptr, nullptr, nullptr, 0, B_verify, max_ctx_, V_, st_main_);
            launch_tree_post_commit(st_main_, optc_nemo_async_tree_commit());
        } else {
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_draft_out_tok_,
                                    static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            nemo_sampler::nemo_set_verify_pos_kernel<<<1, 32, 0, st_main_>>>(d_anchor_pos_, d_pos_ids_, B_draft);
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_);
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, st_main_);
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_draft, V_, greedy, st_main_);
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#endif
    }

    // ========================================================================
    // Phase D: Bucketed `SAM K=63` Code-Edit Speculation (`T_b in {8, 16, 32, 64}`)
    // ========================================================================
    static int sam_bucket_size(int b) noexcept {
        static constexpr int kSizes[nemo_sampler::kSamBuckets] = {8, 16, 32, 64};
        return kSizes[b];
    }

    static int choose_sam_bucket(int T) noexcept {
        if (T <= 8)  return 0;
        if (T <= 16) return 1;
        if (T <= 32) return 2;
        if (T <= 64) return 3;
        return -1;
    }

    // Context-aware WDDM TDR-safe round chunking (100% untouched at <= 64K; <= 200 ms/launch at 128K-1M!)
    int effective_spec_while_chunk_rounds(int pos) const noexcept {
        int cap = std::min(optc_nemo_spec_while_chunk_rounds(), nemo_sampler::kSpecWhileMaxRounds);
        if (optc_nemo_spec_while_chunk_rounds_explicit()) return std::max(1, cap);
        if      (pos >= 524288) cap = std::min(cap, 4);
        else if (pos >= 262144) cap = std::min(cap, 8);
        else if (pos >= 131072) cap = std::min(cap, 16);
        else if (pos >= 65536)  cap = std::min(cap, 32);
        return std::max(1, cap);
    }

    int effective_while_chunk_steps(int pos) const noexcept {
        int cap = std::min(optc_nemo_while_chunk_steps(), nemo_sampler::kWhileRingCap);
        if (optc_nemo_while_chunk_steps_explicit()) return std::max(1, cap);
        if      (pos >= 524288) cap = std::min(cap, 8);
        else if (pos >= 262144) cap = std::min(cap, 16);
        else if (pos >= 131072) cap = std::min(cap, 32);
        else if (pos >= 65536)  cap = std::min(cap, 64);
        return std::max(1, cap);
    }

    cudaGraphExec_t ensure_sam_graph(int bucket, bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_sam_greedy_exec_[bucket] : g_sam_sample_exec_[bucket];
        cudaGraph_t&     gr   = greedy ? g_sam_greedy_[bucket]      : g_sam_sample_[bucket];
        if (exec != nullptr) return exec;

        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (256ULL << 20)) {
            return nullptr; // VRAM tight (e.g. 512K-1M): cleanly fall back to eager SAM verify!
        }

        const int T = sam_bucket_size(bucket);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto dsa_handles = create_dsa_cond_handles(gr);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(T, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false,
                       (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs,
                       /*is_sam_verify=*/true);
        nemo_sampler::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            T, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_dsa_ifs(pending_dsa_ifs, T, /*is_tree_verify=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#else
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_target(T, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false,
                       nullptr, nullptr, /*is_sam_verify=*/true);
        nemo_sampler::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            T, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#endif
        return exec;
    }

    // Lossless `SAM K<=63` Burst Verification (`TVD = 0` exact for greedy & stochastic!)
    // Uses read-only GDP verify + 1-launch 32L `gdp_commit_linear_all_layers` + zero-rollback NoPE KV
    // + exact-`n_commit` DFlash-2 KV ring ingest so Tree-DFlash2 resumes seamlessly on prose!
    int sam_verify_burst_locked(
        int32_t anchor,
        const int32_t* draft_cands,
        int K,
        const nemo_sampler::SampleParamsDevice& sp,
        bool greedy,
        int32_t* out_emitted, // [K + 1]
        int& out_accepted
    ) {
        const int n_verify = K + 1;
        int32_t toks[nemo_sampler::kMaxSamTokens];
        int32_t poss[nemo_sampler::kMaxSamTokens];
        toks[0] = anchor;
        for (int i = 0; i < K; ++i) toks[1 + i] = draft_cands[i];
        for (int i = 0; i < n_verify; ++i) poss[i] = cur_pos_ + i;

        const int32_t zpen = 0;
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));

        bool ran_graphed = false;
        const int bucket = optc_nemo_sam_graphs_enabled() ? choose_sam_bucket(n_verify) : -1;
        if (bucket >= 0) {
            const int T_b = sam_bucket_size(bucket);
            if (cur_pos_ + T_b <= max_ctx_) {
                for (int i = n_verify; i < T_b; ++i) {
                    toks[i] = toks[n_verify - 1];
                    poss[i] = cur_pos_ + i;
                }
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T_b) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T_b) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
                cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
                if (exec != nullptr) {
                    OPTC_CK(cudaGraphLaunch(exec, st_main_));
                    ran_graphed = true;
                }
            }
        }
        if (!ran_graphed) {
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(n_verify) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(n_verify) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            forward_target(n_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           nullptr, nullptr, /*is_sam_verify=*/true);
            nemo_sampler::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                n_verify, V_, greedy, st_main_);
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);

        int accepted = 0;
        for (int i = 0; i < K; ++i) {
            const int32_t pt = h_mapped_io_->out_tok[i];
            out_emitted[i] = pt;
            if (is_eos_token(pt)) {
                break;
            }
            if (pt == draft_cands[i]) {
                accepted += 1;
            } else {
                break;
            }
        }
        const int n_commit = accepted + 1;
        out_emitted[accepted] = h_mapped_io_->out_tok[accepted];
        out_accepted = accepted;

        // Commit ONLY the `n_commit` accepted tokens to all 32 GDP layers in 1 PDL launch (0-ULP FP32!)
        if (n_gdp_layers_ > 0) {
            kernels::nemochonk::gdp_commit_linear_all_layers<float, __nv_bfloat16>(
                d_gdp_S_live_ptrs_, d_gdp_conv_live_ptrs_,
                gdp_sam_commit_cache_, nullptr, n_commit, st_main_);
        }
        // Sync DFlash-2 5L context KV rings with ONLY `n_commit` accepted taps (`d_pos_ids_[0..n_commit-1]` is intact!)
        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(n_commit, d_pos_ids_, st_main_);
        }
        cur_pos_ += n_commit;
        if (live_valid_) {
            live_tokens_.insert(live_tokens_.end(), toks, toks + n_commit);
            if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
        }
        return n_commit;
    }

    // ========================================================================
    // Prefix Snapshot & Live State Management
    // ========================================================================
    int compute_answer_room_reserve(int max_gen) const {
        if (answer_room_mode_ == "0" || answer_room_mode_ == "off" || max_gen < 32) return 0;
        if (answer_room_mode_ == "auto") {
            return std::min(std::max(512, max_gen / 4), max_gen / 2);
        }
        const int n = std::atoi(answer_room_mode_.c_str());
        if (n <= 0) return 0;
        return std::min(n, max_gen / 2);
    }

    bool is_eos_token(int32_t tid) const noexcept {
        if (tid < 0 || tid >= V_) return true;
        for (int32_t e : eos_ids_) {
            if (e == tid) return true;
        }
        return false;
    }

    int32_t normalize_tok_id(int32_t tid) const noexcept {
        return (tid >= 0 && tid < V_) ? tid : 0;
    }

    void preallocate_snapshot_pool() {
        const size_t max_snap_ram = optc_nemo_prefix_snap_max_bytes();
        if (max_snap_ram == 0) return;
        const size_t max_need = compute_snapshot_layout(max_ctx_, nullptr);
        const size_t pool_bytes = std::min(max_need, max_snap_ram);
        if (pool_bytes > 0 && snap_pool_buf_.alloc(pool_bytes)) {
            std::memset(snap_pool_buf_.raw(), 0, snap_pool_buf_.bytes);
        }
        const size_t small_bytes = std::min(pool_bytes, 64ULL << 20);
        if (small_bytes > 0 && small_bytes < pool_bytes && snap_small_pool_buf_.alloc(small_bytes)) {
            std::memset(snap_small_pool_buf_.raw(), 0, snap_small_pool_buf_.bytes);
        }
    }

    void enqueue_deferred_snapshot_phase2_locked() {
        if (!snap_phase2_pending_ || prefix_snaps_.empty()) {
            snap_phase2_pending_ = false;
            return;
        }
        const PrefixSnapshot& snap = prefix_snaps_.back();
        uint8_t* base = const_cast<uint8_t*>(snap.buf.raw());
        const int plen = snap.prefix_len;

        // Phase 2: Append-only KV/DSA/FULL-ring state [0..plen-1] (never mutated by decode!)
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const QsaKvLayerState& kv = qsa_kv_[q];
            const size_t nb = snap.qsa_kv_bytes_per_layer;
            if (kv_mode_ == KvMode::FP16) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_data[q], kv.K_pages_f16, nb, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_data[q], kv.V_pages_f16, nb, cudaMemcpyDeviceToHost, st_snap_));
            } else if (kv_mode_ == KvMode::K8V8) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_data[q], kv.K_pages_i8, nb, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_data[q], kv.V_pages_i8, nb, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_sc[q], kv.K_scales, static_cast<size_t>(plen) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_sc[q], kv.V_scales, static_cast<size_t>(plen) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
            } else {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_data[q], kv.K_pages_u4, nb, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_data[q], kv.V_pages_u4, nb, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_sc[q], kv.K_scales, static_cast<size_t>(plen) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_sc[q], kv.V_scales, static_cast<size_t>(plen) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
            }
            if (use_fp8_dsa_) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_idx[q], kv.K_idx_pages_fp8, snap.qsa_idx_bytes_per_layer, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_idx_sc[q], kv.K_idx_scales_ue8m0, static_cast<size_t>(plen) * sizeof(uint8_t), cudaMemcpyDeviceToHost, st_snap_));
            } else {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_idx[q], kv.K_idx_pages, snap.qsa_idx_bytes_per_layer, cudaMemcpyDeviceToHost, st_snap_));
            }
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const bool is_append_only_ring = DL.is_full_attn && (DL.window >= max_ctx_);
                if (!is_append_only_ring) continue;
                const int saved = snap.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t spitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                OPTC_CK(cudaMemcpy2DAsync(base + snap.off_dflash_k[l], width, dflash_k_rings_[l], spitch,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpy2DAsync(base + snap.off_dflash_v[l], width, dflash_v_rings_[l], spitch,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
            }
        }

        OPTC_CK(cudaEventRecord(ev_snap_all_done_, st_snap_));
        snap_phase2_pending_ = false;
        snap_in_flight_ = true;
    }

    void sync_pending_snapshot_locked() {
        if (snap_phase2_pending_) {
            enqueue_deferred_snapshot_phase2_locked();
        }
        if (snap_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_snap_all_done_));
            snap_in_flight_ = false;
        }
    }

    size_t compute_snapshot_layout(int plen, PrefixSnapshot* out_snap) const {
        size_t off = 0;
        auto reserve = [&](size_t nb) -> size_t {
            const size_t cur = off;
            off += align256(nb);
            return cur;
        };

        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
        if (out_snap) {
            out_snap->off_gdp_S.resize(static_cast<size_t>(n_gdp_layers_));
            out_snap->off_gdp_conv.resize(static_cast<size_t>(n_gdp_layers_));
        }
        for (int g = 0; g < n_gdp_layers_; ++g) {
            const size_t os = reserve(s_bytes);
            const size_t oc = reserve(c_bytes);
            if (out_snap) {
                out_snap->off_gdp_S[static_cast<size_t>(g)]    = os;
                out_snap->off_gdp_conv[static_cast<size_t>(g)] = oc;
            }
        }

        const size_t o_logits = reserve(static_cast<size_t>(V_) * sizeof(float));
        if (out_snap) out_snap->off_last_logits = o_logits;

        const size_t kv_bytes = (kv_mode_ == KvMode::FP16) ? (static_cast<size_t>(plen) * qsa_d_ * sizeof(__half))
                              : (kv_mode_ == KvMode::K8V8) ? (static_cast<size_t>(plen) * qsa_d_ * sizeof(int8_t))
                                                           : (static_cast<size_t>(plen) * (qsa_d_ / 2) * sizeof(uint8_t));
        const size_t sc_bytes  = (kv_mode_ == KvMode::FP16) ? 0ULL : (static_cast<size_t>(plen) * sizeof(float));
        const size_t idx_bytes = use_fp8_dsa_
            ? (static_cast<size_t>(plen) * idx_d_ * sizeof(uint8_t))
            : (static_cast<size_t>(plen) * idx_d_ * sizeof(__half));
        const size_t idx_sc_bytes = use_fp8_dsa_ ? (static_cast<size_t>(plen) * sizeof(uint8_t)) : 0ULL;

        if (out_snap) {
            out_snap->qsa_kv_bytes_per_layer  = kv_bytes;
            out_snap->qsa_idx_bytes_per_layer = idx_bytes;
            out_snap->off_qsa_k_data.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_v_data.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_k_sc.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_v_sc.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_k_idx.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_k_idx_sc.resize(static_cast<size_t>(n_qsa_layers_));
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const size_t ok = reserve(kv_bytes);
            const size_t ov = reserve(kv_bytes);
            const size_t oks = (sc_bytes > 0) ? reserve(sc_bytes) : 0;
            const size_t ovs = (sc_bytes > 0) ? reserve(sc_bytes) : 0;
            const size_t oi  = reserve(idx_bytes);
            const size_t ois = (idx_sc_bytes > 0) ? reserve(idx_sc_bytes) : 0;
            if (out_snap) {
                const size_t qs = static_cast<size_t>(q);
                out_snap->off_qsa_k_data[qs]   = ok;
                out_snap->off_qsa_v_data[qs]   = ov;
                out_snap->off_qsa_k_sc[qs]     = oks;
                out_snap->off_qsa_v_sc[qs]     = ovs;
                out_snap->off_qsa_k_idx[qs]    = oi;
                out_snap->off_qsa_k_idx_sc[qs] = ois;
            }
        }

        if (drafter_enabled_) {
            const int nl = dflash_cfg_.n_layers;
            if (out_snap) {
                out_snap->off_dflash_k.resize(static_cast<size_t>(nl));
                out_snap->off_dflash_v.resize(static_cast<size_t>(nl));
                out_snap->dflash_saved_slots.resize(static_cast<size_t>(nl));
            }
            for (int l = 0; l < nl; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                // Wave N5: Trim cold SWA snapshot on short prompts (e.g. 61 tok = 1.0 MiB instead of 67.4 MiB!)
                const int saved_slots = std::min(plen, DL.ring_cap);
                const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                      static_cast<size_t>(saved_slots) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t ok = reserve(rbytes);
                const size_t ov = reserve(rbytes);
                if (out_snap) {
                    const size_t ls = static_cast<size_t>(l);
                    out_snap->off_dflash_k[ls]       = ok;
                    out_snap->off_dflash_v[ls]       = ov;
                    out_snap->dflash_saved_slots[ls] = saved_slots;
                }
            }
        }
        return off;
    }

    // Async pinned D2H prefix snapshot on `st_snap_`:
    //   Phase 1 (`gdp_S`, `gdp_conv`, `d_logits_`, SWA rings) -> `ev_snap_gdp_done_` -> GPU wait on `st_main_`
    //   Phase 2 (`qsa_kv_[0..plen-1]`, FULL rings) -> runs 100% asynchronously alongside decode!
    void start_async_prefix_snapshot_locked(
        const std::vector<int32_t>& prompt_ids,
        int32_t first_tok,
        bool has_greedy_tok
    ) {
        const size_t max_snap_ram = optc_nemo_prefix_snap_max_bytes();
        if (max_snap_ram == 0 || prompt_ids.empty()) return;

        sync_pending_snapshot_locked();

        const int plen = static_cast<int>(prompt_ids.size());
        PrefixSnapshot snap{};
        const size_t total_bytes = compute_snapshot_layout(plen, &snap);
        if (total_bytes == 0 || total_bytes > max_snap_ram) return;

        // Avoid duplicating an identical cached snapshot
        for (auto& s : prefix_snaps_) {
            if (s.tokens == prompt_ids && s.has_drafter == drafter_enabled_ &&
                s.fp8_dsa == use_fp8_dsa_ && s.kv_mode == kv_mode_) {
                if (has_greedy_tok && !s.has_greedy_next_tok) {
                    s.greedy_next_tok = first_tok;
                    s.has_greedy_next_tok = true;
                }
                return;
            }
        }

        // Evict oldest snapshots until within host RAM budget (recycling a pinned buffer if large enough!)
        // Reserve `snap_pool_buf_` for large (>64 MiB) snapshots so tiny warmup prompts never steal the 64K pinned buffer!
        PinnedHostBuf recycled;
        if (snap_small_pool_buf_.ptr && total_bytes <= snap_small_pool_buf_.bytes) {
            recycled = std::move(snap_small_pool_buf_);
        } else if (snap_pool_buf_.ptr && snap_pool_buf_.bytes >= total_bytes &&
                   (total_bytes > (64ULL << 20) || snap_pool_buf_.bytes <= (64ULL << 20))) {
            recycled = std::move(snap_pool_buf_);
        }
        while (!prefix_snaps_.empty() && prefix_snaps_bytes_ + (recycled.ptr ? recycled.bytes : total_bytes) > max_snap_ram) {
            prefix_snaps_bytes_ -= prefix_snaps_.front().host_bytes;
            if (!recycled.ptr && prefix_snaps_.front().buf.bytes >= total_bytes) {
                recycled = std::move(prefix_snaps_.front().buf);
            }
            prefix_snaps_.pop_front();
        }

        if (recycled.ptr) {
            snap.buf = std::move(recycled);
        } else {
            if (!snap.buf.alloc(total_bytes)) return; // graceful skip if OS pinned limit reached
        }

        snap.tokens              = prompt_ids;
        snap.prefix_len          = plen;
        snap.greedy_next_tok     = first_tok;
        snap.has_greedy_next_tok = has_greedy_tok;
        snap.has_drafter         = drafter_enabled_;
        snap.fp8_dsa             = use_fp8_dsa_;
        snap.kv_mode             = kv_mode_;
        snap.host_bytes          = snap.buf.bytes;

        uint8_t* base = snap.buf.raw();
        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);

        OPTC_CK(cudaEventRecord(ev_snap_start_, st_main_));
        OPTC_CK(cudaStreamWaitEvent(st_snap_, ev_snap_start_, 0));

        // Phase 1: Copy state that decode will immediately mutate in-place (`gdp_S`, `gdp_conv`, `d_logits_`, trimmed SWA)
        for (int g = 0; g < n_gdp_layers_; ++g) {
            OPTC_CK(cudaMemcpyAsync(base + snap.off_gdp_S[g], gdp_state_[g].S_live,
                                    s_bytes, cudaMemcpyDeviceToHost, st_snap_));
            OPTC_CK(cudaMemcpyAsync(base + snap.off_gdp_conv[g], gdp_state_[g].conv_live,
                                    c_bytes, cudaMemcpyDeviceToHost, st_snap_));
        }
        OPTC_CK(cudaMemcpyAsync(base + snap.off_last_logits, d_logits_,
                                static_cast<size_t>(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const bool is_append_only_ring = DL.is_full_attn && (DL.window >= max_ctx_);
                if (is_append_only_ring) continue;
                const int saved = snap.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                if (saved >= DL.ring_cap) {
                    const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                          static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpyAsync(base + snap.off_dflash_k[l], dflash_k_rings_[l],
                                            rbytes, cudaMemcpyDeviceToHost, st_snap_));
                    OPTC_CK(cudaMemcpyAsync(base + snap.off_dflash_v[l], dflash_v_rings_[l],
                                            rbytes, cudaMemcpyDeviceToHost, st_snap_));
                } else {
                    const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    const size_t spitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpy2DAsync(base + snap.off_dflash_k[l], width, dflash_k_rings_[l], spitch,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                    OPTC_CK(cudaMemcpy2DAsync(base + snap.off_dflash_v[l], width, dflash_v_rings_[l], spitch,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                }
            }
        }

        // GPU-side barrier only (ZERO CPU stall): decode on `st_main_` waits for Phase 1 (~29 MiB -> ~1 ms)!
        OPTC_CK(cudaEventRecord(ev_snap_gdp_done_, st_snap_));
        OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_gdp_done_, 0));
        OPTC_CK(cudaEventRecord(ev_snap_all_done_, st_snap_));
        snap_in_flight_ = true;

        prefix_snaps_bytes_ += snap.host_bytes;
        prefix_snaps_.push_back(std::move(snap));
        snap_phase2_pending_ = true;

        if (!optc_nemo_snap_phase2_defer()) {
            enqueue_deferred_snapshot_phase2_locked();
        }
    }

    const PrefixSnapshot* find_best_prefix_snapshot_locked(const std::vector<int32_t>& prompt_ids) const {
        const int prompt_n = static_cast<int>(prompt_ids.size());
        const PrefixSnapshot* best = nullptr;
        for (const auto& snap : prefix_snaps_) {
            if (snap.has_drafter != drafter_enabled_ || snap.fp8_dsa != use_fp8_dsa_ ||
                snap.kv_mode != kv_mode_ || snap.prefix_len <= 0 || snap.prefix_len > prompt_n) {
                continue;
            }
            if (best != nullptr && snap.prefix_len <= best->prefix_len) continue;
            if (std::equal(snap.tokens.begin(), snap.tokens.end(), prompt_ids.begin())) {
                best = &snap;
            }
        }
        return best;
    }

    void restore_prefix_snapshot_locked(const PrefixSnapshot& snap, bool restore_logits) {
        const uint8_t* base = snap.buf.raw();
        const int plen = snap.prefix_len;
        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);

        for (int g = 0; g < n_gdp_layers_; ++g) {
            OPTC_CK(cudaMemcpyAsync(gdp_state_[g].S_live, base + snap.off_gdp_S[g],
                                    s_bytes, cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(gdp_state_[g].conv_live, base + snap.off_gdp_conv[g],
                                    c_bytes, cudaMemcpyHostToDevice, st_main_));
        }
        if (restore_logits) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, base + snap.off_last_logits,
                                    static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const QsaKvLayerState& kv = qsa_kv_[q];
            const size_t nb = snap.qsa_kv_bytes_per_layer;
            if (kv_mode_ == KvMode::FP16) {
                OPTC_CK(cudaMemcpyAsync(kv.K_pages_f16, base + snap.off_qsa_k_data[q], nb, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.V_pages_f16, base + snap.off_qsa_v_data[q], nb, cudaMemcpyHostToDevice, st_main_));
            } else if (kv_mode_ == KvMode::K8V8) {
                OPTC_CK(cudaMemcpyAsync(kv.K_pages_i8, base + snap.off_qsa_k_data[q], nb, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.V_pages_i8, base + snap.off_qsa_v_data[q], nb, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.K_scales, base + snap.off_qsa_k_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.V_scales, base + snap.off_qsa_v_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
            } else {
                OPTC_CK(cudaMemcpyAsync(kv.K_pages_u4, base + snap.off_qsa_k_data[q], nb, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.V_pages_u4, base + snap.off_qsa_v_data[q], nb, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.K_scales, base + snap.off_qsa_k_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.V_scales, base + snap.off_qsa_v_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
            }
            if (use_fp8_dsa_) {
                OPTC_CK(cudaMemcpyAsync(kv.K_idx_pages_fp8, base + snap.off_qsa_k_idx[q], snap.qsa_idx_bytes_per_layer, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.K_idx_scales_ue8m0, base + snap.off_qsa_k_idx_sc[q], static_cast<size_t>(plen) * sizeof(uint8_t), cudaMemcpyHostToDevice, st_main_));
            } else {
                OPTC_CK(cudaMemcpyAsync(kv.K_idx_pages, base + snap.off_qsa_k_idx[q], snap.qsa_idx_bytes_per_layer, cudaMemcpyHostToDevice, st_main_));
            }
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int saved = snap.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                if (saved >= DL.ring_cap) {
                    const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                          static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpyAsync(dflash_k_rings_[l], base + snap.off_dflash_k[l],
                                            rbytes, cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(dflash_v_rings_[l], base + snap.off_dflash_v[l],
                                            rbytes, cudaMemcpyHostToDevice, st_main_));
                } else {
                    const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    const size_t dpitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpy2DAsync(dflash_k_rings_[l], dpitch, base + snap.off_dflash_k[l], width,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpy2DAsync(dflash_v_rings_[l], dpitch, base + snap.off_dflash_v[l], width,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, st_main_));
                }
            }
        }
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        cur_pos_ = plen;
    }

    int32_t sample_existing_logits_locked(
        int32_t pos,
        const nemo_sampler::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        nemo_sampler::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
            /*T=*/1, V_, greedy, st_main_);
        int32_t tok = 0;
        OPTC_CK(cudaMemcpyAsync(&tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        return tok;
    }

    // Ingest tokens[0..n-1] starting at `cur_pos_`, returning the sampled next token from the final position.
    int32_t prefill_sequence_locked(
        const int32_t* ids_ptr,
        int total,
        const nemo_sampler::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));

        // Phase D: Bucketed Short-Prefill Graph Replay for `1 < total <= 32` (`use_pen == 0`)
        // Reuses pre-warmed `{8, 16, 32}` SAM graphs (read-only GDP + linear commit) to eliminate eager WDDM gaps!
        if (total > 1 && total <= 32 && use_pen == 0 && sam_enabled_ && optc_nemo_sam_graphs_enabled()) {
            const int bucket = choose_sam_bucket(total);
            if (bucket >= 0) {
                const int T_b = sam_bucket_size(bucket);
                if (cur_pos_ + T_b <= max_ctx_) {
                    cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
                    if (exec != nullptr) {
                        int32_t toks[nemo_sampler::kMaxSamTokens];
                        int32_t poss[nemo_sampler::kMaxSamTokens];
                        for (int i = 0; i < total; ++i) {
                            toks[i] = ids_ptr[i];
                            poss[i] = cur_pos_ + i;
                        }
                        for (int i = total; i < T_b; ++i) {
                            toks[i] = ids_ptr[total - 1];
                            poss[i] = cur_pos_ + i;
                        }
                        OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T_b) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, st_main_));
                        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T_b) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, st_main_));
                        h_mapped_io_->out_tok[total - 1] = -1;
                        OPTC_CK(cudaGraphLaunch(exec, st_main_));
                        if (n_gdp_layers_ > 0) {
                            kernels::nemochonk::gdp_commit_linear_all_layers<float, __nv_bfloat16>(
                                d_gdp_S_live_ptrs_, d_gdp_conv_live_ptrs_,
                                gdp_sam_commit_cache_, nullptr, total, st_main_);
                        }
                        if (drafter_enabled_) {
                            dflash2_ingest_ctx_kv(total, d_pos_ids_, st_main_);
                        }
                        OPTC_CK(cudaMemcpyAsync(
                            d_logits_,
                            d_logits_ + static_cast<size_t>(total - 1) * V_,
                            static_cast<size_t>(V_) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st_main_));
                        cur_pos_ += total;
                        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                        wddm_safe_wait_event(ev_done_);
                        return h_mapped_io_->out_tok[total - 1];
                    }
                }
            }
        }

        std::vector<int32_t> pos_buf(static_cast<size_t>(prefill_chunk_));
        int32_t last_tok = 0;

        for (int off = 0; off < total; off += prefill_chunk_) {
            const int len = std::min(prefill_chunk_, total - off);
            const bool is_last_chunk = (off + len >= total);
            for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = cur_pos_ + i;

            OPTC_CK(cudaMemcpyAsync(d_tok_in_, ids_ptr + off,
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

            // Lever #8c: skip wasted intermediate `lm_head` GEMM on non-final prefill chunks!
            forward_target(len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/cur_pos_ + len,
                           /*compute_logits=*/is_last_chunk);
            if (drafter_enabled_) {
                dflash2_ingest_ctx_kv(len, d_pos_ids_, st_main_);
            }
            cur_pos_ += len;

            if (is_last_chunk) {
                nemo_sampler::launch_sample_logits(
                    d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (len - 1),
                    d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                    /*T=*/1, V_, greedy, st_main_);
                OPTC_CK(cudaMemcpyAsync(&last_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaStreamSynchronize(st_main_));
            } else if (total > 65536 && (((off + len) & 16383) < prefill_chunk_)) {
                // WDDM-safe periodic queue drain on >64K prefills (0% overhead on <=64K!)
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                wddm_safe_wait_event(ev_done_);
            }
        }
        return last_tok;
    }

    int32_t prefill_sequence_locked(
        const std::vector<int32_t>& ids,
        const nemo_sampler::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        return prefill_sequence_locked(ids.data(), static_cast<int>(ids.size()), sp, greedy, use_pen);
    }

    // Single T=1 graphed decode step (advances `cur_pos_` by 1 and returns next token)
    int32_t decode_step_t1_graphed_locked(
        int32_t in_tok,
        const nemo_sampler::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        ensure_decode_graph(greedy);
        const int32_t pos = cur_pos_;
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        if (use_pen != 0) {
            nemo_sampler::nemo_record_tokens_kernel<<<1, 32, 0, st_main_>>>(d_tok_in_, d_token_counts_, 1, V_);
        }

        volatile int32_t* out_slot = &h_mapped_io_->out_tok[0];
        *out_slot = -1;
        OPTC_CK(cudaGraphLaunch(greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_, st_main_));
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        cur_pos_ += 1;
        return *out_slot;
    }

public:
    GenerateStats generate(const GenerateRequest& raw_req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu_);

        GenerateRequest req = raw_req;
        if (!req.has_temperature)        req.temperature        = cfg_.default_temperature;
        if (!req.has_top_p)              req.top_p              = cfg_.default_top_p;
        if (!req.has_top_k)              req.top_k              = cfg_.default_top_k;
        if (!req.has_presence_penalty)   req.presence_penalty   = cfg_.default_presence_penalty;
        if (!req.has_frequency_penalty)  req.frequency_penalty  = cfg_.default_frequency_penalty;
        if (!req.has_repetition_penalty) req.repetition_penalty = cfg_.default_repetition_penalty;

        GenerateStats st{};
        const std::string prompt = chat_tmpl_->format_prompt(req.messages, req.enable_thinking, req.tools_json);
        std::vector<int32_t> prompt_ids = tok_->encode(prompt);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(normalize_tok_id(shape_.bos_token_id));
        }
        for (int32_t& id : prompt_ids) id = normalize_tok_id(id);

        if (static_cast<int>(prompt_ids.size()) >= max_ctx_ - 2) {
            throw std::invalid_argument(
                "Prompt length (" + std::to_string(prompt_ids.size()) +
                ") exceeds max_context (" + std::to_string(max_ctx_) + ")");
        }

        const int prompt_n = static_cast<int>(prompt_ids.size());
        st.prompt_tokens = prompt_n;

        const bool greedy = (req.temperature <= 0.0f);
        const float eff_pres = (!greedy) ? req.presence_penalty : 0.0f;
        const float eff_freq = (!greedy) ? req.frequency_penalty : 0.0f;
        const int32_t use_pen = (eff_pres != 0.0f || eff_freq != 0.0f) ? 1 : 0;

        const float eff_min_p = greedy ? 0.0f : optc_nemo_min_p_default();
        const int eff_top_k = greedy
            ? 1
            : ((!req.has_top_k && eff_min_p > 0.0f)
                ? nemo_sampler::kMaxTopK
                : std::max(1, std::min(req.top_k, nemo_sampler::kMaxTopK)));
        nemo_sampler::SampleParamsDevice sp{};
        sp.top_k             = eff_top_k;
        sp.temperature       = req.temperature;
        sp.top_p             = req.top_p;
        sp.min_p             = eff_min_p;
        sp.seed              = (req.seed != 0) ? req.seed : 0x517CC1B727220A95ULL;
        sp.presence_penalty  = eff_pres;
        sp.frequency_penalty = eff_freq;

        // 1) Lever #3: Live-VRAM + Host-Snapshot LCP Prefix Reuse (works for greedy AND temp > 0!)
        sync_pending_snapshot_locked();
        auto t_pf0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        bool need_sync_main = false;
        bool should_snapshot = false;

        const int live_len = (live_valid_ && static_cast<int>(live_tokens_.size()) == cur_pos_)
            ? static_cast<int>(live_tokens_.size()) : 0;
        const bool live_is_prefix =
            (live_len > 0 && live_len <= prompt_n &&
             std::equal(live_tokens_.begin(), live_tokens_.end(), prompt_ids.begin()));
        // If live VRAM matches the ENTIRE prompt exactly, we need either cached greedy token OR live logits!
        const bool live_exact_usable =
            live_is_prefix && (live_len == prompt_n) &&
            ((greedy && use_pen == 0 && live_has_next_tok_) || live_has_logits_);
        const int eff_live_len =
            (live_is_prefix && (live_len < prompt_n || live_exact_usable)) ? live_len : 0;

        const PrefixSnapshot* best_snap = find_best_prefix_snapshot_locked(prompt_ids);
        const int best_snap_len = best_snap ? best_snap->prefix_len : 0;

        if (eff_live_len > 0 && eff_live_len >= best_snap_len) {
            // Live VRAM Prefix Hit (ZERO H2D copy!)
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
            st.cache_n = eff_live_len;
            if (eff_live_len == prompt_n) {
                if (greedy && use_pen == 0 && live_has_next_tok_) {
                    next_tok = live_next_tok_;
                    need_sync_main = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    if (greedy && use_pen == 0) {
                        live_next_tok_ = next_tok;
                        live_has_next_tok_ = true;
                    }
                }
            } else {
                // Multi-turn continuation: prefill ONLY delta suffix [eff_live_len .. prompt_n)!
                next_tok = prefill_sequence_locked(
                    prompt_ids.data() + eff_live_len, prompt_n - eff_live_len, sp, greedy, use_pen);
                live_tokens_       = prompt_ids;
                live_valid_        = true;
                live_has_logits_   = true;
                live_next_tok_     = next_tok;
                live_has_next_tok_ = (greedy && use_pen == 0);
                should_snapshot    = true;
            }
        } else if (best_snap != nullptr) {
            // Host-RAM Pinned Snapshot LCP Prefix Hit!
            const bool exact_snap = (best_snap_len == prompt_n);
            const bool reuse_snap_greedy = exact_snap && greedy && use_pen == 0 && best_snap->has_greedy_next_tok;
            restore_prefix_snapshot_locked(*best_snap, /*restore_logits=*/exact_snap && !reuse_snap_greedy);
            st.cache_n = best_snap_len;
            if (exact_snap) {
                live_tokens_ = prompt_ids;
                live_valid_  = true;
                if (reuse_snap_greedy) {
                    next_tok           = best_snap->greedy_next_tok;
                    live_next_tok_     = next_tok;
                    live_has_next_tok_ = true;
                    live_has_logits_   = false;
                    need_sync_main     = true;
                } else {
                    next_tok           = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_   = true;
                    live_next_tok_     = next_tok;
                    live_has_next_tok_ = (greedy && use_pen == 0);
                }
            } else {
                // Snapshot LCP prefix + delta suffix prefill!
                next_tok = prefill_sequence_locked(
                    prompt_ids.data() + best_snap_len, prompt_n - best_snap_len, sp, greedy, use_pen);
                live_tokens_       = prompt_ids;
                live_valid_        = true;
                live_has_logits_   = true;
                live_next_tok_     = next_tok;
                live_has_next_tok_ = (greedy && use_pen == 0);
                should_snapshot    = true;
            }
        } else {
            // Cold Prefill
            reset_live_state_locked();
            live_tokens_.clear();
            live_valid_        = false;
            live_has_logits_   = false;
            live_has_next_tok_ = false;
            next_tok = prefill_sequence_locked(prompt_ids, sp, greedy, use_pen);
            st.cache_n         = 0;
            live_tokens_       = prompt_ids;
            live_valid_        = true;
            live_has_logits_   = true;
            live_next_tok_     = next_tok;
            live_has_next_tok_ = (greedy && use_pen == 0);
            should_snapshot    = true;
        }
        if (need_sync_main) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        hooks_.emit_prefill(st.prompt_tokens, st.cache_n);

        // Enqueue async pinned D2H snapshot AFTER `t_pf1` (zero stall in `prefill_ms`!)
        if (should_snapshot) {
            start_async_prefix_snapshot_locked(prompt_ids, next_tok, greedy && use_pen == 0);
        }

        // 2) Generation Budget, Stop Filter, and `answer_room` Wrap-Up Safeguard (Smoke Check 10!)
        int max_gen = (req.max_tokens > 0) ? req.max_tokens : 64;
        const int avail_ctx = std::max(1, max_ctx_ - cur_pos_ - 2);
        if (max_gen > avail_ctx) max_gen = avail_ctx;

        const bool use_think_wrap = req.enable_thinking && supports_think_ && !think_wrap_str_.empty();
        std::vector<int32_t> wrap_safe_ids;
        if (use_think_wrap) {
            wrap_safe_ids.reserve(think_wrap_raw_ids_.size());
            for (int32_t id : think_wrap_raw_ids_) wrap_safe_ids.push_back(normalize_tok_id(id));
        }
        const int reserve_toks = use_think_wrap ? compute_answer_room_reserve(max_gen) : 0;
        const int wrap_cost = use_think_wrap
            ? std::min<int>(static_cast<int>(wrap_safe_ids.size()), std::max(1, max_gen / 4))
            : 0;
        const int think_budget = (reserve_toks > 0 && max_gen > reserve_toks + wrap_cost + 1)
            ? (max_gen - reserve_toks - wrap_cost)
            : ((reserve_toks > 0 && max_gen >= 32) ? std::max(1, max_gen / 4) : max_gen);

        bool in_think = use_think_wrap;
        bool wrap_triggered = false;
        std::string think_tail_text;

        auto check_think_closed = [&](int32_t tid) {
            if (!in_think) return;
            if (think_end_tok_ >= 0) {
                if (tid == think_end_tok_) in_think = false;
                return;
            }
            const std::string piece = tok_->decode_token(tid);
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

        StopStringFilter stop_filter;
        stop_filter.init(req.stop);
        std::string utf8_carry;
        bool client_ok = true;
        bool hit_eos = false;
        bool hit_user_stop = false;

        const bool sam_active = sam_enabled_ && (use_pen == 0) && (session_sam_ != nullptr);
        if (sam_active) {
            const auto& sam_toks = session_sam_->tokens();
            if (sam_toks.size() <= prompt_ids.size() &&
                std::equal(sam_toks.begin(), sam_toks.end(), prompt_ids.begin())) {
                if (prompt_ids.size() > sam_toks.size()) {
                    session_sam_->push_tokens(
                        prompt_ids.data() + sam_toks.size(),
                        prompt_ids.size() - sam_toks.size());
                }
            } else {
                session_sam_->reset();
                session_sam_->reserve(prompt_ids.size() + 2048);
                session_sam_->push_tokens(prompt_ids.data(), prompt_ids.size());
            }
        }

        auto emit_token = [&](int32_t tid) -> bool {
            if (is_eos_token(tid)) {
                hit_eos = true;
                return false;
            }
            if (sam_active) session_sam_->push_token(tid);
            st.completion_tokens += 1;
            hooks_.emit_tokens(1);
            check_think_closed(tid);

            const std::string piece = tok_->decode_stream_piece(tid, utf8_carry);
            if (!piece.empty()) {
                std::string emit_str;
                if (stop_filter.feed(piece, emit_str)) {
                    if (!emit_str.empty() && !cb(emit_str)) client_ok = false;
                    hit_user_stop = true;
                    return false;
                }
                if (!emit_str.empty() && !cb(emit_str)) {
                    client_ok = false;
                    return false;
                }
            }
            return client_ok;
        };

        auto inject_think_wrap = [&](int32_t pending_anchor) -> int32_t {
            wrap_triggered = true;
            in_think = false;
            live_has_logits_ = false;
            live_has_next_tok_ = false;

            std::vector<int32_t> inject_seq;
            if (pending_anchor >= 0) inject_seq.push_back(pending_anchor);
            for (int32_t wtid : wrap_safe_ids) inject_seq.push_back(wtid);

            if (!cb(think_wrap_str_)) client_ok = false;
            const int counted_wrap = std::min<int>(static_cast<int>(wrap_safe_ids.size()), std::max(1, wrap_cost));
            st.completion_tokens += counted_wrap;
            if (counted_wrap > 0) {
                hooks_.emit_tokens(counted_wrap);
            }
            const int32_t tok_after = prefill_sequence_locked(inject_seq, sp, greedy, use_pen);
            if (sam_active && !wrap_safe_ids.empty()) {
                session_sam_->push_tokens(wrap_safe_ids.data(), wrap_safe_ids.size());
            }
            if (live_valid_) {
                live_tokens_.insert(live_tokens_.end(), inject_seq.begin(), inject_seq.end());
            }
            return tok_after;
        };

        auto t_dec0 = std::chrono::steady_clock::now();

        // Emit first token from prefill (or trigger wrap if EOS while in <think>)
        if (st.completion_tokens < max_gen) {
            if (!emit_token(next_tok)) {
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + wrap_cost + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(/*pending_anchor=*/-1);
                    if (client_ok && st.completion_tokens < max_gen) {
                        (void)emit_token(next_tok);
                    }
                }
            }
        }

        // Once decode advances live KV/GDP past the prompt, `d_logits_` will be overwritten,
        // while `live_tokens_` continues tracking every ingested token for Turn 2+ live VRAM prefix reuse!
        if (client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen) {
            live_has_logits_ = false;
            live_has_next_tok_ = false;
        }

        // 3) Decode Loop (SAM K=63 + DFlash-2 SPEC_WHILE / SPEC_GRAPH OR Plain WHILE / T=1 Graph)
        const bool can_use_dflash = drafter_enabled_ && (use_pen == 0);
        const int B_spec = drafter_enabled_
            ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size)
            : 1;
        bool sam_hot = false;

        // Clamp SAM proposals so a prompt-question echo inside `[THINK]` never crosses the
        // `prompt_n` boundary to propose `[/INST] [THINK] ...` tokens!
        auto sam_propose_bounded = [&](int32_t* out_buf, int req_max_k, int min_m, SamMatchInfo* info_out) -> int {
            SamMatchInfo info{};
            int kp = session_sam_->propose_from_tail(out_buf, req_max_k, min_m, &info);
            if (kp > 0 && info.match_end_pos >= 0 && info.match_end_pos < prompt_n) {
                const int prompt_avail = std::max(0, (prompt_n - 2) - info.match_end_pos);
                kp = std::min(kp, prompt_avail);
            }
            if (info_out) *info_out = info;
            return kp;
        };

        while (client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen && cur_pos_ + 2 < max_ctx_) {
            // Check answer_room wrap trigger before decoding more tokens
            if (in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                st.completion_tokens >= think_budget &&
                st.completion_tokens + wrap_cost + 1 < max_gen) {
                next_tok = inject_think_wrap(/*pending_anchor=*/next_tok);
                if (!client_ok) break;
                if (st.completion_tokens < max_gen) {
                    if (!emit_token(next_tok)) break;
                }
                continue;
            }

            const int rem_total = max_gen - st.completion_tokens;
            const int rem_before_wrap = (in_think && !wrap_triggered && think_budget < max_gen)
                ? std::max(1, think_budget - st.completion_tokens)
                : rem_total;
            const int chunk_token_cap = std::min({rem_total, rem_before_wrap, max_ctx_ - cur_pos_ - 2});

            // Path 0: Phase D Exact Lossless `SAM K=63` Code-Edit Burst Verification!
            // Under Tree-DFlash2 B=8 (~466 t/s), require a high-confidence match (`match_len >= 10` & `k_prop >= 12`)
            // and probe `K<=15` before opening full `K=63` so prose NEVER suffers false `host_cancel` interrupts!
            const int eff_sam_min_match = (can_use_dflash && !cfg_.sam_min_match_explicit)
                ? std::max(sam_min_match_, 10) : sam_min_match_;
            const int sam_min_k_prop = can_use_dflash ? 12 : 2;
            if (sam_active && chunk_token_cap >= sam_min_k_prop + 1) {
                int max_k = std::min(sam_max_k_, std::min(chunk_token_cap - 1, max_ctx_ - cur_pos_ - 3));
                if (can_use_dflash && !sam_hot) {
                    max_k = std::min(max_k, 15); // Fast T=16 probe on first hit; full K=63 once confirmed!
                }
                if (max_k >= sam_min_k_prop) {
                    int32_t sam_draft[nemo_sampler::kMaxSamTokens];
                    SamMatchInfo sinfo{};
                    const int k_prop = sam_propose_bounded(
                        sam_draft, max_k, eff_sam_min_match, &sinfo);
                    if (k_prop >= sam_min_k_prop) {
                        int32_t sam_emitted[nemo_sampler::kMaxSamTokens];
                        int sam_acc = 0;
                        const int n_commit = sam_verify_burst_locked(
                            next_tok, sam_draft, k_prop, sp, greedy, sam_emitted, sam_acc);

                        st.sam_rounds    += 1;
                        st.spec_rounds   += 1;
                        st.spec_drafted  += k_prop;
                        st.spec_accepted += sam_acc;
                        st.spec_emitted  += n_commit;

                        for (int k = 0; k < n_commit; ++k) {
                            next_tok = sam_emitted[k];
                            if (!emit_token(next_tok)) break;
                            if (st.completion_tokens >= max_gen) break;
                        }
                        sam_hot = (n_commit >= (can_use_dflash ? 10 : 4));

                        if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                            st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) + 1 < max_gen) {
                            hit_eos = false;
                            next_tok = inject_think_wrap(/*pending_anchor=*/-1);
                            if (client_ok && st.completion_tokens < max_gen) {
                                (void)emit_token(next_tok);
                            }
                        }
                        continue;
                    }
                }
            }

            // Path A: DFlash-2 SPEC_WHILE multi-round CUDA Graph
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (can_use_dflash && optc_nemo_spec_while() &&
                chunk_token_cap >= 2 && cur_pos_ + B_spec + 2 <= max_ctx_) {
                ensure_spec_while_graph(greedy);

                const int max_rounds = sam_hot ? 1 : effective_spec_while_chunk_rounds(cur_pos_);
                sam_hot = false;
                nemo_sampler::SpecWhileControlDevice ctrl{};
                ctrl.rounds_executed = 0;
                ctrl.max_rounds      = static_cast<uint32_t>(max_rounds);
                ctrl.emitted_tokens  = 0;
                ctrl.max_emit_tokens = chunk_token_cap;
                ctrl.max_ctx         = max_ctx_;
                ctrl.B               = B_spec;
                ctrl.vocab_size      = V_;
                ctrl.use_pen         = 0;
                ctrl.num_eos         = std::min(static_cast<int>(eos_ids_.size()), nemo_sampler::kMaxWhileEos);
                for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];
                ctrl.next_anchor_tok = next_tok;
                ctrl.next_anchor_pos = cur_pos_;

                h_spec_while_io_->host_cancel     = 0;
                h_spec_while_io_->rounds_executed = 0;
                h_spec_while_io_->next_anchor_tok = next_tok;
                h_spec_while_io_->next_anchor_pos = cur_pos_;
                for (int r = 0; r < max_rounds; ++r) {
                    h_spec_while_io_->rounds[r].n_commit_ready = 0;
                }

                nemo_sampler::nemo_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
                    d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                    d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                    sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature));

                OPTC_CK(cudaGraphLaunch(greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

                int r_idx = 0;
                bool sam_wakeup = false;
                auto t_poll0 = std::chrono::steady_clock::now();
                while (r_idx < max_rounds) {
                    const volatile int32_t ready = h_spec_while_io_->rounds[r_idx].n_commit_ready;
                    if (ready > 0) {
                        const auto& rec = h_spec_while_io_->rounds[r_idx];
                        st.spec_rounds   += 1;
                        st.spec_drafted  += (B_spec - 1);
                        st.spec_accepted += rec.accepted_draft;
                        st.spec_emitted  += ready;

                        bool stop_now = false;
                        for (int k = 0; k < ready; ++k) {
                            const int32_t tk = rec.pred_tok[k];
                            next_tok = tk;
                            if (!emit_token(tk)) {
                                stop_now = true;
                                break;
                            }
                            if (st.completion_tokens >= max_gen) {
                                stop_now = true;
                                break;
                            }
                        }
                        if (stop_now) {
                            h_spec_while_io_->host_cancel = 1;
                        } else if (sam_active && !sam_wakeup && (r_idx + 1 < max_rounds) &&
                                   (max_gen - st.completion_tokens >= sam_min_k_prop + 1)) {
                            int32_t probe_buf[16];
                            if (sam_propose_bounded(probe_buf, sam_min_k_prop, eff_sam_min_match, nullptr) >= sam_min_k_prop) {
                                h_spec_while_io_->host_cancel = 1;
                                sam_wakeup = true;
                            }
                        }
                        r_idx += 1;
                        continue;
                    }
                    if (cudaEventQuery(ev_done_) == cudaSuccess) {
                        // Drain any remaining completed rounds
                        while (r_idx < max_rounds && h_spec_while_io_->rounds[r_idx].n_commit_ready > 0) {
                            const auto& rec = h_spec_while_io_->rounds[r_idx];
                            st.spec_rounds   += 1;
                            st.spec_drafted  += (B_spec - 1);
                            st.spec_accepted += rec.accepted_draft;
                            st.spec_emitted  += rec.n_commit_ready;
                            for (int k = 0; k < rec.n_commit_ready; ++k) {
                                const int32_t tk = rec.pred_tok[k];
                                next_tok = tk;
                                if (!emit_token(tk) || st.completion_tokens >= max_gen) break;
                            }
                            r_idx += 1;
                        }
                        break;
                    }
                    NEMO_CPU_PAUSE();
                    auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_poll0).count() > 25) {
                        std::this_thread::yield();
                        t_poll0 = now;
                    }
                }
                wddm_safe_wait_event(ev_done_);

                // Wave N5: Read authoritative summary directly from zero-copy mapped IO (drops legacy-stream cudaMemcpy!)
                const uint32_t n_exec_raw  = h_spec_while_io_->rounds_executed;
                const int32_t  out_pos_map = h_spec_while_io_->next_anchor_pos;
                const int32_t  out_tok_map = h_spec_while_io_->next_anchor_tok;
                if (live_valid_) {
                    const uint32_t n_exec = std::min<uint32_t>(n_exec_raw, nemo_sampler::kSpecWhileMaxRounds);
                    for (uint32_t r = 0; r < n_exec; ++r) {
                        const auto& rec = h_spec_while_io_->rounds[r];
                        const int n_comm = rec.accepted_draft + 1;
                        for (int k = 0; k < n_comm && k < B_spec; ++k) {
                            live_tokens_.push_back(rec.draft_tok[k]);
                        }
                    }
                    if (static_cast<int>(live_tokens_.size()) != out_pos_map) {
                        live_valid_ = false;
                    }
                }
                cur_pos_ = out_pos_map;
                next_tok = out_tok_map;

                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(/*pending_anchor=*/-1);
                    if (client_ok && st.completion_tokens < max_gen) {
                        (void)emit_token(next_tok);
                    }
                }
                continue;
            }
#endif

            // Path B: Single-round DFlash-2 Spec Graph fallback (when SPEC_WHILE is disabled)
            if (can_use_dflash && optc_nemo_spec_graph() &&
                chunk_token_cap >= 2 && cur_pos_ + B_spec + 2 <= max_ctx_) {
                ensure_spec_graph(greedy);
                if (use_tree_dflash_) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                    nemo_sampler::SpecWhileControlDevice ctrl{};
                    ctrl.rounds_executed = 0;
                    ctrl.max_rounds      = 1;
                    ctrl.emitted_tokens  = 0;
                    ctrl.max_emit_tokens = chunk_token_cap;
                    ctrl.max_ctx         = max_ctx_;
                    ctrl.B               = B_spec;
                    ctrl.vocab_size      = V_;
                    ctrl.use_pen         = 0;
                    ctrl.num_eos         = std::min(static_cast<int>(eos_ids_.size()), nemo_sampler::kMaxWhileEos);
                    for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];
                    ctrl.next_anchor_tok = next_tok;
                    ctrl.next_anchor_pos = cur_pos_;
                    h_spec_while_io_->host_cancel = 0;
                    h_spec_while_io_->rounds[0].n_commit_ready = 0;

                    nemo_sampler::nemo_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
                        d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                        d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                        sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature));
                    OPTC_CK(cudaGraphLaunch(greedy ? g_spec_greedy_exec_ : g_spec_sample_exec_, st_main_));
                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    wddm_safe_wait_event(ev_done_);

                    const auto& rec = h_spec_while_io_->rounds[0];
                    const int n_commit = std::max(1, std::min(static_cast<int>(rec.n_commit_ready), B_spec));
                    const int accepted = rec.accepted_draft;
                    cur_pos_ += n_commit;
                    if (live_valid_) {
                        for (int k = 0; k < n_commit; ++k) live_tokens_.push_back(rec.draft_tok[k]);
                        if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                    }
                    st.spec_rounds   += 1;
                    st.spec_drafted  += (B_spec - 1);
                    st.spec_accepted += accepted;
                    st.spec_emitted  += n_commit;

                    for (int k = 0; k < n_commit; ++k) {
                        next_tok = rec.pred_tok[k];
                        if (!emit_token(next_tok)) break;
                        if (st.completion_tokens >= max_gen) break;
                    }
#endif
                } else {
                    const float zero_t = 0.0f;
                    OPTC_CK(cudaMemcpyAsync(d_anchor_tok_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_anchor_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_draft_temp_, &zero_t, sizeof(float), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_draft_seed_, &sp.seed, sizeof(uint64_t), cudaMemcpyHostToDevice, st_main_));

                    OPTC_CK(cudaGraphLaunch(greedy ? g_spec_greedy_exec_ : g_spec_sample_exec_, st_main_));
                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    wddm_safe_wait_event(ev_done_);

                    int accepted = 0;
                    const int max_take = std::min(B_spec, chunk_token_cap);
                    for (int k = 0; k < B_spec - 1 && (k + 1) < max_take; ++k) {
                        const int32_t pt = h_mapped_io_->out_tok[k];
                        if (is_eos_token(pt)) break;
                        if (pt == h_mapped_io_->draft_tok[k + 1]) accepted += 1;
                        else break;
                    }
                    const int n_commit = accepted + 1;

                    // Roll back GDP states to post-`accepted`
                    OPTC_CK(cudaMemcpyAsync(d_acc_idx_, &accepted, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    launch_gdp_rollback(d_acc_idx_, st_main_);

                    cur_pos_ += n_commit;
                    if (live_valid_) {
                        for (int k = 0; k < n_commit; ++k) {
                            live_tokens_.push_back(h_mapped_io_->draft_tok[k]);
                        }
                        if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                    }
                    st.spec_rounds   += 1;
                    st.spec_drafted  += (B_spec - 1);
                    st.spec_accepted += accepted;
                    st.spec_emitted  += n_commit;

                    for (int k = 0; k < n_commit; ++k) {
                        next_tok = h_mapped_io_->out_tok[k];
                        if (!emit_token(next_tok)) break;
                        if (st.completion_tokens >= max_gen) break;
                    }
                }
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(/*pending_anchor=*/-1);
                    if (client_ok && st.completion_tokens < max_gen) {
                        (void)emit_token(next_tok);
                    }
                }
                continue;
            }

            // Path C: Plain T=1 WHILE CUDA Graph (when drafter is OFF and WHILE is enabled)
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (!drafter_enabled_ && optc_nemo_while_decode() && chunk_token_cap >= 2) {
                ensure_while_graph(greedy);
                const int steps = std::min(chunk_token_cap, sam_hot ? 1 : effective_while_chunk_steps(cur_pos_));
                sam_hot = false;

                nemo_sampler::WhileControlDevice ctrl{};
                ctrl.steps_executed = 0;
                ctrl.max_steps      = static_cast<uint32_t>(steps);
                ctrl.vocab_size     = V_;
                ctrl.use_pen        = use_pen;
                ctrl.num_eos        = std::min(static_cast<int>(eos_ids_.size()), nemo_sampler::kMaxWhileEos);
                for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];

                h_while_io_->host_cancel = 0;
                for (int s = 0; s < steps; ++s) h_while_io_->out_ring[s] = -1;

                const int32_t while_init_tok = next_tok;
                const int     while_start_pos = cur_pos_;
                nemo_sampler::nemo_while_init_kernel<<<1, 32, 0, st_main_>>>(
                    d_while_ctrl_, d_sp_, d_tok_in_, d_pos_ids_, d_token_counts_,
                    sp, ctrl, while_init_tok, while_start_pos);

                OPTC_CK(cudaGraphLaunch(greedy ? g_while_greedy_exec_ : g_while_sample_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

                int s_idx = 0;
                bool sam_wakeup = false;
                auto t_poll0 = std::chrono::steady_clock::now();
                while (s_idx < steps) {
                    const volatile int32_t tk = h_while_io_->out_ring[s_idx];
                    if (tk >= 0) {
                        next_tok = tk;
                        st.t1_tail_rounds += 1;
                        if (!emit_token(tk) || st.completion_tokens >= max_gen) {
                            h_while_io_->host_cancel = 1;
                        } else if (sam_active && !sam_wakeup && (s_idx + 1 < steps) &&
                                   (max_gen - st.completion_tokens >= 2)) {
                            int32_t probe_buf[2];
                            if (sam_propose_bounded(probe_buf, 2, sam_min_match_, nullptr) >= 2) {
                                h_while_io_->host_cancel = 1;
                                sam_wakeup = true;
                            }
                        }
                        s_idx += 1;
                        continue;
                    }
                    if (cudaEventQuery(ev_done_) == cudaSuccess) {
                        while (s_idx < steps && h_while_io_->out_ring[s_idx] >= 0) {
                            const int32_t tk2 = h_while_io_->out_ring[s_idx];
                            next_tok = tk2;
                            st.t1_tail_rounds += 1;
                            if (!emit_token(tk2) || st.completion_tokens >= max_gen) break;
                            s_idx += 1;
                        }
                        break;
                    }
                    NEMO_CPU_PAUSE();
                    auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_poll0).count() > 25) {
                        std::this_thread::yield();
                        t_poll0 = now;
                    }
                }
                wddm_safe_wait_event(ev_done_);

                // Sync authoritative `cur_pos_` and `live_tokens_` across ALL steps executed on GPU
                int actual_steps = 0;
                while (actual_steps < steps && h_while_io_->out_ring[actual_steps] >= 0) {
                    actual_steps += 1;
                }
                cur_pos_ = while_start_pos + actual_steps;
                if (live_valid_ && actual_steps > 0) {
                    live_tokens_.push_back(while_init_tok);
                    for (int s = 0; s + 1 < actual_steps; ++s) {
                        live_tokens_.push_back(h_while_io_->out_ring[s]);
                    }
                    if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                }

                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(/*pending_anchor=*/-1);
                    if (client_ok && st.completion_tokens < max_gen) {
                        (void)emit_token(next_tok);
                    }
                }
                continue;
            }
#endif

            // Path D: Single-step T=1 CUDA Graph (tail / single remaining token / penalties fallback)
            const int32_t fed_tok = next_tok;
            next_tok = decode_step_t1_graphed_locked(fed_tok, sp, greedy, use_pen);
            if (live_valid_) {
                live_tokens_.push_back(fed_tok);
                if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
            }
            st.t1_tail_rounds += 1;
            if (!emit_token(next_tok)) {
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + static_cast<int>(wrap_safe_ids.size()) + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(/*pending_anchor=*/-1);
                    if (client_ok && st.completion_tokens < max_gen) {
                        (void)emit_token(next_tok);
                    }
                }
            }
        }

        // Flush any buffered UTF-8 carry / stop-filter tail
        if (client_ok) {
            if (!utf8_carry.empty()) {
                std::string emit_str;
                if (!stop_filter.feed(utf8_carry, emit_str)) {
                    if (!emit_str.empty()) (void)cb(emit_str);
                } else {
                    if (!emit_str.empty()) (void)cb(emit_str);
                    hit_user_stop = true;
                }
                utf8_carry.clear();
            }
            if (!hit_user_stop) {
                std::string tail;
                stop_filter.flush(tail);
                if (!tail.empty()) (void)cb(tail);
            }
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        st.finish_reason = (hit_eos || hit_user_stop) ? "stop"
                         : (st.completion_tokens >= max_gen ? "length" : "stop");

        // Enqueue deferred append-only Phase 2 KV-snapshot D2H asynchronously on `st_snap_` after decode!
        enqueue_deferred_snapshot_phase2_locked();
        return st;
    }

    // ========================================================================
    // Determinism & Lossless DFlash-2 Parity Gate (Smoke Check 11!)
    // ========================================================================
    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_pending_snapshot_locked();
        if (steps < 1) steps = 4;
        if (replays < 2) replays = 10;

        nemo_sampler::SampleParamsDevice sp{};
        sp.top_k = 1;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.seed = 0x12345678ULL;

        std::vector<int32_t> prompt_ids = {
            normalize_tok_id(shape_.bos_token_id),
            normalize_tok_id(32),
            normalize_tok_id(65),
            normalize_tok_id(66),
        };

        // 1) Replay Plain T=1 CUDA Graph `replays` times and verify `diff_bits == 0` on ALL logits!
        std::vector<uint32_t> ref_bits(static_cast<size_t>(V_));
        std::vector<uint32_t> cur_bits(static_cast<size_t>(V_));
        std::vector<int32_t>  ref_seq;

        for (int rep = 0; rep < replays; ++rep) {
            reset_live_state_locked();
            int32_t tok = prefill_sequence_locked(prompt_ids, sp, /*greedy=*/true, /*use_pen=*/0);
            std::vector<int32_t> seq;
            seq.push_back(tok);
            for (int s = 0; s < steps; ++s) {
                tok = decode_step_t1_graphed_locked(tok, sp, /*greedy=*/true, /*use_pen=*/0);
                seq.push_back(tok);
            }
            OPTC_CK(cudaMemcpy(cur_bits.data(), d_logits_, static_cast<size_t>(V_) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (rep == 0) {
                ref_bits = cur_bits;
                ref_seq  = seq;
            } else {
                if (seq != ref_seq) {
                    err_out = "Plain T=1 graph token mismatch on replay " + std::to_string(rep);
                    return false;
                }
                for (int i = 0; i < V_; ++i) {
                    if (cur_bits[static_cast<size_t>(i)] != ref_bits[static_cast<size_t>(i)]) {
                        err_out = "Plain T=1 graph logit diff_bits!=0 at idx=" + std::to_string(i) +
                                  " replay=" + std::to_string(rep);
                        return false;
                    }
                }
            }
        }

        // 2) If DFlash-2 drafter is attached:
        //    (a) 10x DFlash-2 spec-round graph replay -> diff_bits == 0 on draft_tok & verify logits
        //    (b) 24-step 100% lossless greedy parity (Plain T=1 vs DFlash-2 Spec & Tree SPEC_WHILE!)
        //    (c) For Tree-DFlash2: 24-step 100% lossless stochastic parity (T=1.0, min_p=0.005, same seed!)
        if (drafter_enabled_) {
            const int B = use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size;
            ensure_spec_graph(/*greedy=*/true);

            std::vector<int32_t>  spec_ref_draft(static_cast<size_t>(B));
            std::vector<int32_t>  spec_ref_out(static_cast<size_t>(B));
            std::vector<uint32_t> spec_ref_logits(static_cast<size_t>(B) * V_);
            std::vector<uint32_t> spec_cur_logits(static_cast<size_t>(B) * V_);

            for (int rep = 0; rep < replays; ++rep) {
                reset_live_state_locked();
                int32_t anchor = prefill_sequence_locked(prompt_ids, sp, /*greedy=*/true, /*use_pen=*/0);
                if (use_tree_dflash_) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                    nemo_sampler::SpecWhileControlDevice ctrl{};
                    ctrl.rounds_executed = 0;
                    ctrl.max_rounds      = 1;
                    ctrl.emitted_tokens  = 0;
                    ctrl.max_emit_tokens = B;
                    ctrl.max_ctx         = max_ctx_;
                    ctrl.B               = B;
                    ctrl.vocab_size      = V_;
                    ctrl.use_pen         = 0;
                    ctrl.num_eos         = 0;
                    ctrl.next_anchor_tok = anchor;
                    ctrl.next_anchor_pos = cur_pos_;
                    h_spec_while_io_->host_cancel = 0;
                    h_spec_while_io_->rounds[0].n_commit_ready = 0;
                    nemo_sampler::nemo_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
                        d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                        d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                        sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature));
#endif
                } else {
                    const float zero_t = 0.0f;
                    const int32_t zpen = 0;
                    OPTC_CK(cudaMemcpyAsync(d_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_anchor_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_draft_temp_, &zero_t, sizeof(float), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_draft_seed_, &sp.seed, sizeof(uint64_t), cudaMemcpyHostToDevice, st_main_));
                }

                OPTC_CK(cudaGraphLaunch(g_spec_greedy_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                wddm_safe_wait_event(ev_done_);
                OPTC_CK(cudaMemcpy(spec_cur_logits.data(), d_logits_,
                                   spec_cur_logits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

                if (rep == 0) {
                    for (int i = 0; i < B; ++i) {
                        spec_ref_draft[i] = h_mapped_io_->draft_tok[i];
                        spec_ref_out[i]   = h_mapped_io_->out_tok[i];
                    }
                    spec_ref_logits = spec_cur_logits;
                } else {
                    for (int i = 0; i < B; ++i) {
                        if (h_mapped_io_->draft_tok[i] != spec_ref_draft[i] ||
                            h_mapped_io_->out_tok[i]   != spec_ref_out[i]) {
                            err_out = "DFlash-2 spec graph token mismatch on replay " + std::to_string(rep);
                            return false;
                        }
                    }
                    for (size_t i = 0; i < spec_cur_logits.size(); ++i) {
                        if (spec_cur_logits[i] != spec_ref_logits[i]) {
                            err_out = "DFlash-2 spec graph logit diff_bits!=0 at idx=" + std::to_string(i) +
                                      " replay=" + std::to_string(rep);
                            return false;
                        }
                    }
                }
            }

            // 24-step exact lossless greedy parity: Plain T=1 vs DFlash-2 Spec!
            const int kParitySteps = 24;
            std::vector<int32_t> plain_24;
            reset_live_state_locked();
            int32_t tok_p = prefill_sequence_locked(prompt_ids, sp, /*greedy=*/true, /*use_pen=*/0);
            plain_24.push_back(tok_p);
            for (int s = 1; s < kParitySteps; ++s) {
                tok_p = decode_step_t1_graphed_locked(tok_p, sp, /*greedy=*/true, /*use_pen=*/0);
                plain_24.push_back(tok_p);
            }

            std::vector<int32_t> spec_24;
            reset_live_state_locked();
            int32_t tok_s = prefill_sequence_locked(prompt_ids, sp, /*greedy=*/true, /*use_pen=*/0);
            spec_24.push_back(tok_s);
            while (static_cast<int>(spec_24.size()) < kParitySteps) {
                const int rem = kParitySteps - static_cast<int>(spec_24.size());
                if (use_tree_dflash_) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                    nemo_sampler::SpecWhileControlDevice ctrl{};
                    ctrl.rounds_executed = 0;
                    ctrl.max_rounds      = 1;
                    ctrl.emitted_tokens  = 0;
                    ctrl.max_emit_tokens = rem;
                    ctrl.max_ctx         = max_ctx_;
                    ctrl.B               = B;
                    ctrl.vocab_size      = V_;
                    ctrl.use_pen         = 0;
                    ctrl.num_eos         = 0;
                    ctrl.next_anchor_tok = tok_s;
                    ctrl.next_anchor_pos = cur_pos_;
                    h_spec_while_io_->host_cancel = 0;
                    h_spec_while_io_->rounds[0].n_commit_ready = 0;
                    nemo_sampler::nemo_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
                        d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                        d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                        sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature));
                    OPTC_CK(cudaGraphLaunch(g_spec_greedy_exec_, st_main_));
                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    wddm_safe_wait_event(ev_done_);
                    const auto& rec = h_spec_while_io_->rounds[0];
                    const int n_commit = std::max(1, std::min(static_cast<int>(rec.n_commit_ready), B));
                    cur_pos_ += n_commit;
                    for (int k = 0; k < n_commit && static_cast<int>(spec_24.size()) < kParitySteps; ++k) {
                        tok_s = rec.pred_tok[k];
                        spec_24.push_back(tok_s);
                    }
#endif
                } else {
                    const float zero_t = 0.0f;
                    const int32_t zpen = 0;
                    OPTC_CK(cudaMemcpyAsync(d_anchor_tok_, &tok_s, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_anchor_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_draft_temp_, &zero_t, sizeof(float), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_draft_seed_, &sp.seed, sizeof(uint64_t), cudaMemcpyHostToDevice, st_main_));

                    OPTC_CK(cudaGraphLaunch(g_spec_greedy_exec_, st_main_));
                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    wddm_safe_wait_event(ev_done_);

                    int accepted = 0;
                    const int max_take = std::min(B, rem);
                    for (int k = 0; k < B - 1 && (k + 1) < max_take; ++k) {
                        if (h_mapped_io_->out_tok[k] == h_mapped_io_->draft_tok[k + 1]) accepted += 1;
                        else break;
                    }
                    const int n_commit = accepted + 1;
                    OPTC_CK(cudaMemcpyAsync(d_acc_idx_, &accepted, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    launch_gdp_rollback(d_acc_idx_, st_main_);
                    cur_pos_ += n_commit;

                    for (int k = 0; k < n_commit && static_cast<int>(spec_24.size()) < kParitySteps; ++k) {
                        tok_s = h_mapped_io_->out_tok[k];
                        spec_24.push_back(tok_s);
                    }
                }
            }

            for (int i = 0; i < kParitySteps; ++i) {
                if (spec_24[i] != plain_24[i]) {
                    err_out = "DFlash-2 24-step greedy parity mismatch at step " + std::to_string(i) +
                              " (plain=" + std::to_string(plain_24[i]) +
                              ", spec=" + std::to_string(spec_24[i]) + ")";
                    return false;
                }
            }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            // Tree-DFlash2 SPEC_WHILE 24-step lossless parity for BOTH greedy (T=0) AND stochastic (T=1.0, min_p=0.005)!
            if (use_tree_dflash_) {
                auto check_tree_while_parity = [&](const nemo_sampler::SampleParamsDevice& sp_chk,
                                                   bool is_greedy_chk, const char* tag) -> bool {
                    std::vector<int32_t> ref_24;
                    reset_live_state_locked();
                    int32_t tp = prefill_sequence_locked(prompt_ids, sp_chk, is_greedy_chk, /*use_pen=*/0);
                    ref_24.push_back(tp);
                    for (int s = 1; s < kParitySteps; ++s) {
                        tp = decode_step_t1_graphed_locked(tp, sp_chk, is_greedy_chk, /*use_pen=*/0);
                        ref_24.push_back(tp);
                    }

                    ensure_spec_while_graph(is_greedy_chk);
                    std::vector<int32_t> while_24;
                    reset_live_state_locked();
                    int32_t tw = prefill_sequence_locked(prompt_ids, sp_chk, is_greedy_chk, /*use_pen=*/0);
                    while_24.push_back(tw);
                    while (static_cast<int>(while_24.size()) < kParitySteps) {
                        const int rem = kParitySteps - static_cast<int>(while_24.size());
                        const int max_rds = std::min(8, nemo_sampler::kSpecWhileMaxRounds);
                        nemo_sampler::SpecWhileControlDevice ctrl{};
                        ctrl.rounds_executed = 0;
                        ctrl.max_rounds      = static_cast<uint32_t>(max_rds);
                        ctrl.emitted_tokens  = 0;
                        ctrl.max_emit_tokens = rem;
                        ctrl.max_ctx         = max_ctx_;
                        ctrl.B               = B;
                        ctrl.vocab_size      = V_;
                        ctrl.use_pen         = 0;
                        ctrl.num_eos         = 0;
                        ctrl.next_anchor_tok = tw;
                        ctrl.next_anchor_pos = cur_pos_;
                        h_spec_while_io_->host_cancel = 0;
                        for (int r = 0; r < max_rds; ++r) h_spec_while_io_->rounds[r].n_commit_ready = 0;

                        nemo_sampler::nemo_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
                            d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                            d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                            sp_chk, ctrl, /*draft_temp=*/0.0f, sp_chk.seed, effective_tree_tau(sp_chk.temperature));
                        OPTC_CK(cudaGraphLaunch(
                            is_greedy_chk ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_, st_main_));
                        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                        wddm_safe_wait_event(ev_done_);

                        const uint32_t n_exec = std::min<uint32_t>(
                            h_spec_while_io_->rounds_executed, static_cast<uint32_t>(max_rds));
                        for (uint32_t r = 0; r < n_exec; ++r) {
                            const auto& rec = h_spec_while_io_->rounds[r];
                            const int nc = std::max(1, std::min(static_cast<int>(rec.n_commit_ready), B));
                            for (int k = 0; k < nc && static_cast<int>(while_24.size()) < kParitySteps; ++k) {
                                tw = rec.pred_tok[k];
                                while_24.push_back(tw);
                            }
                        }
                        cur_pos_ = h_spec_while_io_->next_anchor_pos;
                        tw       = h_spec_while_io_->next_anchor_tok;
                    }
                    for (int i = 0; i < kParitySteps; ++i) {
                        if (while_24[i] != ref_24[i]) {
                            err_out = std::string("Tree-DFlash2 SPEC_WHILE 24-step ") + tag +
                                      " parity mismatch at step " + std::to_string(i) +
                                      " (plain=" + std::to_string(ref_24[i]) +
                                      ", tree=" + std::to_string(while_24[i]) + ")";
                            return false;
                        }
                    }
                    return true;
                };

                if (!check_tree_while_parity(sp, /*is_greedy_chk=*/true, "greedy")) return false;

                nemo_sampler::SampleParamsDevice sp_stoch{};
                sp_stoch.top_k       = nemo_sampler::kMaxTopK;
                sp_stoch.temperature = 1.0f;
                sp_stoch.top_p       = 1.0f;
                sp_stoch.min_p       = 0.005f;
                sp_stoch.seed        = 0x12345678ULL;
                if (!check_tree_while_parity(sp_stoch, /*is_greedy_chk=*/false, "stoch(T=1.0,min_p=0.005)")) return false;
            }
#endif
        }

        // 3) Phase D SAM K=63 Burst Lossless Parity Gate (T_b=8 & T_b=24, Greedy & Stochastic, exact vs Plain T=1!)
        if (sam_enabled_ && sam_max_k_ >= 7 && max_ctx_ >= 64) {
            auto check_sam_parity = [&](const nemo_sampler::SampleParamsDevice& sp_chk,
                                        bool is_greedy_chk, int burst_k, const char* tag) -> bool {
                const int total_steps = burst_k + 4;
                std::vector<int32_t> ref_seq_sam;
                reset_live_state_locked();
                int32_t tp = prefill_sequence_locked(prompt_ids, sp_chk, is_greedy_chk, /*use_pen=*/0);
                ref_seq_sam.push_back(tp);
                for (int s = 1; s < total_steps; ++s) {
                    tp = decode_step_t1_graphed_locked(tp, sp_chk, is_greedy_chk, /*use_pen=*/0);
                    ref_seq_sam.push_back(tp);
                }

                // Feed exact draft prefix with deliberate mismatch at mid-point to test partial commit + tail T=1!
                const int split_k = burst_k / 2;
                std::vector<int32_t> cands(static_cast<size_t>(burst_k));
                for (int i = 0; i < burst_k; ++i) {
                    cands[static_cast<size_t>(i)] = (i == split_k)
                        ? ((ref_seq_sam[static_cast<size_t>(i + 1)] + 1) % V_)
                        : ref_seq_sam[static_cast<size_t>(i + 1)];
                }

                reset_live_state_locked();
                int32_t anchor = prefill_sequence_locked(prompt_ids, sp_chk, is_greedy_chk, /*use_pen=*/0);
                std::vector<int32_t> sam_seq;
                sam_seq.push_back(anchor);

                int32_t emitted[nemo_sampler::kMaxSamTokens];
                int acc = 0;
                const int nc = sam_verify_burst_locked(
                    anchor, cands.data(), burst_k, sp_chk, is_greedy_chk, emitted, acc);
                if (acc != split_k || nc != split_k + 1) {
                    err_out = std::string("SAM burst ") + tag + " unexpected acc=" + std::to_string(acc) +
                              " expected=" + std::to_string(split_k);
                    return false;
                }
                for (int i = 0; i < nc; ++i) sam_seq.push_back(emitted[i]);
                anchor = emitted[nc - 1];

                // Second burst with 100% match across remaining steps to validate post-commit GDP+NoPE state!
                const int rem_k = total_steps - static_cast<int>(sam_seq.size());
                if (rem_k >= 2) {
                    std::vector<int32_t> cands2(static_cast<size_t>(rem_k));
                    for (int i = 0; i < rem_k; ++i) {
                        cands2[static_cast<size_t>(i)] = ref_seq_sam[sam_seq.size() + static_cast<size_t>(i)];
                    }
                    int acc2 = 0;
                    const int nc2 = sam_verify_burst_locked(
                        anchor, cands2.data(), rem_k - 1, sp_chk, is_greedy_chk, emitted, acc2);
                    for (int i = 0; i < nc2 && static_cast<int>(sam_seq.size()) < total_steps; ++i) {
                        sam_seq.push_back(emitted[i]);
                    }
                    anchor = emitted[nc2 - 1];
                }
                while (static_cast<int>(sam_seq.size()) < total_steps) {
                    anchor = decode_step_t1_graphed_locked(anchor, sp_chk, is_greedy_chk, /*use_pen=*/0);
                    sam_seq.push_back(anchor);
                }
                for (int i = 0; i < total_steps; ++i) {
                    if (sam_seq[static_cast<size_t>(i)] != ref_seq_sam[static_cast<size_t>(i)]) {
                        err_out = std::string("SAM burst ") + tag + " parity mismatch at step " + std::to_string(i) +
                                  " (plain=" + std::to_string(ref_seq_sam[static_cast<size_t>(i)]) +
                                  ", sam=" + std::to_string(sam_seq[static_cast<size_t>(i)]) + ")";
                        return false;
                    }
                }
                return true;
            };

            if (!check_sam_parity(sp, /*is_greedy_chk=*/true, 7, "greedy-b8")) return false;
            if (sam_max_k_ >= 31 && max_ctx_ >= 64) {
                if (!check_sam_parity(sp, /*is_greedy_chk=*/true, 31, "greedy-b32")) return false;
            }
            nemo_sampler::SampleParamsDevice sp_sam_stoch{};
            sp_sam_stoch.top_k       = nemo_sampler::kMaxTopK;
            sp_sam_stoch.temperature = 1.0f;
            sp_sam_stoch.top_p       = 1.0f;
            sp_sam_stoch.min_p       = 0.005f;
            sp_sam_stoch.seed        = 0x12345678ULL;
            if (!check_sam_parity(sp_sam_stoch, /*is_greedy_chk=*/false, 7, "stoch-b8")) return false;
        }

        // Reset clean state after determinism check
        live_tokens_.clear();
        live_valid_ = false;
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        if (session_sam_) session_sam_->reset();
        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
        return true;
    }

private:
    // Config & interfaces
    ServerConfig                         cfg_;
    std::shared_ptr<ITokenizer>          tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    ParsedModelMeta                      meta_;
    ModelShape                           shape_;
    RunnerInfo                           info_;
    LiveTelemetryHooks                   hooks_;
    std::mutex                           mu_;

    // Architecture dimensions
    KvMode kv_mode_ = KvMode::K8V8;
    bool   use_fp8_dsa_ = true;
    int    n_layers_ = 40;
    int    H_ = 3072;
    int    V_ = 262144;
    int    hc_count_ = 3;
    float  wide_max_forget_ = 0.1f;
    float  relu2_clamp_scale_ = 16.0f;
    float  rms_norm_eps_ = 1e-5f;
    float  dsa_norm_eps_ = 1e-6f;
    int    gdp_h_ = 24, gdp_dk_ = 128, gdp_dv_ = 64, gdp_p_ = 3;
    int    gdp_dq_ = 3072, gdp_dk_tot_ = 9216, gdp_dv_tot_ = 4608, gdp_d_tot_ = 16896;
    int    qsa_hq_ = 16, qsa_hkv_ = 1, qsa_d_ = 256;
    int    idx_h_ = 4, idx_d_ = 128, idx_budget_ = 2048;
    int    E_ = 512, top_k_ = 10, latent_dim_ = 768, moe_inter_ = 4096, shared_inter_ = 4096, dense_inter_ = 12288;
    float  moe_routed_scale_ = 3.16f;
    int    n_gdp_layers_ = 0, n_qsa_layers_ = 0, n_moe_layers_ = 0;
    int    max_ctx_ = 65536;
    int    num_kv_pages_ = 128;
    int    prefill_chunk_ = 512;
    bool   prefill_chunk_explicit_ = false;
    bool   sam_enabled_ = true;
    int    sam_max_k_ = 63;
    int    sam_min_match_ = 6;
    int    dsa_score_batch_ = 16;
    size_t dsa_score_buf_floats_ = 0;
    double boot_ms_ = 0.0;
    std::string gpu_name_;

    // EOS & answer_room state
    std::vector<int32_t> eos_ids_;
    bool                 supports_think_ = false;
    std::string          think_close_tag_;
    int32_t              think_end_tok_ = -1;
    std::string          answer_room_mode_ = "auto";
    std::string          think_wrap_str_;
    std::vector<int32_t> think_wrap_raw_ids_;

    // CUDA streams, events, arenas
    cudaStream_t st_main_   = nullptr;
    cudaStream_t st_moe_    = nullptr;
    cudaStream_t st_dsa_    = nullptr;
    cudaStream_t st_rtr_    = nullptr;
    cudaStream_t st_if_cap_ = nullptr;
    cudaStream_t st_snap_   = nullptr;
    cudaEvent_t  ev_done_          = nullptr;
    cudaEvent_t  ev_fork_          = nullptr;
    cudaEvent_t  ev_join_          = nullptr;
    cudaEvent_t  ev_dsa_fork_      = nullptr;
    cudaEvent_t  ev_dsa_join_      = nullptr;
    cudaEvent_t  ev_rtr_fork_      = nullptr;
    cudaEvent_t  ev_rtr_join_      = nullptr;
    cudaEvent_t  ev_commit_fork_   = nullptr;
    cudaEvent_t  ev_commit_join_   = nullptr;
    cudaEvent_t  ev_snap_start_    = nullptr;
    cudaEvent_t  ev_snap_gdp_done_ = nullptr;
    cudaEvent_t  ev_snap_all_done_ = nullptr;
    bool         snap_in_flight_      = false;
    bool         snap_phase2_pending_ = false;
    PinnedHostBuf snap_pool_buf_;
    PinnedHostBuf snap_small_pool_buf_;
    std::unique_ptr<StaticVramArena> weight_arena_;
    std::unique_ptr<StaticVramArena> drafter_weight_arena_;
    std::unique_ptr<StaticVramArena> runtime_arena_;

    // Target weights
    const __nv_bfloat16*         d_embed_w_ = nullptr;
    const float*                 d_readout_logit_ = nullptr;
    const float*                 d_final_norm_w_ = nullptr;
    Exl3LinearW                  lm_head_{};
    std::vector<NemoChonkLayerW> layers_;

    // DFlash-2 drafter weights & config
    bool                       drafter_enabled_ = false;
    bool                       use_tree_dflash_ = false;
    int                        dflash_tree_verify_size_ = 16;
    int                        dflash_tree_max_depth_ = 0;
    int                        dflash_tree_max_width_ = 6;
    float                      dflash_tree_tau_ = 1.0f;
    int                        dflash_tree_ingest_cap_ = 16;
    DFlash2Config              dflash_cfg_{};
    DFlash2LinearW             dflash_fc_{};
    const float*               dflash_hidden_norm_ = nullptr;
    const float*               dflash_final_norm_ = nullptr;
    std::vector<DFlash2LayerW> dflash_layers_;
    const __nv_bfloat16*       dflash_sel_hidden_proj_ = nullptr;
    const __nv_bfloat16*       dflash_sel_pred_cb_ = nullptr;
    const __nv_bfloat16*       dflash_sel_succ_cb_ = nullptr;
    const uint64_t*            dflash_draft_head_q4_ = nullptr;
    const uint8_t*             dflash_draft_head_s1_ = nullptr;
    const float*               dflash_draft_head_s2_ = nullptr;
    const int32_t*             dflash_draft_head_vocab_ids_ = nullptr;

    // Live GPU state & workspaces
    int                          cur_pos_ = 0;
    std::vector<GdpLayerState>   gdp_state_;
    std::vector<QsaKvLayerState> qsa_kv_;
    float**                      d_gdp_S_live_ptrs_ = nullptr;
    float**                      d_gdp_S_snap_ptrs_ = nullptr;
    __nv_bfloat16**              d_gdp_conv_live_ptrs_ = nullptr;
    __nv_bfloat16**              d_gdp_conv_snap_ptrs_ = nullptr;
    int32_t*                     d_page_table_ = nullptr;

    int32_t* d_tok_in_ = nullptr;
    int32_t* d_pos_ids_ = nullptr;
    float*   d_streams_ = nullptr;
    __half*  d_x_norm_ = nullptr;
    __half*  d_alt_resid_ = nullptr;
    __half*  d_attn_out_ = nullptr;
    __half*  d_ffn_out_ = nullptr;
    __half*  d_shared_out_ = nullptr;

    __half* d_gdp_q_raw_ = nullptr;
    __half* d_gdp_k_raw_ = nullptr;
    __half* d_gdp_v_raw_ = nullptr;
    float*  d_gdp_q_conv_ = nullptr;
    float*  d_gdp_k_conv_ = nullptr;
    float*  d_gdp_v_conv_ = nullptr;
    __half* d_gdp_z_ = nullptr;
    __half* d_gdp_b_ = nullptr;
    __half* d_gdp_a_ = nullptr;
    __half* d_gdp_o_in_ = nullptr;
    void*   d_gdp_ws_ = nullptr;
    size_t  gdp_ws_bytes_ = 0;

    __half*  d_qsa_q_ = nullptr;
    __half*  d_qsa_k_ = nullptr;
    __half*  d_qsa_v_ = nullptr;
    __half*  d_qsa_o_ = nullptr;
    __half*  d_qsa_q_pad_ = nullptr;
    __half*  d_qsa_o_pad_ = nullptr;
    void*    d_qsa_dec_scratch_ = nullptr;
    size_t   qsa_dec_scratch_bytes_ = 0;
    __half*  d_idx_x_ = nullptr;
    __half*  d_idx_q_ = nullptr;
    __half*  d_idx_k_raw_ = nullptr;
    __half*  d_idx_w_ = nullptr;
    float*   d_dsa_scores_ = nullptr;
    int32_t* d_dsa_topk_ = nullptr;

    __half*  d_dense_inter_ = nullptr;
    void*    d_router_ws_ = nullptr;
    size_t   router_ws_bytes_ = 0;
    int32_t* d_moe_raw_exp_ = nullptr;
    float*   d_moe_raw_w_ = nullptr;
    int32_t* d_moe_U_active_ = nullptr;
    int32_t* d_moe_active_exp_ = nullptr;
    int32_t* d_moe_tok_offsets_ = nullptr;
    int32_t* d_moe_tok_ids_ = nullptr;
    float*   d_moe_tok_w_ = nullptr;
    int32_t* d_moe_tok_slot_map_ = nullptr;
    int32_t* d_iota_slots_ = nullptr;
    __half*  d_moe_lat_in_ = nullptr;
    __half*  d_moe_lat_out_ = nullptr;
    __half*  d_moe_w2_xhad_ = nullptr;
    int      moe_w2_xhad_slots_ = 0;
    __half*  d_moe_w1_out_ = nullptr;
    __half*  d_moe_w2_out_ = nullptr;
    float*   d_moe_w1_row_amax_ = nullptr;

    void*   d_exl3_ws_ = nullptr;
    size_t  exl3_ws_bytes_ = 0;
    void*   d_exl3_ws_moe_ = nullptr;
    size_t  exl3_ws_moe_bytes_ = 0;

    float*                                d_logits_ = nullptr;
    float*                                d_samp_blk_val_ = nullptr;
    int32_t*                              d_samp_blk_idx_ = nullptr;
    int32_t*                              d_out_tok_ = nullptr;
    int32_t*                              d_token_counts_ = nullptr;
    nemo_sampler::SampleParamsDevice*     d_sp_ = nullptr;
    nemo_sampler::WhileControlDevice*     d_while_ctrl_ = nullptr;
    nemo_sampler::SpecWhileControlDevice* d_spec_ctrl_ = nullptr;
    int32_t*                              d_use_pen_ = nullptr;
    int32_t*                              d_anchor_tok_ = nullptr;
    int32_t*                              d_anchor_pos_ = nullptr;
    int32_t*                              d_acc_idx_ = nullptr;
    float*                                d_draft_temp_ = nullptr;
    uint64_t*                             d_draft_seed_ = nullptr;
    float*                                d_tree_tau_   = nullptr;

    // DFlash-2 runtime buffers
    std::vector<__nv_bfloat16*> dflash_k_rings_;
    std::vector<__nv_bfloat16*> dflash_v_rings_;
    __nv_bfloat16*              d_tap_buf_ = nullptr;
    __nv_bfloat16*              d_ctx_proj_ = nullptr;
    __nv_bfloat16*              d_ctx_kv_ = nullptr;
    int32_t*                    d_draft_in_tok_ = nullptr;
    int32_t*                    d_draft_pos_ids_ = nullptr;
    int32_t*                    d_draft_out_tok_ = nullptr;
    __nv_bfloat16*              d_draft_h_ = nullptr;
    __nv_bfloat16*              d_draft_norm_ = nullptr;
    __nv_bfloat16*              d_draft_conv_out_ = nullptr;
    __nv_bfloat16*              d_draft_delta_ = nullptr;
    __nv_bfloat16*              d_draft_qkv_ = nullptr;
    __nv_bfloat16*              d_draft_q_ = nullptr;
    __nv_bfloat16*              d_draft_k_ = nullptr;
    __nv_bfloat16*              d_draft_v_ = nullptr;
    __nv_bfloat16*              d_draft_attn_out_ = nullptr;
    __nv_bfloat16*              d_draft_gu_ = nullptr;
    __nv_bfloat16*              d_draft_act_ = nullptr;
    __nv_bfloat16*              d_draft_sub_out_ = nullptr;
    __nv_bfloat16*              d_sel_z_ = nullptr;
    float*                      d_sel_blk_val_ = nullptr;
    int32_t*                    d_sel_blk_idx_ = nullptr;
    float*                      d_sel_cand_unary_ = nullptr;
    int32_t*                    d_sel_cand_ids_ = nullptr;

    // Wave N4 Tree-DFlash2 device state & commit caches
    float*                                                     d_gdp_fork_stack_ = nullptr;
    void*                                                      d_gdp_commit_cache_raw_ = nullptr;
    kernels::nemochonk::GdpTreeCommitCache<float, __nv_bfloat16> gdp_commit_cache_{};
    void*                                                      d_gdp_sam_commit_cache_raw_ = nullptr;
    kernels::nemochonk::GdpTreeCommitCache<float, __nv_bfloat16> gdp_sam_commit_cache_{};
    __half**                                                   d_qsa_K_f16_ptrs_ = nullptr;
    __half**                                                   d_qsa_V_f16_ptrs_ = nullptr;
    int8_t**                                                   d_qsa_K_i8_ptrs_ = nullptr;
    int8_t**                                                   d_qsa_V_i8_ptrs_ = nullptr;
    uint8_t**                                                  d_qsa_K_u4_ptrs_ = nullptr;
    uint8_t**                                                  d_qsa_V_u4_ptrs_ = nullptr;
    float**                                                    d_qsa_K_sc_ptrs_ = nullptr;
    float**                                                    d_qsa_V_sc_ptrs_ = nullptr;
    uint8_t**                                                  d_qsa_K_idx_fp8_ptrs_ = nullptr;
    uint8_t**                                                  d_qsa_K_idx_ue8_ptrs_ = nullptr;
    __half**                                                   d_qsa_K_idx_f16_ptrs_ = nullptr;
    kernels::DFlash2TreePlanDevice*                            d_tree_plan_ = nullptr;
    int32_t*                                                   d_tree_win_path_ = nullptr;
    int32_t*                                                   d_tree_emit_tokens_ = nullptr;
    int32_t*                                                   d_tree_n_commit_ = nullptr;
    int32_t*                                                   d_tree_pre_anchor_pos_ = nullptr;
    __nv_bfloat16*                                             d_tap_compact_ = nullptr;
    kernels::DFlash2IngestTreeDesc                             dflash_ingest_tree_desc_{};

    // Zero-copy mapped host I/O
    nemo_sampler::MappedIoBlock*     h_mapped_io_ = nullptr;
    nemo_sampler::MappedIoBlock*     d_mapped_io_ = nullptr;
    nemo_sampler::WhileIoMapped*     h_while_io_ = nullptr;
    nemo_sampler::WhileIoMapped*     d_while_io_ = nullptr;
    nemo_sampler::SpecWhileIoMapped* h_spec_while_io_ = nullptr;
    nemo_sampler::SpecWhileIoMapped* d_spec_while_io_ = nullptr;

    // CUDA Graphs
    cudaGraph_t     g_dec_greedy_ = nullptr;
    cudaGraphExec_t g_dec_greedy_exec_ = nullptr;
    cudaGraph_t     g_dec_sample_ = nullptr;
    cudaGraphExec_t g_dec_sample_exec_ = nullptr;
    cudaGraph_t     g_while_greedy_ = nullptr;
    cudaGraphExec_t g_while_greedy_exec_ = nullptr;
    cudaGraph_t     g_while_sample_ = nullptr;
    cudaGraphExec_t g_while_sample_exec_ = nullptr;
    cudaGraph_t     g_spec_greedy_ = nullptr;
    cudaGraphExec_t g_spec_greedy_exec_ = nullptr;
    cudaGraph_t     g_spec_sample_ = nullptr;
    cudaGraphExec_t g_spec_sample_exec_ = nullptr;
    cudaGraph_t     g_spec_while_greedy_ = nullptr;
    cudaGraphExec_t g_spec_while_greedy_exec_ = nullptr;
    cudaGraph_t     g_spec_while_sample_ = nullptr;
    cudaGraphExec_t g_spec_while_sample_exec_ = nullptr;
    cudaGraph_t     g_sam_greedy_[nemo_sampler::kSamBuckets]{};
    cudaGraphExec_t g_sam_greedy_exec_[nemo_sampler::kSamBuckets]{};
    cudaGraph_t     g_sam_sample_[nemo_sampler::kSamBuckets]{};
    cudaGraphExec_t g_sam_sample_exec_[nemo_sampler::kSamBuckets]{};
    std::unique_ptr<SessionSam> session_sam_;
    std::thread                 bg_warmup_thread_;
    std::atomic<bool>           bg_warmup_stop_{false};

    // Prefix cache (live VRAM sequence + async pinned host snapshots)
    std::vector<int32_t>       live_tokens_;
    bool                       live_valid_ = false;
    bool                       live_has_logits_ = false;
    int32_t                    live_next_tok_ = 0;
    bool                       live_has_next_tok_ = false;
    std::deque<PrefixSnapshot> prefix_snaps_;
    size_t                     prefix_snaps_bytes_ = 0;
};

} // namespace

std::unique_ptr<IModelRunner> create_nemochonk_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<NemoChonkRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

} // namespace optc
