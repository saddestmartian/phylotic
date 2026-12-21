// NemoChonk-Nano-95B-A7B Pure C++20 Host Orchestration TU (`src/runners/nemochonk_runner.cpp`)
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
#include "optc/bayesian_spec_controller.hpp"
#include "optc/disk_kv_cache.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/runner_factory.hpp"
#include "optc/session_sam.hpp"
#include "optc/tokenizer.hpp"
#include "optc/vmm_kv_arena.hpp"

#include "nemochonk_launchers.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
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

// Wave 2B Lever #4: Per-layer CUDA VMM lazy physical backing for QSA KV & DSA pools
struct QsaVmmLayerArenas {
    VmmLazyKvArena k_data;
    VmmLazyKvArena v_data;
    VmmLazyKvArena k_scales;
    VmmLazyKvArena v_scales;
    VmmLazyKvArena k_idx;
    VmmLazyKvArena k_idx_scales;

    void reset() noexcept {
        k_data.reset();
        v_data.reset();
        k_scales.reset();
        v_scales.reset();
        k_idx.reset();
        k_idx_scales.reset();
    }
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
    size_t               used_bytes = 0;
    bool                 disk_persisted = false;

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
        use_vmm_kv_  = optc_nemo_env_flag("OPTC_VMM_KV", true);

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
        num_kv_pages_ = (max_ctx_ + nemo_launch::kKvPageSize - 1) / nemo_launch::kKvPageSize;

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
        std::unique_ptr<nemo_launch::OverlappedBootLoaderHandle, decltype(&nemo_launch::destroy_overlapped_boot_loader)>
            fast_loader(use_fast_boot ? nemo_launch::create_overlapped_boot_loader() : nullptr,
                        &nemo_launch::destroy_overlapped_boot_loader);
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
            nemo_launch::overlapped_boot_start_preread(fast_loader.get(), segs.data(), segs.size());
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
            nemo_launch::overlapped_boot_start_streaming(fast_loader.get(), d_dsts.data(), d_dsts.size());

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
            fb_stats = nemo_launch::overlapped_boot_wait_streaming(fast_loader.get());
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

        // Wave 2B Lever #3: Online Bayesian Speculation Controller + Short-Hit SAM K=4..15
        init_bayesian_spec_controller();

        // Wave 2B Lever #5: Persistent NVMe Disk KV Prefix Cache
        {
            uint64_t model_file_size = 0;
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cfg_.model_path, ec);
            if (!ec) model_file_size = static_cast<uint64_t>(sz);
            disk_model_fp_ = DiskKvCache::make_model_fingerprint(
                info_.model_id, info_.arch_family, model_file_size);
            disk_kv_mode_ = std::string(kv_mode_ == KvMode::K8V8 ? "k8v8" : (kv_mode_ == KvMode::K4V4 ? "k4v4" : "fp16"))
                          + (use_fp8_dsa_ ? "_fp8dsa" : "_fp16dsa")
                          + (drafter_enabled_ ? ("_df2_" + std::to_string(dflash_cfg_.n_layers) + "l") : "_nodf2");
            if (!cfg_.kv_cache_dir.empty()) {
                const uint64_t eff_gb = static_cast<uint64_t>(std::max<size_t>(1, cfg_.kv_cache_max_gb));
                disk_kv_cache_ = std::make_unique<DiskKvCache>(
                    std::filesystem::path(cfg_.kv_cache_dir), eff_gb * 1024ULL * 1024ULL * 1024ULL);
            }
        }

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
        size_t vmm_res_b = 0, vmm_com_b = 0;
        vmm_kv_stats_bytes(vmm_res_b, vmm_com_b);
        std::fprintf(stderr,
            "[nemochonk] Loaded %s (%dL: %d GDP + %d SparseMQA, %d MoE %dE top-%d, H=%d, V=%d) in %.1f ms | "
            "KV=%s/%s max_ctx=%d pf_chunk=%d | VMM=%s(res=%.0fMiB,com=%.0fMiB) BaySpec=%d(short=%d) DiskKV=%s | "
            "Drafter=%s | VRAM %.2f / %.2f GiB\n",
            info_.model_id.c_str(), n_layers_, n_gdp_layers_, n_qsa_layers_,
            n_moe_layers_, E_, top_k_, H_, V_, boot_ms_,
            (kv_mode_ == KvMode::K8V8 ? "K8V8" : (kv_mode_ == KvMode::K4V4 ? "K4V4" : "FP16")),
            dsa_tag, max_ctx_, prefill_chunk_,
            vmm_kv_active_ ? "ON" : (use_vmm_kv_ ? "FALLBACK" : "OFF"),
            static_cast<double>(vmm_res_b) / 1048576.0,
            static_cast<double>(vmm_com_b) / 1048576.0,
            bayesian_spec_.config().bayesian_enabled ? 1 : 0,
            bayesian_spec_.config().sam_short_hit_enabled ? 1 : 0,
            disk_kv_cache_ ? "ON" : "OFF",
            info_.drafter_label.c_str(),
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
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        qsa_vmm_.clear();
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
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "\"solospec_lora\":false,\"solospec_mode\":\"off\",\"solospec_attn_mode\":0,"
            "\"solospec_attn_mode_name\":\"row0_only\",\"solospec_litetree\":false,\"solospec_min_ctx\":2048,"
            "\"solospec_supertree\":false,\"solospec_supertree_depth\":3,"
            "\"drafter_v3\":false,\"drafter_dmtp\":false,\"drafter_dflash2\":%s,\"drafter_arch\":\"%s\","
            "\"spec_tree_size\":%d,\"sam_max_k\":%d,\"prefill_skip_head\":true,\"prefill_idx_group\":1,"
            "\"hc_nvfp4_2t_mask\":\"0x0\",\"loop_depth\":1,\"boot_ms\":%.1f,"
            "\"vmm_kv\":%s,\"bayesian_spec\":%s,\"sam_short_hit\":%s,\"disk_kv\":%s",
            drafter_enabled_ ? "true" : "false",
            drafter_enabled_ ? "nemochonk_dflash2" : "none",
            drafter_enabled_ ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) : 1,
            sam_enabled_ ? sam_max_k_ : 0,
            boot_ms_,
            vmm_kv_active_ ? "true" : "false",
            bayesian_spec_.config().bayesian_enabled ? "true" : "false",
            bayesian_spec_.config().sam_short_hit_enabled ? "true" : "false",
            disk_kv_cache_ ? "true" : "false");
        return std::string(buf);
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const double used_mib = static_cast<double>(tot_b - free_b) / 1048576.0;
        const double tot_mib  = static_cast<double>(tot_b) / 1048576.0;
        size_t vmm_res_b = 0, vmm_com_b = 0;
        vmm_kv_stats_bytes(vmm_res_b, vmm_com_b);
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"boot_ms\":%.1f,"
            "\"vmm_kv_active\":%s,\"vmm_kv_reserved_mib\":%.1f,\"vmm_kv_committed_mib\":%.1f,"
            "\"bayesian_spec_decisions\":%llu,\"bayesian_sam_short_rounds\":%llu,\"bayesian_sam_burst_rounds\":%llu,"
            "\"disk_kv_enabled\":%s,\"disk_kv_hits\":%llu,\"disk_kv_writes\":%llu",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            max_ctx_, used_mib, tot_mib, boot_ms_,
            vmm_kv_active_ ? "true" : "false",
            static_cast<double>(vmm_res_b) / 1048576.0,
            static_cast<double>(vmm_com_b) / 1048576.0,
            static_cast<unsigned long long>(bayesian_spec_.decision_count()),
            static_cast<unsigned long long>(bayesian_sam_short_rounds_),
            static_cast<unsigned long long>(bayesian_sam_burst_rounds_),
            disk_kv_cache_ ? "true" : "false",
            static_cast<unsigned long long>(disk_kv_hits_),
            static_cast<unsigned long long>(disk_kv_writes_));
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
        bayesian_spec_.reset();
        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
        trim_qsa_kv_vmm_locked(nemo_launch::kKvPageSize);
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
            for (int b = 0; b < nemo_launch::kSamBuckets; ++b) {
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

    size_t flush_prefix_cache_to_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        size_t flushed = 0;
        for (auto& snap : prefix_snaps_) {
            if (snap.prefix_len <= 0 || snap.tokens.empty() || !snap.buf.raw()) continue;
            const std::string pfx_hash = DiskKvCache::hash_tokens_hex(snap.tokens);
            std::error_code ec;
            const bool on_disk = snap.disk_persisted &&
                std::filesystem::exists(disk_kv_cache_->entry_path(disk_model_fp_, pfx_hash), ec);
            if (on_disk) {
                ++flushed;
                continue;
            }
            if (persist_snapshot_to_disk_locked(snap)) {
                ++flushed;
            }
        }
        return flushed;
    }

    size_t warm_prefix_cache_from_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        const size_t max_snap_ram = optc_nemo_prefix_snap_max_bytes();
        if (max_snap_ram == 0) return 0;

        const auto entries = disk_kv_cache_->list_entries(disk_model_fp_);
        size_t warmed = 0;
        std::vector<uint8_t> payload;
        for (const auto& entry : entries) {
            if (entry.kv_mode != disk_kv_mode_) continue;
            if (entry.token_count == 0 || entry.token_count >= static_cast<uint64_t>(max_ctx_)) continue;
            const int plen = static_cast<int>(entry.token_count);
            const size_t est_bytes = compute_snapshot_layout(plen, nullptr);
            if (est_bytes == 0 || est_bytes > max_snap_ram) continue;
            if (prefix_snaps_bytes_ + est_bytes > max_snap_ram) break;

            uint64_t tok_count = 0;
            uint32_t flags = 0;
            const DiskKvStatus st = disk_kv_cache_->get(
                disk_model_fp_, entry.prefix_hash_hex, disk_kv_mode_, payload, &tok_count, &flags);
            if (st != DiskKvStatus::kOk) continue;

            PrefixSnapshot snap{};
            if (!deserialize_prefix_snapshot_locked(payload, snap)) continue;
            bool dup = false;
            for (const auto& existing : prefix_snaps_) {
                if (existing.tokens == snap.tokens && existing.has_drafter == snap.has_drafter &&
                    existing.fp8_dsa == snap.fp8_dsa && existing.kv_mode == snap.kv_mode) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            prefix_snaps_bytes_ += snap.host_bytes;
            prefix_snaps_.push_back(std::move(snap));
            ++warmed;
        }
        return warmed;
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

    struct LocalUploadJob {
        uint64_t    file_offset = 0;
        uint64_t    nbytes      = 0;
        void*       device_dst  = nullptr;
        uint64_t    fnv1a_64    = 0;
        std::string name;
    };

    static void submit_bulk_upload(
        const OptcReader& rd, const std::vector<LocalUploadJob>& jobs,
        bool verify_checksum, cudaStream_t stream
    ) {
        std::vector<nemo_launch::TensorUploadJobPod> pods;
        pods.reserve(jobs.size());
        for (const auto& j : jobs) {
            pods.push_back(nemo_launch::TensorUploadJobPod{
                j.file_offset, j.nbytes, j.device_dst, j.fnv1a_64, j.name.c_str()
            });
        }
        nemo_launch::bulk_upload_tensors(rd, pods.data(), pods.size(), verify_checksum, stream);
    }

    template <typename T>
    T* queue_tensor(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<LocalUploadJob>& jobs,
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
        jobs.push_back(LocalUploadJob{e.data_offset, e.nbytes, dst, e.fnv1a_64, name});
        return static_cast<T*>(dst);
    }

    Exl3LinearW queue_exl3_linear(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<LocalUploadJob>& jobs,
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
        std::vector<LocalUploadJob>& jobs,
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
        std::vector<LocalUploadJob>& jobs,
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

        std::vector<LocalUploadJob> jobs;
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
            submit_bulk_upload(rd, jobs, optc_nemo_verify_checksum(), st_main_);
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
            dflash_cfg_.block_size < 2 || dflash_cfg_.block_size > nemo_launch::kDFlash2MaxBlockSize ||
            dflash_cfg_.selector_top_k < 1 || dflash_cfg_.selector_top_k > nemo_launch::kDFlash2MaxTopK32) {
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

        std::vector<LocalUploadJob> jobs;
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
            submit_bulk_upload(drd, jobs, optc_nemo_verify_checksum(), st_main_);
        }
        drafter_enabled_ = true;

        // Wave N4 Tree-DFlash2 activation control (`OPTC_NANO_DFLASH_TREE`: -1=auto, 0=linear, 1=tree)
        const bool has_selector = (dflash_sel_hidden_proj_ != nullptr &&
                                   dflash_sel_pred_cb_ != nullptr &&
                                   dflash_sel_succ_cb_ != nullptr);
        const int tree_mode = optc_nemo_dflash_tree_mode();
        const bool tree_geom_ok = has_selector && use_fp8_dsa_ &&
                                  (dflash_tree_verify_size_ >= 2) &&
                                  (dflash_tree_verify_size_ <= nemo_launch::kTreeDFlashMaxNodes);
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
        const size_t kv_slots = static_cast<size_t>(num_kv_pages_) * nemo_launch::kKvPageSize;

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
                    add_sz(nemo_launch::gdp_tree_fork_stack_bytes(B_verify_cfg, gdp_h_, gdp_dv_, gdp_dk_));
                }
                if (need_tree_gdp_commit) {
                    add_sz(nemo_launch::gdp_tree_commit_cache_bytes(
                        n_gdp_layers_, B_verify_cfg, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_));
                }
                if (need_sam_gdp_commit) {
                    add_sz(nemo_launch::gdp_tree_commit_cache_bytes(
                        n_gdp_layers_, sam_cap, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_));
                }
                if (drafter_enabled_ && !use_tree_dflash_) {
                    add_sz(static_cast<size_t>(n_gdp_layers_) * sizeof(float*));
                    add_sz(static_cast<size_t>(n_gdp_layers_) * sizeof(__nv_bfloat16*));
                }
            }

            // 2) Sparse MQA Paged KV + DSA K_idx_pages
            // Wave 2B Lever #4: When OPTC_VMM_KV=1, back per-layer QSA KV & DSA pools with lazy
            // VmmLazyKvArena (0 physical VRAM until committed on demand!); keep <2 MiB scale arrays
            // in runtime_arena_ to avoid 2 MiB VMM chunk rounding bloat.
            const size_t kv_data_bytes = (kv_mode_ == KvMode::FP16) ? (kv_slots * qsa_d_ * sizeof(__half))
                                       : (kv_mode_ == KvMode::K8V8) ? (kv_slots * qsa_d_ * sizeof(int8_t))
                                                                    : (kv_slots * (qsa_d_ / 2) * sizeof(uint8_t));
            const size_t kv_sc_bytes   = (kv_mode_ == KvMode::FP16) ? 0ULL : (kv_slots * sizeof(float));
            const size_t idx_data_bytes = use_fp8_dsa_ ? (kv_slots * idx_d_ * sizeof(uint8_t))
                                                       : (kv_slots * idx_d_ * sizeof(__half));
            const size_t idx_sc_bytes   = use_fp8_dsa_ ? (kv_slots * sizeof(uint8_t)) : 0ULL;
            const bool vmm_kv_scales  = use_vmm_kv_ && (kv_sc_bytes >= VmmLazyKvArena::kDefaultChunkBytes);
            const bool vmm_idx_scales = use_vmm_kv_ && (idx_sc_bytes >= VmmLazyKvArena::kDefaultChunkBytes);
            for (int q = 0; q < n_qsa_layers_; ++q) {
                if (!use_vmm_kv_) {
                    add_sz(kv_data_bytes);
                    add_sz(kv_data_bytes);
                    add_sz(idx_data_bytes);
                }
                if (kv_sc_bytes > 0 && !vmm_kv_scales) {
                    add_sz(kv_sc_bytes);
                    add_sz(kv_sc_bytes);
                }
                if (idx_sc_bytes > 0 && !vmm_idx_scales) {
                    add_sz(idx_sc_bytes);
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
            out_gdp_ws = nemo_launch::gdp_prefill_workspace_bytes(T_max, gdp_h_, gdp_dk_, gdp_dv_, gdp_p_);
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
                const int eff_splits_hi = std::min(64, nemo_launch::kNopeMqaDecodeSplits);
                out_qsa_dec = std::max(
                    nemo_launch::nope_mqa_decode_scratch_bytes(
                        4, 16, qsa_d_, nemo_launch::kNopeMqaDecodeSplits),
                    nemo_launch::nope_mqa_decode_scratch_bytes(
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
            out_rtr_ws = nemo_launch::nemochonk_router_workspace_bytes(T_max, E_);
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
            add_sz(static_cast<size_t>(out_logits_rows) * nemo_launch::kStage1Blocks * nemo_launch::kMaxTopK * sizeof(float));
            add_sz(static_cast<size_t>(out_logits_rows) * nemo_launch::kStage1Blocks * nemo_launch::kMaxTopK * sizeof(int32_t));
            add_sz(static_cast<size_t>(out_logits_rows) * sizeof(int32_t));
            add_sz(static_cast<size_t>(V_) * sizeof(int32_t));
            add_sz(sizeof(nemo_launch::SampleParamsDevice));
            add_sz(sizeof(nemo_launch::WhileControlDevice));
            add_sz(sizeof(nemo_launch::SpecWhileControlDevice));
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
                add_sz(static_cast<size_t>(B) * nemo_launch::kDFlash2TopKBlocks * nemo_launch::kDFlash2MaxTopK32 * sizeof(float));
                add_sz(static_cast<size_t>(B) * nemo_launch::kDFlash2TopKBlocks * nemo_launch::kDFlash2MaxTopK32 * sizeof(int32_t));
                add_sz(static_cast<size_t>(B) * nemo_launch::kDFlash2MaxTopK32 * sizeof(float));
                add_sz(static_cast<size_t>(B) * nemo_launch::kDFlash2MaxTopK32 * sizeof(int32_t));
                if (use_tree_dflash_) {
                    add_sz(sizeof(nemo_launch::DFlash2TreePlanDevice));
                    add_sz(static_cast<size_t>(nemo_launch::kTreeDFlashMaxNodes) * sizeof(int32_t));
                    add_sz(static_cast<size_t>(nemo_launch::kTreeDFlashMaxNodes) * sizeof(int32_t));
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
                const size_t fork_bytes = nemo_launch::gdp_tree_fork_stack_bytes(B_verify_cfg, gdp_h_, gdp_dv_, gdp_dk_);
                d_gdp_fork_stack_ = reinterpret_cast<float*>(runtime_arena_->alloc(fork_bytes));
            }
            if (need_tree_gdp_commit) {
                const size_t cc_bytes = nemo_launch::gdp_tree_commit_cache_bytes(
                    n_gdp_layers_, B_verify_cfg, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
                d_gdp_commit_cache_raw_ = runtime_arena_->alloc(cc_bytes);
                gdp_commit_cache_ = nemo_launch::gdp_tree_bind_commit_cache(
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
        qsa_vmm_.clear();
        vmm_kv_active_ = false;
        vmm_committed_slots_ = 0;
        if (use_vmm_kv_ && n_qsa_layers_ > 0) {
            const size_t kv_data_bytes = (kv_mode_ == KvMode::FP16) ? (kv_slots * qsa_d_ * sizeof(__half))
                                       : (kv_mode_ == KvMode::K8V8) ? (kv_slots * qsa_d_ * sizeof(int8_t))
                                                                    : (kv_slots * (qsa_d_ / 2) * sizeof(uint8_t));
            const size_t kv_sc_bytes   = (kv_mode_ == KvMode::FP16) ? 0ULL : (kv_slots * sizeof(float));
            const size_t idx_data_bytes = use_fp8_dsa_ ? (kv_slots * idx_d_ * sizeof(uint8_t))
                                                       : (kv_slots * idx_d_ * sizeof(__half));
            const size_t idx_sc_bytes   = use_fp8_dsa_ ? (kv_slots * sizeof(uint8_t)) : 0ULL;
            const bool vmm_kv_scales  = (kv_sc_bytes >= VmmLazyKvArena::kDefaultChunkBytes);
            const bool vmm_idx_scales = (idx_sc_bytes >= VmmLazyKvArena::kDefaultChunkBytes);

            qsa_vmm_.resize(static_cast<size_t>(n_qsa_layers_));
            auto reserve_vmm = [&](VmmLazyKvArena& a, size_t bytes, const char* tag) {
                if (!a.reserve(bytes, /*device=*/0)) {
                    throw std::runtime_error(
                        std::string("NemoChonkRunner VMM reserve failed (") + tag + "): " + a.last_error());
                }
                if (a.is_vmm_active()) vmm_kv_active_ = true;
            };

            for (int q = 0; q < n_qsa_layers_; ++q) {
                QsaKvLayerState& kv   = qsa_kv_[static_cast<size_t>(q)];
                QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
                reserve_vmm(va.k_data, kv_data_bytes, "K_pages");
                reserve_vmm(va.v_data, kv_data_bytes, "V_pages");
                if (kv_mode_ == KvMode::FP16) {
                    kv.K_pages_f16 = va.k_data.data_as<__half>();
                    kv.V_pages_f16 = va.v_data.data_as<__half>();
                } else if (kv_mode_ == KvMode::K8V8) {
                    kv.K_pages_i8 = va.k_data.data_as<int8_t>();
                    kv.V_pages_i8 = va.v_data.data_as<int8_t>();
                } else {
                    kv.K_pages_u4 = va.k_data.data_as<uint8_t>();
                    kv.V_pages_u4 = va.v_data.data_as<uint8_t>();
                }
                if (kv_sc_bytes > 0) {
                    if (vmm_kv_scales) {
                        reserve_vmm(va.k_scales, kv_sc_bytes, "K_scales");
                        reserve_vmm(va.v_scales, kv_sc_bytes, "V_scales");
                        kv.K_scales = va.k_scales.data_as<float>();
                        kv.V_scales = va.v_scales.data_as<float>();
                    } else {
                        kv.K_scales = runtime_arena_->alloc_typed<float>(kv_slots);
                        kv.V_scales = runtime_arena_->alloc_typed<float>(kv_slots);
                    }
                }
                reserve_vmm(va.k_idx, idx_data_bytes, "K_idx");
                if (use_fp8_dsa_) {
                    kv.K_idx_pages_fp8 = va.k_idx.data_as<uint8_t>();
                    if (vmm_idx_scales) {
                        reserve_vmm(va.k_idx_scales, idx_sc_bytes, "K_idx_scales");
                        kv.K_idx_scales_ue8m0 = va.k_idx_scales.data_as<uint8_t>();
                    } else {
                        kv.K_idx_scales_ue8m0 = runtime_arena_->alloc_typed<uint8_t>(kv_slots);
                    }
                    kv.K_idx_pages = nullptr;
                } else {
                    kv.K_idx_pages        = va.k_idx.data_as<__half>();
                    kv.K_idx_pages_fp8    = nullptr;
                    kv.K_idx_scales_ue8m0 = nullptr;
                }
            }
        } else {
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
        nemo_launch::launch_fill_iota(d_iota_slots_, max_slots, st_main_);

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
        d_samp_blk_val_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(logits_rows) * nemo_launch::kStage1Blocks * nemo_launch::kMaxTopK);
        d_samp_blk_idx_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(logits_rows) * nemo_launch::kStage1Blocks * nemo_launch::kMaxTopK);
        d_out_tok_      = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(logits_rows));
        d_token_counts_ = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(V_));
        d_sp_           = runtime_arena_->alloc_typed<nemo_launch::SampleParamsDevice>(1);
        d_while_ctrl_   = runtime_arena_->alloc_typed<nemo_launch::WhileControlDevice>(1);
        d_spec_ctrl_    = runtime_arena_->alloc_typed<nemo_launch::SpecWhileControlDevice>(1);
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
            d_sel_blk_val_   = runtime_arena_->alloc_typed<float>(static_cast<size_t>(B) * nemo_launch::kDFlash2TopKBlocks * nemo_launch::kDFlash2MaxTopK32);
            d_sel_blk_idx_   = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B) * nemo_launch::kDFlash2TopKBlocks * nemo_launch::kDFlash2MaxTopK32);
            d_sel_cand_unary_= runtime_arena_->alloc_typed<float>(static_cast<size_t>(B) * nemo_launch::kDFlash2MaxTopK32);
            d_sel_cand_ids_  = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(B) * nemo_launch::kDFlash2MaxTopK32);
            if (use_tree_dflash_) {
                d_tree_plan_           = runtime_arena_->alloc_typed<nemo_launch::DFlash2TreePlanDevice>(1);
                d_tree_win_path_       = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(nemo_launch::kTreeDFlashMaxNodes));
                d_tree_emit_tokens_    = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(nemo_launch::kTreeDFlashMaxNodes));
                d_tree_n_commit_       = runtime_arena_->alloc_typed<int32_t>(1);
                d_tree_pre_anchor_pos_ = runtime_arena_->alloc_typed<int32_t>(1);
                d_tap_compact_         = runtime_arena_->alloc_typed<__nv_bfloat16>(
                    static_cast<size_t>(dflash_tree_ingest_cap_) * n_taps * H_);

                // Pre-bind descriptor for one-call post-epilogue `launch_dflash2_ingest_ctx_kv_tree`
                dflash_ingest_tree_desc_ = nemo_launch::DFlash2IngestTreeDesc{};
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
            const size_t sam_cc_bytes = nemo_launch::gdp_tree_commit_cache_bytes(
                n_gdp_layers_, sam_cap, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
            d_gdp_sam_commit_cache_raw_ = runtime_arena_->alloc(sam_cc_bytes);
            gdp_sam_commit_cache_ = nemo_launch::gdp_tree_bind_commit_cache(
                d_gdp_sam_commit_cache_raw_, n_gdp_layers_, sam_cap, gdp_h_, gdp_d_tot_, gdp_p_, gdp_dk_, gdp_dv_);
        }

        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
    }

    // Wave 2B Lever #4: Lazily commit 2 MiB-aligned physical VRAM for QSA KV pages [0..needed_slots)
    // Fast-path O(1) no-op once committed >= needed_pages * kKvPageSize.
    void ensure_qsa_kv_committed_locked(int needed_slots) {
        if (!use_vmm_kv_ || qsa_vmm_.empty() || n_qsa_layers_ <= 0) return;
        const int clamped_slots = std::max(1, std::min(needed_slots, max_ctx_));
        const int needed_pages  = std::min(
            num_kv_pages_,
            (clamped_slots + nemo_launch::kKvPageSize - 1) / nemo_launch::kKvPageSize);
        const int aligned_slots = needed_pages * nemo_launch::kKvPageSize;
        if (aligned_slots <= vmm_committed_slots_) return;

        const size_t n = static_cast<size_t>(aligned_slots);
        const size_t kv_bytes = (kv_mode_ == KvMode::FP16) ? (n * qsa_d_ * sizeof(__half))
                              : (kv_mode_ == KvMode::K8V8) ? (n * qsa_d_ * sizeof(int8_t))
                                                           : (n * (qsa_d_ / 2) * sizeof(uint8_t));
        const size_t sc_bytes  = (kv_mode_ == KvMode::FP16) ? 0ULL : (n * sizeof(float));
        const size_t idx_bytes = use_fp8_dsa_ ? (n * idx_d_ * sizeof(uint8_t))
                                              : (n * idx_d_ * sizeof(__half));
        const size_t idx_sc_bytes = use_fp8_dsa_ ? (n * sizeof(uint8_t)) : 0ULL;

        auto commit_one = [](VmmLazyKvArena& a, size_t bytes, const char* tag) {
            if (!a.is_valid() || bytes == 0) return;
            if (!a.ensure_committed(bytes)) {
                throw std::runtime_error(
                    std::string("NemoChonkRunner VMM commit failed (") + tag + "): " + a.last_error());
            }
        };

        for (int q = 0; q < n_qsa_layers_; ++q) {
            QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            commit_one(va.k_data,       kv_bytes,     "K_pages");
            commit_one(va.v_data,       kv_bytes,     "V_pages");
            commit_one(va.k_scales,     sc_bytes,     "K_scales");
            commit_one(va.v_scales,     sc_bytes,     "V_scales");
            commit_one(va.k_idx,        idx_bytes,    "K_idx");
            commit_one(va.k_idx_scales, idx_sc_bytes, "K_idx_scales");
        }
        vmm_committed_slots_ = aligned_slots;
    }

    // Release trailing physical VMM segments above `keep_slots` (caller must sync streams first!).
    void trim_qsa_kv_vmm_locked(int keep_slots) {
        if (!use_vmm_kv_ || qsa_vmm_.empty() || n_qsa_layers_ <= 0) return;
        const int clamped = std::max(nemo_launch::kKvPageSize, std::min(keep_slots, max_ctx_));
        const int pages   = std::min(
            num_kv_pages_,
            (clamped + nemo_launch::kKvPageSize - 1) / nemo_launch::kKvPageSize);
        const size_t n = static_cast<size_t>(pages) * nemo_launch::kKvPageSize;
        const size_t kv_bytes = (kv_mode_ == KvMode::FP16) ? (n * qsa_d_ * sizeof(__half))
                              : (kv_mode_ == KvMode::K8V8) ? (n * qsa_d_ * sizeof(int8_t))
                                                           : (n * (qsa_d_ / 2) * sizeof(uint8_t));
        const size_t sc_bytes  = (kv_mode_ == KvMode::FP16) ? 0ULL : (n * sizeof(float));
        const size_t idx_bytes = use_fp8_dsa_ ? (n * idx_d_ * sizeof(uint8_t))
                                              : (n * idx_d_ * sizeof(__half));
        const size_t idx_sc_bytes = use_fp8_dsa_ ? (n * sizeof(uint8_t)) : 0ULL;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            if (va.k_data.is_valid())       (void)va.k_data.trim_to(kv_bytes);
            if (va.v_data.is_valid())       (void)va.v_data.trim_to(kv_bytes);
            if (va.k_scales.is_valid())     (void)va.k_scales.trim_to(sc_bytes);
            if (va.v_scales.is_valid())     (void)va.v_scales.trim_to(sc_bytes);
            if (va.k_idx.is_valid())        (void)va.k_idx.trim_to(idx_bytes);
            if (va.k_idx_scales.is_valid()) (void)va.k_idx_scales.trim_to(idx_sc_bytes);
        }
        vmm_committed_slots_ = 0;
    }

    void vmm_kv_stats_bytes(size_t& reserved_out, size_t& committed_out) const noexcept {
        reserved_out = 0;
        committed_out = 0;
        auto acc = [&](const VmmLazyKvArena& a) {
            if (!a.is_valid()) return;
            reserved_out  += a.reserved_bytes();
            committed_out += a.committed_bytes();
        };
        for (const auto& va : qsa_vmm_) {
            acc(va.k_data);
            acc(va.v_data);
            acc(va.k_scales);
            acc(va.v_scales);
            acc(va.k_idx);
            acc(va.k_idx_scales);
        }
    }

    // Wave 2B Lever #3: Configure Online Bayesian Speculation Controller for NemoChonk geometry
    void init_bayesian_spec_controller() {
        BayesianSpecConfig bcfg = BayesianSpecConfig::from_env();
        const int dflash_k = drafter_enabled_
            ? std::max(1, (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) - 1)
            : 0;
        if (dflash_k > 0) {
            bcfg.drafter_widths = {dflash_k};
            bcfg.default_static_drafter_width = dflash_k;
        } else {
            bcfg.drafter_widths.clear();
            bcfg.default_static_drafter_width = 0;
        }
        bcfg.sam_short_min_k         = drafter_enabled_ ? 4 : 2;
        bcfg.sam_short_max_k         = std::min(15, std::max(bcfg.sam_short_min_k, sam_max_k_));
        bcfg.sam_burst_min_k         = 16;
        bcfg.sam_burst_max_k         = std::min(63, std::max(16, sam_max_k_));
        bcfg.sam_short_min_match_len = (drafter_enabled_ && !cfg_.sam_min_match_explicit)
            ? bcfg.sam_strong_match_len
            : sam_min_match_;
        bcfg.sam_burst_min_match_len = (drafter_enabled_ && !cfg_.sam_min_match_explicit)
            ? std::max(sam_min_match_, 10)
            : sam_min_match_;
        // Calibrated NemoChonk-95B initial latency priors (adapted online via EWMA!)
        bcfg.base_verify_ms     = 10.50;
        bcfg.verify_per_tok_ms  = 0.25;
        bcfg.drafter_fixed_ms   = 1.80;
        bcfg.drafter_per_tok_ms = 0.05;
        bcfg.sam_fixed_ms       = 0.00;
        bcfg.sam_per_tok_ms     = 0.00;
        bayesian_spec_.set_config(bcfg);
        bayesian_spec_.reset();
    }

    // Side-effect-free read-only check matching `BayesianSpecController::select_action` criteria
    // so mid-chunk SPEC_WHILE / WHILE polling NEVER mutates `decision_steps_` or interrupts prose!
    bool bayesian_would_prefer_sam_const(
        bool is_sampled,
        bool drafter_avail,
        int sam_avail_k,
        int sam_match_len,
        int budget
    ) const noexcept {
        const auto& bcfg = bayesian_spec_.config();
        if (!bcfg.bayesian_enabled || budget <= 0) return false;

        double baseline_score = 1.0 / bayesian_spec_.estimated_latency_ms(SpecActionKind::PLAIN, 0);
        double best_drafter_score = 0.0;
        int best_drafter_k = 0;
        if (drafter_avail) {
            for (int raw_b : bcfg.drafter_widths) {
                const int k = std::min(raw_b, budget);
                if (k <= 0) continue;
                const double etok = bayesian_spec_.expected_tokens(
                    SpecSource::DRAFTER, k, is_sampled, 0, nullptr, 0, nullptr, false);
                const double lat = bayesian_spec_.estimated_latency_ms(SpecActionKind::DRAFTER, k);
                const double sc = etok / lat;
                if (sc > best_drafter_score) {
                    best_drafter_score = sc;
                    best_drafter_k = k;
                }
            }
        }
        if (best_drafter_k > 0 && best_drafter_score > baseline_score) {
            baseline_score = best_drafter_score;
        }

        if (bcfg.sam_short_hit_enabled &&
            sam_avail_k >= bcfg.sam_short_min_k &&
            sam_match_len >= bcfg.sam_short_min_match_len &&
            budget >= bcfg.sam_short_min_k) {
            const int k_hi = std::min({bcfg.sam_short_max_k, sam_avail_k, budget, BayesianSpecController::kMaxSlots});
            const double slot0_mean = bayesian_spec_.slot_posterior_mean(
                SpecSource::SAM_SHORT, 0, is_sampled, sam_match_len);
            double best_ss = 0.0;
            for (int k = bcfg.sam_short_min_k; k <= k_hi; ++k) {
                const double etok = bayesian_spec_.expected_tokens(
                    SpecSource::SAM_SHORT, k, is_sampled, sam_match_len, nullptr, 0, nullptr, true);
                const double lat = bayesian_spec_.estimated_latency_ms(SpecActionKind::SAM_SHORT, k);
                best_ss = std::max(best_ss, etok / lat);
            }
            const double req_floor = (best_drafter_k > 0)
                ? best_drafter_score * (1.0 + bcfg.sam_short_hysteresis_margin)
                : baseline_score * (1.0 + bcfg.sam_short_hysteresis_margin);
            if (slot0_mean >= bcfg.sam_short_min_post_mean &&
                best_ss > req_floor && best_ss > baseline_score) {
                return true;
            }
        }

        if (sam_avail_k >= bcfg.sam_burst_min_k &&
            sam_match_len >= bcfg.sam_burst_min_match_len &&
            budget >= bcfg.sam_burst_min_k) {
            const int k_hi = std::min({bcfg.sam_burst_max_k, sam_avail_k, budget, BayesianSpecController::kMaxSlots});
            double best_sb = 0.0;
            for (int k = bcfg.sam_burst_min_k; k <= k_hi; ++k) {
                const double etok = bayesian_spec_.expected_tokens(
                    SpecSource::SAM_BURST, k, is_sampled, sam_match_len, nullptr, 0, nullptr, false);
                const double lat = bayesian_spec_.estimated_latency_ms(SpecActionKind::SAM_BURST, k);
                best_sb = std::max(best_sb, etok / lat);
            }
            if (best_sb > baseline_score) {
                return true;
            }
        }
        return false;
    }

    void allocate_mapped_io() {
        OPTC_CK(cudaHostAlloc(&h_mapped_io_, sizeof(nemo_launch::MappedIoBlock), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_mapped_io_, h_mapped_io_, 0));
        std::memset(h_mapped_io_, 0, sizeof(nemo_launch::MappedIoBlock));

        OPTC_CK(cudaHostAlloc(&h_while_io_, sizeof(nemo_launch::WhileIoMapped), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_while_io_, h_while_io_, 0));
        std::memset(h_while_io_, 0, sizeof(nemo_launch::WhileIoMapped));

        OPTC_CK(cudaHostAlloc(&h_spec_while_io_, sizeof(nemo_launch::SpecWhileIoMapped), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_spec_while_io_, h_spec_while_io_, 0));
        std::memset(h_spec_while_io_, 0, sizeof(nemo_launch::SpecWhileIoMapped));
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
        for (int b = 0; b < nemo_launch::kSamBuckets; ++b) {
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
        nemo_launch::Exl3Epilogue epilogue = nemo_launch::Exl3Epilogue::NONE,
        float epilogue_param = 16.0f,
        bool force_decode_t64 = false
    ) {
        cudaError_t err = nemo_launch::exl3_mul1_gemm_f16_f16(
            X, W.trellis, W.suh, W.svh, Y, T, W.K, W.N, W.bits_x2,
            ws, ws_bytes, stream, epilogue, epilogue_param, force_decode_t64);
        OPTC_CK(err);
    }

    void run_exl3_linear(
        const __half* X, const Exl3LinearW& W, __half* Y, int T, cudaStream_t stream,
        nemo_launch::Exl3Epilogue epilogue = nemo_launch::Exl3Epilogue::NONE,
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
        using namespace nemo_launch;

        const int  rtr_bit = (T == 1) ? 1 : (T <= 8 ? 2 : (T <= 16 ? 4 : 8));
        const bool use_async_router = ((optc_nemo_async_router_mask() & rtr_bit) != 0);

        if (use_async_router) {
            // Wave N5 Async #3: Overlap router_topk_csr (st_rtr_) || latent_down (moe_stream)
            // Both read ONLY d_alt_resid_ with completely disjoint scratch!
            OPTC_CK(cudaEventRecord(ev_rtr_fork_, moe_stream));
            OPTC_CK(cudaStreamWaitEvent(st_rtr_, ev_rtr_fork_, 0));
            nemochonk_router_topk_csr(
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
            nemochonk_router_topk_csr(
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
            cudaError_t err = exl3_mul1_moe_csr_gemm_f16(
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
                cudaError_t err = exl3_mul1_moe_csr_gemm_f16(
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
                    cudaError_t e0 = exl3_moe_csr_input_had_f16(
                        d_moe_w1_out_, w2_desc, csr_w2, d_moe_w2_xhad_, moe_inter_, moe_stream);
                    OPTC_CK(e0);
                    cudaError_t err = exl3_mul1_moe_csr_gemm_f16(
                        d_moe_w2_xhad_, w2_desc, csr_w2, d_moe_w2_out_,
                        max_slots_cur, moe_inter_, latent_dim_, L.experts_w2.bits_x2,
                        d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                        Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true,
                        nullptr, nullptr, nullptr);
                    OPTC_CK(err);
                } else {
                    cudaError_t err = exl3_mul1_moe_csr_gemm_f16(
                        d_moe_w1_out_, w2_desc, csr_w2, d_moe_w2_out_,
                        max_slots_cur, moe_inter_, latent_dim_, L.experts_w2.bits_x2,
                        d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                        Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/false,
                        nullptr, nullptr, nullptr);
                    OPTC_CK(err);
                }
            }
        }

        latent_moe_reduce_rmsnorm(
            d_moe_w2_out_, d_moe_raw_w_, d_moe_tok_slot_map_,
            L.routed_expert_norm_w, d_moe_lat_out_,
            T, top_k_, latent_dim_, rms_norm_eps_, moe_stream);

        run_exl3_linear_ws(d_moe_lat_out_, L.latent_up, d_ffn_out_, T,
                           d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream);
    }

    void run_dflash2_linear(const __nv_bfloat16* X, const DFlash2LinearW& W, __nv_bfloat16* Y, int T, cudaStream_t stream) {
        if (W.is_nvfp4) {
            if (T <= nemo_launch::kDFlash2MaxBlockSize) {
                nemo_launch::launch_dflash2_nvfp4_linear(
                    X, reinterpret_cast<const uint64_t*>(W.q4), W.s1, W.s2, Y, T, W.N, W.K, stream);
            } else {
                nemo_launch::launch_nvfp4_dense_linear(
                    X, reinterpret_cast<const uint64_t*>(W.q4), W.s1, W.s2, Y, T, W.N, W.K, stream,
                    /*bf16_act_prefill=*/true);
            }
        } else if (T <= nemo_launch::kDFlash2MaxBlockSize) {
            nemo_launch::launch_dflash2_bf16_linear_b16(X, W.bf16_w, Y, T, W.N, W.K, stream);
        } else {
            nemo_launch::launch_bf16_dense_linear(X, W.bf16_w, Y, T, W.N, W.K, stream);
        }
    }

    void run_dflash2_linear_kv_slice(const __nv_bfloat16* X, const DFlash2LinearW& qkv_W, __nv_bfloat16* Y, int T, cudaStream_t stream) {
        const int c_q  = dflash_cfg_.Hq * dflash_cfg_.D;
        const int c_kv = 2 * dflash_cfg_.Hkv * dflash_cfg_.D;
        if (qkv_W.is_nvfp4) {
            const uint8_t* q4_kv = qkv_W.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv_W.K >> 1);
            const uint8_t* s1_kv = qkv_W.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv_W.K >> 4);
            if (T <= nemo_launch::kDFlash2MaxBlockSize) {
                nemo_launch::launch_dflash2_nvfp4_linear(
                    X, reinterpret_cast<const uint64_t*>(q4_kv), s1_kv, qkv_W.s2, Y, T, c_kv, qkv_W.K, stream);
            } else {
                nemo_launch::launch_nvfp4_dense_linear(
                    X, reinterpret_cast<const uint64_t*>(q4_kv), s1_kv, qkv_W.s2, Y, T, c_kv, qkv_W.K, stream,
                    /*bf16_act_prefill=*/true);
            }
        } else {
            const __nv_bfloat16* w_kv = qkv_W.bf16_w + static_cast<size_t>(c_q) * static_cast<size_t>(qkv_W.K);
            if (T <= nemo_launch::kDFlash2MaxBlockSize) {
                nemo_launch::launch_dflash2_bf16_linear_b16(X, w_kv, Y, T, c_kv, qkv_W.K, stream);
            } else {
                nemo_launch::launch_bf16_dense_linear(X, w_kv, Y, T, c_kv, qkv_W.K, stream);
            }
        }
    }

    void launch_gdp_rollback(const int32_t* d_acc_idx, cudaStream_t stream) {
        if (n_gdp_layers_ <= 0) return;
        const size_t s_elems = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_;
        const size_t c_elems = static_cast<size_t>(3) * gdp_d_tot_;
        const int blocks_x = 16; // 16 * 32 = 512 CTAs across 170 SMs on RTX 5090
        nemo_launch::launch_gdp_rollback_all_layers(
            d_gdp_S_live_ptrs_, d_gdp_S_snap_ptrs_,
            d_gdp_conv_live_ptrs_, d_gdp_conv_snap_ptrs_,
            d_acc_idx, s_elems, c_elems, n_gdp_layers_, blocks_x, stream);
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
        const nemo_launch::DsaCondHandleArray* dsa_cond_handles = nullptr,
        std::vector<PendingDsaIfCapture>* pending_dsa_ifs = nullptr,
        bool is_sam_verify = false
    ) {
        using namespace nemo_launch;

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
        nemo_launch::launch_embed_expand_3stream(
            d_embed_w_, tok_in_ptr, d_streams_, T, H_, V_, stream);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave N5 Async #2: Evaluate `pos + 1 > idx_budget_` ONCE per step to gate all 8 QSA DSA score+topk If-nodes!
        if (dsa_cond_handles != nullptr && dsa_cond_handles->count > 0 && use_fp8_dsa_ && prefill_kv_len == 0) {
            nemo_launch::launch_set_dsa_cond_handles(
                is_tree_verify ? d_tree_plan_->abs_pos : d_pos_ids_,
                is_tree_verify ? &d_tree_plan_->size : nullptr,
                T, idx_budget_, *dsa_cond_handles, stream);
        }
#endif

        // 0b) Layer-0 Pre-Attention Read (+ Shortcut-MoE Dual Read if Layer 0 is MoE)
        if (n_layers_ > 0) {
            const NemoChonkLayerW& L0 = layers_[0];
            if (L0.ffn == FfnKind::MOE) {
                wide_residual_dual_read_rmsnorm(
                    d_streams_,
                    L0.attn_read_logit, L0.attn_norm_w, d_x_norm_,
                    L0.shortcut_moe_read_logit, L0.shortcut_moe_pre_norm_w, d_alt_resid_,
                    T, H_, rms_norm_eps_, stream);
            } else {
                wide_residual_read_rmsnorm(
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
                    Exl3BatchedProjItemHalf items[4] = {
                        {L.q_proj.trellis,      L.q_proj.suh,      L.q_proj.svh,      nullptr, d_gdp_q_raw_, L.q_proj.N,      L.q_proj.bits_x2},
                        {L.k_proj.trellis,      L.k_proj.suh,      L.k_proj.svh,      nullptr, d_gdp_k_raw_, L.k_proj.N,      L.k_proj.bits_x2},
                        {L.v_proj.trellis,      L.v_proj.suh,      L.v_proj.svh,      nullptr, d_gdp_v_raw_, L.v_proj.N,      L.v_proj.bits_x2},
                        {L.o_gate_proj.trellis, L.o_gate_proj.suh, L.o_gate_proj.svh, nullptr, d_gdp_z_,     L.o_gate_proj.N, L.o_gate_proj.bits_x2},
                    };
                    cudaError_t err = exl3_mul1_gemm_batched_proj_f16(
                        d_x_norm_, items, 4, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode);
                    OPTC_CK(err);
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj,      d_gdp_q_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.k_proj,      d_gdp_k_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.v_proj,      d_gdp_v_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.o_gate_proj, d_gdp_z_,     T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                }

                // Lever #5: Fused dual small_proj (`beta + decay` in 1 launch!)
                small_fp16_proj_dual(
                    d_x_norm_,
                    L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                    L.decay_proj, d_gdp_a_, gdp_h_,
                    T, H_, stream);

                if (is_tree_verify) {
                    gdp_causal_conv1d_silu_tree_plan(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        gs.conv_live, gdp_commit_cache_.conv_layer(L.gdp_idx),
                        d_tree_plan_,
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        T, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    gdp_decode_fused_tree_plan(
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
                    gdp_causal_conv1d_silu_sam_ro(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        gs.conv_live, gdp_sam_commit_cache_.conv_layer(L.gdp_idx),
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        T, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    gdp_decode_fused_sam_ro(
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

                    gdp_causal_conv1d_silu(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        gs.conv_live, gs.conv_live, conv_snap,
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        T, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    if (T <= 16) {
                        gdp_decode_fused(
                            d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                            d_gdp_z_, d_gdp_b_, d_gdp_a_,
                            L.A_log, L.dt_bias, L.o_norm_w,
                            gs.S_live, gs.S_live, S_snap,
                            d_gdp_o_in_, T, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                    } else {
                        gdp_prefill_chunked(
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
                dsa_layernorm(
                    d_x_norm_, L.idx_q_in_norm_w, L.idx_q_in_norm_b, d_idx_x_, T, H_, dsa_norm_eps_, dsa_st);
                small_fp16_proj_triple(
                    d_idx_x_,
                    L.idx_wq_b,      d_idx_q_,     idx_h_ * idx_d_,
                    L.idx_wk,        d_idx_k_raw_, idx_d_,
                    L.idx_weights_w, d_idx_w_,     idx_h_,
                    T, H_, dsa_st);
                if (use_fp8_dsa_) {
                    dsa_k_ln_quant_scatter_fp8(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                        d_page_table_, scatter_pos_ptr, T, dsa_norm_eps_, dsa_st);
                } else {
                    dsa_knorm_scatter(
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
                                dsa_indexer_score_and_topk_fp8(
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
                        dsa_indexer_score_fp8_tree_plan(
                            d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                            d_page_table_, d_tree_plan_, d_dsa_scores_,
                            T, max_ctx_, max_ctx_, idx_budget_, idx_scale, dsa_st);
                        dsa_topk_select_tree_plan(
                            d_dsa_scores_, d_tree_plan_, d_dsa_topk_,
                            T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, dsa_st);
                    } else {
                        for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                            const int nt = std::min(dsa_score_batch_, T - t0);
                            dsa_indexer_score_fp8_dev_pos(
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
                        nemo_launch::launch_dsa_score_dev_pos(
                            d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                            d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                            kv.K_idx_pages, d_page_table_, d_pos_ids_ + t0,
                            d_dsa_scores_, nt, max_ctx_, idx_budget_, idx_scale, score_ctas, dsa_st);
                        nemo_launch::launch_dsa_topk_dev_pos(
                            d_dsa_scores_, d_pos_ids_ + t0,
                            d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                            nt, max_ctx_, idx_budget_, dsa_st);
                    }
                }

                if (use_async_dsa) {
                    OPTC_CK(cudaEventRecord(ev_dsa_join_, st_dsa_));
                }

                // QSA QKV projection + Paged KV scatter on `stream` (100% overlapped with `st_dsa_`!)
                if (use_batched_proj) {
                    Exl3BatchedProjItemHalf items[3] = {
                        {L.q_proj.trellis, L.q_proj.suh, L.q_proj.svh, nullptr, d_qsa_q_, L.q_proj.N, L.q_proj.bits_x2},
                        {L.k_proj.trellis, L.k_proj.suh, L.k_proj.svh, nullptr, d_qsa_k_, L.k_proj.N, L.k_proj.bits_x2},
                        {L.v_proj.trellis, L.v_proj.suh, L.v_proj.svh, nullptr, d_qsa_v_, L.v_proj.N, L.v_proj.bits_x2},
                    };
                    cudaError_t err = exl3_mul1_gemm_batched_proj_f16(
                        d_x_norm_, items, 3, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode);
                    OPTC_CK(err);
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj, d_qsa_q_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.k_proj, d_qsa_k_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                    run_exl3_linear(d_x_norm_, L.v_proj, d_qsa_v_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                }

                if (kv_mode_ == KvMode::FP16) {
                    nope_mqa_kv_scatter(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr, nullptr, nullptr,
                        d_page_table_, scatter_pos_ptr, T, stream);
                } else if (kv_mode_ == KvMode::K8V8) {
                    nope_mqa_kv_scatter(
                        d_qsa_k_, d_qsa_v_,
                        nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream);
                } else {
                    nope_mqa_kv_scatter_k4v4(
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
                        nope_mqa_decode_k4v4_tree_plan(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_tree_plan_, d_dsa_topk_, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream);
                    } else if (use_mqa_decode_path) {
                        // Wave N3 Lever N3-G: 128-split BK=16 K4V4 decode + SMEM combine + PDL (exact FP32 for SAM <=64!)
                        nope_mqa_decode_k4v4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_dsa_topk_, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, mqa_dec_splits, attn_scale, stream);
                    } else {
                        // Lever #9: Tensor-Core K4V4 prefill (supports arbitrary 1 <= Hq <= 16, zero scratch!)
                        nope_mqa_prefill_k4v4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_dsa_topk_, idx_budget_,
                            d_qsa_o_, T, qsa_hq_, attn_scale, stream);
                    }
                } else {
                    const __half* q_use = d_qsa_q_;
                    __half*       o_use = d_qsa_o_;
                    if (qsa_hq_ != 16) {
                        nemo_launch::launch_pad_q_to16(
                            d_qsa_q_, d_qsa_q_pad_, T, qsa_hq_, stream);
                        q_use = d_qsa_q_pad_;
                        o_use = d_qsa_o_pad_;
                    }
                    if (is_tree_verify) {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_decode_tree_plan(/*use_k8v8=*/true, 
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_tree_plan_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, kNopeMqaDecodeSplits, attn_scale, stream);
                        } else {
                            nope_mqa_decode_tree_plan(/*use_k8v8=*/false, 
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_tree_plan_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, kNopeMqaDecodeSplits, attn_scale, stream);
                        }
                    } else if (use_mqa_decode_path) {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_decode(/*use_k8v8=*/true, 
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, mqa_dec_splits, attn_scale, stream);
                        } else {
                            nope_mqa_decode(/*use_k8v8=*/false, 
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, mqa_dec_splits, attn_scale, stream);
                        }
                    } else {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_prefill(/*use_k8v8=*/true, 
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, o_use, T, attn_scale, stream);
                        } else {
                            nope_mqa_prefill(/*use_k8v8=*/false, 
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_pos_ids_,
                                d_dsa_topk_, idx_budget_, o_use, T, attn_scale, stream);
                        }
                    }
                    if (qsa_hq_ != 16) {
                        nemo_launch::launch_unpad_o_from16(
                            d_qsa_o_pad_, d_qsa_o_, T, qsa_hq_, stream);
                    }
                }

                run_exl3_linear(d_qsa_o_, L.o_proj, d_attn_out_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
            }

            // 1c) Post-Mixer WideResidual Write + FFN (`NONE`, `DENSE`, or `Shortcut Latent-MoE`)
            //     Lever #8a: Fuses Attn-Write -> FFN-Read, and Layer-End Write -> Next-Layer Read(s)!
            if (L.ffn != FfnKind::NONE) {
                wide_residual_write_then_read_rmsnorm(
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
                    wide_residual_write_then_dual_read_rmsnorm(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        NL.shortcut_moe_read_logit, NL.shortcut_moe_pre_norm_w, d_alt_resid_,
                        T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                } else {
                    wide_residual_write_then_read_rmsnorm(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                }
            } else if (compute_logits && compute_all_logits) {
                wide_residual_write_then_read_rmsnorm(
                    d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                    d_readout_logit_, d_final_norm_w_, d_x_norm_,
                    T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                    tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                final_norm_done = true;
            } else {
                wide_residual_write(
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
                wide_residual_read_rmsnorm(
                    streams_lm, d_readout_logit_, d_final_norm_w_, d_x_norm_, T_lm, H_, rms_norm_eps_, stream);
            }

            cudaError_t err = exl3_mul1_gemm_decode_f16_f32(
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
        nemo_launch::launch_dflash2_rmsnorm_bf16_f32w(
            d_ctx_proj_, dflash_hidden_norm_, d_ctx_proj_,
            T, H_d, dflash_cfg_.rms_norm_eps, stream);

        const bool can_batch = (T <= dflash_cfg_.block_size) &&
                               (dflash_cfg_.n_layers > 0) &&
                               (dflash_cfg_.n_layers <= nemo_launch::kDFlash2MaxLayers);
        if (can_batch) {
            bool all_nvfp4 = true;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (!dflash_layers_[static_cast<size_t>(l)].qkv.is_nvfp4) {
                    all_nvfp4 = false;
                    break;
                }
            }
            if (all_nvfp4) {
                nemo_launch::DFlash2Nvfp4KvSliceBatchDesc kv_desc{};
                kv_desc.n_layers = dflash_cfg_.n_layers;
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LinearW& qkv = dflash_layers_[static_cast<size_t>(l)].qkv;
                    kv_desc.W_q4[l] = reinterpret_cast<const uint64_t*>(
                        qkv.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 1));
                    kv_desc.W_s1[l] = qkv.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 4);
                    kv_desc.W_s2[l] = qkv.s2;
                }
                nemo_launch::launch_dflash2_nvfp4_batched_kv_slice(
                    d_ctx_proj_, kv_desc, d_ctx_kv_, T, c_kv, H_d, stream);
            } else {
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                    __nv_bfloat16* y_l = d_ctx_kv_ + static_cast<size_t>(l) * static_cast<size_t>(T) * c_kv;
                    run_dflash2_linear_kv_slice(d_ctx_proj_, DL.qkv, y_l, T, stream);
                }
            }

            nemo_launch::DFlash2CtxKvRingBatchDesc ring_desc{};
            ring_desc.n_layers = dflash_cfg_.n_layers;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                ring_desc.k_norm_w[l]   = DL.k_norm_w;
                ring_desc.K_ring[l]     = dflash_k_rings_[static_cast<size_t>(l)];
                ring_desc.V_ring[l]     = dflash_v_rings_[static_cast<size_t>(l)];
                ring_desc.rcap[l]       = DL.ring_cap;
                ring_desc.apply_rope[l] = DL.apply_rope ? 1u : 0u;
            }
            nemo_launch::launch_dflash2_ctx_kv_prep_ring_batched(
                d_ctx_kv_, ring_desc, pos_ids_dev,
                T, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps, stream);
        } else {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                run_dflash2_linear_kv_slice(d_ctx_proj_, DL.qkv, d_ctx_kv_, T, stream);
                nemo_launch::launch_dflash2_ctx_kv_prep_ring(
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
        nemo_launch::launch_dflash2_prepare_embed_norm0(
            d_embed_w_, norm0_w, d_anchor_tok_, d_anchor_pos_,
            d_draft_h_, x_norm0, B, H_d, V_, dflash_cfg_.mask_token_id, dflash_cfg_.rms_norm_eps,
            stream, /*out_block_tok=*/nullptr, /*out_block_pos=*/nullptr);

        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];

            nemo_launch::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, DL.attn_conv_proj, d_draft_delta_, B, 2 * K_conv * G_d, H_d, stream);
            nemo_launch::launch_dflash2_grouped_conv_apply(
                d_draft_norm_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/0, stream, K_conv);

            run_dflash2_linear(d_draft_conv_out_, DL.qkv, d_draft_qkv_, B, stream);
            nemo_launch::launch_dflash2_qkv_prep_block(
                d_draft_qkv_, DL.q_norm_w, DL.k_norm_w, d_anchor_pos_,
                d_draft_q_, d_draft_k_, d_draft_v_,
                B, Hq_d, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                stream, DL.apply_rope);
            nemo_launch::launch_dflash2_noncausal_swa_attn(
                d_draft_q_,
                dflash_k_rings_[static_cast<size_t>(l)],
                dflash_v_rings_[static_cast<size_t>(l)],
                d_draft_k_, d_draft_v_, d_draft_attn_out_,
                d_anchor_pos_, B, Hq_d, Hkv_d, DL.window, stream, DL.ring_cap);
            run_dflash2_linear(d_draft_attn_out_, DL.o_proj, d_draft_sub_out_, B, stream);

            nemo_launch::launch_dflash2_conv_res_norm_bf16(
                d_draft_sub_out_, DL.attn_conv_base, d_draft_delta_, d_draft_h_,
                DL.post_attn_norm_w, d_draft_norm_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps,
                stream, /*norm_row_offset=*/0, K_conv);

            nemo_launch::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, DL.mlp_conv_proj, d_draft_delta_, B, 2 * K_conv * G_d, H_d, stream);
            nemo_launch::launch_dflash2_grouped_conv_apply(
                d_draft_norm_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/0, stream, K_conv);

            if (DL.gate_up.is_nvfp4 && H_d >= 256 && ((H_d & 255) == 0)) {
                nemo_launch::launch_dflash2_nvfp4_gate_up_swiglu(
                    d_draft_conv_out_,
                    reinterpret_cast<const uint64_t*>(DL.gate_up.q4), DL.gate_up.s1, DL.gate_up.s2,
                    d_draft_act_, B, I_d, H_d, stream);
            } else {
                run_dflash2_linear(d_draft_conv_out_, DL.gate_up, d_draft_gu_, B, stream);
                nemo_launch::launch_swiglu_packed_bf16(d_draft_gu_, d_draft_act_, B, I_d, stream);
            }
            run_dflash2_linear(d_draft_act_, DL.down_proj, d_draft_sub_out_, B, stream);

            const bool is_last = (l + 1 == dflash_cfg_.n_layers);
            const float* next_norm_w = is_last
                ? dflash_final_norm_
                : dflash_layers_[static_cast<size_t>(l + 1)].input_norm_w;
            nemo_launch::launch_dflash2_conv_res_norm_bf16(
                d_draft_sub_out_, DL.mlp_conv_base, d_draft_delta_, d_draft_h_,
                next_norm_w, d_draft_norm_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps,
                stream, /*norm_row_offset=*/is_last ? 1 : 0, K_conv);
        }

        if (dflash_cfg_.n_layers == 0) {
            nemo_launch::launch_dflash2_rmsnorm_bf16_f32w(
                d_draft_h_ + H_d, dflash_final_norm_, d_draft_norm_,
                S, H_d, dflash_cfg_.rms_norm_eps, stream);
        }

        // 3) Draft Head + Bilinear CandidateSelector (Wave N5: S_head dead-row fix + Fused NVFP4 Top-48K Selector!)
        const bool use_dh48k = dflash_cfg_.has_draft_head && (dflash_draft_head_q4_ != nullptr);
        const int  V_draft_eff = use_dh48k ? dflash_cfg_.draft_head_vocab_size : V_;
        const int32_t* draft_vocab_ids = use_dh48k ? dflash_draft_head_vocab_ids_ : nullptr;

        if (use_tree_dflash_) {
            const int S_head = nemo_launch::dflash2_tree_effective_steps(
                S, dflash_tree_verify_size_, dflash_tree_max_depth_);
            nemo_launch::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, dflash_sel_hidden_proj_, d_sel_z_, S_head, dflash_cfg_.selector_rank, H_d, stream);

            if (use_dh48k) {
                nemo_launch::launch_dflash2_nvfp4_draft_head_selector_tree(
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
                cudaError_t err = nemo_launch::exl3_mul1_gemm_decode_bf16_f32(
                    d_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                    S_head, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream);
                OPTC_CK(err);
                nemo_launch::launch_dflash2_candidate_selector_tree(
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
                nemo_launch::launch_dflash2_nvfp4_draft_head_logits(
                    d_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                    d_logits_, S, V_draft_eff, H_d, /*output_multiplier=*/1.0f, stream);
            } else {
                cudaError_t err = nemo_launch::exl3_mul1_gemm_decode_bf16_f32(
                    d_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                    S, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream);
                OPTC_CK(err);
            }

            nemo_launch::launch_dflash2_bf16_linear_b16(
                d_draft_norm_, dflash_sel_hidden_proj_, d_sel_z_, S, dflash_cfg_.selector_rank, H_d, stream);

            if (d_temp_override != nullptr && d_seed_override != nullptr) {
                nemo_launch::launch_dflash2_candidate_selector_dev(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_,
                    d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_temp_override, d_seed_override,
                    d_draft_out_tok_, S, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_draft_eff, stream, draft_vocab_ids, V_);
            } else {
                nemo_launch::launch_dflash2_candidate_selector(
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
    nemo_launch::DsaCondHandleArray create_dsa_cond_handles(cudaGraph_t root_gr) {
        nemo_launch::DsaCondHandleArray arr{};
        if (optc_nemo_dsa_graph_if() && use_fp8_dsa_ &&
            n_qsa_layers_ > 0 && n_qsa_layers_ <= nemo_launch::kMaxDsaCondHandles) {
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
        using namespace nemo_launch;
        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_h_ * idx_d_));
        for (const auto& item : pending) {
            const NemoChonkLayerW& L = layers_[static_cast<size_t>(item.layer_idx)];
            QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(L.qsa_idx)];
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, item.body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            if (is_tree_verify) {
                dsa_indexer_score_fp8_tree_plan(
                    d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                    d_page_table_, d_tree_plan_, d_dsa_scores_,
                    T, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_if_cap_);
                dsa_topk_select_tree_plan(
                    d_dsa_scores_, d_tree_plan_, d_dsa_topk_,
                    T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, st_if_cap_);
            } else {
                for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                    const int nt = std::min(dsa_score_batch_, T - t0);
                    dsa_indexer_score_fp8_dev_pos(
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
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + 1, nemo_launch::kKvPageSize));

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
        nemo_launch::launch_sample_logits(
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
        nemo_launch::launch_sample_logits(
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
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + 1, nemo_launch::kKvPageSize));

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
        nemo_launch::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
            /*T=*/1, V_, greedy, cap_stream);
        nemo_launch::launch_while_epilogue(
            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_,
            d_while_ctrl_, &d_while_io_->out_ring[0], &d_while_io_->host_cancel, handle, cap_stream);
        OPTC_CK(cudaStreamEndCapture(cap_stream, &captured_body));
        OPTC_CK(cudaStreamDestroy(cap_stream));
        populate_pending_dsa_ifs(pending_dsa_ifs, /*T=*/1, /*is_tree_verify=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    }

    void launch_tree_target_commits_only(cudaStream_t stream) {
        if (n_gdp_layers_ > 0) {
            nemo_launch::gdp_commit_tree_path_all_layers(
                d_gdp_S_live_ptrs_, d_gdp_conv_live_ptrs_,
                gdp_commit_cache_,
                d_tree_win_path_, d_tree_n_commit_,
                /*host_n_commit=*/0, stream);
        }
        if (n_qsa_layers_ > 0) {
            nemo_launch::nope_mqa_compact_tree_kv_all_layers(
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

            nemo_launch::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
                dflash_tree_ingest_cap_,
                /*pos_is_post_commit=*/false, stream);

            OPTC_CK(cudaStreamWaitEvent(stream, ev_commit_join_, 0));
        } else {
            launch_tree_target_commits_only(stream);
            nemo_launch::launch_dflash2_ingest_ctx_kv_tree(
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
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + B_verify, nemo_launch::kKvPageSize));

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
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_verify, V_, greedy, cap_stream);

            // 4) Wave N5 1-Launch Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish (PDL!)
            if (use_async_commit) {
                nemo_launch::launch_tree_spec_while_verify_clamp_publish(
                    /*use_while_handle=*/true, /*use_if_draft_handle=*/true,
                    d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                    d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle, if_draft_handle, cap_stream);

                // 5) Wave N5 Async #1: Overlap {gdp_commit, nope_compact} on st_moe_ ||
                //    {ingest_ctx_kv_tree, If(keep): next_draft} on cap_stream, joining cleanly before next iter & exit!
                OPTC_CK(cudaEventRecord(ev_commit_fork_, cap_stream));
                OPTC_CK(cudaStreamWaitEvent(st_moe_, ev_commit_fork_, 0));
                launch_tree_target_commits_only(st_moe_);
                OPTC_CK(cudaEventRecord(ev_commit_join_, st_moe_));

                nemo_launch::launch_dflash2_ingest_ctx_kv_tree(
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
                nemo_launch::launch_tree_spec_while_verify_clamp_publish(
                    /*use_while_handle=*/true, /*use_if_draft_handle=*/false,
                    d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                    d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle, cudaGraphConditionalHandle{}, cap_stream);

                launch_tree_post_commit(cap_stream, /*async_overlap=*/false);
            }
        } else {
            // 2) Copy draft tokens into d_tok_in_[0..B-1] and set d_pos_ids_[0..B-1] = anchor_pos + i
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, cap_stream));
            nemo_launch::launch_set_verify_pos(d_anchor_pos_, d_pos_ids_, B_draft, cap_stream);

            // 3) Target T=B Verify (records GDP S_snap/conv_snap[0..B-1] & captures DFlash-2 taps!)
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);

            // 4) Ingest all B tap rows into zero-rollback DFlash-2 rings (rcap = window + B!)
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, cap_stream);

            // 5) Sample target logits[0..B-1] -> d_out_tok_[0..B-1]
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_draft, V_, greedy, cap_stream);

            // 6) On-device verify epilogue: computes `last_accepted`, advances anchor_tok/pos, publishes round
            nemo_launch::launch_spec_while_epilogue(
                d_draft_out_tok_, d_out_tok_, d_anchor_tok_, d_anchor_pos_,
                d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle, cap_stream);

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
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + B_verify, nemo_launch::kKvPageSize));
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
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_verify, V_, greedy, st_main_);
            nemo_launch::launch_tree_spec_while_verify_clamp_publish(
                /*use_while_handle=*/false, /*use_if_draft_handle=*/false,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                d_token_counts_, d_spec_ctrl_, d_spec_while_io_,
                cudaGraphConditionalHandle{}, cudaGraphConditionalHandle{}, st_main_);
            launch_tree_post_commit(st_main_, optc_nemo_async_tree_commit());
        } else {
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_draft_out_tok_,
                                    static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            nemo_launch::launch_set_verify_pos(d_anchor_pos_, d_pos_ids_, B_draft, st_main_);
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs);
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, st_main_);
            nemo_launch::launch_sample_logits(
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
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_verify, V_, greedy, st_main_);
            nemo_launch::nemochonk_tree_verify_commit_and_clamp_plan(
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
            nemo_launch::launch_set_verify_pos(d_anchor_pos_, d_pos_ids_, B_draft, st_main_);
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_);
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, st_main_);
            nemo_launch::launch_sample_logits(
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
        static constexpr int kSizes[nemo_launch::kSamBuckets] = {8, 16, 32, 64};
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
        int cap = std::min(optc_nemo_spec_while_chunk_rounds(), nemo_launch::kSpecWhileMaxRounds);
        if (optc_nemo_spec_while_chunk_rounds_explicit()) return std::max(1, cap);
        if      (pos >= 524288) cap = std::min(cap, 4);
        else if (pos >= 262144) cap = std::min(cap, 8);
        else if (pos >= 131072) cap = std::min(cap, 16);
        else if (pos >= 65536)  cap = std::min(cap, 32);
        return std::max(1, cap);
    }

    int effective_while_chunk_steps(int pos) const noexcept {
        int cap = std::min(optc_nemo_while_chunk_steps(), nemo_launch::kWhileRingCap);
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
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + T, nemo_launch::kKvPageSize));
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
        nemo_launch::launch_sample_logits(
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
        nemo_launch::launch_sample_logits(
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
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t* out_emitted, // [K + 1]
        int& out_accepted
    ) {
        const int n_verify = K + 1;
        int32_t toks[nemo_launch::kMaxSamTokens];
        int32_t poss[nemo_launch::kMaxSamTokens];
        toks[0] = anchor;
        for (int i = 0; i < K; ++i) toks[1 + i] = draft_cands[i];
        for (int i = 0; i < n_verify; ++i) poss[i] = cur_pos_ + i;

        const int32_t zpen = 0;
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));

        bool ran_graphed = false;
        const int bucket = optc_nemo_sam_graphs_enabled() ? choose_sam_bucket(n_verify) : -1;
        const int sam_commit_slots = cur_pos_ + std::max(
            n_verify,
            (bucket >= 0 && cur_pos_ + sam_bucket_size(bucket) <= max_ctx_) ? sam_bucket_size(bucket) : n_verify);
        ensure_qsa_kv_committed_locked(sam_commit_slots);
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
            nemo_launch::launch_sample_logits(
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
            nemo_launch::gdp_commit_linear_all_layers(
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
                    s.disk_persisted = false;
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
        snap.used_bytes          = total_bytes;
        snap.disk_persisted      = false;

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
        ensure_qsa_kv_committed_locked(plen);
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

    // ========================================================================
    // Wave 2B Lever #5: Versioned Binary Disk KV Snapshot Serialization
    // ========================================================================
    static constexpr uint32_t kDiskSnapMagic    = 0x4E434B56u; // "NCKV"
    static constexpr uint32_t kDiskSnapVersion  = 1u;
    static constexpr size_t   kDiskSnapHdrBytes = 92u; // 21 x u32 + 1 x u64

    bool serialize_prefix_snapshot_locked(const PrefixSnapshot& snap, std::vector<uint8_t>& out_payload) const {
        out_payload.clear();
        if (snap.prefix_len <= 0 ||
            snap.tokens.size() != static_cast<size_t>(snap.prefix_len) ||
            snap.buf.raw() == nullptr) {
            return false;
        }
        const size_t data_bytes = (snap.used_bytes > 0)
            ? snap.used_bytes
            : compute_snapshot_layout(snap.prefix_len, nullptr);
        if (data_bytes == 0 || data_bytes > snap.buf.bytes) {
            return false;
        }

        const int32_t df_nl  = snap.has_drafter ? static_cast<int32_t>(dflash_cfg_.n_layers) : 0;
        const int32_t df_hkv = snap.has_drafter ? static_cast<int32_t>(dflash_cfg_.Hkv) : 0;
        const int32_t df_d   = snap.has_drafter ? static_cast<int32_t>(dflash_cfg_.D) : 0;
        if (df_nl > 0 &&
            (static_cast<int32_t>(snap.dflash_saved_slots.size()) != df_nl ||
             static_cast<int32_t>(dflash_layers_.size()) < df_nl)) {
            return false;
        }

        const size_t df_meta_bytes = static_cast<size_t>(df_nl) * 2ULL * sizeof(int32_t);
        const size_t tok_bytes     = static_cast<size_t>(snap.prefix_len) * sizeof(int32_t);
        const size_t total_size    = kDiskSnapHdrBytes + df_meta_bytes + tok_bytes + data_bytes;
        out_payload.resize(total_size);

        size_t pos = 0;
        auto write_u32 = [&](uint32_t v) {
            optc::detail::put_u32_le(out_payload.data() + pos, v);
            pos += 4;
        };
        auto write_i32 = [&](int32_t v) { write_u32(static_cast<uint32_t>(v)); };
        auto write_u64 = [&](uint64_t v) {
            optc::detail::put_u64_le(out_payload.data() + pos, v);
            pos += 8;
        };

        const uint32_t flags = (snap.fp8_dsa ? 1u : 0u)
                             | (snap.has_drafter ? 2u : 0u)
                             | (snap.has_greedy_next_tok ? 4u : 0u);

        write_u32(kDiskSnapMagic);
        write_u32(kDiskSnapVersion);
        write_i32(n_layers_);
        write_i32(n_gdp_layers_);
        write_i32(n_qsa_layers_);
        write_i32(H_);
        write_i32(V_);
        write_i32(gdp_h_);
        write_i32(gdp_dk_);
        write_i32(gdp_dv_);
        write_i32(gdp_p_);
        write_i32(gdp_d_tot_);
        write_i32(qsa_d_);
        write_i32(idx_d_);
        write_i32(static_cast<int32_t>(snap.kv_mode));
        write_u32(flags);
        write_i32(df_nl);
        write_i32(df_hkv);
        write_i32(df_d);
        write_i32(snap.prefix_len);
        write_i32(snap.greedy_next_tok);
        write_u64(static_cast<uint64_t>(data_bytes));

        for (int32_t l = 0; l < df_nl; ++l) {
            write_i32(snap.dflash_saved_slots[static_cast<size_t>(l)]);
            write_i32(dflash_layers_[static_cast<size_t>(l)].ring_cap);
        }
        for (int32_t tid : snap.tokens) {
            write_i32(tid);
        }
        std::memcpy(out_payload.data() + pos, snap.buf.raw(), data_bytes);
        return true;
    }

    bool deserialize_prefix_snapshot_locked(const std::vector<uint8_t>& payload, PrefixSnapshot& out_snap) const {
        out_snap = PrefixSnapshot{};
        if (payload.size() < kDiskSnapHdrBytes) return false;

        size_t pos = 0;
        auto read_u32 = [&]() -> uint32_t {
            const uint32_t v = optc::detail::get_u32_le(payload.data() + pos);
            pos += 4;
            return v;
        };
        auto read_i32 = [&]() -> int32_t { return static_cast<int32_t>(read_u32()); };
        auto read_u64 = [&]() -> uint64_t {
            const uint64_t v = optc::detail::get_u64_le(payload.data() + pos);
            pos += 8;
            return v;
        };

        const uint32_t magic   = read_u32();
        const uint32_t version = read_u32();
        if (magic != kDiskSnapMagic || version != kDiskSnapVersion) return false;

        const int32_t f_n_layers     = read_i32();
        const int32_t f_n_gdp_layers = read_i32();
        const int32_t f_n_qsa_layers = read_i32();
        const int32_t f_H            = read_i32();
        const int32_t f_V            = read_i32();
        const int32_t f_gdp_h        = read_i32();
        const int32_t f_gdp_dk       = read_i32();
        const int32_t f_gdp_dv       = read_i32();
        const int32_t f_gdp_p        = read_i32();
        const int32_t f_gdp_d_tot    = read_i32();
        const int32_t f_qsa_d        = read_i32();
        const int32_t f_idx_d        = read_i32();
        const int32_t f_kv_mode      = read_i32();
        const uint32_t f_flags       = read_u32();
        const int32_t f_df_nl        = read_i32();
        const int32_t f_df_hkv       = read_i32();
        const int32_t f_df_d         = read_i32();
        const int32_t f_plen         = read_i32();
        const int32_t f_greedy_tok   = read_i32();
        const uint64_t f_data_bytes  = read_u64();

        const bool f_fp8_dsa         = (f_flags & 1u) != 0u;
        const bool f_has_drafter     = (f_flags & 2u) != 0u;
        const bool f_has_greedy_tok  = (f_flags & 4u) != 0u;

        // Strict shape/config validation against active runner
        if (f_n_layers != n_layers_ || f_n_gdp_layers != n_gdp_layers_ || f_n_qsa_layers != n_qsa_layers_ ||
            f_H != H_ || f_V != V_ ||
            f_gdp_h != gdp_h_ || f_gdp_dk != gdp_dk_ || f_gdp_dv != gdp_dv_ ||
            f_gdp_p != gdp_p_ || f_gdp_d_tot != gdp_d_tot_ ||
            f_qsa_d != qsa_d_ || f_idx_d != idx_d_ ||
            f_kv_mode != static_cast<int32_t>(kv_mode_) ||
            f_fp8_dsa != use_fp8_dsa_ || f_has_drafter != drafter_enabled_) {
            return false;
        }
        if (drafter_enabled_) {
            if (f_df_nl != dflash_cfg_.n_layers || f_df_hkv != dflash_cfg_.Hkv || f_df_d != dflash_cfg_.D ||
                f_df_nl < 0 || static_cast<size_t>(f_df_nl) != dflash_layers_.size()) {
                return false;
            }
        } else {
            if (f_df_nl != 0) return false;
        }
        if (f_plen <= 0 || f_plen >= max_ctx_) return false;
        if (f_has_greedy_tok && (f_greedy_tok < 0 || f_greedy_tok >= V_)) return false;

        const size_t expected_data_bytes = compute_snapshot_layout(f_plen, &out_snap);
        if (expected_data_bytes == 0 || f_data_bytes != static_cast<uint64_t>(expected_data_bytes)) {
            return false;
        }

        const uint64_t df_meta_bytes = static_cast<uint64_t>(f_df_nl) * 2ULL * sizeof(int32_t);
        const uint64_t tok_bytes     = static_cast<uint64_t>(f_plen) * sizeof(int32_t);
        const uint64_t expected_total = static_cast<uint64_t>(kDiskSnapHdrBytes) + df_meta_bytes + tok_bytes + f_data_bytes;
        if (expected_total != static_cast<uint64_t>(payload.size())) {
            return false;
        }

        // Validate DFlash-2 ring slot counts and ring capacities match exactly
        for (int32_t l = 0; l < f_df_nl; ++l) {
            const int32_t saved_slots = read_i32();
            const int32_t ring_cap    = read_i32();
            if (saved_slots != out_snap.dflash_saved_slots[static_cast<size_t>(l)] ||
                ring_cap != dflash_layers_[static_cast<size_t>(l)].ring_cap) {
                return false;
            }
        }

        out_snap.tokens.resize(static_cast<size_t>(f_plen));
        for (int32_t i = 0; i < f_plen; ++i) {
            const int32_t tid = read_i32();
            if (tid < 0 || tid >= V_) return false;
            out_snap.tokens[static_cast<size_t>(i)] = tid;
        }

        if (!out_snap.buf.alloc(expected_data_bytes)) return false;
        std::memcpy(out_snap.buf.raw(), payload.data() + pos, expected_data_bytes);

        out_snap.prefix_len          = f_plen;
        out_snap.greedy_next_tok     = f_greedy_tok;
        out_snap.has_greedy_next_tok = f_has_greedy_tok;
        out_snap.has_drafter         = f_has_drafter;
        out_snap.fp8_dsa             = f_fp8_dsa;
        out_snap.kv_mode             = kv_mode_;
        out_snap.host_bytes          = out_snap.buf.bytes;
        out_snap.used_bytes          = expected_data_bytes;
        out_snap.disk_persisted      = true;
        return true;
    }

    bool persist_snapshot_to_disk_locked(PrefixSnapshot& snap) {
        if (!disk_kv_cache_) return false;
        std::vector<uint8_t> payload;
        if (!serialize_prefix_snapshot_locked(snap, payload)) return false;
        const std::string pfx_hash = DiskKvCache::hash_tokens_hex(snap.tokens);
        const DiskKvStatus st = disk_kv_cache_->put(
            disk_model_fp_, pfx_hash, disk_kv_mode_,
            static_cast<uint64_t>(snap.prefix_len),
            payload.data(), payload.size(), kDiskSnapVersion);
        if (st == DiskKvStatus::kOk) {
            snap.disk_persisted = true;
            ++disk_kv_writes_;
            return true;
        }
        return false;
    }

    const PrefixSnapshot* try_load_prefix_snapshot_from_disk_locked(
        const std::vector<int32_t>& prompt_ids,
        int min_len_exclusive,
        std::unique_ptr<PrefixSnapshot>& transient_out
    ) {
        transient_out.reset();
        if (!disk_kv_cache_ || prompt_ids.empty()) return nullptr;
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (min_len_exclusive >= prompt_n) return nullptr;

        auto insert_or_return = [&](PrefixSnapshot&& snap) -> const PrefixSnapshot* {
            const size_t max_snap_ram = optc_nemo_prefix_snap_max_bytes();
            if (max_snap_ram > 0 && snap.host_bytes <= max_snap_ram) {
                while (!prefix_snaps_.empty() && prefix_snaps_bytes_ + snap.host_bytes > max_snap_ram) {
                    prefix_snaps_bytes_ -= prefix_snaps_.front().host_bytes;
                    prefix_snaps_.pop_front();
                }
                prefix_snaps_bytes_ += snap.host_bytes;
                prefix_snaps_.push_back(std::move(snap));
                return &prefix_snaps_.back();
            }
            transient_out = std::make_unique<PrefixSnapshot>(std::move(snap));
            return transient_out.get();
        };

        // 1) Fast O(1) exact prompt match lookup on NVMe
        std::vector<uint8_t> payload;
        uint64_t tok_count = 0;
        uint32_t flags = 0;
        const std::string exact_hash = DiskKvCache::hash_tokens_hex(prompt_ids);
        if (disk_kv_cache_->get(disk_model_fp_, exact_hash, disk_kv_mode_, payload, &tok_count, &flags) == DiskKvStatus::kOk) {
            PrefixSnapshot snap{};
            if (deserialize_prefix_snapshot_locked(payload, snap) && snap.tokens == prompt_ids) {
                ++disk_kv_hits_;
                return insert_or_return(std::move(snap));
            }
        }

        // 2) Longest-Common-Prefix (LCP) metadata scan for multi-turn / shared-system-prompt misses
        auto entries = disk_kv_cache_->list_entries(disk_model_fp_);
        std::vector<DiskKvEntryMeta> cands;
        cands.reserve(entries.size());
        for (auto& e : entries) {
            if (e.kv_mode != disk_kv_mode_) continue;
            if (e.token_count <= static_cast<uint64_t>(min_len_exclusive) ||
                e.token_count >= static_cast<uint64_t>(prompt_n)) {
                continue;
            }
            cands.push_back(std::move(e));
        }
        std::sort(cands.begin(), cands.end(), [](const DiskKvEntryMeta& a, const DiskKvEntryMeta& b) {
            return a.token_count > b.token_count; // longest prefix first
        });

        uint64_t last_len = 0;
        std::string last_hash;
        for (const auto& c : cands) {
            if (c.token_count != last_len) {
                last_len  = c.token_count;
                last_hash = DiskKvCache::hash_tokens_hex(prompt_ids.data(), static_cast<size_t>(last_len));
            }
            if (c.prefix_hash_hex != last_hash) continue;
            payload.clear();
            if (disk_kv_cache_->get(disk_model_fp_, c.prefix_hash_hex, disk_kv_mode_, payload, &tok_count, &flags) != DiskKvStatus::kOk) {
                continue;
            }
            PrefixSnapshot snap{};
            if (deserialize_prefix_snapshot_locked(payload, snap) &&
                snap.prefix_len == static_cast<int>(last_len) &&
                std::equal(snap.tokens.begin(), snap.tokens.end(), prompt_ids.begin())) {
                ++disk_kv_hits_;
                return insert_or_return(std::move(snap));
            }
        }
        return nullptr;
    }

    int32_t sample_existing_logits_locked(
        int32_t pos,
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        nemo_launch::launch_sample_logits(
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
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));

        // Wave 2B Lever #4: Ensure QSA KV VMM pages are committed for entire prefill (+ short-prefill bucket)
        {
            int commit_slots = cur_pos_ + total;
            if (total > 1 && total <= 32 && use_pen == 0 && sam_enabled_ && optc_nemo_sam_graphs_enabled()) {
                const int b_pf = choose_sam_bucket(total);
                if (b_pf >= 0 && cur_pos_ + sam_bucket_size(b_pf) <= max_ctx_) {
                    commit_slots = std::max(commit_slots, cur_pos_ + sam_bucket_size(b_pf));
                }
            }
            ensure_qsa_kv_committed_locked(commit_slots);
        }

        // Phase D: Bucketed Short-Prefill Graph Replay for `1 < total <= 32` (`use_pen == 0`)
        // Reuses pre-warmed `{8, 16, 32}` SAM graphs (read-only GDP + linear commit) to eliminate eager WDDM gaps!
        if (total > 1 && total <= 32 && use_pen == 0 && sam_enabled_ && optc_nemo_sam_graphs_enabled()) {
            const int bucket = choose_sam_bucket(total);
            if (bucket >= 0) {
                const int T_b = sam_bucket_size(bucket);
                if (cur_pos_ + T_b <= max_ctx_) {
                    cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
                    if (exec != nullptr) {
                        int32_t toks[nemo_launch::kMaxSamTokens];
                        int32_t poss[nemo_launch::kMaxSamTokens];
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
                            nemo_launch::gdp_commit_linear_all_layers(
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
                nemo_launch::launch_sample_logits(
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
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        return prefill_sequence_locked(ids.data(), static_cast<int>(ids.size()), sp, greedy, use_pen);
    }

    // Single T=1 graphed decode step (advances `cur_pos_` by 1 and returns next token)
    int32_t decode_step_t1_graphed_locked(
        int32_t in_tok,
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        ensure_qsa_kv_committed_locked(cur_pos_ + 1);
        ensure_decode_graph(greedy);
        const int32_t pos = cur_pos_;
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        if (use_pen != 0) {
            nemo_launch::launch_record_tokens(d_tok_in_, d_token_counts_, 1, V_, st_main_);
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
                ? nemo_launch::kMaxTopK
                : std::max(1, std::min(req.top_k, nemo_launch::kMaxTopK)));
        nemo_launch::SampleParamsDevice sp{};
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
        int best_snap_len = best_snap ? best_snap->prefix_len : 0;

        // Wave 2B Lever #5: On RAM prefix miss (or shorter RAM/VRAM prefix), restore exact or LCP snapshot from NVMe!
        std::unique_ptr<PrefixSnapshot> transient_disk_snap;
        if (disk_kv_cache_ != nullptr && std::max(eff_live_len, best_snap_len) < prompt_n) {
            const PrefixSnapshot* disk_snap = try_load_prefix_snapshot_from_disk_locked(
                prompt_ids, std::max(eff_live_len, best_snap_len), transient_disk_snap);
            if (disk_snap != nullptr && disk_snap->prefix_len > best_snap_len) {
                best_snap = disk_snap;
                best_snap_len = disk_snap->prefix_len;
            }
        }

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

            // Path 0: Wave 2B Lever #3 (Online Bayesian Speculation Controller + Short-Hit SAM K=4..15)
            // & Phase D Exact Lossless `SAM K=63` Code-Edit Burst Verification!
            // When OPTC_SPEC_BAYESIAN=0, reverts 100% cleanly to Wave N5 thresholds (`match_len>=10, k>=12`).
            // When OPTC_SPEC_BAYESIAN=1, preserves Phase D's zero-regression prose guarantee (`0 us/r` idle tax
            // & `sam=[0,0,0,0]` on uncached prose) while unlocking calibrated `SAM_SHORT K=4..15` drafter-skip
            // on coding/repetitive spans whenever conservative LCB E[tok]/ms beats DFlash-2!
            const auto& bcfg = bayesian_spec_.config();
            const bool bayesian_on = bcfg.bayesian_enabled;
            const int eff_sam_min_match = bayesian_on
                ? (bcfg.sam_short_hit_enabled ? bcfg.sam_short_min_match_len : bcfg.sam_burst_min_match_len)
                : ((can_use_dflash && !cfg_.sam_min_match_explicit) ? std::max(sam_min_match_, 10) : sam_min_match_);
            const int sam_min_k_prop = bayesian_on
                ? (bcfg.sam_short_hit_enabled ? bcfg.sam_short_min_k : bcfg.sam_burst_min_k)
                : (can_use_dflash ? 12 : 2);
            if (sam_active && chunk_token_cap >= sam_min_k_prop + 1) {
                int max_k = std::min(sam_max_k_, std::min(chunk_token_cap - 1, max_ctx_ - cur_pos_ - 3));
                if (!bayesian_on && can_use_dflash && !sam_hot) {
                    max_k = std::min(max_k, 15); // Wave N5 fallback: fast T=16 probe on first hit
                }
                if (max_k >= sam_min_k_prop) {
                    int32_t sam_draft[nemo_launch::kMaxSamTokens];
                    SamMatchInfo sinfo{};
                    const int k_prop = sam_propose_bounded(
                        sam_draft, max_k, eff_sam_min_match, &sinfo);
                    if (k_prop >= sam_min_k_prop) {
                        int k_run = k_prop;
                        SpecActionKind sam_act = (k_prop < 16)
                            ? SpecActionKind::SAM_SHORT : SpecActionKind::SAM_BURST;
                        bool run_sam = true;
                        if (bayesian_on) {
                            SpecStepQuery sq{};
                            sq.is_sampled           = !greedy;
                            sq.drafter_available    = can_use_dflash;
                            sq.drafter_is_tree      = use_tree_dflash_;
                            sq.sam_available        = true;
                            sq.sam_available_k      = k_prop;
                            sq.sam_match_len        = sinfo.match_len;
                            sq.max_tokens_remaining = std::min(chunk_token_cap - 1, max_ctx_ - cur_pos_ - 3);
                            sq.pre_step_feature     = PreDrawSlotFeature{}; // valid=false (causal; no realized tokens)
                            const SpecDecision dec = bayesian_spec_.select_action(sq);
                            if (dec.action == SpecActionKind::SAM_SHORT || dec.action == SpecActionKind::SAM_BURST) {
                                sam_act = dec.action;
                                k_run   = std::max(1, std::min(dec.width_k, k_prop));
                            } else {
                                run_sam = false;
                            }
                        }

                        if (run_sam) {
                            int32_t sam_emitted[nemo_launch::kMaxSamTokens];
                            int sam_acc = 0;
                            const auto t_sam0 = std::chrono::steady_clock::now();
                            const int n_commit = sam_verify_burst_locked(
                                next_tok, sam_draft, k_run, sp, greedy, sam_emitted, sam_acc);
                            const auto t_sam1 = std::chrono::steady_clock::now();

                            if (bayesian_on) {
                                const double sam_ms = std::chrono::duration<double, std::milli>(t_sam1 - t_sam0).count();
                                SpecStepOutcome sout{};
                                sout.action              = sam_act;
                                sout.width_k             = k_run;
                                sout.n_accepted          = sam_acc;
                                sout.is_sampled          = !greedy;
                                sout.sam_match_len       = sinfo.match_len;
                                sout.observed_latency_ms = (sam_ms >= 0.05 && sam_ms <= 5000.0) ? sam_ms : 0.0;
                                bayesian_spec_.observe_outcome(sout);
                                if (sam_act == SpecActionKind::SAM_SHORT) ++bayesian_sam_short_rounds_;
                                else ++bayesian_sam_burst_rounds_;
                            }

                            st.sam_rounds    += 1;
                            st.spec_rounds   += 1;
                            st.spec_drafted  += k_run;
                            st.spec_accepted += sam_acc;
                            st.spec_emitted  += n_commit;

                            for (int k = 0; k < n_commit; ++k) {
                                next_tok = sam_emitted[k];
                                if (!emit_token(next_tok)) break;
                                if (st.completion_tokens >= max_gen) break;
                            }
                            sam_hot = (n_commit >= (can_use_dflash ? (sam_act == SpecActionKind::SAM_SHORT ? 5 : 10) : 4));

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
            }

            // Path A: DFlash-2 SPEC_WHILE multi-round CUDA Graph
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (can_use_dflash && optc_nemo_spec_while() &&
                chunk_token_cap >= 2 && cur_pos_ + B_spec + 2 <= max_ctx_) {
                const int max_rounds = sam_hot ? 1 : effective_spec_while_chunk_rounds(cur_pos_);
                const int max_launch_tokens = std::min(chunk_token_cap, max_rounds * B_spec);
                ensure_qsa_kv_committed_locked(cur_pos_ + max_launch_tokens + B_spec);
                ensure_spec_while_graph(greedy);
                sam_hot = false;
                nemo_launch::SpecWhileControlDevice ctrl{};
                ctrl.rounds_executed = 0;
                ctrl.max_rounds      = static_cast<uint32_t>(max_rounds);
                ctrl.emitted_tokens  = 0;
                ctrl.max_emit_tokens = chunk_token_cap;
                ctrl.max_ctx         = max_ctx_;
                ctrl.B               = B_spec;
                ctrl.vocab_size      = V_;
                ctrl.use_pen         = 0;
                ctrl.num_eos         = std::min(static_cast<int>(eos_ids_.size()), nemo_launch::kMaxWhileEos);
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

                nemo_launch::launch_spec_while_init(
                    d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                    d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                    sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature), st_main_);

                OPTC_CK(cudaGraphLaunch(greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

                int r_idx = 0;
                bool sam_wakeup = false;
                auto t_poll0 = std::chrono::steady_clock::now();
                auto t_round_prev = t_poll0;
                while (r_idx < max_rounds) {
                    const volatile int32_t ready = h_spec_while_io_->rounds[r_idx].n_commit_ready;
                    if (ready > 0) {
                        const auto& rec = h_spec_while_io_->rounds[r_idx];
                        st.spec_rounds   += 1;
                        st.spec_drafted  += (B_spec - 1);
                        st.spec_accepted += rec.accepted_draft;
                        st.spec_emitted  += ready;

                        if (bayesian_on) {
                            const auto t_rnow = std::chrono::steady_clock::now();
                            const double r_ms = std::chrono::duration<double, std::milli>(t_rnow - t_round_prev).count();
                            t_round_prev = t_rnow;
                            SpecStepOutcome dout{};
                            dout.action              = SpecActionKind::DRAFTER;
                            dout.width_k             = B_spec - 1;
                            dout.n_accepted          = rec.accepted_draft;
                            dout.is_sampled          = !greedy;
                            dout.observed_latency_ms = (r_ms >= 0.05 && r_ms <= 5000.0) ? r_ms : 0.0;
                            bayesian_spec_.observe_outcome(dout);
                        }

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
                            int32_t probe_buf[nemo_launch::kMaxSamTokens];
                            SamMatchInfo pinfo{};
                            const int probe_rem = std::max(0, max_gen - st.completion_tokens - 1);
                            const int probe_req = bayesian_on
                                ? std::min(sam_max_k_, std::max(sam_min_k_prop, probe_rem))
                                : sam_min_k_prop;
                            const int kp = (probe_req >= sam_min_k_prop)
                                ? sam_propose_bounded(probe_buf, probe_req, eff_sam_min_match, &pinfo)
                                : 0;
                            if (kp >= sam_min_k_prop &&
                                (!bayesian_on || bayesian_would_prefer_sam_const(
                                    !greedy, can_use_dflash, kp, pinfo.match_len, probe_rem))) {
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
                            if (bayesian_on) {
                                SpecStepOutcome dout{};
                                dout.action              = SpecActionKind::DRAFTER;
                                dout.width_k             = B_spec - 1;
                                dout.n_accepted          = rec.accepted_draft;
                                dout.is_sampled          = !greedy;
                                dout.observed_latency_ms = 0.0;
                                bayesian_spec_.observe_outcome(dout);
                            }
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
                    const uint32_t n_exec = std::min<uint32_t>(n_exec_raw, nemo_launch::kSpecWhileMaxRounds);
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
                ensure_qsa_kv_committed_locked(cur_pos_ + B_spec);
                ensure_spec_graph(greedy);
                const auto t_sg0 = std::chrono::steady_clock::now();
                if (use_tree_dflash_) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                    nemo_launch::SpecWhileControlDevice ctrl{};
                    ctrl.rounds_executed = 0;
                    ctrl.max_rounds      = 1;
                    ctrl.emitted_tokens  = 0;
                    ctrl.max_emit_tokens = chunk_token_cap;
                    ctrl.max_ctx         = max_ctx_;
                    ctrl.B               = B_spec;
                    ctrl.vocab_size      = V_;
                    ctrl.use_pen         = 0;
                    ctrl.num_eos         = std::min(static_cast<int>(eos_ids_.size()), nemo_launch::kMaxWhileEos);
                    for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];
                    ctrl.next_anchor_tok = next_tok;
                    ctrl.next_anchor_pos = cur_pos_;
                    h_spec_while_io_->host_cancel = 0;
                    h_spec_while_io_->rounds[0].n_commit_ready = 0;

                    nemo_launch::launch_spec_while_init(
                        d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                        d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                        sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature), st_main_);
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
                    if (bayesian_on) {
                        const double sg_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_sg0).count();
                        SpecStepOutcome dout{};
                        dout.action              = SpecActionKind::DRAFTER;
                        dout.width_k             = B_spec - 1;
                        dout.n_accepted          = accepted;
                        dout.is_sampled          = !greedy;
                        dout.observed_latency_ms = (sg_ms >= 0.05 && sg_ms <= 5000.0) ? sg_ms : 0.0;
                        bayesian_spec_.observe_outcome(dout);
                    }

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
                    if (bayesian_on) {
                        const double sg_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_sg0).count();
                        SpecStepOutcome dout{};
                        dout.action              = SpecActionKind::DRAFTER;
                        dout.width_k             = B_spec - 1;
                        dout.n_accepted          = accepted;
                        dout.is_sampled          = !greedy;
                        dout.observed_latency_ms = (sg_ms >= 0.05 && sg_ms <= 5000.0) ? sg_ms : 0.0;
                        bayesian_spec_.observe_outcome(dout);
                    }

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
                const int steps = std::min(chunk_token_cap, sam_hot ? 1 : effective_while_chunk_steps(cur_pos_));
                ensure_qsa_kv_committed_locked(cur_pos_ + steps);
                ensure_while_graph(greedy);
                sam_hot = false;

                nemo_launch::WhileControlDevice ctrl{};
                ctrl.steps_executed = 0;
                ctrl.max_steps      = static_cast<uint32_t>(steps);
                ctrl.vocab_size     = V_;
                ctrl.use_pen        = use_pen;
                ctrl.num_eos        = std::min(static_cast<int>(eos_ids_.size()), nemo_launch::kMaxWhileEos);
                for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];

                h_while_io_->host_cancel = 0;
                for (int s = 0; s < steps; ++s) h_while_io_->out_ring[s] = -1;

                const int32_t while_init_tok = next_tok;
                const int     while_start_pos = cur_pos_;
                nemo_launch::launch_while_init(
                    d_while_ctrl_, d_sp_, d_tok_in_, d_pos_ids_, d_token_counts_,
                    sp, ctrl, while_init_tok, while_start_pos, st_main_);

                OPTC_CK(cudaGraphLaunch(greedy ? g_while_greedy_exec_ : g_while_sample_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

                int s_idx = 0;
                bool sam_wakeup = false;
                auto t_poll0 = std::chrono::steady_clock::now();
                auto t_step_prev = t_poll0;
                while (s_idx < steps) {
                    const volatile int32_t tk = h_while_io_->out_ring[s_idx];
                    if (tk >= 0) {
                        next_tok = tk;
                        st.t1_tail_rounds += 1;
                        if (bayesian_on) {
                            const auto t_snow = std::chrono::steady_clock::now();
                            const double s_ms = std::chrono::duration<double, std::milli>(t_snow - t_step_prev).count();
                            t_step_prev = t_snow;
                            SpecStepOutcome pout{};
                            pout.action              = SpecActionKind::PLAIN;
                            pout.width_k             = 0;
                            pout.n_accepted          = 0;
                            pout.is_sampled          = !greedy;
                            pout.observed_latency_ms = (s_ms >= 0.05 && s_ms <= 5000.0) ? s_ms : 0.0;
                            bayesian_spec_.observe_outcome(pout);
                        }
                        if (!emit_token(tk) || st.completion_tokens >= max_gen) {
                            h_while_io_->host_cancel = 1;
                        } else if (sam_active && !sam_wakeup && (s_idx + 1 < steps) &&
                                   (max_gen - st.completion_tokens >= sam_min_k_prop + 1)) {
                            int32_t probe_buf[nemo_launch::kMaxSamTokens];
                            SamMatchInfo pinfo{};
                            const int probe_rem = std::max(0, max_gen - st.completion_tokens - 1);
                            const int probe_req = bayesian_on
                                ? std::min(sam_max_k_, std::max(sam_min_k_prop, probe_rem))
                                : 2;
                            const int kp = (probe_req >= sam_min_k_prop)
                                ? sam_propose_bounded(probe_buf, probe_req, eff_sam_min_match, &pinfo)
                                : 0;
                            if (kp >= sam_min_k_prop &&
                                (!bayesian_on || bayesian_would_prefer_sam_const(
                                    !greedy, /*drafter_avail=*/false, kp, pinfo.match_len, probe_rem))) {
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
            const auto t_t1_0 = std::chrono::steady_clock::now();
            next_tok = decode_step_t1_graphed_locked(fed_tok, sp, greedy, use_pen);
            if (bayesian_on) {
                const double t1_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_t1_0).count();
                SpecStepOutcome pout{};
                pout.action              = SpecActionKind::PLAIN;
                pout.width_k             = 0;
                pout.n_accepted          = 0;
                pout.is_sampled          = !greedy;
                pout.observed_latency_ms = (t1_ms >= 0.05 && t1_ms <= 5000.0) ? t1_ms : 0.0;
                bayesian_spec_.observe_outcome(pout);
            }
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

        // Wave 2B Lever #5: Write-through newly saved PrefixSnapshot(s) to NVMe Disk KV Cache
        // (runs AFTER `t_dec1` and client streaming so TTFT & decode throughput see 0 ms disk stall!)
        if (disk_kv_cache_ != nullptr) {
            bool any_unpersisted = false;
            for (const auto& s : prefix_snaps_) {
                if (!s.disk_persisted) { any_unpersisted = true; break; }
            }
            if (any_unpersisted) {
                sync_pending_snapshot_locked();
                for (auto& s : prefix_snaps_) {
                    if (!s.disk_persisted) {
                        (void)persist_snapshot_to_disk_locked(s);
                    }
                }
            }
        }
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

        nemo_launch::SampleParamsDevice sp{};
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
                    nemo_launch::SpecWhileControlDevice ctrl{};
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
                    nemo_launch::launch_spec_while_init(
                        d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                        d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                        sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature), st_main_);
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

                ensure_qsa_kv_committed_locked(cur_pos_ + B);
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
                    nemo_launch::SpecWhileControlDevice ctrl{};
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
                    nemo_launch::launch_spec_while_init(
                        d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                        d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                        sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature), st_main_);
                    ensure_qsa_kv_committed_locked(cur_pos_ + B);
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

                    ensure_qsa_kv_committed_locked(cur_pos_ + B);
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
                auto check_tree_while_parity = [&](const nemo_launch::SampleParamsDevice& sp_chk,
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
                        const int max_rds = std::min(8, nemo_launch::kSpecWhileMaxRounds);
                        nemo_launch::SpecWhileControlDevice ctrl{};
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

                        nemo_launch::launch_spec_while_init(
                            d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                            d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
                            sp_chk, ctrl, /*draft_temp=*/0.0f, sp_chk.seed, effective_tree_tau(sp_chk.temperature), st_main_);
                        ensure_qsa_kv_committed_locked(cur_pos_ + rem + B);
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

                nemo_launch::SampleParamsDevice sp_stoch{};
                sp_stoch.top_k       = nemo_launch::kMaxTopK;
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
            auto check_sam_parity = [&](const nemo_launch::SampleParamsDevice& sp_chk,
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

                int32_t emitted[nemo_launch::kMaxSamTokens];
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
            nemo_launch::SampleParamsDevice sp_sam_stoch{};
            sp_sam_stoch.top_k       = nemo_launch::kMaxTopK;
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
        bayesian_spec_.reset();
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
    nemo_launch::SampleParamsDevice*     d_sp_ = nullptr;
    nemo_launch::WhileControlDevice*     d_while_ctrl_ = nullptr;
    nemo_launch::SpecWhileControlDevice* d_spec_ctrl_ = nullptr;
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
    nemo_launch::GdpTreeCommitCache gdp_commit_cache_{};
    void*                                                      d_gdp_sam_commit_cache_raw_ = nullptr;
    nemo_launch::GdpTreeCommitCache gdp_sam_commit_cache_{};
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
    nemo_launch::DFlash2TreePlanDevice*                            d_tree_plan_ = nullptr;
    int32_t*                                                   d_tree_win_path_ = nullptr;
    int32_t*                                                   d_tree_emit_tokens_ = nullptr;
    int32_t*                                                   d_tree_n_commit_ = nullptr;
    int32_t*                                                   d_tree_pre_anchor_pos_ = nullptr;
    __nv_bfloat16*                                             d_tap_compact_ = nullptr;
    nemo_launch::DFlash2IngestTreeDesc                             dflash_ingest_tree_desc_{};

    // Zero-copy mapped host I/O
    nemo_launch::MappedIoBlock*     h_mapped_io_ = nullptr;
    nemo_launch::MappedIoBlock*     d_mapped_io_ = nullptr;
    nemo_launch::WhileIoMapped*     h_while_io_ = nullptr;
    nemo_launch::WhileIoMapped*     d_while_io_ = nullptr;
    nemo_launch::SpecWhileIoMapped* h_spec_while_io_ = nullptr;
    nemo_launch::SpecWhileIoMapped* d_spec_while_io_ = nullptr;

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
    cudaGraph_t     g_sam_greedy_[nemo_launch::kSamBuckets]{};
    cudaGraphExec_t g_sam_greedy_exec_[nemo_launch::kSamBuckets]{};
    cudaGraph_t     g_sam_sample_[nemo_launch::kSamBuckets]{};
    cudaGraphExec_t g_sam_sample_exec_[nemo_launch::kSamBuckets]{};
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

    // Wave 2B Lever #3: Online Bayesian Speculation Controller + Short-Hit SAM K=4..15
    BayesianSpecController     bayesian_spec_;
    uint64_t                   bayesian_sam_short_rounds_ = 0;
    uint64_t                   bayesian_sam_burst_rounds_ = 0;

    // Wave 2B Lever #4: CUDA VMM Lazy KV Backing
    bool                           use_vmm_kv_ = true;
    bool                           vmm_kv_active_ = false;
    int                            vmm_committed_slots_ = 0;
    std::vector<QsaVmmLayerArenas> qsa_vmm_;

    // Wave 2B Lever #5: Persistent NVMe Disk KV Prefix Cache
    std::unique_ptr<DiskKvCache> disk_kv_cache_;
    std::string                  disk_model_fp_;
    std::string                  disk_kv_mode_;
    uint64_t                     disk_kv_hits_ = 0;
    uint64_t                     disk_kv_writes_ = 0;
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
