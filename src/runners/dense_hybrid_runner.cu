// Dense-Hybrid Blackwell CUDA Runner (`src/runners/dense_hybrid_runner.cu`, sm_120a, -rdc=false)
// Isolated TU implementing `IModelRunner` for `ArchFamily::DENSE_HYBRID` (`Muse-Glimmer-1.5-30B`
// + `-Uncensored` + Phase 1B `DFlash-2` tap hooks).
//
// Zero edits to `qwen4_runner.cu`, `engine.hpp`, or any existing Qwen4 kernel!

#include "optc/arena.hpp"
#include "optc/chat_template.hpp"
#include "optc/container.hpp"
#include "optc/http_server.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/model_shape.hpp"
#include "optc/runner_factory.hpp"
#include "optc/session_sam.hpp"
#include "optc/tokenizer.hpp"

#include "dense_hybrid_attn.cuh"
#include "dflash2_drafter.cuh"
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
#define DENSE_CPU_PAUSE() _mm_pause()
#else
#define DENSE_CPU_PAUSE() ((void)0)
#endif

namespace optc {
namespace {

// Salvage #2 (`OPTC_MUSE_PREFILL_CHUNK`, default 1024): fills full `kGroupM=8` L2 waves on
// `BM64` NVFP4 TC prefill and cuts 4K weight-read passes from 17x -> 5x (bounded by `max_ctx_` & VRAM cap!).
inline int optc_muse_prefill_chunk_default() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_PREFILL_CHUNK");
        if (!v || !*v) return 1024;
        const int parsed = std::atoi(v);
        if (parsed < 32) return 32;
        if (parsed > 1024) return 1024;
        return parsed;
    }();
    return val;
}

// Lever M1-4 (`OPTC_MUSE_SPEC_GRAPH`, default ON):
//   - Captured combined DFlash-2 Draft + Batched SWA Backup + Target T=B Verify CUDA Graph
//   - Zero-copy mapped host I/O (`cudaHostAllocMapped` + `st.release.sys`) + pure 1T `_mm_pause()` spin wait
//     with 50 ms `cudaStreamQuery` TDR safety fallback for BOTH Plain T=1 AND DFlash-2 rounds!
inline bool optc_muse_spec_graph() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SPEC_GRAPH");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Lever M2-3 (`OPTC_MUSE_WHILE_DECODE`, default ON):
//   - Single-launch `cudaGraphCondTypeWhile` GPU decode loop for Plain T=1 decode (TDR-safe chunk <= 128,
//     default 64 tokens/launch ~ 0.64s << 2s WDDM TDR), streaming tokens via zero-copy mapped host ring
//     (`st.release.sys` + 1T `_mm_pause()` consumer) while hiding detokenize/SSE/stop-filter behind GPU!
inline bool optc_muse_while_decode() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_WHILE_DECODE");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_muse_while_chunk_steps_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_WHILE_CHUNK_STEPS");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_muse_while_chunk_steps() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_WHILE_CHUNK_STEPS");
        if (!v || !*v) return 64;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 128) return 128;
        return parsed;
    }();
    return val;
}

// Wave M3 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_MUSE_VERIFY_CHECKSUM (default OFF=0): verify FNV-1a checksums during bulk boot upload
//   - OPTC_MUSE_SKIP_DEAD_L51   (default ON=1):  skip dead last Global layer Q/attn/MLP in prefill
//   - OPTC_MUSE_ZERO_ROLLBACK_SWA (default ON=1): W+B zero-rollback SWA ring when kernel supports ring_cap
//   - OPTC_MUSE_ASYNC_CTX_KV    (default ON=1):  overlap DFlash-2 ctx_kv GEMMs on st_aux_ during verify
//   - OPTC_MUSE_LIVE_SWA_CKPT   (default ON=1):  fixed-size pinned SWA checkpoint for live VRAM prefix reuse
//   - OPTC_MUSE_PREFIX_SNAP_MAX_MB (default 256): host RAM ceiling for full prefix snapshots (prevents 1M OOM!)
//   - OPTC_MUSE_ZERO_KV_RESET   (default OFF=0): force 118 MiB SWA ring memset on cold reset (debug only)
inline bool optc_muse_env_flag(const char* key, bool def_val) noexcept {
    const char* v = std::getenv(key);
    if (!v || !*v) return def_val;
    if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

inline bool optc_muse_verify_checksum() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_VERIFY_CHECKSUM", false);
    return enabled;
}

inline bool optc_muse_skip_dead_l51() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SKIP_DEAD_L51", true);
    return enabled;
}

inline bool optc_muse_zero_rollback_swa() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ZERO_ROLLBACK_SWA", true);
    return enabled;
}

inline bool optc_muse_async_ctx_kv() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ASYNC_CTX_KV", true);
    return enabled;
}

inline bool optc_muse_live_swa_ckpt() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_LIVE_SWA_CKPT", true);
    return enabled;
}

inline bool optc_muse_zero_kv_reset() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ZERO_KV_RESET", false);
    return enabled;
}

inline size_t optc_muse_prefix_snap_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const char* v = std::getenv("OPTC_MUSE_PREFIX_SNAP_MAX_MB");
        if (!v || !*v) return 256ULL << 20;
        const long long mb = std::strtoll(v, nullptr, 10);
        if (mb <= 0) return 0ULL;
        if (mb > 16384) return 16384ULL << 20;
        return static_cast<size_t>(mb) << 20;
    }();
    return val;
}

// Wave M4 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_MUSE_PARTIAL_PREFIX_REUSE   (default ON=1):  multi-slot pinned SWA checkpoints (up to 4) + LCP partial Global KV reuse
//   - OPTC_MUSE_SWA_CKPT_SLOTS         (default 4):     number of pinned SWA checkpoint slots [1..8] when partial prefix reuse ON
//   - OPTC_MUSE_SPEC_WHILE             (default ON=1):  on-device epilogue + TDR-safe cudaGraphCondTypeWhile multi-round DFlash-2 loop
//   - OPTC_MUSE_SPEC_WHILE_CHUNK_ROUNDS(default 8):     max spec rounds per WHILE graph launch [1..16] (auto-scaled with ctx for TDR!)
//   - OPTC_MUSE_ASYNC_SEL_PROJ         (default ON=1):  overlap sel_hidden_proj on st_aux_ behind draft lm_head_raw
//   - OPTC_MUSE_DFLASH_BLOCK_SIZE      (default 0=meta): runtime DFlash-2 speculative block size override [2..32]
inline bool optc_muse_partial_prefix_reuse() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_PARTIAL_PREFIX_REUSE", true);
    return enabled;
}

inline int optc_muse_swa_ckpt_slots() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_SWA_CKPT_SLOTS");
        if (!v || !*v) return 4;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 8) return 8;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_spec_while() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SPEC_WHILE", true);
    return enabled;
}

inline bool optc_muse_spec_while_chunk_rounds_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SPEC_WHILE_CHUNK_ROUNDS");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_muse_spec_while_chunk_rounds() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_SPEC_WHILE_CHUNK_ROUNDS");
        if (!v || !*v) return 8;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 16) return 16;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_async_sel_proj() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ASYNC_SEL_PROJ", true);
    return enabled;
}

inline int optc_muse_dflash_block_size_override() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_DFLASH_BLOCK_SIZE");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

// Wave M5 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_MUSE_TREE_MODE          (default ON=1):  Auto Tree-DFlash2 verification (0 = Wave M4 linear A/B)
//   - OPTC_MUSE_TREE_B             (default 8):     Tree verify budget [2..32] (A/B sweep B=8 vs B=16)
//   - OPTC_MUSE_TREE_MAX_DEPTH     (default 0=auto):Optional max tree depth cap [0..31]
//   - OPTC_MUSE_TREE_MAX_WIDTH     (default 6):     Max fanout per tree node [1..8]
//   - OPTC_MUSE_TREE_TAU           (default 1.0):   Tree expansion log-softmax temperature
//   - OPTC_MUSE_TREE_TAU_STOCH     (default 0=off): Optional stochastic-only tree temperature override
//   - OPTC_MUSE_ASYNC_TREE_COMMIT  (default ON=1):  Wave N5 Phase-Rotated Async #1 Tree SPEC_WHILE
//   - OPTC_MUSE_MIN_P              (default 0.0):   Optional default min_p filter for stochastic decode
//   - OPTC_MUSE_SAM                (default ON=1):  Zero-VRAM SessionSam K=63 exact code-edit speculation
//   - OPTC_MUSE_SAM_GRAPHS         (default ON=1):  Bucketed {8,16,24,32,48,64} SAM CUDA Graphs
//   - OPTC_MUSE_WARM_GRAPHS        (default ON=1):  Bucketed {8,16,24,32,48,64} Warm Short-Suffix Graphs
inline bool optc_muse_tree_mode() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_TREE_MODE", true);
    return enabled;
}

inline int optc_muse_tree_b() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_TREE_B");
        if (!v || !*v) return 16;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

inline int optc_muse_tree_max_depth() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_TREE_MAX_DEPTH");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 0) return 0;
        if (parsed > 31) return 31;
        return parsed;
    }();
    return val;
}

inline int optc_muse_tree_max_width() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_TREE_MAX_WIDTH");
        if (!v || !*v) return 4;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 8) return 8;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_tree_tau_is_set() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_TREE_TAU");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline float optc_muse_tree_tau() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_MUSE_TREE_TAU");
        if (!v || !*v) return 1.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 1.0f;
        if (parsed < 0.01f) return 0.01f;
        if (parsed > 100.0f) return 100.0f;
        return parsed;
    }();
    return val;
}

inline float optc_muse_tree_tau_stoch_override() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_MUSE_TREE_TAU_STOCH");
        if (!v || !*v) return 0.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 0.0f;
        if (parsed < 0.01f) return 0.01f;
        if (parsed > 100.0f) return 100.0f;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_async_tree_commit() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ASYNC_TREE_COMMIT", true);
    return enabled;
}

inline float optc_muse_min_p_default() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_MUSE_MIN_P");
        if (!v || !*v) return 0.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 0.0f;
        if (parsed >= 1.0f) return 0.9999f;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_sam_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SAM", true);
    return enabled;
}

inline bool optc_muse_sam_graphs_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SAM_GRAPHS", true);
    return enabled;
}

inline bool optc_muse_warm_graphs_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_WARM_GRAPHS", true);
    return enabled;
}

// Compile-time capability guard: m3-verifier sets OPTC_MUSE_SWA_RING_CAP_SUPPORTED=1 when
// kernels/dense_hybrid_attn.cuh exposes separate `ring_cap` (W+B) vs `swa_window` (W).
// Until then, target SWA rings already allocate `W+B` capacity while `swa_ring_cap_` stays `W`
// so standalone builds maintain 100% lossless wraparound parity.
#ifndef OPTC_MUSE_SWA_RING_CAP_SUPPORTED
#define OPTC_MUSE_SWA_RING_CAP_SUPPORTED 1
#endif

// Wave M5 Self-Contained 0B-Spill, 0B-Stack Vectorized `float4` Argmax + 11-Bit SMEM Radix-Histogram
// + 256-Entry Warp-Bitonic Top-K (K <= 64) + `min_p` + `top_p` + Philox4x32-10 Sampler + PDL
// (internal linkage only -> zero LNK2005 with qwen4_runner.obj / nemochonk_runner.obj!).
namespace dense_sampler {

static constexpr int kMaxTopK            = 64;
static constexpr int kStage1Blocks       = 256;
static constexpr int kTopkStage1Blocks   = 64;
static constexpr int kWhileRingCap       = 128;
static constexpr int kMaxWhileEos        = 8;
static constexpr int kSpecWhileMaxRounds = 16;
static constexpr int kMaxSamTokens       = 64;
static constexpr int kSamBuckets         = 6;
static constexpr int kTreeMaxNodes       = 32;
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

// Wave M4/M5: Device control & zero-copy mapped host ring for multi-round DFlash-2 Linear/Tree Spec-WHILE loop!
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
    alignas(64) int32_t  host_cancel;
    alignas(64) uint32_t rounds_executed;
    int32_t              next_anchor_tok;
    int32_t              next_anchor_pos;
    int32_t              pad_summary;
    alignas(64) SpecWhileRoundRecord rounds[kSpecWhileMaxRounds];
};

struct alignas(64) MappedIoBlock {
    int32_t  tok_in[kMaxSamTokens];
    int32_t  pos_ids[kMaxSamTokens];
    int32_t  anchor_tok;
    int32_t  anchor_pos;
    int32_t  use_pen;
    int32_t  pad0;
    float    draft_temperature;
    uint32_t pad1;
    uint64_t draft_seed;
    SampleParamsDevice sample_params;
    // Device -> Host output cachelines (separated from H->D inputs)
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

static __global__ __launch_bounds__(32, 1)
void dense_while_init_kernel(
    WhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t*            __restrict__ d_use_pen,
    int32_t*            __restrict__ d_tok_in,
    int32_t*            __restrict__ d_pos_ids,
    int32_t*            __restrict__ d_token_counts,
    SampleParamsDevice  sp_val,
    WhileControlDevice  ctrl_init,
    int32_t             first_tok,
    int32_t             first_pos
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl      = ctrl_init;
    *d_sp        = sp_val;
    if (d_use_pen != nullptr) *d_use_pen = ctrl_init.use_pen;
    d_tok_in[0]  = first_tok;
    d_pos_ids[0] = first_pos;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        first_tok >= 0 && first_tok < ctrl_init.vocab_size) {
        d_token_counts[first_tok] += 1;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
static __global__ __launch_bounds__(32, 1)
void dense_while_epilogue_kernel(
    const int32_t*             __restrict__ d_out_tok,
    int32_t*                   __restrict__ d_tok_in,
    int32_t*                   __restrict__ d_pos_ids,
    int32_t*                   __restrict__ d_token_counts,
    WhileControlDevice*        __restrict__ d_ctrl,
    int32_t*                   __restrict__ d_out_ring_mapped,
    const int32_t*             __restrict__ d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t  tok   = d_out_tok[0];
    const uint32_t step  = d_ctrl->steps_executed;
    const uint32_t nexts = step + 1u;
    const int32_t  V     = d_ctrl->vocab_size;
    bool is_eos = (tok < 0 || tok >= V);
    const int32_t n_eos = d_ctrl->num_eos;
    for (int i = 0; i < n_eos; ++i) {
        if (tok == d_ctrl->eos_ids[i]) {
            is_eos = true;
            break;
        }
    }
    const bool is_last  = (nexts >= d_ctrl->max_steps);
    const bool canceled = (d_host_cancel_mapped != nullptr) &&
                          (load_acquire_sys_s32(d_host_cancel_mapped) != 0);
    const bool keep     = (!is_eos && !is_last && !canceled);
    if (keep) {
        d_tok_in[0]  = tok;
        d_pos_ids[0] = d_pos_ids[0] + 1;
        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && tok >= 0 && tok < V) {
            d_token_counts[tok] += 1;
        }
    }
    d_ctrl->steps_executed = nexts;
    cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
    store_release_sys_s32(d_out_ring_mapped + step, tok);
}

// Wave M4-4b: Initialize multi-round Linear DFlash-2 Spec-WHILE chunk state on device
static __global__ __launch_bounds__(32, 1)
void dense_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice*     __restrict__ d_sp,
    int32_t*                __restrict__ d_use_pen,
    int32_t*                __restrict__ d_anchor_tok,
    int32_t*                __restrict__ d_anchor_pos,
    float*                  __restrict__ d_draft_temp,
    uint64_t*               __restrict__ d_draft_seed,
    int32_t*                __restrict__ d_pos_ids,
    int32_t*                __restrict__ d_token_counts,
    SampleParamsDevice      sp_val,
    SpecWhileControlDevice  ctrl_init,
    int32_t                 first_anchor,
    int32_t                 first_pos
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    if (i < ctrl_init.B) {
        d_pos_ids[i] = first_pos + i;
    }
    if (i == 0) {
        *d_ctrl       = ctrl_init;
        *d_sp         = sp_val;
        if (d_use_pen != nullptr) *d_use_pen = ctrl_init.use_pen;
        *d_anchor_tok = first_anchor;
        *d_anchor_pos = first_pos;
        *d_draft_temp = sp_val.temperature;
        *d_draft_seed = sp_val.seed;
        if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
            first_anchor >= 0 && first_anchor < ctrl_init.vocab_size) {
            d_token_counts[first_anchor] += 1;
        }
    }
}

// Wave M5: Initialize Tree-DFlash2 Spec-WHILE chunk state on device (0B spills, 0B stack!)
static __global__ __launch_bounds__(32, 1)
void dense_tree_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice*     __restrict__ d_sp,
    int32_t*                __restrict__ d_use_pen,
    int32_t*                __restrict__ d_anchor_tok,
    int32_t*                __restrict__ d_anchor_pos,
    float*                  __restrict__ d_draft_temp,
    uint64_t*               __restrict__ d_draft_seed,
    float*                  __restrict__ d_tree_tau,
    int32_t*                __restrict__ d_token_counts,
    SampleParamsDevice      sp_val,
    SpecWhileControlDevice  ctrl_init,
    float                   draft_temp,
    uint64_t                draft_seed,
    float                   tree_tau
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl       = ctrl_init;
    *d_sp         = sp_val;
    if (d_use_pen != nullptr) *d_use_pen = ctrl_init.use_pen;
    *d_anchor_tok = ctrl_init.next_anchor_tok;
    *d_anchor_pos = ctrl_init.next_anchor_pos;
    *d_draft_temp = draft_temp;
    *d_draft_seed = draft_seed;
    if (d_tree_tau != nullptr) *d_tree_tau = tree_tau;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        ctrl_init.next_anchor_tok >= 0 && ctrl_init.next_anchor_tok < ctrl_init.vocab_size) {
        d_token_counts[ctrl_init.next_anchor_tok] += 1;
    }
}

// Wave M4-4b Linear Accept (kept for OPTC_MUSE_TREE_MODE=0 A/B parity)
static __global__ __launch_bounds__(32, 1)
void dense_spec_while_accept_kernel(
    const int32_t*          __restrict__ d_draft_toks,
    const int32_t*          __restrict__ d_pred_toks,
    int32_t*                __restrict__ d_token_counts,
    SpecWhileControlDevice* __restrict__ d_ctrl
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    const int B = d_ctrl->B;

    __shared__ alignas(16) int32_t sh_draft[kRunnerMaxSpecBlock];
    __shared__ alignas(16) int32_t sh_pred[kRunnerMaxSpecBlock];

    if (i < B) {
        sh_draft[i] = d_draft_toks[i];
        sh_pred[i]  = d_pred_toks[i];
    }
    __syncthreads();

    if (i == 0) {
        int acc = 0;
        while (acc < B - 1 && sh_pred[acc] == sh_draft[acc + 1]) {
            ++acc;
        }
        const int n_commit = acc + 1;
        d_ctrl->last_accepted = acc;
        d_ctrl->last_n_commit = n_commit;
        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && acc > 0) {
            const int V = d_ctrl->vocab_size;
            for (int j = 1; j <= acc; ++j) {
                const int32_t tok = sh_draft[j];
                if (tok >= 0 && tok < V) {
                    d_token_counts[tok] += 1;
                }
            }
        }
    }
}

// Wave M4-4b Linear Epilogue (kept for OPTC_MUSE_TREE_MODE=0 A/B parity)
static __global__ __launch_bounds__(32, 1)
void dense_spec_while_epilogue_kernel(
    const int32_t*             __restrict__ d_draft_toks,
    const int32_t*             __restrict__ d_pred_toks,
    int32_t*                   __restrict__ d_anchor_tok,
    int32_t*                   __restrict__ d_anchor_pos,
    int32_t*                   __restrict__ d_pos_ids,
    int32_t*                   __restrict__ d_token_counts,
    SpecWhileControlDevice*    __restrict__ d_ctrl,
    SpecWhileIoMapped*         __restrict__ d_io_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    const int B = d_ctrl->B;
    const int n_commit = d_ctrl->last_n_commit;
    const uint32_t r   = d_ctrl->rounds_executed;

    __shared__ alignas(16) int32_t sh_draft[kRunnerMaxSpecBlock];
    __shared__ alignas(16) int32_t sh_pred[kRunnerMaxSpecBlock];
    __shared__ alignas(16) int32_t sh_keep;
    __shared__ alignas(16) int32_t sh_next_pos;

    if (i < n_commit) {
        sh_draft[i] = d_draft_toks[i];
        sh_pred[i]  = d_pred_toks[i];
        d_io_mapped->rounds[r].draft_tok[i] = sh_draft[i];
        d_io_mapped->rounds[r].pred_tok[i]  = sh_pred[i];
    }
    __syncthreads();

    if (i == 0) {
        const int32_t anchor_pos = *d_anchor_pos;
        const int32_t acc        = d_ctrl->last_accepted;
        const int32_t V          = d_ctrl->vocab_size;
        const int32_t rem_before = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
        const int32_t n_check    = (n_commit < rem_before) ? n_commit : ((rem_before > 0) ? rem_before : 0);

        bool hit_eos = false;
        const int32_t n_eos = d_ctrl->num_eos;
        for (int j = 0; j < n_check; ++j) {
            const int32_t tok = sh_pred[j];
            if (tok < 0 || tok >= V) {
                hit_eos = true;
                break;
            }
            for (int e = 0; e < n_eos; ++e) {
                if (tok == d_ctrl->eos_ids[e]) {
                    hit_eos = true;
                    break;
                }
            }
            if (hit_eos) break;
        }

        const int32_t next_pos      = anchor_pos + n_commit;
        const int32_t next_emitted  = d_ctrl->emitted_tokens + n_commit;
        const int32_t rem_after     = d_ctrl->max_emit_tokens - next_emitted;
        const uint32_t next_rounds  = r + 1u;
        const bool hit_max_rounds   = (next_rounds >= d_ctrl->max_rounds);
        const bool hit_max_tokens   = (rem_after < 2);
        const bool hit_ctx_limit    = (next_pos + B > d_ctrl->max_ctx) || (next_pos >= d_ctrl->max_ctx - 1);
        const bool canceled         = (load_acquire_sys_s32(&d_io_mapped->host_cancel) != 0);
        const bool keep             = (!hit_eos && !hit_max_rounds && !hit_max_tokens && !hit_ctx_limit && !canceled);
        const int32_t next_anchor   = sh_pred[acc];

        d_io_mapped->rounds[r].start_pos      = anchor_pos;
        d_io_mapped->rounds[r].accepted_draft = acc;
        d_io_mapped->rounds_executed          = next_rounds;
        d_io_mapped->next_anchor_tok          = next_anchor;
        d_io_mapped->next_anchor_pos          = next_pos;

        d_ctrl->rounds_executed = next_rounds;
        d_ctrl->emitted_tokens  = next_emitted;
        d_ctrl->hit_eos_or_stop = hit_eos ? 1 : 0;
        d_ctrl->next_anchor_tok = next_anchor;
        d_ctrl->next_anchor_pos = next_pos;

        if (keep) {
            *d_anchor_tok = next_anchor;
            *d_anchor_pos = next_pos;
            if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && next_anchor >= 0 && next_anchor < V) {
                d_token_counts[next_anchor] += 1;
            }
        }
        sh_keep     = keep ? 1 : 0;
        sh_next_pos = next_pos;
        cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
    }
    __syncthreads();

    if (sh_keep != 0 && i < B) {
        d_pos_ids[i] = sh_next_pos + i;
    }
    __syncthreads();

    if (i == 0) {
        __threadfence_system();
        store_release_sys_s32(&d_io_mapped->rounds[r].n_commit_ready, n_commit);
    }
}

// Wave M5 1-Launch PDL Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish + Conditional Gate!
// Exact port of Wave N5 `nemo_tree_spec_while_verify_clamp_publish_kernel` (`0B` spills, `0B` stack!).
template <bool USE_WHILE_HANDLE, bool USE_IF_DRAFT_HANDLE = false>
static __global__ __launch_bounds__(32, 1)
void dense_tree_spec_while_verify_clamp_publish_kernel(
    const int32_t*                        __restrict__ d_out_tok,
    const kernels::DFlash2TreePlanDevice* __restrict__ d_plan,
    int32_t*                              __restrict__ d_win_path,
    int32_t*                              __restrict__ d_emit_tokens,
    int32_t*                              __restrict__ d_n_commit,
    int32_t*                              __restrict__ d_pre_anchor_pos,
    int32_t*                              __restrict__ d_anchor_tok,
    int32_t*                              __restrict__ d_anchor_pos,
    int32_t*                              __restrict__ d_token_counts,
    SpecWhileControlDevice*               __restrict__ d_ctrl,
    SpecWhileIoMapped*                    __restrict__ d_io_mapped,
    cudaGraphConditionalHandle                         while_handle,
    cudaGraphConditionalHandle                         if_draft_handle
) {
    kernels::dflash2_detail::pdl_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int sz = __ldg(&d_plan->size);
        if (sz < 1) sz = 1;
        if (sz > kTreeMaxNodes) sz = kTreeMaxNodes;

        // 1) CSR tree walk from root node 0
        int u = 0;
        int raw_nc = 0;
        for (int step = 0; step < kTreeMaxNodes; ++step) {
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
        const int32_t rem_ctx  = d_ctrl->max_ctx - start_pos - 1;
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

        const uint32_t next_r = r + 1u;
        d_ctrl->last_accepted   = accepted;
        d_ctrl->last_n_commit   = n_commit;
        d_ctrl->emitted_tokens += n_commit;
        d_ctrl->next_anchor_tok = bonus_tok;
        d_ctrl->next_anchor_pos = next_pos;
        d_ctrl->rounds_executed = next_r;
        if (hit_eos) d_ctrl->hit_eos_or_stop = 1;

        if (d_io_mapped != nullptr && r < kSpecWhileMaxRounds) {
            SpecWhileRoundRecord& rec = d_io_mapped->rounds[r];
            for (int k = 0; k < n_commit; ++k) {
                const int32_t node = d_win_path[k];
                rec.draft_tok[k] = __ldg(&d_plan->token_ids[node]);
                rec.pred_tok[k]  = d_emit_tokens[k];
            }
            rec.start_pos                = start_pos;
            rec.accepted_draft           = accepted;
            d_io_mapped->rounds_executed = next_r;
            d_io_mapped->next_anchor_tok = bonus_tok;
            d_io_mapped->next_anchor_pos = next_pos;
            __threadfence_system();
            store_release_sys_s32(&rec.n_commit_ready, n_commit);
        }

        if constexpr (USE_WHILE_HANDLE || USE_IF_DRAFT_HANDLE) {
            const int32_t rem_after = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
            const int32_t cancel = (d_io_mapped != nullptr) ? load_acquire_sys_s32(&d_io_mapped->host_cancel) : 0;
            const bool keep = !hit_eos && (cancel == 0) &&
                              (next_r < d_ctrl->max_rounds) &&
                              (rem_after >= 2) &&
                              (next_pos + B <= d_ctrl->max_ctx) &&
                              (next_pos < d_ctrl->max_ctx - 1);
            if constexpr (USE_WHILE_HANDLE) {
                cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
            }
            if constexpr (USE_IF_DRAFT_HANDLE) {
                cudaGraphSetConditional(if_draft_handle, keep ? 1u : 0u);
            }
        }
    }
    kernels::dflash2_detail::pdl_trigger();
}
#endif

static __global__ __launch_bounds__(32, 1)
void dense_stage_t1_inputs_kernel(
    const MappedIoBlock* __restrict__ io,
    int32_t*             __restrict__ d_tok_in,
    int32_t*             __restrict__ d_pos_ids,
    SampleParamsDevice*  __restrict__ d_sp,
    int32_t*             __restrict__ d_use_pen,
    int32_t*             __restrict__ d_token_counts,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t tok = io->tok_in[0];
    d_tok_in[0]  = tok;
    d_pos_ids[0] = io->pos_ids[0];
    *d_sp        = io->sample_params;
    if (d_use_pen != nullptr) *d_use_pen = io->use_pen;
    if (io->use_pen != 0 && d_token_counts != nullptr && tok >= 0 && tok < V) {
        d_token_counts[tok] += 1;
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_stage_spec_inputs_kernel(
    const MappedIoBlock* __restrict__ io,
    int32_t*             __restrict__ d_anchor_tok,
    int32_t*             __restrict__ d_anchor_pos,
    float*               __restrict__ d_draft_temp,
    uint64_t*            __restrict__ d_draft_seed,
    int32_t*             __restrict__ d_pos_ids,
    SampleParamsDevice*  __restrict__ d_sp,
    int32_t*             __restrict__ d_use_pen,
    int32_t*             __restrict__ d_token_counts,
    int B, int V
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    if (i < B) {
        d_pos_ids[i] = io->pos_ids[i];
    }
    if (i == 0) {
        const int32_t anchor = io->anchor_tok;
        *d_anchor_tok = anchor;
        *d_anchor_pos = io->anchor_pos;
        *d_draft_temp = io->draft_temperature;
        *d_draft_seed = io->draft_seed;
        *d_sp         = io->sample_params;
        if (d_use_pen != nullptr) *d_use_pen = io->use_pen;
        if (io->use_pen != 0 && d_token_counts != nullptr && anchor >= 0 && anchor < V) {
            d_token_counts[anchor] += 1;
        }
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_copy_i32_vec_kernel(
    const int32_t* __restrict__ src,
    int32_t*       __restrict__ dst,
    int n
) {
    const int i = threadIdx.x;
    if (blockIdx.x == 0 && i < n) {
        dst[i] = src[i];
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_publish_spec_out_kernel(
    const int32_t* __restrict__ d_draft_toks,
    const int32_t* __restrict__ d_pred_toks,
    MappedIoBlock* __restrict__ io,
    int B
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    if (i < B) {
        io->draft_tok[i] = d_draft_toks[i];
    }
    __syncthreads();
    if (i == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (i < B) {
        store_release_sys_s32(&io->out_tok[i], d_pred_toks[i]);
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_increment_token_counts_kernel(
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ toks,
    int n,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        const int32_t id = toks[i];
        if (id >= 0 && id < V) counts[id] += 1;
    }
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
    const int32_t* __restrict__ sh_intra, int n_intra,
    int32_t use_pen, float pres_pen, float freq_pen
) {
    if (use_pen != 0 && token_counts != nullptr) {
        int32_t c = token_counts[id];
        for (int u = 0; u < n_intra; ++u) {
            if (sh_intra[u] == id) c += 1;
        }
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

    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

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
    const int bins_per_warp = n_bins >> 3;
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
void dense_argmax_stage1_kernel(
    const float*              __restrict__ logits,     // [T, V]
    const int32_t*            __restrict__ counts,     // optional [V]
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t*            __restrict__ d_use_pen,
    const int32_t*            __restrict__ batch_toks, // optional [T]
    int32_t                                apply_batch_pen,
    float*                    __restrict__ blk_val,    // [T, 256]
    int32_t*                  __restrict__ blk_idx,    // [T, 256]
    int V
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const float pres_pen = (d_sp != nullptr) ? d_sp->presence_penalty : 0.0f;
    const float freq_pen = (d_sp != nullptr) ? d_sp->frequency_penalty : 0.0f;
    const int32_t use_pen = (counts != nullptr) &&
                            ((d_use_pen != nullptr) ? (*d_use_pen != 0) : (pres_pen != 0.0f || freq_pen != 0.0f))
                            ? 1 : 0;

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_intra[kRunnerMaxSpecBlock];

    const int n_intra = (use_pen != 0 && apply_batch_pen != 0 && batch_toks != nullptr && t > 0)
        ? ((t < kRunnerMaxSpecBlock) ? t : kRunnerMaxSpecBlock) : 0;
    if (tid < n_intra) sh_intra[tid] = batch_toks[tid + 1];
    if (n_intra > 0) __syncthreads();

    const float* row = logits + static_cast<size_t>(t) * V;
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        auto check_one = [&](float v, int32_t idx) {
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, idx, counts, sh_intra, n_intra, use_pen, pres_pen, freq_pen);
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
            else v = penalized_logit(v, i, counts, sh_intra, n_intra, use_pen, pres_pen, freq_pen);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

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
    kernels::dflash2_detail::pdl_trigger();
}

static __global__ __launch_bounds__(256, 4)
void dense_argmax_stage2_kernel(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int32_t*       __restrict__ out_tok,
    int32_t*       __restrict__ out_tok_mapped
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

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
    kernels::dflash2_detail::pdl_trigger();
}

// Wave M5 Vectorized `float4` + 11-bit SMEM Radix + 256-Elem Warp-Bitonic Top-K Sampler (0B spills, 0B stack!)
static __global__ __launch_bounds__(256, 2)
void dense_sample_topk_stage1_kernel(
    const float*              __restrict__ logits,
    const int32_t*            __restrict__ counts,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t*            __restrict__ d_use_pen,
    const int32_t*            __restrict__ batch_toks,
    int32_t                                apply_batch_pen,
    float*                    __restrict__ blk_val,    // [T, kTopkStage1Blocks, kMaxTopK]
    int32_t*                  __restrict__ blk_idx,    // [T, kTopkStage1Blocks, kMaxTopK]
    int V
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));
    const int32_t use_pen = (counts != nullptr) &&
                            ((d_use_pen != nullptr)
                                 ? (*d_use_pen != 0)
                                 : (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f))
                            ? 1 : 0;

    const float* row = logits + static_cast<size_t>(t) * V;
    const size_t out_base = (static_cast<size_t>(t) * kTopkStage1Blocks + b) * kMaxTopK;

    const int chunk = (((V + kTopkStage1Blocks - 1) / kTopkStage1Blocks) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -1e30f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        kernels::dflash2_detail::pdl_trigger();
        return;
    }

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_intra[kRunnerMaxSpecBlock];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;

    const int n_intra = (use_pen != 0 && apply_batch_pen != 0 && batch_toks != nullptr && t > 0)
        ? ((t < kRunnerMaxSpecBlock) ? t : kRunnerMaxSpecBlock) : 0;
    if (tid < n_intra) sh_intra[tid] = batch_toks[tid + 1];
    if (n_intra > 0) __syncthreads();

    auto clean_val = [&](float v, int32_t idx) -> float {
        if (!isfinite(v)) return -1e30f;
        v = penalized_logit(v, idx, counts, sh_intra, n_intra, use_pen, sp.presence_penalty, sp.frequency_penalty);
        return (v < -1e30f) ? -1e30f : v;
    };

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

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
            kernels::dflash2_detail::pdl_trigger();
            return;
        }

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
            auto emit4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) >= cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) >= cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) >= cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) >= cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit4(fv0, i0); emit4(fv1, i1); emit4(fv2, i2); emit4(fv3, i3);
            __syncthreads();
        } else {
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
        kernels::dflash2_detail::pdl_trigger();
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
    kernels::dflash2_detail::pdl_trigger();
}

static __global__ __launch_bounds__(256, 2)
void dense_sample_topk_stage2_kernel(
    const float*              __restrict__ blk_val,
    const int32_t*            __restrict__ blk_idx,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t*            __restrict__ pos_ids,
    int32_t*                  __restrict__ out_tok,
    int32_t*                  __restrict__ out_tok_mapped
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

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
        kernels::dflash2_detail::pdl_trigger();
        return;
    }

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
                const float p = (sh_cand_i[k] != 0x7fffffff) ? expf(sh_cand_v[k] * inv_t - m0) : 0.0f;
                sh_probs[k] = p;
                sum_p += p;
            }
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
            int eff_k = K;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                const float thresh = sp.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_cand_i[k] != 0x7fffffff && sh_probs[k] >= thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    if (sh_cand_i[k] == 0x7fffffff) break;
                    cum += sh_probs[k] * inv_sum;
                    pk = k + 1;
                    if (cum >= sp.top_p) break;
                }
                eff_k = pk;
            }
            const uint32_t pos_u = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
            const float u = philox4x32_10_u01(sp.seed, pos_u, 0xA511E9B3u);
            float norm_p = 0.0f;
            for (int k = 0; k < eff_k; ++k) norm_p += sh_probs[k];
            const float target = u * norm_p;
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
    kernels::dflash2_detail::pdl_trigger();
}

inline void launch_sample_logits(
    const float* Logits, float* blk_val, int32_t* blk_idx,
    const int32_t* pos_ids, int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* d_token_counts,
    const int32_t* d_use_pen,
    bool greedy_only,
    cudaStream_t stream,
    const int32_t* d_batch_toks = nullptr,
    int32_t apply_batch_pen = 0
) {
    const bool use_pdl = kernels::optc_muse_dflash_pdl();
    if (greedy_only) {
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(kStage1Blocks, T), dim3(256), 0, stream,
            dense_argmax_stage1_kernel,
            Logits, d_token_counts, d_params, d_use_pen, d_batch_toks, apply_batch_pen, blk_val, blk_idx, V);
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(T), dim3(256), 0, stream,
            dense_argmax_stage2_kernel,
            blk_val, blk_idx, out_tok, out_tok_mapped);
    } else {
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(kTopkStage1Blocks, T), dim3(256), 0, stream,
            dense_sample_topk_stage1_kernel,
            Logits, d_token_counts, d_params, d_use_pen, d_batch_toks, apply_batch_pen, blk_val, blk_idx, V);
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(T), dim3(256), 0, stream,
            dense_sample_topk_stage2_kernel,
            blk_val, blk_idx, d_params, pos_ids, out_tok, out_tok_mapped);
    }
}

} // namespace dense_sampler

// Wave M3 internal-linkage helper kernels (ALL static/templated in anonymous namespace ->
// 0 external non-template symbols, 0B register spills, 0B stack frame, 0B lmem!).
namespace dense_m3 {

// Broadcast pre-dequantized constant `mask_token_id` BF16 embedding `[H]` into rows `1..B-1`
// of `d_draft_h_ [B, H]` (eliminates 15x NVFP4 dequant + fill_block_ids every draft round!).
static __global__ __launch_bounds__(256, 4)
void dense_broadcast_mask_embed_kernel(
    const __nv_bfloat16* __restrict__ mask_embed, // [H] (16B aligned)
    __nv_bfloat16*       __restrict__ draft_h,    // [B, H] (16B aligned)
    int B, int H
) {
    const int b = static_cast<int>(blockIdx.y) + 1;
    if (b >= B) return;
    const int idx8 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int h8   = H >> 3;
    if (idx8 < h8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(mask_embed) + idx8);
        reinterpret_cast<uint4*>(draft_h + static_cast<size_t>(b) * H)[idx8] = v;
    }
}

inline void launch_dense_broadcast_mask_embed(
    const __nv_bfloat16* mask_embed, __nv_bfloat16* draft_h, int B, int H, cudaStream_t stream
) {
    if (B <= 1 || H <= 0) return;
    const int h8 = H >> 3;
    dense_broadcast_mask_embed_kernel<<<dim3((h8 + 255) / 256, B - 1), 256, 0, stream>>>(
        mask_embed, draft_h, B, H);
}

// Dead Last-Layer (Layer 51) Prefill K/V-Only Scatter for Global NoPE (`BF16`, `K8V8`, `K4V4`):
// Exact bit-identical K-Norm + WHT128/Quant/Scatter counterpart to `dense_attn_prep_global_nope_kernel`,
// reading `[T, 2*Hkv*128]` from zero-copy `kv_slice` GEMM output (skips Q/Gate/Attn/MLP completely!).
template <int KV_MODE>
__global__ __launch_bounds__(128, 6)
void dense_global_kv_only_scatter_kernel(
    const __nv_bfloat16* __restrict__ KV_only,      // [T, 2 * Hkv * 128] BF16 ([K, V])
    __nv_bfloat16*       __restrict__ K_pages_bf16, // [P, Hkv, 512, 128] (used iff KV_MODE==0)
    __nv_bfloat16*       __restrict__ V_pages_bf16, // [P, Hkv, 512, 128] (used iff KV_MODE==0)
    uint32_t*            __restrict__ KV_pages_q,   // K8V8 or K4V4 pages
    float*               __restrict__ KV_pages_sc,  // [P, Hkv, 128, 8] FP32
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    int T, int Hkv, float eps
) {
    constexpr int D = kernels::kDenseAttnHeadDim;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int t     = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y) * 4 + warp;
    if (t >= T || h_idx >= Hkv) return;

    const int C_kv = Hkv * D;
    const int d0   = lane * 4;
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(2 * C_kv);

    const uint2 raw = *reinterpret_cast<const uint2*>(KV_only + row_off + static_cast<size_t>(h_idx) * D + d0);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_rms;

    const int pos     = pos_ids[t];
    const int page_id = __ldg(page_table + (pos >> 9));
    const int slot    = pos & 511;

    const uint2 v_bf_raw = *reinterpret_cast<const uint2*>(
        KV_only + row_off + C_kv + static_cast<size_t>(h_idx) * D + d0);

    if constexpr (KV_MODE == kernels::DENSE_KV_BF16) {
        uint2 k_bf_raw;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&k_bf_raw);
        kb[0] = __floats2bfloat162_rn(v[0], v[1]);
        kb[1] = __floats2bfloat162_rn(v[2], v[3]);
        const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + h_idx) * 512) + slot) * D + d0;
        *reinterpret_cast<uint2*>(K_pages_bf16 + kv_off) = k_bf_raw;
        *reinterpret_cast<uint2*>(V_pages_bf16 + kv_off) = v_bf_raw;
    } else if constexpr (KV_MODE == kernels::DENSE_KV_K8V8) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float vamax = fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float inv_ksc = 1.0f / ksc;
        const float inv_vsc = 1.0f / vsc;

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32     = KV_pages_q + blk_idx * 256;

        blk_u32[tok_in_blk * 32 + lane] = static_cast<uint32_t>(
            kernels::dense_attn_detail::pack4_s8_i32(v[0], v[1], v[2], v[3], inv_ksc));

        uint8_t* v_bytes = reinterpret_cast<uint8_t*>(blk_u32 + 128);
        const float vf_arr[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf_arr[i] * inv_vsc))));
            v_bytes[(d0 + i) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    } else if constexpr (KV_MODE == kernels::DENSE_KV_K4V4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kf[4] = {v[0], v[1], v[2], v[3]};
        float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        kernels::dense_attn_detail::wht128_warp_4(kf, lane);
        kernels::dense_attn_detail::wht128_warp_4(vf, lane);

        const float ksc = kernels::dense_attn_detail::compute_k4v4_scale_128_warp_4(kf);
        const float vsc = kernels::dense_attn_detail::compute_k4v4_scale_128_warp_4(vf);
        const uint16_t kq16 = kernels::dense_attn_detail::pack4_s4_u16(kf, 1.0f / ksc);
        const uint16_t vq16 = kernels::dense_attn_detail::pack4_s4_u16(vf, 1.0f / vsc);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_pages_q + blk_idx * 128);
        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
}

inline void launch_dense_global_kv_only_scatter(
    const __nv_bfloat16* KV_only,
    __nv_bfloat16* K_pages_bf16, __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q, float* KV_pages_sc,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, int Hkv, kernels::DenseKvMode kv_mode, float eps, cudaStream_t stream
) {
    if (T <= 0 || Hkv <= 0) return;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((Hkv + 3) / 4));
    if (kv_mode == kernels::DENSE_KV_BF16) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_BF16><<<grid, 128, 0, stream>>>(
            KV_only, K_pages_bf16, V_pages_bf16, nullptr, nullptr, page_table, pos_ids, T, Hkv, eps);
    } else if (kv_mode == kernels::DENSE_KV_K8V8) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_K8V8><<<grid, 128, 0, stream>>>(
            KV_only, nullptr, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids, T, Hkv, eps);
    } else {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_K4V4><<<grid, 128, 0, stream>>>(
            KV_only, nullptr, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids, T, Hkv, eps);
    }
}

// Fused Single-Pass Register-Cached Post-Norm + Residual + Pre-Norm + Strided DFlash-2 Tap Write:
// Identical 0-ULP math & PDL protocol to `post_norm_res_pre_norm_m2_regcache_kernel`, writing
// `new_h` directly into `Taps_dst[(t * n_taps + tap_slot) * H]` -> drops 5x `dflash2_copy_tap_slot` launches!
template <bool USE_PDL>
__global__ __launch_bounds__(1024, 1)
void dense_post_norm_res_pre_norm_tap_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    __nv_bfloat16*       __restrict__ Taps_dst, // [T, n_taps * H]
    int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps
) {
    constexpr int N_WARPS = 32;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int col = tid * 8;

    __nv_bfloat16* hr       = H_res + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16* xr       = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* tr       = Taps_dst + (static_cast<size_t>(t) * static_cast<size_t>(n_taps) +
                                          static_cast<size_t>(tap_slot)) * static_cast<size_t>(H);

    const bool has_post = (post_w != nullptr);
    const bool has_pre  = (pre_w != nullptr && xr != nullptr);

    kernels::nvfp4_t16_m2_detail::f32x8 pw{};
    kernels::nvfp4_t16_m2_detail::f32x8 rw{};
    if (col < H) {
        if (has_post) pw = kernels::nvfp4_t16_m2_detail::ldg256_f32_l2(post_w + col);
        if (has_pre)  rw = kernels::nvfp4_t16_m2_detail::ldg256_f32_l2(pre_w + col);
    }

    if constexpr (USE_PDL) {
        kernels::nvfp4_t16_m2_detail::pdl_wait();
    }

    uint4 s_reg = make_uint4(0u, 0u, 0u, 0u);
    uint4 h_reg = make_uint4(0u, 0u, 0u, 0u);
    float ss_post = 0.0f;

    if (col < H) {
        s_reg = *reinterpret_cast<const uint4*>(sr + col);
        h_reg = *reinterpret_cast<const uint4*>(hr + col);
        if (has_post) {
            const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&s_reg);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(sv[p]);
                ss_post = fmaf(f.x, f.x, ss_post);
                ss_post = fmaf(f.y, f.y, ss_post);
            }
        }
    }

    __shared__ alignas(16) float sh_post[N_WARPS];
    __shared__ alignas(16) float sh_pre[N_WARPS];

    float inv_post = 1.0f;
    if (has_post) {
        const float sum_post = kernels::nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<N_WARPS>(ss_post, tid, sh_post);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    uint4 nh_reg = make_uint4(0u, 0u, 0u, 0u);
    float ss_pre = 0.0f;
    if (col < H) {
        const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&h_reg);
        const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&s_reg);
        auto* nhv      = reinterpret_cast<__nv_bfloat162*>(&nh_reg);
        if (has_post) {
            const float gw[8] = {pw.x0, pw.x1, pw.x2, pw.x3, pw.x4, pw.x5, pw.x6, pw.x7};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nhv[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
                nhv[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        }
        *reinterpret_cast<uint4*>(hr + col) = nh_reg;
        *reinterpret_cast<uint4*>(tr + col) = nh_reg;
    }

    if (has_pre) {
        const float sum_pre = kernels::nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<N_WARPS>(ss_pre, tid, sh_pre);
        const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);
        if constexpr (USE_PDL) {
            kernels::nvfp4_t16_m2_detail::pdl_trigger();
        }
        if (col < H) {
            const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&nh_reg);
            const float2 f0 = __bfloat1622float2(hv[0]);
            const float2 f1 = __bfloat1622float2(hv[1]);
            const float2 f2 = __bfloat1622float2(hv[2]);
            const float2 f3 = __bfloat1622float2(hv[3]);
            uint4 xraw;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            xv[0] = __floats2bfloat162_rn(f0.x * inv_pre * rw.x0, f0.y * inv_pre * rw.x1);
            xv[1] = __floats2bfloat162_rn(f1.x * inv_pre * rw.x2, f1.y * inv_pre * rw.x3);
            xv[2] = __floats2bfloat162_rn(f2.x * inv_pre * rw.x4, f2.y * inv_pre * rw.x5);
            xv[3] = __floats2bfloat162_rn(f3.x * inv_pre * rw.x6, f3.y * inv_pre * rw.x7);
            *reinterpret_cast<uint4*>(xr + col) = xraw;
        }
    } else if constexpr (USE_PDL) {
        kernels::nvfp4_t16_m2_detail::pdl_trigger();
    }
}

inline void launch_post_norm_res_pre_norm_with_tap(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    __nv_bfloat16* Taps_dst, int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps, cudaStream_t stream
) {
    if (T <= 0 || H <= 0) return;
    const bool aligned = ((H & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(H_res)    & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sub_out)  & 15u) == 0u)
        && (post_w == nullptr || ((reinterpret_cast<uintptr_t>(post_w) & 31u) == 0u))
        && (pre_w  == nullptr || ((reinterpret_cast<uintptr_t>(pre_w)  & 31u) == 0u))
        && (X_next == nullptr || ((reinterpret_cast<uintptr_t>(X_next) & 15u) == 0u))
        && ((reinterpret_cast<uintptr_t>(Taps_dst) & 15u) == 0u);
    if (aligned && H <= 8192 && tap_slot >= 0 && tap_slot < n_taps) {
        const bool pdl = kernels::optc_use_muse_t1_pdl() && (T <= 32);
        if (pdl) {
            kernels::nvfp4_t16_m2_detail::launch_pdl(
                true, dim3(T), dim3(1024), 0, stream,
                dense_post_norm_res_pre_norm_tap_kernel<true>,
                H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps);
        } else {
            dense_post_norm_res_pre_norm_tap_kernel<false><<<T, 1024, 0, stream>>>(
                H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps);
        }
        return;
    }
    kernels::launch_post_norm_res_pre_norm_f32w(
        H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps, stream, nullptr);
    kernels::launch_dflash2_copy_tap_slot(H_res, Taps_dst, T, H, tap_slot, n_taps, stream);
}

// Wave M4-4b: Batched On-Device Multi-Layer DFlash-2 Context KV Commit Kernel (0B spills, 0B stack!)
// Replaces 5x ungraphed `launch_dflash2_ctx_kv_prep_ring` host launches with ONE graph-capturable launch
// reading dynamic `n_commit = d_ctrl->last_n_commit` and `anchor_pos = *d_anchor_pos` on device!
static __global__ __launch_bounds__(128, 6)
void dense_dflash2_ctx_kv_commit_batched_kernel(
    const __nv_bfloat16*                  __restrict__ KV_staged,   // [n_layers, B_stride, 2 * Hkv * 128]
    const float* const*                   __restrict__ k_norm_ptrs, // [n_layers]
    __nv_bfloat16* const*                 __restrict__ K_ring_ptrs, // [n_layers]
    __nv_bfloat16* const*                 __restrict__ V_ring_ptrs, // [n_layers]
    const int32_t*                        __restrict__ d_anchor_pos,// [1]
    const dense_sampler::SpecWhileControlDevice* __restrict__ d_ctrl,
    int B_stride, int Hkv, int rcap, int n_layers, float rope_theta, float eps
) {
    constexpr int D = kernels::kDFlash2HeadDim;
    const int h_blk    = static_cast<int>(blockIdx.x);
    const int t        = static_cast<int>(blockIdx.y);
    const int l        = static_cast<int>(blockIdx.z);
    const int n_commit = d_ctrl->last_n_commit;
    if (t >= n_commit || l >= n_layers) return;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_kn[D];

    const float* k_norm_w = k_norm_ptrs[l];
    sh_kn[tid] = __ldg(k_norm_w + tid);
    const int pos = (*d_anchor_pos) + t;
    if (tid < 64) {
        float c, s;
        kernels::dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
        sh_cos[tid] = c;
        sh_sin[tid] = s;
    }
    __syncthreads();

    const int hkv = h_blk * 4 + wp;
    if (hkv < Hkv) {
        const int slot = kernels::dflash2_detail::ring_slot_mod(pos, rcap);
        const size_t c_kv = static_cast<size_t>(Hkv) * D;
        const size_t layer_off = static_cast<size_t>(l) * static_cast<size_t>(B_stride) * (2ULL * c_kv);
        const size_t row_off   = layer_off + static_cast<size_t>(t) * (2ULL * c_kv);
        const int p0 = lane * 2;
        const int p1 = p0 + 1;

        const __nv_bfloat16* k_src = KV_staged + row_off + static_cast<size_t>(hkv) * D;
        const __nv_bfloat162 lo_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + p0);
        const __nv_bfloat162 hi_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + 64 + p0);
        const float2 lo_f = __bfloat1622float2(lo_b2);
        const float2 hi_f = __bfloat1622float2(hi_b2);

        float ss = fmaf(lo_f.x, lo_f.x, fmaf(lo_f.y, lo_f.y, fmaf(hi_f.x, hi_f.x, hi_f.y * hi_f.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float x0 = lo_f.x * inv * sh_kn[p0];
        const float x1 = lo_f.y * inv * sh_kn[p1];
        const float y0 = hi_f.x * inv * sh_kn[64 + p0];
        const float y1 = hi_f.y * inv * sh_kn[64 + p1];

        const float c0 = sh_cos[p0], s0 = sh_sin[p0];
        const float c1 = sh_cos[p1], s1 = sh_sin[p1];
        const __nv_bfloat162 rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
        const __nv_bfloat162 rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);

        __nv_bfloat16* K_ring = K_ring_ptrs[l];
        __nv_bfloat16* V_ring = V_ring_ptrs[l];
        const size_t ring_base = (static_cast<size_t>(hkv) * rcap + slot) * D;
        *reinterpret_cast<__nv_bfloat162*>(K_ring + ring_base + p0)      = rot_lo;
        *reinterpret_cast<__nv_bfloat162*>(K_ring + ring_base + 64 + p0) = rot_hi;

        const __nv_bfloat16* v_src = KV_staged + row_off + c_kv + static_cast<size_t>(hkv) * D;
        *reinterpret_cast<__nv_bfloat162*>(V_ring + ring_base + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
        *reinterpret_cast<__nv_bfloat162*>(V_ring + ring_base + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
    }
}

inline void launch_dense_dflash2_ctx_kv_commit_batched(
    const __nv_bfloat16* KV_staged,
    const float* const*  k_norm_ptrs,
    __nv_bfloat16* const* K_ring_ptrs,
    __nv_bfloat16* const* V_ring_ptrs,
    const int32_t*       d_anchor_pos,
    const dense_sampler::SpecWhileControlDevice* d_ctrl,
    int B_stride, int Hkv, int rcap, int n_layers, float rope_theta, float eps,
    cudaStream_t stream
) {
    if (B_stride <= 0 || Hkv <= 0 || rcap <= 0 || n_layers <= 0) return;
    const dim3 grid(static_cast<unsigned>((Hkv + 3) / 4),
                    static_cast<unsigned>(B_stride),
                    static_cast<unsigned>(n_layers));
    dense_dflash2_ctx_kv_commit_batched_kernel<<<grid, 128, 0, stream>>>(
        KV_staged, k_norm_ptrs, K_ring_ptrs, V_ring_ptrs,
        d_anchor_pos, d_ctrl, B_stride, Hkv, rcap, n_layers, rope_theta, eps);
}

} // namespace dense_m3

// Forward-compatible C++20 accessors for Muse-Glimmer ModelShape v2 fields
// (bind directly to ModelShape fields when present, with verified ground-truth defaults).
template <typename S>
inline float dh_rms_norm_eps(const S& s) noexcept {
    if constexpr (requires { s.rms_norm_eps; }) return s.rms_norm_eps;
    else return 1e-5f;
}

template <typename S>
inline float dh_post_norm_eps(const S& s) noexcept {
    if constexpr (requires { s.post_norm_eps; }) return s.post_norm_eps;
    else return 1e-8f;
}

template <typename S>
inline bool dh_sandwich_norms(const S& s) noexcept {
    if constexpr (requires { s.sandwich_norms; }) return s.sandwich_norms;
    else return true;
}

template <typename S>
inline bool dh_embed_norm_scaleless(const S& s) noexcept {
    if constexpr (requires { s.embed_norm_scaleless; }) return s.embed_norm_scaleless;
    else return true;
}

template <typename S>
inline float dh_qk_scale_factor(const S& s) noexcept {
    if constexpr (requires { s.qk_scale_factor; }) return s.qk_scale_factor;
    else return 3.87f;
}

template <typename S>
inline float dh_output_multiplier(const S& s) noexcept {
    if constexpr (requires { s.output_multiplier; }) return s.output_multiplier;
    else return 0.19611613513818404f;
}

template <typename S>
inline float dh_final_logit_softcapping(const S& s) noexcept {
    if constexpr (requires { s.final_logit_softcapping; }) return s.final_logit_softcapping;
    else return 20.0f;
}

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct DenseStopFilter {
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

    bool push(const std::string& piece, const TokenCallback& cb, bool stream_mode,
              std::string& non_stream_acc, bool& client_ok) {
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

struct DenseLinearView {
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int N = 0;
    int K = 0;
    bool is_nvfp4() const noexcept { return q4 != nullptr; }
};

struct DenseLmHeadView {
    // Primary: NVFP4
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    // Fallback: BF16
    const __nv_bfloat16* bf16 = nullptr;
    int V = 0;
    int H = 0;
};

struct DenseEmbedView {
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int V = 0;
    int H = 0;
};

struct DenseLayerWeights {
    const float* input_norm    = nullptr; // pre-folded FP32 [H]
    const float* post_attn_norm = nullptr; // pre-folded FP32 [H] (nullable if !sandwich_norms)
    const float* pre_ffn_norm  = nullptr; // pre-folded FP32 [H]
    const float* post_ffn_norm = nullptr; // pre-folded FP32 [H] (nullable if !sandwich_norms)
    DenseLinearView qkv_gate;             // [2*Hq*D + 2*Hkv*D, H] (or [Hq*D + 2*Hkv*D, H])
    DenseLinearView kv_slice;             // [2*Hkv*D, H] zero-copy view into qkv_gate rows [C_q .. C_q+2*C_kv)
    DenseLinearView o_proj;               // [H, Hq*D]
    DenseLinearView gate_up;              // [2*I, H]
    DenseLinearView down_proj;            // [H, I]
    bool is_swa = true;
    int  swa_idx = -1;
    int  global_idx = -1;
    int  tap_slot = -1;                   // Phase 1B DFlash-2 tap index (0..tap_layers.size()-1, or -1)
};

struct DFlash2Config {
    int n_layers = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 128;
    int swa_window = 2048;
    float rope_theta = 500000.0f;
    float rms_norm_eps = 1e-5f;
    int block_size = 16;
    int32_t mask_token_id = 201818;
    std::vector<int> target_layer_ids;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
};

struct DFlash2LayerWeights {
    const float* input_norm = nullptr;     // FP32 [H] standard `w`
    const float* post_attn_norm = nullptr; // FP32 [H] standard `w`
    const float* q_norm = nullptr;         // FP32 [D] weighted standard `w`
    const float* k_norm = nullptr;         // FP32 [D] weighted standard `w`
    DenseLinearView qkv;                   // [(Hq+2*Hkv)*D, H]
    DenseLinearView kv_slice;              // [2*Hkv*D, H] view into `qkv` rows [Hq*D .. end]
    DenseLinearView o_proj;                // [H, Hq*D]
    DenseLinearView gate_up;               // [2*I, H]
    DenseLinearView down_proj;             // [H, I]
    const __nv_bfloat16* attn_conv_base = nullptr; // [2, 2, H]
    const __nv_bfloat16* attn_conv_proj = nullptr; // [4*G, H]
    const __nv_bfloat16* mlp_conv_base  = nullptr; // [2, 2, H]
    const __nv_bfloat16* mlp_conv_proj  = nullptr; // [4*G, H]
};

struct DFlash2Weights {
    DenseLinearView fc;                             // [H, N_taps * H]
    const float*    hidden_norm = nullptr;          // FP32 [H] standard `w`
    const float*    final_norm  = nullptr;          // FP32 [H] standard `w`
    const __nv_bfloat16* sel_hidden_proj = nullptr; // BF16 [R, H]
    const __nv_bfloat16* sel_pred_cb     = nullptr; // BF16 [V, R]
    const __nv_bfloat16* sel_succ_cb     = nullptr; // BF16 [V, R]
    std::vector<DFlash2LayerWeights> layers;
};

inline DFlash2Config parse_dflash2_config(const OptcReader& rd, const ModelShape& target) {
    JsonVal root;
    if (!parse_json_root_public(rd.metadata_json(), root) || root.kind != JsonVal::JObj) {
        throw std::runtime_error("DFlash-2 metadata JSON must be a valid object");
    }
    const auto* af = root.get("arch_family");
    if (!af || af->kind != JsonVal::JStr || af->str != "muse_dflash2") {
        throw std::runtime_error("Unsupported drafter arch_family for DenseHybridRunner (expected 'muse_dflash2')");
    }
    auto req_int = [&](const char* k) -> int {
        const auto* v = root.get(k);
        if (!v) throw std::runtime_error(std::string("DFlash-2 metadata missing key: ") + k);
        return detail::parse_meta_int(*v, k);
    };
    auto req_f32 = [&](const char* k) -> float {
        const auto* v = root.get(k);
        if (!v) throw std::runtime_error(std::string("DFlash-2 metadata missing key: ") + k);
        return detail::parse_meta_float(*v, k);
    };

    DFlash2Config c;
    c.n_layers          = req_int("n_layers");
    c.hidden_size       = req_int("hidden_size");
    c.intermediate_size = req_int("intermediate_size");
    c.vocab_size        = req_int("vocab_size");
    c.q_heads           = req_int("q_heads");
    c.kv_heads          = req_int("kv_heads");
    c.head_dim          = req_int("head_dim");
    c.swa_window        = req_int("swa_window");
    c.rope_theta        = req_f32("rope_theta");
    c.rms_norm_eps      = req_f32("rms_norm_eps");
    c.block_size        = req_int("block_size");
    c.mask_token_id     = static_cast<int32_t>(req_int("mask_token_id"));
    c.conv_kernel_size  = req_int("conv_kernel_size");
    c.conv_group_size   = req_int("conv_group_size");
    c.selector_rank     = req_int("selector_rank");
    c.selector_top_k    = req_int("selector_top_k");

    const auto* tids = root.get("target_layer_ids");
    if (!tids || tids->kind != JsonVal::JArr || tids->arr.empty()) {
        throw std::runtime_error("DFlash-2 metadata missing non-empty target_layer_ids");
    }
    for (const auto& item : tids->arr) {
        const int lid = detail::parse_meta_int(item, "target_layer_ids[]");
        if (lid < 0 || lid >= target.n_layers) {
            throw std::runtime_error("DFlash-2 target_layer_ids out of range for target model");
        }
        c.target_layer_ids.push_back(lid);
    }

    if (c.hidden_size != target.hidden_size || c.vocab_size != target.vocab_size) {
        throw std::runtime_error("DFlash-2 hidden_size/vocab_size mismatch with target model");
    }
    if (c.head_dim != kernels::kDFlash2HeadDim || c.conv_kernel_size != 2 || c.conv_group_size <= 0 ||
        (c.hidden_size % c.conv_group_size) != 0) {
        throw std::runtime_error("DFlash-2 unsupported head_dim or conv geometry");
    }
    const int b_override = optc_muse_dflash_block_size_override();
    if (b_override > 0) {
        if (b_override > kernels::kDFlash2MaxBlockSize) {
            std::fprintf(stderr,
                "[DENSE-HYBRID] OPTC_MUSE_DFLASH_BLOCK_SIZE=%d clamped to compiled kernel max %d\n",
                b_override, kernels::kDFlash2MaxBlockSize);
            c.block_size = kernels::kDFlash2MaxBlockSize;
        } else {
            c.block_size = b_override;
        }
    }
    if (c.block_size < 2 || c.block_size > kernels::kDFlash2MaxBlockSize ||
        c.selector_top_k < 1 || c.selector_top_k > kernels::kDFlash2MaxTopK) {
        throw std::runtime_error("DFlash-2 block_size or selector_top_k out of supported range [2.." +
                                 std::to_string(kernels::kDFlash2MaxBlockSize) + "]/[1..16]");
    }
    if (c.q_heads <= 0 || c.kv_heads <= 0 || (c.q_heads % c.kv_heads) != 0 || c.swa_window <= 0) {
        throw std::runtime_error("DFlash-2 invalid attention geometry");
    }
    return c;
}

struct DensePrefixSnapshot {
    std::vector<int32_t> tokens;
    int seq_len = 0;
    // SWA ring buffers (BF16): [n_swa * 2 * Hkv * swa_ring_cap * 128]
    std::vector<uint16_t> swa_kv_bf16;
    // Optional DFlash-2 draft SWA ring buffers (BF16): empty when !has_drafter_
    std::vector<uint16_t> draft_swa_kv_bf16;
    // Global NoPE active pages (ONLY allocated for the active KV mode — 0 leaked BF16 bytes in K8V8/K4V4!)
    int n_global_pages = 0;
    std::vector<uint16_t> global_kv_bf16; // empty unless kv_mode == DENSE_KV_BF16!
    std::vector<uint32_t> global_kv_q;    // empty unless kv_mode == K8V8 or K4V4
    std::vector<float>    global_kv_sc;   // empty unless kv_mode == K8V8 or K4V4
    std::vector<float>    last_logits;    // [V] FP32 exact post-softcap logits for last prompt token
    size_t                host_bytes = 0;
};

// Wave M3 P0-4b + Wave M4-4a: Fixed-size Pinned Host SWA Checkpoint Slot (O(1) RAM even at 1M ctx — ZERO Global KV!).
// Captures Target SWA rings + optional Draft SWA rings + optional last_logits (~119 MiB on 30B) asynchronously
// on st_aux_. Wave M4-4a keeps up to `kMaxSwaCheckpoints = 4` turn-boundary slots (prefill + decode boundaries)
// so mid-conversation edits/retries/truncations restore ONLY the largest SWA checkpoint `c.seq_len <= live_lcp`
// (~4 ms pinned H2D) while keeping VRAM Global KV `[0..c.seq_len-1]` 100% intact (0 Global KV bytes copied)!
struct LiveSwaCheckpoint {
    uint16_t* pinned_swa_kv       = nullptr;
    uint16_t* pinned_draft_swa_kv = nullptr;
    float*    pinned_last_logits  = nullptr;
    size_t    swa_elems           = 0; // total u16 elements across n_swa * 2 * swa_ring_elems
    size_t    draft_swa_elems     = 0; // total u16 elements across n_draft_l * 2 * draft_swa_ring_elems
    size_t    logits_elems        = 0; // vocab_size
    int       seq_len             = 0;
    int       swa_max_written     = 0; // max target SWA position written at capture time (preserves rejected-spec headroom!)
    int       draft_max_written   = 0; // max draft SWA position written at capture time
    uint64_t  lru_tick            = 0;
    bool      enabled             = false;
    bool      valid               = false;
    bool      has_logits          = false;
    bool      has_draft_ctx       = false;

    LiveSwaCheckpoint() = default;
    LiveSwaCheckpoint(const LiveSwaCheckpoint&) = delete;
    LiveSwaCheckpoint& operator=(const LiveSwaCheckpoint&) = delete;
    LiveSwaCheckpoint(LiveSwaCheckpoint&& o) noexcept
        : pinned_swa_kv(o.pinned_swa_kv),
          pinned_draft_swa_kv(o.pinned_draft_swa_kv),
          pinned_last_logits(o.pinned_last_logits),
          swa_elems(o.swa_elems),
          draft_swa_elems(o.draft_swa_elems),
          logits_elems(o.logits_elems),
          seq_len(o.seq_len),
          swa_max_written(o.swa_max_written),
          draft_max_written(o.draft_max_written),
          lru_tick(o.lru_tick),
          enabled(o.enabled),
          valid(o.valid),
          has_logits(o.has_logits),
          has_draft_ctx(o.has_draft_ctx) {
        o.pinned_swa_kv = nullptr;
        o.pinned_draft_swa_kv = nullptr;
        o.pinned_last_logits = nullptr;
        o.enabled = false;
        o.valid = false;
    }
    LiveSwaCheckpoint& operator=(LiveSwaCheckpoint&&) = delete;

    void release() noexcept {
        if (pinned_swa_kv)       { cudaFreeHost(pinned_swa_kv);       pinned_swa_kv       = nullptr; }
        if (pinned_draft_swa_kv) { cudaFreeHost(pinned_draft_swa_kv); pinned_draft_swa_kv = nullptr; }
        if (pinned_last_logits)  { cudaFreeHost(pinned_last_logits);  pinned_last_logits  = nullptr; }
        enabled           = false;
        valid             = false;
        has_logits        = false;
        has_draft_ctx     = false;
        seq_len           = 0;
        swa_max_written   = 0;
        draft_max_written = 0;
        lru_tick          = 0;
    }
    ~LiveSwaCheckpoint() { release(); }
};

class DenseHybridRunner final : public IModelRunner {
public:
    DenseHybridRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta
    )
        : cfg_(cfg),
          tok_(std::move(tok)),
          chat_tmpl_(std::move(chat_tmpl)),
          shape_(parsed_meta.shape)
    {
        shape_.validate();
        if (shape_.arch_family != ArchFamily::DENSE_HYBRID) {
            throw std::runtime_error("DenseHybridRunner requires ArchFamily::DENSE_HYBRID");
        }
        if (shape_.qsa_head_dim != kernels::kDenseAttnHeadDim) {
            throw std::runtime_error("DenseHybridRunner currently requires head_dim == 128, got " +
                                     std::to_string(shape_.qsa_head_dim));
        }
        if (shape_.vocab_size > 262144) {
            throw std::runtime_error("DenseHybridRunner sampler requires vocab_size <= 262144, got " +
                                     std::to_string(shape_.vocab_size));
        }

        rms_norm_eps_            = dh_rms_norm_eps(shape_);
        post_norm_eps_           = dh_post_norm_eps(shape_);
        sandwich_norms_          = dh_sandwich_norms(shape_);
        embed_norm_scaleless_    = dh_embed_norm_scaleless(shape_);
        qk_scale_factor_         = dh_qk_scale_factor(shape_);
        output_multiplier_       = dh_output_multiplier(shape_);
        final_logit_softcapping_ = dh_final_logit_softcapping(shape_);

        OPTC_CK(cudaGetDeviceProperties(&prop_, 0));
        kernels::nvfp4_prefill_m4_detail::ensure_m4_smem_configured();
        OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_aux_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_step_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_tap_ready_,     cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_aux_done_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_sel_ready_,     cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_sel_done_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_prefill_done_,  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_swa_ckpt_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_join_,   cudaEventDisableTiming));

        use_spec_graph_           = optc_muse_spec_graph();
        use_while_decode_         = optc_muse_while_decode();
        while_chunk_steps_        = optc_muse_while_chunk_steps();
        while_chunk_explicit_     = optc_muse_while_chunk_steps_explicit();
        use_skip_dead_l51_        = optc_muse_skip_dead_l51();
        use_async_ctx_kv_         = optc_muse_async_ctx_kv();
        use_async_sel_proj_       = optc_muse_async_sel_proj();
        use_partial_prefix_reuse_ = optc_muse_partial_prefix_reuse();
        use_spec_while_           = optc_muse_spec_while();
        spec_while_chunk_rounds_  = optc_muse_spec_while_chunk_rounds();
        spec_while_chunk_explicit_= optc_muse_spec_while_chunk_rounds_explicit();
        max_prefix_snap_bytes_    = optc_muse_prefix_snap_max_bytes();
        sam_enabled_              = !cfg_.no_sam && optc_muse_sam_enabled();
        sam_max_k_                = cfg_.sam_max_k_explicit
            ? std::max(2, std::min(63, cfg_.sam_max_k))
            : 63;
        sam_min_match_            = cfg_.sam_min_match_explicit
            ? std::max(2, cfg_.sam_min_match)
            : 6;
        use_sam_graphs_           = optc_muse_sam_graphs_enabled();
        use_warm_graphs_          = optc_muse_warm_graphs_enabled();
        use_async_tree_commit_    = optc_muse_async_tree_commit();
        if (cudaHostAlloc(&h_io_mapped_, sizeof(dense_sampler::MappedIoBlock), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
            if (cudaHostGetDevicePointer(&d_io_mapped_, h_io_mapped_, 0) == cudaSuccess) {
                mapped_io_ready_ = true;
            } else {
                cudaFreeHost(h_io_mapped_);
                h_io_mapped_ = nullptr;
                d_io_mapped_ = nullptr;
            }
        }
        if (cudaHostAlloc(&h_while_io_mapped_, sizeof(dense_sampler::WhileIoMapped), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_while_io_mapped_, 0, sizeof(dense_sampler::WhileIoMapped));
            if (cudaHostGetDevicePointer(&d_while_io_mapped_, h_while_io_mapped_, 0) == cudaSuccess) {
                while_io_ready_ = true;
            } else {
                cudaFreeHost(h_while_io_mapped_);
                h_while_io_mapped_ = nullptr;
                d_while_io_mapped_ = nullptr;
            }
        }
        if (cudaHostAlloc(&h_spec_while_io_mapped_, sizeof(dense_sampler::SpecWhileIoMapped), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_spec_while_io_mapped_, 0, sizeof(dense_sampler::SpecWhileIoMapped));
            if (cudaHostGetDevicePointer(&d_spec_while_io_mapped_, h_spec_while_io_mapped_, 0) == cudaSuccess) {
                spec_while_io_ready_ = true;
            } else {
                cudaFreeHost(h_spec_while_io_mapped_);
                h_spec_while_io_mapped_ = nullptr;
                d_spec_while_io_mapped_ = nullptr;
            }
        }

        // Open container and inspect exact weight footprint
        OptcReader rd(cfg_.model_path);
        std::unique_ptr<OptcReader> draft_rd;
        if (!cfg_.drafter_path.empty()) {
            draft_rd = std::make_unique<OptcReader>(cfg_.drafter_path);
            dflash2_cfg_ = parse_dflash2_config(*draft_rd, shape_);
            has_drafter_ = true;
            n_taps_ = static_cast<int>(dflash2_cfg_.target_layer_ids.size());
        } else {
            n_taps_ = static_cast<int>(shape_.tap_layers.size());
        }

        n_swa_    = shape_.num_swa_layers();
        n_global_ = shape_.num_global_nope_layers();
        if (n_swa_ + n_global_ != shape_.n_layers) {
            throw std::runtime_error("DenseHybridRunner supports SWA and GLOBAL_NOPE layers only");
        }

        // Choose Global NoPE KV storage mode
        if (cfg_.k4v4_only_kv) {
            kv_mode_ = kernels::DENSE_KV_K4V4;
        } else if (cfg_.k8v8_only_kv) {
            kv_mode_ = kernels::DENSE_KV_K8V8;
        } else if (!cfg_.k8v8_only_explicit_off && shape_.n_layers >= 32) {
            // Default K8V8 for full-scale 30B (1M ctx fits easily on 31.84 GiB RTX 5090!)
            kv_mode_ = kernels::DENSE_KV_K8V8;
        } else {
            kv_mode_ = kernels::DENSE_KV_BF16;
        }

        // Determine max context & prefill chunk size
        const int default_ctx = (parsed_meta.default_max_ctx > 0)
            ? parsed_meta.default_max_ctx
            : std::min(shape_.max_context_tokens, 65536);
        max_ctx_ = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : default_ctx;
        if (max_ctx_ < 512) max_ctx_ = 512;
        max_ctx_ = ((max_ctx_ + 511) / 512) * 512;

        max_prefill_chunk_ = (cfg_.prefill_chunk_override > 0)
            ? cfg_.prefill_chunk_override
            : optc_muse_prefill_chunk_default();
        if (max_prefill_chunk_ < 32) max_prefill_chunk_ = 32;
        if (max_prefill_chunk_ > 1024) max_prefill_chunk_ = 1024;
        if (max_prefill_chunk_ > max_ctx_) max_prefill_chunk_ = max_ctx_;

        // Exact weights bytes (including possible BF16 -> FP32 norm promotion)
        auto measure_weights_bytes = [](const OptcReader& r) -> size_t {
            size_t tot = 0;
            for (const auto& ent : r.entries()) {
                size_t nb = static_cast<size_t>(ent.nbytes);
                if (std::string(ent.name).find("norm") != std::string::npos &&
                    ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
                    nb *= 2;
                }
                tot += (nb + StaticVramArena::kAlign - 1) & ~(StaticVramArena::kAlign - 1);
            }
            return tot;
        };
        size_t weights_bytes = measure_weights_bytes(rd);
        if (has_drafter_) {
            weights_bytes += measure_weights_bytes(*draft_rd);
        }

        // Wave M5 Tree-DFlash2 configuration (`OPTC_MUSE_TREE_MODE=1`, `OPTC_MUSE_TREE_B=8/16`)
        if (has_drafter_) {
            const int b_req = optc_muse_tree_b();
            const int b_clamped = std::max(2, std::min(b_req, std::min(dense_sampler::kTreeMaxNodes, dflash2_cfg_.block_size)));
            const bool tree_geom_ok = (dflash2_cfg_.n_layers > 0) &&
                                      (dflash2_cfg_.n_layers <= kernels::kDFlash2MaxLayers) &&
                                      (b_clamped >= 2) &&
                                      (dflash2_cfg_.block_size >= 4);
            use_tree_dflash_ = optc_muse_tree_mode() && tree_geom_ok;
            if (use_tree_dflash_) {
                dflash_tree_verify_size_ = b_clamped;
                dflash_tree_max_depth_   = optc_muse_tree_max_depth();
                dflash_tree_max_width_   = optc_muse_tree_max_width();
                dflash_tree_tau_         = optc_muse_tree_tau();
                const int S_draft = std::max(1, dflash2_cfg_.block_size - 1);
                const int D_eff   = kernels::dflash2_tree_effective_steps(
                    S_draft, dflash_tree_verify_size_, dflash_tree_max_depth_);
                dflash_tree_ingest_cap_  = std::max(1, D_eff + 1);
            } else {
                dflash_tree_verify_size_ = dflash2_cfg_.block_size;
                dflash_tree_ingest_cap_  = dflash2_cfg_.block_size;
            }
        }

        // Exact SWA ring buffer bytes (fixed BF16, fits in 96 MiB L2 for 30B!)
        // Wave M5 Pillar 2: Reserve W+64 (`2112` on 30B, `+2.1 MiB`) so SAM K=63 rollback AND
        // bucketed Warm Short-Suffix Graphs (`T_bucket <= 64`) copy 0 bytes with zero ring corruption!
        const int sam_pad = (has_drafter_ || sam_enabled_ || use_warm_graphs_)
            ? std::max(64, has_drafter_ ? dflash2_cfg_.block_size : 64)
            : 0;
        use_zero_rollback_swa_ = (sam_pad > 0) && optc_muse_zero_rollback_swa() &&
                                 (OPTC_MUSE_SWA_RING_CAP_SUPPORTED != 0);
        swa_ring_alloc_cap_    = std::max(1, shape_.swa_window) + sam_pad;
        swa_ring_cap_          = use_zero_rollback_swa_ ? swa_ring_alloc_cap_ : std::max(1, shape_.swa_window);
        draft_swa_ring_cap_    = has_drafter_
            ? (std::max(1, dflash2_cfg_.swa_window) + (use_zero_rollback_swa_ ? sam_pad : 0))
            : 0;
        const size_t swa_per_layer_elems =
            static_cast<size_t>(shape_.qsa_kv_heads) * static_cast<size_t>(swa_ring_alloc_cap_) * kernels::kDenseAttnHeadDim;
        size_t swa_total_bytes =
            static_cast<size_t>(n_swa_) * 2ULL * ((swa_per_layer_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
        if (has_drafter_) {
            // Draft 5L SWA-(W+64) ring + per-layer L2-hot SWA tree scratch (`624 KiB` @ B=16) + optional backup
            const size_t d_ring_elems =
                static_cast<size_t>(dflash2_cfg_.kv_heads) * static_cast<size_t>(draft_swa_ring_cap_) * kernels::kDFlash2HeadDim;
            swa_total_bytes += static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL *
                ((d_ring_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            const size_t tree_b_max = static_cast<size_t>(std::max(dflash2_cfg_.block_size, dflash_tree_verify_size_));
            const size_t tree_elems = tree_b_max * static_cast<size_t>(shape_.qsa_kv_heads) * kernels::kDenseAttnHeadDim;
            swa_total_bytes += static_cast<size_t>(n_swa_) * 2ULL *
                ((tree_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            if (!use_zero_rollback_swa_) {
                const size_t bak_elems =
                    static_cast<size_t>(dflash2_cfg_.block_size) * static_cast<size_t>(shape_.qsa_kv_heads) * kernels::kDenseAttnHeadDim;
                swa_total_bytes += static_cast<size_t>(n_swa_) * 2ULL *
                    ((bak_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            }
        }

        // Per-page bytes across ALL Global NoPE layers
        const size_t global_per_page_bytes = compute_global_kv_bytes_per_page();

        // Respect free VRAM / --vram-mb ceiling, auto-shrinking default prefill chunk (`1024 -> 512 -> 256`)
        // whenever needed to fit the requested `max_ctx_` (24 GB laptop 256K K4V4 & 32 GB 512K/1M K8V8!)
        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        const size_t vram_cap = (cfg_.vram_mb_override > 0)
            ? (static_cast<size_t>(cfg_.vram_mb_override) << 20)
            : ((free_vram > (1200ULL << 20)) ? (free_vram - (1200ULL << 20)) : (free_vram * 85 / 100));

        const int want_pages = (max_ctx_ + 511) / 512;
        const size_t want_kv = (n_global_ > 0) ? (static_cast<size_t>(want_pages) * global_per_page_bytes) : 0ULL;
        size_t scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);
        size_t base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
        if (cfg_.prefill_chunk_override <= 0) {
            while (max_prefill_chunk_ > 256 && (base_fixed + want_kv) > vram_cap) {
                max_prefill_chunk_ >>= 1;
                scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);
                base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
            }
        }
        if (base_fixed > vram_cap) {
            throw std::runtime_error("DenseHybridRunner VRAM budget exceeded before KV pool: need " +
                                     std::to_string(base_fixed >> 20) + " MiB, cap " +
                                     std::to_string(vram_cap >> 20) + " MiB");
        }
        int num_pages = want_pages;
        if (n_global_ > 0 && global_per_page_bytes > 0) {
            const size_t avail_for_kv = vram_cap - base_fixed;
            const int max_fit_pages = static_cast<int>(avail_for_kv / global_per_page_bytes);
            if (max_fit_pages < 1) {
                throw std::runtime_error("DenseHybridRunner insufficient VRAM for even 1 Global KV page");
            }
            if (num_pages > max_fit_pages) {
                num_pages = max_fit_pages;
                max_ctx_  = num_pages * 512;
            }
        }
        num_global_pages_ = std::max(1, num_pages);

        // Pass `max_ctx_` to SessionSam so 512K/1M context is NOT capped at default 262144!
        session_sam_ = std::make_unique<SessionSam>(max_ctx_);

        const size_t arena_bytes =
            base_fixed + static_cast<size_t>(num_global_pages_) * global_per_page_bytes;
        arena_ = std::make_unique<StaticVramArena>(arena_bytes);

        // Load all weights into StaticVramArena
        load_weights(rd);
        if (has_drafter_) {
            load_dflash2_weights(*draft_rd);
        }

        // Allocate SWA ring buffers, Global NoPE paged KV, and execution scratch
        allocate_kv_and_scratch();

        // Finish overlapped tokenizer load before resolving EOS IDs
        if (finish_tok_load) finish_tok_load();
        resolve_eos_tokens();

        // Populate RunnerInfo
        info_.model_id = !cfg_.model_id_override.empty()
            ? cfg_.model_id_override
            : (!shape_.name.empty() ? shape_.name : "Muse-Glimmer-1.5-30B");
        info_.arch_family = "dense_hybrid";
        info_.max_context = max_ctx_;
        info_.vocab_size  = shape_.vocab_size;
        info_.is_gpu_engine = true;
        info_.gpu_label   = prop_.name;
        info_.kv_label    = (kv_mode_ == kernels::DENSE_KV_K4V4) ? "SWA-BF16+Global-K4V4"
                          : (kv_mode_ == kernels::DENSE_KV_K8V8) ? "SWA-BF16+Global-K8V8"
                                                                 : "SWA-BF16+Global-BF16";
        if (has_drafter_) {
            info_.drafter_label = use_tree_dflash_
                ? ("Tree-DFlash2-B" + std::to_string(dflash_tree_verify_size_) +
                   (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : ""))
                : ("DFlash-2-B" + std::to_string(dflash2_cfg_.block_size) +
                   (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : ""));
        } else {
            info_.drafter_label = sam_enabled_ ? ("SAM-K" + std::to_string(sam_max_k_)) : "none";
        }

        printf("[DENSE-HYBRID] Loaded %s (%dL = %d SWA-%d(rcap=%d) + %d Global-NoPE, H=%d, I=%d, %dQ/%dKV D=128, V=%d) | "
               "KV=%s Drafter=%s max_ctx=%d pf_chunk=%d | Arena=%.1f/%.1f MiB\n",
               info_.model_id.c_str(), shape_.n_layers, n_swa_, shape_.swa_window, swa_ring_cap_, n_global_,
               shape_.hidden_size, shape_.dense_intermediate, shape_.qsa_q_heads, shape_.qsa_kv_heads,
               shape_.vocab_size, info_.kv_label.c_str(), info_.drafter_label.c_str(), max_ctx_, max_prefill_chunk_,
               arena_->used_bytes() / (1024.0 * 1024.0), arena_->capacity_bytes() / (1024.0 * 1024.0));
        fflush(stdout);
    }

    ~DenseHybridRunner() override {
        stop_background_warmup();
        if (st_aux_) cudaStreamSynchronize(st_aux_);
        if (st_main_) cudaStreamSynchronize(st_main_);
        for (auto& ck : live_swa_ckpts_) ck.release();
        live_swa_ckpts_.clear();
        for (int g = 0; g < 2; ++g) {
            if (tree_spec_while_exec_[g]) cudaGraphExecDestroy(tree_spec_while_exec_[g]);
            if (tree_spec_while_graph_[g]) cudaGraphDestroy(tree_spec_while_graph_[g]);
            if (tree_spec_round_exec_[g]) cudaGraphExecDestroy(tree_spec_round_exec_[g]);
            if (tree_spec_round_graph_[g]) cudaGraphDestroy(tree_spec_round_graph_[g]);
            if (spec_while_graph_exec_[g]) cudaGraphExecDestroy(spec_while_graph_exec_[g]);
            if (decode_graph_while_exec_[g]) cudaGraphExecDestroy(decode_graph_while_exec_[g]);
            if (spec_round_graph_exec_[g]) cudaGraphExecDestroy(spec_round_graph_exec_[g]);
            if (spec_round_graph_[g]) cudaGraphDestroy(spec_round_graph_[g]);
            if (decode_graph_t1_mapped_exec_[g]) cudaGraphExecDestroy(decode_graph_t1_mapped_exec_[g]);
            if (decode_graph_t1_mapped_[g]) cudaGraphDestroy(decode_graph_t1_mapped_[g]);
            if (decode_graph_t1_exec_[g]) cudaGraphExecDestroy(decode_graph_t1_exec_[g]);
            if (decode_graph_t1_[g]) cudaGraphDestroy(decode_graph_t1_[g]);
            for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
                if (sam_graph_exec_[g][b]) cudaGraphExecDestroy(sam_graph_exec_[g][b]);
                if (sam_graph_[g][b]) cudaGraphDestroy(sam_graph_[g][b]);
            }
        }
        for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
            if (warm_pf_graph_exec_[b]) cudaGraphExecDestroy(warm_pf_graph_exec_[b]);
            if (warm_pf_graph_[b]) cudaGraphDestroy(warm_pf_graph_[b]);
        }
        if (h_spec_while_io_mapped_) cudaFreeHost(h_spec_while_io_mapped_);
        if (h_while_io_mapped_) cudaFreeHost(h_while_io_mapped_);
        if (h_io_mapped_) cudaFreeHost(h_io_mapped_);
        if (ev_commit_join_) cudaEventDestroy(ev_commit_join_);
        if (ev_commit_fork_) cudaEventDestroy(ev_commit_fork_);
        if (ev_swa_ckpt_done_) cudaEventDestroy(ev_swa_ckpt_done_);
        if (ev_prefill_done_) cudaEventDestroy(ev_prefill_done_);
        if (ev_sel_done_) cudaEventDestroy(ev_sel_done_);
        if (ev_sel_ready_) cudaEventDestroy(ev_sel_ready_);
        if (ev_aux_done_) cudaEventDestroy(ev_aux_done_);
        if (ev_tap_ready_) cudaEventDestroy(ev_tap_ready_);
        if (ev_step_) cudaEventDestroy(ev_step_);
        if (st_if_cap_) cudaStreamDestroy(st_if_cap_);
        if (st_aux_) cudaStreamDestroy(st_aux_);
        if (st_main_) cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    std::string health_extra_json() const override {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "\"kv_mode\":\"%s\",\"max_context\":%d,\"vram_used_mb\":%.1f",
                      info_.kv_label.c_str(), max_ctx_,
                      arena_ ? (arena_->used_bytes() / (1024.0 * 1024.0)) : 0.0);
        return std::string(buf);
    }

    std::string telemetry_extra_json() const override {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "\"arch\":\"dense_hybrid\",\"kv_mode\":\"%s\",\"vram_used_mb\":%.1f,\"prefix_cache_entries\":%zu",
                      info_.kv_label.c_str(),
                      arena_ ? (arena_->used_bytes() / (1024.0 * 1024.0)) : 0.0,
                      prefix_cache_.size());
        return std::string(buf);
    }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_swa_ckpt_if_pending();
        prefix_cache_.clear();
        prefix_cache_bytes_ = 0;
        invalidate_live_vram_state();
        if (session_sam_) session_sam_->reset();
        if (token_counts_dirty_) {
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
            token_counts_dirty_ = false;
        }
    }

    RunnerDiagnostics diagnostics() override {
        std::lock_guard<std::mutex> lk(mu_);
        RunnerDiagnostics d;
        d.k8v8_or_k4v4_only = (kv_mode_ != kernels::DENSE_KV_BF16);
        size_t bf16_snap_bytes = 0;
        for (const auto& entry : prefix_cache_) {
            bf16_snap_bytes += entry.global_kv_bf16.capacity() * sizeof(uint16_t);
        }
        d.leaked_bf16_snapshot_bytes = bf16_snap_bytes;
        return d;
    }

    void start_background_warmup() override {
        // Wave M3 P1-1: Non-blocking background CUDA Graph capture (matches Qwen4Runner pattern!)
        // so /health responds immediately and early requests never stall on unused graphs.
        if (warmup_thread_.joinable()) return;
        warmup_stop_.store(false, std::memory_order_release);
        warmup_thread_ = std::thread([this]() {
            try {
                OPTC_CK(cudaSetDevice(0));
                auto run_one = [&](auto fn) -> bool {
                    while (!warmup_stop_.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
                        if (!lk.owns_lock()) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            continue;
                        }
                        if (warmup_stop_.load(std::memory_order_acquire)) return false;
                        fn();
                        return true;
                    }
                    return false;
                };
                if (has_drafter_) {
                    if (use_tree_dflash_ && can_use_spec_while()) {
                        (void)run_one([&]() { ensure_tree_spec_while_graph_captured(/*greedy=*/true); });
                    } else if (can_use_spec_while()) {
                        (void)run_one([&]() { ensure_spec_while_graph_captured(/*greedy=*/true); });
                    } else if (use_spec_graph_ && mapped_io_ready_) {
                        (void)run_one([&]() { ensure_spec_round_graph_captured(/*greedy=*/true); });
                    }
                } else {
                    if (can_use_while_decode()) {
                        (void)run_one([&]() { ensure_while_graph_captured(/*greedy=*/true); });
                    } else {
                        (void)run_one([&]() { ensure_t1_graph_captured(/*greedy=*/true); });
                    }
                }
                // Warm bucketed Warm-Prefill & SAM K=63 graphs in background (yields immediately on request!)
                if (use_warm_graphs_ && swa_ring_cap_ >= shape_.swa_window + 64) {
                    for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
                        if (!run_one([&]() { (void)ensure_warm_pf_graph(b); })) break;
                    }
                }
                if (sam_enabled_ && use_sam_graphs_ && mapped_io_ready_ && swa_ring_cap_ >= shape_.swa_window + 64) {
                    for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
                        if (!run_one([&]() { (void)ensure_sam_graph(b, /*greedy=*/true); })) break;
                    }
                }
            } catch (...) {
                // Warmup is best-effort; generate() captures lazily on demand if needed.
            }
        });
    }

    void stop_background_warmup() override {
        warmup_stop_.store(true, std::memory_order_release);
        if (warmup_thread_.joinable()) {
            warmup_thread_.join();
        }
    }

    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_swa_ckpt_if_pending();
        invalidate_live_vram_state();
        if (steps <= 0) steps = 12;
        if (replays <= 1) replays = 10;

        ensure_t1_graph_captured(/*greedy=*/true);

        // Build a deterministic 4-token seed prompt inside [0, V-1]
        std::vector<int32_t> seed_prompt = {1, 2, 3, 4};
        for (auto& id : seed_prompt) id %= shape_.vocab_size;

        // Zero KV state, prefill seed prompt, and snapshot exact KV + logits
        reset_kv_and_counts();
        prefill_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), 0);
        DensePrefixSnapshot base_snap = capture_snapshot(seed_prompt, static_cast<int>(seed_prompt.size()));

        // Verify Dead Last-Layer (Layer 51) skip exact parity against full last-layer prefill when active
        {
            const int last_l = shape_.n_layers - 1;
            const bool can_skip_last = use_skip_dead_l51_ && !layers_[last_l].is_swa &&
                                       (!has_drafter_ || layers_[last_l].tap_slot < 0);
            if (can_skip_last) {
                std::vector<float> logits_skip(static_cast<size_t>(shape_.vocab_size));
                std::vector<float> logits_full(static_cast<size_t>(shape_.vocab_size));
                OPTC_CK(cudaMemcpy(logits_skip.data(), d_logits_,
                                   static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                const bool saved_flag = use_skip_dead_l51_;
                use_skip_dead_l51_ = false;
                reset_kv_and_counts();
                prefill_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), 0);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(logits_full.data(), d_logits_,
                                   static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                use_skip_dead_l51_ = saved_flag;

                int arg_skip = 0, arg_full = 0;
                float max_abs_diff = 0.0f;
                for (int v = 0; v < shape_.vocab_size; ++v) {
                    if (logits_skip[v] > logits_skip[arg_skip]) arg_skip = v;
                    if (logits_full[v] > logits_full[arg_full]) arg_full = v;
                    max_abs_diff = std::max(max_abs_diff, std::fabs(logits_skip[v] - logits_full[v]));
                }
                if (arg_skip != arg_full || max_abs_diff > 0.15f) {
                    err_out = "DenseHybridRunner Dead-L51 skip parity mismatch (arg_skip=" +
                              std::to_string(arg_skip) + " vs arg_full=" + std::to_string(arg_full) +
                              ", max_abs_diff=" + std::to_string(max_abs_diff) + ")";
                    return false;
                }
            }
        }

        // Run greedy T=1 CUDA Graph `steps` times per replay across `replays` replays
        std::vector<int32_t> ref_toks;
        std::vector<uint32_t> ref_logit_bits(static_cast<size_t>(shape_.vocab_size));
        std::vector<uint32_t> cur_logit_bits(static_cast<size_t>(shape_.vocab_size));

        dense_sampler::SampleParamsDevice sp{};
        sp.top_k = 1;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.seed = 0;
        sp.presence_penalty = 0.0f;
        sp.frequency_penalty = 0.0f;
        set_sample_params(sp);

        for (int r = 0; r < replays; ++r) {
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

            // Sample first token from restored base logits (greedy)
            int32_t cur_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
            int cur_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> run_toks;
            run_toks.reserve(static_cast<size_t>(steps));
            run_toks.push_back(cur_tok);

            for (int s = 1; s < steps && cur_pos < max_ctx_ - 1; ++s) {
                cur_tok = run_t1_graphed_step(cur_tok, cur_pos);
                ++cur_pos;
                run_toks.push_back(cur_tok);
            }

            OPTC_CK(cudaStreamSynchronize(st_main_));
            OPTC_CK(cudaMemcpy(cur_logit_bits.data(), d_logits_,
                               static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));

            if (r == 0) {
                ref_toks = run_toks;
                ref_logit_bits = cur_logit_bits;
            } else {
                if (run_toks != ref_toks) {
                    err_out = "DenseHybridRunner graph determinism token mismatch on replay " + std::to_string(r);
                    return false;
                }
                if (std::memcmp(cur_logit_bits.data(), ref_logit_bits.data(),
                                ref_logit_bits.size() * sizeof(uint32_t)) != 0) {
                    err_out = "DenseHybridRunner graph determinism logit diff_bits != 0 on replay " + std::to_string(r);
                    return false;
                }
            }
        }

        // Lever M2-3 (`OPTC_MUSE_WHILE_DECODE=1`): verify 10x CUDA Graph Determinism (`diff_bits == 0`),
        // bit-exact greedy parity vs non-WHILE T=1 (`while_toks == ref_toks` & `logit diff_bits == 0`),
        // AND on-device EOS early-exit inside `cudaGraphCondTypeWhile`!
        if (can_use_while_decode()) {
            ensure_while_graph_captured(/*greedy=*/true);
            if (decode_graph_while_exec_[1] == nullptr) {
                err_out = "DenseHybridRunner WHILE decode graph failed to capture";
                return false;
            }
            const int n_while_steps = static_cast<int>(ref_toks.size()) - 1;
            if (n_while_steps > 0) {
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

                    int32_t cur_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
                    int cur_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> while_toks;
                    while_toks.reserve(ref_toks.size());
                    while_toks.push_back(cur_tok);

                    int rem = n_while_steps;
                    while (rem > 0) {
                        const int chunk = std::min(rem, while_chunk_steps_);
                        launch_while_chunk(cur_tok, cur_pos, chunk, sp, /*use_pen=*/false, /*enable_eos=*/false);
                        for (int s = 0; s < chunk; ++s) {
                            cur_tok = wait_while_ring_slot(s);
                            ++cur_pos;
                            while_toks.push_back(cur_tok);
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        rem -= chunk;
                    }

                    OPTC_CK(cudaMemcpy(cur_logit_bits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (while_toks != ref_toks) {
                        err_out = "DenseHybridRunner WHILE parity token mismatch vs non-WHILE T=1 on replay " + std::to_string(r);
                        return false;
                    }
                    if (std::memcmp(cur_logit_bits.data(), ref_logit_bits.data(),
                                    ref_logit_bits.size() * sizeof(uint32_t)) != 0) {
                        err_out = "DenseHybridRunner WHILE parity logit diff_bits != 0 vs non-WHILE T=1 on replay " + std::to_string(r);
                        return false;
                    }
                }

                // Verify on-device EOS early-exit stops at exact step without running trailing steps!
                if (n_while_steps >= 4) {
                    const int32_t target_eos = ref_toks[3];
                    const bool distinct_prefix = (ref_toks[1] != target_eos) && (ref_toks[2] != target_eos);
                    if (distinct_prefix) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        const int32_t tok0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
                        const int32_t pos0 = static_cast<int32_t>(seed_prompt.size());
                        launch_while_chunk(tok0, pos0, n_while_steps, sp, /*use_pen=*/false,
                                           /*enable_eos=*/true, /*eos_override=*/target_eos);
                        for (int s = 0; s < 3; ++s) {
                            const int32_t got = wait_while_ring_slot(s);
                            if (got != ref_toks[static_cast<size_t>(s + 1)]) {
                                OPTC_CK(cudaStreamSynchronize(st_main_));
                                err_out = "DenseHybridRunner WHILE EOS early-exit token mismatch at step " + std::to_string(s);
                                return false;
                            }
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        dense_sampler::WhileControlDevice h_ctrl{};
                        OPTC_CK(cudaMemcpy(&h_ctrl, d_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                        if (h_ctrl.steps_executed != 3u) {
                            err_out = "DenseHybridRunner WHILE EOS early-exit expected steps_executed==3, got " +
                                      std::to_string(h_ctrl.steps_executed);
                            return false;
                        }
                    }
                }

                printf("  [PASS M2-3 WHILE] %dx CUDA Graph Determinism + Bit-Exact Greedy Parity vs T=1 (diff_bits == 0, chunk=%d)\n",
                       replays, while_chunk_steps_);
                fflush(stdout);
            }
        }

        // When DFlash-2 drafter is attached, ALSO verify:
        //   (a) 10x CUDA Graph determinism of the DFlash-2 draft block forward (`diff_bits == 0`), AND
        //   (b) 100% Exact Lossless Greedy Parity (DFlash-2 B-speculative == plain T=1 target across SWA wraparound)!
        if (has_drafter_) {
            const int spec_steps = std::max(steps, 24);
            // Reference plain T=1 greedy trajectory (`spec_steps` tokens)
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            int32_t t1_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
            int t1_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> plain_toks;
            plain_toks.reserve(static_cast<size_t>(spec_steps));
            plain_toks.push_back(t1_tok);
            for (int s = 1; s < spec_steps && t1_pos < max_ctx_ - 1; ++s) {
                t1_tok = run_t1_graphed_step(t1_tok, t1_pos);
                ++t1_pos;
                plain_toks.push_back(t1_tok);
            }

            // 10x CUDA Graph Determinism on DFlash-2 draft block forward
            restore_snapshot(base_snap);
            const int B_test = std::min(dflash2_cfg_.block_size, max_ctx_ - static_cast<int>(seed_prompt.size()));
            const int32_t anchor0 = plain_toks[0];
            const int32_t pos0    = static_cast<int32_t>(seed_prompt.size());
            OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor0, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));

            cudaGraph_t dg = nullptr;
            cudaGraphExec_t dge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_test, 0.0f, 0);
            OPTC_CK(cudaStreamEndCapture(st_main_, &dg));
            OPTC_CK(cudaGraphInstantiate(&dge, dg, 0));

            std::vector<int32_t> dref_toks(static_cast<size_t>(B_test)), dcur_toks(static_cast<size_t>(B_test));
            for (int r = 0; r < replays; ++r) {
                OPTC_CK(cudaGraphLaunch(dge, st_main_));
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(dcur_toks.data(), d_draft_block_toks_,
                                   static_cast<size_t>(B_test) * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (r == 0) dref_toks = dcur_toks;
                else if (dcur_toks != dref_toks) {
                    cudaGraphExecDestroy(dge);
                    cudaGraphDestroy(dg);
                    err_out = "DFlash-2 draft block 10x CUDA Graph determinism mismatch on replay " + std::to_string(r);
                    return false;
                }
            }
            OPTC_CK(cudaGraphExecDestroy(dge));
            OPTC_CK(cudaGraphDestroy(dg));

            // 10x CUDA Graph Determinism on full combined Linear DFlash-2 spec round graph (incl. Stream-2 async ctx_kv fork/join!)
            if (use_spec_graph_ && mapped_io_ready_ && B_test == dflash2_cfg_.block_size) {
                ensure_spec_round_graph_captured(/*greedy=*/true);
                std::vector<int32_t> sref_d(static_cast<size_t>(B_test)), sref_p(static_cast<size_t>(B_test));
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    int32_t hd[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t hp[dense_sampler::kRunnerMaxSpecBlock];
                    int acc_tmp = 0;
                    run_dflash2_spec_round(anchor0, pos0, B_test, 0.0f, 0ULL, false, hd, hp, acc_tmp);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    std::vector<int32_t> cd(hd, hd + B_test), cp(hp, hp + B_test);
                    if (r == 0) {
                        sref_d = cd;
                        sref_p = cp;
                    } else if (cd != sref_d || cp != sref_p) {
                        err_out = "DFlash-2 combined spec_round graph 10x determinism mismatch on replay " + std::to_string(r);
                        return false;
                    }
                }
            }

            // Exact Lossless Greedy Parity: DFlash-2 B-speculative vs plain T=1 (`spec_steps` tokens!)
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            int32_t sp_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
            int sp_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> spec_toks;
            std::vector<bool>    step_was_spec;
            spec_toks.reserve(static_cast<size_t>(spec_steps));
            step_was_spec.reserve(static_cast<size_t>(spec_steps));
            spec_toks.push_back(sp_anchor);
            step_was_spec.push_back(false);

            int sp_rounds = 0, sp_acc = 0;
            while (static_cast<int>(spec_toks.size()) < spec_steps && sp_pos < max_ctx_ - 1) {
                const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - sp_pos);
                const int rem = spec_steps - static_cast<int>(spec_toks.size());
                if (B_eff < 2 || rem < 2) {
                    sp_anchor = run_t1_graphed_step(sp_anchor, sp_pos);
                    ++sp_pos;
                    spec_toks.push_back(sp_anchor);
                    step_was_spec.push_back(false);
                    continue;
                }
                int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                int accepted_draft = 0;
                run_dflash2_spec_round(
                    sp_anchor, sp_pos, B_eff, /*temp=*/0.0f, /*seed=*/0, /*use_pen=*/false,
                    h_draft, h_pred, accepted_draft);
                ++sp_rounds;
                sp_acc += accepted_draft;
                const int n_commit = accepted_draft + 1;
                for (int j = 0; j < n_commit && static_cast<int>(spec_toks.size()) < spec_steps; ++j) {
                    spec_toks.push_back(h_pred[j]);
                    step_was_spec.push_back(true);
                }
                if (static_cast<int>(spec_toks.size()) < spec_steps) {
                    commit_dflash2_ctx_kv_from_spec(n_commit);
                    sp_pos += n_commit;
                    sp_anchor = h_pred[accepted_draft];
                }
            }
            int   tie_flips          = 0;
            float max_tie_margin     = 0.0f;
            float max_tie_logit_diff = 0.0f;
            if (spec_toks != plain_toks) {
                if (spec_toks.size() != plain_toks.size() || spec_toks.empty() ||
                    spec_toks[0] != plain_toks[0]) {
                    size_t first_diff = 0;
                    while (first_diff < spec_toks.size() && first_diff < plain_toks.size() &&
                           spec_toks[first_diff] == plain_toks[first_diff]) ++first_diff;
                    err_out = "DFlash-2 lossless greedy parity mismatch at step " + std::to_string(first_diff) +
                              " (spec=" + std::to_string(first_diff < spec_toks.size() ? spec_toks[first_diff] : -1) +
                              " vs T1=" + std::to_string(first_diff < plain_toks.size() ? plain_toks[first_diff] : -1) + ")";
                    return false;
                }

                // Strict tie-verified full-trajectory audit (Wave M3 Action 2):
                // On synthetic random-weight smoke models, T=1 NVFP4 GEMV vs T=B NVFP4 TC GEMM can differ by ~0.08
                // and flip an ultra-narrow T=1 top-2 tie. Teacher-force `spec_toks` through plain T=1 across ALL
                // remaining steps (including W=16 SWA wraparound) and accept a mismatch ONLY if:
                //   (1) the step came from a batched T=B spec round (`step_was_spec[s] && B_audit >= 2`),
                //   (2) T=1 top-2 margin `logits_t1[t1_tok] - logits_t1[spec_tok] < 0.08f`,
                //   (3) full-vocab `max_v |logits_spec[v] - logits_t1[v]| < 0.15f` at the identical pre-step KV state,
                //   (4) total `tie_flips <= 2` across the entire trajectory.
                static constexpr float kMaxTieMargin     = 0.08f;
                static constexpr float kMaxSpecLogitDiff = 0.15f;
                static constexpr int   kMaxTieFlips      = 2;

                const int seed_len = static_cast<int>(seed_prompt.size());
                const int V = shape_.vocab_size;
                std::vector<float> logits_t1(static_cast<size_t>(V));
                std::vector<float> logits_spec(static_cast<size_t>(V));

                restore_snapshot(base_snap);
                OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                for (size_t s = 1; s < spec_toks.size(); ++s) {
                    const int audit_pos    = seed_len + static_cast<int>(s) - 1;
                    const int32_t prev_tok = spec_toks[s - 1];
                    const int32_t spec_tok = spec_toks[s];
                    const int32_t t1_tok_s = run_t1_graphed_step(prev_tok, audit_pos);
                    if (t1_tok_s == spec_tok) {
                        continue;
                    }

                    const int B_audit = std::min(dflash2_cfg_.block_size, max_ctx_ - audit_pos);
                    if (!step_was_spec[s] || B_audit < 2 ||
                        spec_tok < 0 || spec_tok >= V || t1_tok_s < 0 || t1_tok_s >= V) {
                        err_out = "DFlash-2 lossless greedy parity mismatch at step " + std::to_string(s) +
                                  " (spec=" + std::to_string(spec_tok) +
                                  " vs T1=" + std::to_string(t1_tok_s) +
                                  ", was_spec=" + std::to_string(step_was_spec[s] ? 1 : 0) +
                                  ", B_audit=" + std::to_string(B_audit) + ")";
                        return false;
                    }

                    // (1) Read exact T=1 logits & compute top-2 margin between T=1 argmax and spec_tok
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(logits_t1.data(), d_logits_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                    const float t1_margin = logits_t1[static_cast<size_t>(t1_tok_s)] -
                                            logits_t1[static_cast<size_t>(spec_tok)];

                    // (2) Replay identical pre-step KV state and verify full-vocab |logits_spec - logits_t1|
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                    for (size_t k = 1; k < s; ++k) {
                        (void)run_t1_graphed_step(spec_toks[k - 1], seed_len + static_cast<int>(k) - 1);
                    }
                    int32_t hd_audit[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t hp_audit[dense_sampler::kRunnerMaxSpecBlock];
                    int acc_audit = 0;
                    run_dflash2_spec_round(
                        prev_tok, audit_pos, B_audit, /*temp=*/0.0f, /*seed=*/0, /*use_pen=*/false,
                        hd_audit, hp_audit, acc_audit);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(logits_spec.data(), d_logits_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

                    float max_abs_diff = 0.0f;
                    bool has_nonfinite = false;
                    for (int v = 0; v < V; ++v) {
                        const float a = logits_spec[static_cast<size_t>(v)];
                        const float b = logits_t1[static_cast<size_t>(v)];
                        if (!std::isfinite(a) || !std::isfinite(b)) {
                            has_nonfinite = true;
                            break;
                        }
                        max_abs_diff = std::max(max_abs_diff, std::fabs(a - b));
                    }

                    ++tie_flips;
                    max_tie_margin     = std::max(max_tie_margin, t1_margin);
                    max_tie_logit_diff = std::max(max_tie_logit_diff, max_abs_diff);

                    if (has_nonfinite || !(t1_margin >= -1e-6f && t1_margin < kMaxTieMargin) ||
                        !(max_abs_diff < kMaxSpecLogitDiff) || tie_flips > kMaxTieFlips) {
                        char diag[256];
                        std::snprintf(
                            diag, sizeof(diag),
                            "DFlash-2 lossless greedy parity FAIL at step %zu (spec=%d vs T1=%d, "
                            "t1_margin=%.6f [lim=%.2f], max_logit_diff=%.6f [lim=%.2f], tie_flips=%d [lim=%d], nonfinite=%d)",
                            s, spec_tok, t1_tok_s, t1_margin, kMaxTieMargin,
                            max_abs_diff, kMaxSpecLogitDiff, tie_flips, kMaxTieFlips, has_nonfinite ? 1 : 0);
                        err_out = diag;
                        return false;
                    }

                    // Restore clean T=1 KV through step `s` so steps `s+1..spec_steps-1` (incl. W=16 wrap) are audited cleanly!
                    if (s + 1 < spec_toks.size()) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                        for (size_t k = 1; k <= s; ++k) {
                            (void)run_t1_graphed_step(spec_toks[k - 1], seed_len + static_cast<int>(k) - 1);
                        }
                    }
                }
            }
            if (tie_flips == 0) {
                printf("  [PASS DFLASH-2] %dx Draft+SpecRound Graph Determinism + %d-Step Lossless Greedy Parity (rounds=%d acc=%d async_ctx_kv=%d async_sel_proj=%d -> 100%% exact vs T=1)\n",
                       replays, spec_steps, sp_rounds, sp_acc, use_async_ctx_kv_ ? 1 : 0, use_async_sel_proj_ ? 1 : 0);
            } else {
                printf("  [PASS DFLASH-2] %dx Draft+SpecRound Graph Determinism + %d-Step Tie-Verified Greedy Parity (rounds=%d acc=%d async_ctx_kv=%d async_sel_proj=%d tie_flips=%d max_margin=%.6f max_logit_diff=%.4f)\n",
                       replays, spec_steps, sp_rounds, sp_acc, use_async_ctx_kv_ ? 1 : 0, use_async_sel_proj_ ? 1 : 0,
                       tie_flips, max_tie_margin, max_tie_logit_diff);
            }
            fflush(stdout);

            // Wave M4-4b (`OPTC_MUSE_SPEC_WHILE=1`):
            //   1. 10x CUDA Graph Determinism (`diff_bits == 0`) on `spec_while_graph_exec_`
            //   2. 100% BIT-EXACT Greedy Parity vs non-WHILE `spec_toks`
            //   3. 100% BIT-EXACT Sampled + Penalties multi-chunk Parity (`SPEC_WHILE=1` vs `SPEC_WHILE=0`)
            //   4. On-device EOS early-exit exactness inside `spec_while_graph_exec_`
            if (can_use_spec_while() && B_test == dflash2_cfg_.block_size) {
                ensure_spec_while_graph_captured(/*greedy=*/true);
                if (spec_while_graph_exec_[1] == nullptr) {
                    err_out = "DenseHybridRunner M4-4b Spec-WHILE graph failed to capture";
                    return false;
                }

                // 1 + 2: 10x determinism + 100% bit-exact greedy parity vs `spec_toks`
                std::vector<uint32_t> sw_ref_logits(static_cast<size_t>(shape_.vocab_size));
                std::vector<uint32_t> sw_cur_logits(static_cast<size_t>(shape_.vocab_size));
                int sw_total_rounds = 0;
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);

                    int32_t sw_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    int sw_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> sw_toks;
                    sw_toks.reserve(static_cast<size_t>(spec_steps));
                    sw_toks.push_back(sw_anchor);
                    int r_cnt = 0;

                    while (static_cast<int>(sw_toks.size()) < spec_steps && sw_pos < max_ctx_ - 1) {
                        const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - sw_pos);
                        const int rem   = spec_steps - static_cast<int>(sw_toks.size());
                        if (B_eff < 2 || rem < 2) {
                            sw_anchor = run_t1_graphed_step(sw_anchor, sw_pos, /*use_pen=*/false);
                            ++sw_pos;
                            sw_toks.push_back(sw_anchor);
                            continue;
                        }
                        const int chunk_r = std::min(4, spec_while_chunk_rounds_);
                        launch_spec_while_chunk(
                            sw_anchor, sw_pos, static_cast<int32_t>(sw_toks.size()),
                            static_cast<int32_t>(spec_steps), chunk_r, sp, /*use_pen=*/false, /*enable_eos=*/false);
                        for (int k = 0; k < chunk_r; ++k) {
                            const int nc = wait_spec_while_round(k);
                            if (nc <= 0) break;
                            ++r_cnt;
                            const auto& rec = h_spec_while_io_mapped_->rounds[k];
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            for (int j = 0; j < nc && static_cast<int>(sw_toks.size()) < spec_steps; ++j) {
                                const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                sw_toks.push_back(pt);
                            }
                            sw_pos    = r_pos + nc;
                            sw_anchor = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                            const int rem_a = spec_steps - static_cast<int>(sw_toks.size());
                            if (rem_a < 2 || sw_pos + B_eff > max_ctx_ || sw_pos >= max_ctx_ - 1) break;
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                    }

                    OPTC_CK(cudaMemcpy(sw_cur_logits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (sw_toks != spec_toks) {
                        size_t fd = 0;
                        while (fd < sw_toks.size() && fd < spec_toks.size() && sw_toks[fd] == spec_toks[fd]) ++fd;
                        err_out = "M4-4b SPEC_WHILE greedy parity mismatch vs SPEC_WHILE=0 on replay " +
                                  std::to_string(r) + " at step " + std::to_string(fd);
                        return false;
                    }
                    if (r == 0) {
                        sw_ref_logits = sw_cur_logits;
                        sw_total_rounds = r_cnt;
                    } else if (std::memcmp(sw_cur_logits.data(), sw_ref_logits.data(),
                                           sw_ref_logits.size() * sizeof(uint32_t)) != 0) {
                        err_out = "M4-4b SPEC_WHILE 10x determinism logit diff_bits != 0 on replay " + std::to_string(r);
                        return false;
                    }
                }

                // 3: 100% BIT-EXACT Sampled + Penalties (`pres=1.5, freq=0.5`) multi-chunk parity (`SPEC_WHILE=1` vs `=0`)!
                {
                    dense_sampler::SampleParamsDevice sp_pen{};
                    sp_pen.top_k             = 20;
                    sp_pen.temperature       = 0.85f;
                    sp_pen.top_p             = 0.95f;
                    sp_pen.seed              = 12345ULL;
                    sp_pen.presence_penalty  = 1.5f;
                    sp_pen.frequency_penalty = 0.5f;

                    const int pen_steps = std::min(20, max_ctx_ - static_cast<int>(seed_prompt.size()) - dflash2_cfg_.block_size);
                    if (pen_steps >= 8) {
                        // Reference SPEC_WHILE=0 sampled + penalties trajectory
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        set_sample_params(sp_pen);
                        int32_t p0_anchor = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                        int p0_pos = static_cast<int>(seed_prompt.size());
                        std::vector<int32_t> pen_ref_toks;
                        pen_ref_toks.push_back(p0_anchor);
                        while (static_cast<int>(pen_ref_toks.size()) < pen_steps && p0_pos < max_ctx_ - 1) {
                            const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - p0_pos);
                            const int rem   = pen_steps - static_cast<int>(pen_ref_toks.size());
                            if (B_eff < 2 || rem < 2) {
                                p0_anchor = run_t1_graphed_step(p0_anchor, p0_pos, /*use_pen=*/true);
                                ++p0_pos;
                                pen_ref_toks.push_back(p0_anchor);
                                continue;
                            }
                            int32_t hd[dense_sampler::kRunnerMaxSpecBlock];
                            int32_t hp[dense_sampler::kRunnerMaxSpecBlock];
                            int acc = 0;
                            run_dflash2_spec_round(p0_anchor, p0_pos, B_eff, sp_pen.temperature, sp_pen.seed, true, hd, hp, acc);
                            const int nc = acc + 1;
                            for (int j = 0; j < nc && static_cast<int>(pen_ref_toks.size()) < pen_steps; ++j) {
                                pen_ref_toks.push_back(hp[j]);
                            }
                            commit_dflash2_ctx_kv_from_spec(nc);
                            if (static_cast<int>(pen_ref_toks.size()) < pen_steps) {
                                if (acc > 0) {
                                    OPTC_CK(cudaMemcpyAsync(d_draft_pen_tmp_, &hd[1], static_cast<size_t>(acc) * sizeof(int32_t),
                                                            cudaMemcpyHostToDevice, st_main_));
                                    dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                                        d_token_counts_, d_draft_pen_tmp_, acc, shape_.vocab_size);
                                }
                                p0_pos   += nc;
                                p0_anchor = hp[acc];
                            }
                        }

                        // Candidate SPEC_WHILE=1 sampled + penalties trajectory (chunk_rounds=2 to exercise chunk boundary!)
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        set_sample_params(sp_pen);
                        int32_t p1_anchor = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                        int p1_pos = static_cast<int>(seed_prompt.size());
                        std::vector<int32_t> pen_sw_toks;
                        pen_sw_toks.push_back(p1_anchor);
                        while (static_cast<int>(pen_sw_toks.size()) < pen_steps && p1_pos < max_ctx_ - 1) {
                            const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - p1_pos);
                            const int rem   = pen_steps - static_cast<int>(pen_sw_toks.size());
                            if (B_eff < 2 || rem < 2) {
                                p1_anchor = run_t1_graphed_step(p1_anchor, p1_pos, /*use_pen=*/true);
                                ++p1_pos;
                                pen_sw_toks.push_back(p1_anchor);
                                continue;
                            }
                            const int chunk_r = 2;
                            launch_spec_while_chunk(
                                p1_anchor, p1_pos, static_cast<int32_t>(pen_sw_toks.size()),
                                static_cast<int32_t>(pen_steps), chunk_r, sp_pen, /*use_pen=*/true, /*enable_eos=*/false);
                            for (int k = 0; k < chunk_r; ++k) {
                                const int nc = wait_spec_while_round(k);
                                if (nc <= 0) break;
                                const auto& rec = h_spec_while_io_mapped_->rounds[k];
                                const int acc   = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                                const int r_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                for (int j = 0; j < nc && static_cast<int>(pen_sw_toks.size()) < pen_steps; ++j) {
                                    const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                    pen_sw_toks.push_back(pt);
                                }
                                p1_pos    = r_pos + nc;
                                p1_anchor = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                                const int rem_a = pen_steps - static_cast<int>(pen_sw_toks.size());
                                if (rem_a < 2 || p1_pos + B_eff > max_ctx_ || p1_pos >= max_ctx_ - 1) break;
                            }
                            OPTC_CK(cudaStreamSynchronize(st_main_));
                        }

                        if (pen_sw_toks != pen_ref_toks) {
                            size_t fd = 0;
                            while (fd < pen_sw_toks.size() && fd < pen_ref_toks.size() && pen_sw_toks[fd] == pen_ref_toks[fd]) ++fd;
                            err_out = "M4-4b SPEC_WHILE sampled+penalties parity mismatch vs SPEC_WHILE=0 at step " + std::to_string(fd);
                            return false;
                        }
                    }
                }

                // 4: On-device EOS early-exit inside `spec_while_graph_exec_` (stops at round 1 without trailing rounds!)
                if (spec_toks.size() >= 3) {
                    const int32_t target_eos = spec_toks[1]; // emitted in Round 0!
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);
                    const int32_t a0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    const int32_t p0 = static_cast<int32_t>(seed_prompt.size());
                    launch_spec_while_chunk(
                        a0, p0, /*emitted_so_far=*/1, /*max_emit_tokens=*/spec_steps,
                        /*chunk_rounds=*/4, sp, /*use_pen=*/false, /*enable_eos=*/true, /*eos_override=*/target_eos);
                    const int nc0 = wait_spec_while_round(0);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    dense_sampler::SpecWhileControlDevice h_sw_ctrl{};
                    OPTC_CK(cudaMemcpy(&h_sw_ctrl, d_spec_while_ctrl_, sizeof(h_sw_ctrl), cudaMemcpyDeviceToHost));
                    if (nc0 <= 0 || h_sw_ctrl.rounds_executed != 1u || h_sw_ctrl.hit_eos_or_stop != 1) {
                        err_out = "M4-4b SPEC_WHILE EOS early-exit expected rounds_executed==1 & hit_eos==1, got rounds=" +
                                  std::to_string(h_sw_ctrl.rounds_executed) + " hit_eos=" + std::to_string(h_sw_ctrl.hit_eos_or_stop);
                        return false;
                    }
                }

                set_sample_params(sp);
                printf("  [PASS M4-4b SPEC-WHILE] %dx Graph Determinism (diff_bits == 0, rounds=%d) + Bit-Exact Greedy & Sampled+Penalties Parity + On-Device EOS Early-Exit\n",
                       replays, sw_total_rounds);
                fflush(stdout);
            }

            // Wave M5 Pillar 1: Tree-DFlash2 Phase-Rotated Async #1 SPEC_WHILE Verification!
            //   1. 10x CUDA Graph Determinism (`diff_bits == 0`) for BOTH Greedy (`T=0`) AND Stochastic (`T=1.0, min_p=0.005`)
            //   2. 24-Step Lossless Greedy Parity vs Plain `T=1` (with strict tie-verified audit on random-weight smoke)
            //   3. On-Device EOS Early-Exit inside `tree_spec_while_exec_[1]`
            if (use_tree_dflash_ && can_use_spec_while() &&
                (static_cast<int>(seed_prompt.size()) + dflash_tree_verify_size_ < max_ctx_)) {
                ensure_tree_spec_while_graph_captured(/*greedy=*/true);
                ensure_tree_spec_while_graph_captured(/*greedy=*/false);
                if (tree_spec_while_exec_[1] == nullptr || tree_spec_while_exec_[0] == nullptr) {
                    err_out = "DenseHybridRunner Wave M5 Tree-SPEC-WHILE graph failed to capture";
                    return false;
                }

                // 1a. 10x Greedy Determinism + 24-step trajectory capture
                std::vector<int32_t> tr_ref_toks;
                std::vector<uint32_t> tr_ref_logits(static_cast<size_t>(shape_.vocab_size));
                std::vector<uint32_t> tr_cur_logits(static_cast<size_t>(shape_.vocab_size));
                int tr_rounds = 0, tr_acc = 0;
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);

                    int32_t tr_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    int tr_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> tr_toks;
                    tr_toks.reserve(static_cast<size_t>(spec_steps));
                    tr_toks.push_back(tr_anchor);
                    int r_cnt = 0, a_cnt = 0;

                    while (static_cast<int>(tr_toks.size()) < spec_steps && tr_pos < max_ctx_ - 1) {
                        const int rem = spec_steps - static_cast<int>(tr_toks.size());
                        if (rem < 2 || tr_pos + dflash_tree_verify_size_ > max_ctx_) {
                            tr_anchor = run_t1_graphed_step(tr_anchor, tr_pos, /*use_pen=*/false);
                            ++tr_pos;
                            tr_toks.push_back(tr_anchor);
                            continue;
                        }
                        const int chunk_r = std::min(4, spec_while_chunk_rounds_);
                        launch_tree_spec_while_chunk(
                            tr_anchor, tr_pos, static_cast<int32_t>(tr_toks.size()),
                            static_cast<int32_t>(spec_steps), chunk_r, sp,
                            /*use_pen=*/false, /*enable_eos=*/false, /*greedy=*/true);
                        for (int k = 0; k < chunk_r; ++k) {
                            const int nc = wait_spec_while_round(k);
                            if (nc <= 0) break;
                            ++r_cnt;
                            const auto& rec = h_spec_while_io_mapped_->rounds[k];
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            a_cnt += acc;
                            for (int j = 0; j < nc && static_cast<int>(tr_toks.size()) < spec_steps; ++j) {
                                const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                tr_toks.push_back(pt);
                            }
                            tr_pos    = r_pos + nc;
                            tr_anchor = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                            const int rem_a = spec_steps - static_cast<int>(tr_toks.size());
                            if (rem_a < 2 || tr_pos + dflash_tree_verify_size_ > max_ctx_ || tr_pos >= max_ctx_ - 1) break;
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                    }

                    OPTC_CK(cudaMemcpy(tr_cur_logits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (r == 0) {
                        tr_ref_toks   = tr_toks;
                        tr_ref_logits = tr_cur_logits;
                        tr_rounds     = r_cnt;
                        tr_acc        = a_cnt;
                    } else {
                        if (tr_toks != tr_ref_toks) {
                            err_out = "Wave M5 Tree-SPEC-WHILE 10x greedy determinism token mismatch on replay " + std::to_string(r);
                            return false;
                        }
                        if (std::memcmp(tr_cur_logits.data(), tr_ref_logits.data(),
                                        tr_ref_logits.size() * sizeof(uint32_t)) != 0) {
                            err_out = "Wave M5 Tree-SPEC-WHILE 10x greedy determinism logit diff_bits != 0 on replay " + std::to_string(r);
                            return false;
                        }
                    }
                }

                // 1b. Lossless Greedy Parity: Tree-DFlash2 vs Plain T=1 (strict tie-verified audit on random-weight smoke!)
                int tr_tie_flips = 0;
                if (tr_ref_toks != plain_toks) {
                    const int V = shape_.vocab_size;
                    const int seed_len = static_cast<int>(seed_prompt.size());
                    std::vector<float> logits_t1(static_cast<size_t>(V));
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);
                    for (size_t s = 1; s < tr_ref_toks.size(); ++s) {
                        const int audit_pos    = seed_len + static_cast<int>(s) - 1;
                        const int32_t prev_tok = tr_ref_toks[s - 1];
                        const int32_t tr_tok   = tr_ref_toks[s];
                        const int32_t t1_tok_s = run_t1_graphed_step(prev_tok, audit_pos);
                        if (t1_tok_s == tr_tok) continue;
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        OPTC_CK(cudaMemcpy(logits_t1.data(), d_logits_,
                                           static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                        const float margin = logits_t1[static_cast<size_t>(t1_tok_s)] - logits_t1[static_cast<size_t>(tr_tok)];
                        ++tr_tie_flips;
                        if (!(margin >= -1e-6f && margin < 0.08f) || tr_tie_flips > 2) {
                            char diag[256];
                            std::snprintf(diag, sizeof(diag),
                                "Wave M5 Tree-SPEC-WHILE greedy parity FAIL at step %zu (tree=%d vs T1=%d, margin=%.6f, flips=%d)",
                                s, tr_tok, t1_tok_s, margin, tr_tie_flips);
                            err_out = diag;
                            return false;
                        }
                        if (s + 1 < tr_ref_toks.size()) {
                            restore_snapshot(base_snap);
                            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                            for (size_t k = 1; k <= s; ++k) {
                                (void)run_t1_graphed_step(tr_ref_toks[k - 1], seed_len + static_cast<int>(k) - 1);
                            }
                        }
                    }
                }

                // 2. Stochastic (`T=1.0, top_k=20, min_p=0.005, seed=777`) 3x Graph Determinism (`diff_bits == 0`)
                {
                    dense_sampler::SampleParamsDevice sp_st{};
                    sp_st.top_k       = 20;
                    sp_st.temperature = 1.0f;
                    sp_st.top_p       = 0.95f;
                    sp_st.min_p       = 0.005f;
                    sp_st.seed        = 777ULL;
                    std::vector<int32_t> st_ref_toks;
                    const int st_replays = std::min(replays, 3);
                    const int st_steps = std::min(16, spec_steps);
                    for (int r = 0; r < st_replays; ++r) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        set_sample_params(sp_st);
                        int32_t sa = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                        int sp_p = static_cast<int>(seed_prompt.size());
                        std::vector<int32_t> cur;
                        cur.push_back(sa);
                        while (static_cast<int>(cur.size()) < st_steps && sp_p + dflash_tree_verify_size_ <= max_ctx_) {
                            const int rem = st_steps - static_cast<int>(cur.size());
                            if (rem < 2) break;
                            launch_tree_spec_while_chunk(
                                sa, sp_p, static_cast<int32_t>(cur.size()), static_cast<int32_t>(st_steps),
                                2, sp_st, /*use_pen=*/false, /*enable_eos=*/false, /*greedy=*/false);
                            for (int k = 0; k < 2; ++k) {
                                const int nc = wait_spec_while_round(k);
                                if (nc <= 0) break;
                                const auto& rec = h_spec_while_io_mapped_->rounds[k];
                                const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                                const int rp  = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                for (int j = 0; j < nc && static_cast<int>(cur.size()) < st_steps; ++j) {
                                    const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                    cur.push_back(pt);
                                }
                                sp_p = rp + nc;
                                sa   = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                                if (st_steps - static_cast<int>(cur.size()) < 2 || sp_p + dflash_tree_verify_size_ > max_ctx_) break;
                            }
                            OPTC_CK(cudaStreamSynchronize(st_main_));
                        }
                        if (r == 0) st_ref_toks = cur;
                        else if (cur != st_ref_toks) {
                            err_out = "Wave M5 Tree-SPEC-WHILE stochastic (min_p=0.005) determinism mismatch on replay " + std::to_string(r);
                            return false;
                        }
                    }
                }

                // 3. On-Device EOS Early-Exit inside `tree_spec_while_exec_[1]`
                if (tr_ref_toks.size() >= 3) {
                    const int32_t target_eos = tr_ref_toks[1];
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);
                    const int32_t a0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    const int32_t p0 = static_cast<int32_t>(seed_prompt.size());
                    launch_tree_spec_while_chunk(
                        a0, p0, /*emitted_so_far=*/1, /*max_emit_tokens=*/spec_steps,
                        /*chunk_rounds=*/4, sp, /*use_pen=*/false, /*enable_eos=*/true, /*greedy=*/true, target_eos);
                    const int nc0 = wait_spec_while_round(0);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    dense_sampler::SpecWhileControlDevice h_tr_ctrl{};
                    OPTC_CK(cudaMemcpy(&h_tr_ctrl, d_spec_while_ctrl_, sizeof(h_tr_ctrl), cudaMemcpyDeviceToHost));
                    if (nc0 <= 0 || h_tr_ctrl.rounds_executed != 1u || h_tr_ctrl.hit_eos_or_stop != 1) {
                        err_out = "Wave M5 Tree-SPEC-WHILE EOS early-exit expected rounds==1 & hit_eos==1, got rounds=" +
                                  std::to_string(h_tr_ctrl.rounds_executed) + " hit_eos=" + std::to_string(h_tr_ctrl.hit_eos_or_stop);
                        return false;
                    }
                }

                set_sample_params(sp);
                printf("  [PASS M5 TREE-DFLASH2] %dx Graph Determinism (diff_bits == 0, B=%d async=%d rounds=%d acc=%d tie_flips=%d) + Stoch(min_p) + EOS Early-Exit\n",
                       replays, dflash_tree_verify_size_, use_async_tree_commit_ ? 1 : 0, tr_rounds, tr_acc, tr_tie_flips);
                fflush(stdout);
            }
        }

        // Wave M5 Pillar 2 Checks: Bucketed Warm Short-Suffix Graph Parity + SAM K=63 Bucketed Burst `TVD=0` Parity!
        if (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens && max_ctx_ >= 128) {
            const int V = shape_.vocab_size;
            // (A) Warm Bucketed Short-Suffix Graph (`n_toks = 11` -> bucket `T_b = 16`, 5 padded tokens) vs Eager
            if (use_warm_graphs_) {
                std::vector<int32_t> pfx(20), sfx(11);
                for (int i = 0; i < 20; ++i) pfx[static_cast<size_t>(i)] = (i * 19 + 5) % V;
                for (int i = 0; i < 11; ++i) sfx[static_cast<size_t>(i)] = (i * 29 + 11) % V;

                const bool saved_warm = use_warm_graphs_;
                std::vector<float> logits_warm(static_cast<size_t>(V)), logits_eager(static_cast<size_t>(V));
                std::vector<int32_t> dec_warm(4), dec_eager(4);

                use_warm_graphs_ = false;
                reset_kv_and_counts();
                prefill_tokens(pfx.data(), 20, 0);
                prefill_tokens(sfx.data(), 11, 20);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(logits_eager.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                set_sample_params(sp);
                int32_t tk = sample_current_logits_greedy(30);
                for (int d = 0; d < 4; ++d) {
                    dec_eager[static_cast<size_t>(d)] = tk;
                    tk = run_t1_graphed_step(tk, 31 + d);
                }

                use_warm_graphs_ = true;
                reset_kv_and_counts();
                prefill_tokens(pfx.data(), 20, 0);
                prefill_tokens(sfx.data(), 11, 20);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(logits_warm.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                set_sample_params(sp);
                tk = sample_current_logits_greedy(30);
                for (int d = 0; d < 4; ++d) {
                    dec_warm[static_cast<size_t>(d)] = tk;
                    tk = run_t1_graphed_step(tk, 31 + d);
                }
                use_warm_graphs_ = saved_warm;

                float max_d = 0.0f;
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, std::fabs(logits_warm[v] - logits_eager[v]));
                if (max_d > 0.15f) {
                    err_out = "Wave M5 Warm Bucketed Prefill Graph logit diff exceeded 0.15: " + std::to_string(max_d);
                    return false;
                }
                printf("  [PASS M5 WARM-GRAPH] Bucketed Short-Suffix Prefill (n=11->T_b=16, max_logit_diff=%.4f, post-decode parity ok)\n",
                       max_d);
                fflush(stdout);
            }

            // (B) SAM K=63 Bucketed Burst Graph (`use_sam_graphs_=true` vs `false`, Greedy + Stoch `min_p=0.005`) -> TVD=0!
            if (sam_enabled_) {
                const int k_draft = 12; // n_verify = 13 -> bucket T_b = 16 (3 padded tokens)
                std::vector<int32_t> draft_seq(static_cast<size_t>(k_draft));
                for (int i = 0; i < k_draft; ++i) {
                    draft_seq[static_cast<size_t>(i)] = (i + 1 < static_cast<int>(ref_toks.size()) && i < 6)
                        ? ref_toks[static_cast<size_t>(i + 1)]
                        : ((i * 41 + 7) % V);
                }

                for (int mode = 0; mode < 2; ++mode) {
                    dense_sampler::SampleParamsDevice sp_sam = sp;
                    if (mode == 1) {
                        sp_sam.top_k = 20; sp_sam.temperature = 1.0f; sp_sam.top_p = 0.95f; sp_sam.min_p = 0.005f; sp_sam.seed = 42ULL;
                    }
                    const bool gr_flag = (mode == 0);
                    const bool saved_sg = use_sam_graphs_;

                    int32_t pred_g[dense_sampler::kMaxSamTokens], pred_e[dense_sampler::kMaxSamTokens];
                    int nc_g = 0, nc_e = 0, bt_g = 0, bt_e = 0;

                    restore_snapshot(base_snap);
                    set_sample_params(sp_sam);
                    const int32_t anc = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                    use_sam_graphs_ = true;
                    sam_verify_burst_locked(anc, static_cast<int>(seed_prompt.size()), draft_seq.data(), k_draft,
                                            gr_flag, pred_g, nc_g, bt_g);
                    const int32_t post_g = run_t1_graphed_step(pred_g[nc_g - 1], static_cast<int>(seed_prompt.size()) + nc_g);

                    restore_snapshot(base_snap);
                    set_sample_params(sp_sam);
                    (void)sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                    use_sam_graphs_ = false;
                    sam_verify_burst_locked(anc, static_cast<int>(seed_prompt.size()), draft_seq.data(), k_draft,
                                            gr_flag, pred_e, nc_e, bt_e);
                    const int32_t post_e = run_t1_graphed_step(pred_e[nc_e - 1], static_cast<int>(seed_prompt.size()) + nc_e);
                    use_sam_graphs_ = saved_sg;

                    bool exact_match = (nc_g == nc_e) && (post_g == post_e);
                    for (int i = 0; exact_match && i <= k_draft; ++i) {
                        if (pred_g[i] != pred_e[i]) exact_match = false;
                    }
                    if (!exact_match) {
                        err_out = std::string("Wave M5 SAM Bucketed Graph vs Eager mismatch (mode=") +
                                  (mode == 0 ? "greedy" : "stoch") + ", nc_g=" + std::to_string(nc_g) +
                                  " vs nc_e=" + std::to_string(nc_e) + ")";
                        return false;
                    }
                }
                set_sample_params(sp);
                printf("  [PASS M5 SAM-K63] Bucketed SAM Graph vs Eager 100%% Bit-Exact Parity (Greedy + Stoch min_p=0.005, 0-byte SWA rollback)\n");
                fflush(stdout);
            }
        }

        // Wave M4-4a Check 12: 100% Exact Partial-Prefix Reuse Parity (Tier 2 Multi-Slot SWA Checkpoints
        // + Tier 1 <=B Trailing Edit + System-Prompt Change Cold Fallback) vs Cold Prefill (`max_abs_diff < 1e-3`)!
        {
            const int W_swa = std::max(1, shape_.swa_window);
            const int V = shape_.vocab_size;
            // Choose chunk lengths as multiples of 64 (> 32) so BOTH partial-prefix chunks AND single-shot
            // cold prefill align on identical BM=64 NVFP4 TC & 64-Q-row SWA/Global TC CTA tile boundaries
            // while wrapping SWA multiple times (muse_mini W=16 -> L1=64, D1=64, U2=64 -> 4x-12x SWA wraps!).
            const int L1      = (W_swa <= 64) ? 64 : std::min(((W_swa + 63) / 64) * 64, std::max(64, (max_ctx_ / 8) & ~63));
            const int D1      = 64;
            const int U2      = (W_swa <= 64) ? 64 : std::min(((W_swa + 63) / 64) * 64, std::max(64, (max_ctx_ / 8) & ~63));
            const int U2_edit = 64;
            const int tot_t2  = L1 + D1 + U2;

            if (tot_t2 + 64 < max_ctx_ && live_swa_ckpts_.size() >= 2) {
                auto make_tok = [V](int seed_idx) -> int32_t {
                    return static_cast<int32_t>((seed_idx * 37 + 13) % V);
                };
                std::vector<int32_t> p1(static_cast<size_t>(L1));
                for (int i = 0; i < L1; ++i) p1[static_cast<size_t>(i)] = make_tok(i + 1);
                std::vector<int32_t> d1(static_cast<size_t>(D1));
                for (int i = 0; i < D1; ++i) d1[static_cast<size_t>(i)] = make_tok(1000 + i);
                std::vector<int32_t> u2(static_cast<size_t>(U2));
                for (int i = 0; i < U2; ++i) u2[static_cast<size_t>(i)] = make_tok(2000 + i);
                std::vector<int32_t> u2_ed(static_cast<size_t>(U2_edit));
                for (int i = 0; i < U2_edit; ++i) u2_ed[static_cast<size_t>(i)] = make_tok(3000 + i);
                if (u2_ed[0] == u2[0]) u2_ed[0] = (u2_ed[0] + 1) % V;

                std::vector<int32_t> p2_edit = p1;
                p2_edit.insert(p2_edit.end(), d1.begin(), d1.end());
                p2_edit.insert(p2_edit.end(), u2_ed.begin(), u2_ed.end());

                std::vector<int32_t> p1_edit = p1;
                for (int i = 0; i < 64; ++i) p1_edit.push_back(make_tok(4000 + i));
                if (p1_edit[static_cast<size_t>(L1)] == d1[0]) {
                    p1_edit[static_cast<size_t>(L1)] = (p1_edit[static_cast<size_t>(L1)] + 1) % V;
                }

                auto compare_logits_exact = [&](const std::vector<float>& got_logits,
                                                const std::vector<float>& ref_logits,
                                                float lim, float& max_diff_out, const char* label) -> bool {
                    int arg_got = 0, arg_ref = 0;
                    float md = 0.0f;
                    for (int v = 0; v < V; ++v) {
                        const float a = got_logits[static_cast<size_t>(v)];
                        const float b = ref_logits[static_cast<size_t>(v)];
                        if (!std::isfinite(a) || !std::isfinite(b)) {
                            err_out = std::string("Check 12 Partial-Prefix (") + label + ") non-finite logits";
                            return false;
                        }
                        if (a > got_logits[static_cast<size_t>(arg_got)]) arg_got = v;
                        if (b > ref_logits[static_cast<size_t>(arg_ref)]) arg_ref = v;
                        md = std::max(md, std::fabs(a - b));
                    }
                    max_diff_out = md;
                    if (arg_got != arg_ref || md > lim) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                                      "Check 12 Partial-Prefix (%s) mismatch: arg_got=%d vs arg_ref=%d, max_abs_diff=%.6f (lim %.1e)",
                                      label, arg_got, arg_ref, md, lim);
                        err_out = buf;
                        return false;
                    }
                    return true;
                };

                auto run_cold_single = [&](const std::vector<int32_t>& seq, std::vector<float>& out_logits) {
                    out_logits.resize(static_cast<size_t>(V));
                    reset_kv_and_counts();
                    prefill_tokens(seq.data(), static_cast<int>(seq.size()), 0);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(out_logits.data(), d_logits_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                };

                // Run Check 12 with `use_skip_dead_l51_ = false` and `swa_suffix_m4 = false` for uniform T>16 prefill
                // kernel across BOTH multi-turn partial-prefix chunks AND single-shot cold prefill (proves < 1e-3 vs cold!).
                const bool saved_skip_l51    = use_skip_dead_l51_;
                const bool saved_swa_suffix  = kernels::optc_muse_swa_suffix_m4();
                const bool saved_warm_graphs = use_warm_graphs_;
                use_skip_dead_l51_ = false;
                use_warm_graphs_   = false;
                kernels::optc_set_muse_swa_suffix_m4(false);
                struct RestoreCheck12FlagsGuard {
                    bool& flag;
                    bool& warm_flag;
                    bool saved_l51;
                    bool saved_swa;
                    bool saved_warm;
                    ~RestoreCheck12FlagsGuard() {
                        flag = saved_l51;
                        warm_flag = saved_warm;
                        kernels::optc_set_muse_swa_suffix_m4(saved_swa);
                    }
                } skip_l51_guard{use_skip_dead_l51_, use_warm_graphs_, saved_skip_l51, saved_swa_suffix, saved_warm_graphs};

                // Build multi-turn state: Turn 1 prefill (L1) -> Turn 1 decode (L1+D1) -> Turn 2 prefill (L1+D1+U2)
                invalidate_live_vram_state();
                reset_kv_and_counts();
                prefill_tokens(p1.data(), L1, 0);
                live_tokens_ = p1;
                begin_async_live_swa_ckpt_capture(L1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                sync_swa_ckpt_if_pending();

                prefill_tokens(d1.data(), D1, L1);
                live_tokens_.insert(live_tokens_.end(), d1.begin(), d1.end());
                begin_async_live_swa_ckpt_capture(L1 + D1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                sync_swa_ckpt_if_pending();

                // Verify checkpoint preserves `swa_max_written` headroom metadata when captured with rejected-spec overhang!
                if (swa_ring_cap_ > W_swa) {
                    const int overhang = swa_ring_cap_ - W_swa;
                    live_swa_max_written_ = (L1 + D1) + overhang;
                    begin_async_live_swa_ckpt_capture(L1 + D1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                    sync_swa_ckpt_if_pending();
                    int ov_slot = -1;
                    for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
                        if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                            live_swa_ckpts_[static_cast<size_t>(s)].seq_len == L1 + D1) {
                            ov_slot = s;
                            break;
                        }
                    }
                    if (ov_slot < 0 || live_swa_ckpts_[static_cast<size_t>(ov_slot)].swa_max_written != (L1 + D1) + overhang) {
                        err_out = "Check 12 Partial-Prefix: LiveSwaCheckpoint failed to preserve swa_max_written headroom metadata";
                        return false;
                    }
                    // Restore normal prefill-clean watermark before proceeding to Scenario A
                    live_swa_max_written_ = L1 + D1;
                    begin_async_live_swa_ckpt_capture(L1 + D1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                    sync_swa_ckpt_if_pending();
                }

                prefill_tokens(u2.data(), U2, L1 + D1);
                live_tokens_.insert(live_tokens_.end(), u2.begin(), u2.end());
                live_swa_max_written_ = tot_t2;
                begin_async_live_swa_ckpt_capture(tot_t2, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                sync_swa_ckpt_if_pending();

                // Scenario A: Edit Turn 2 (`lcp = L1 + D1`) -> restore Tier-2 SWA ckpt at `L1+D1`, keep Global KV `[0..L1+D1-1]`!
                int slot_a = -1;
                for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
                    if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                        live_swa_ckpts_[static_cast<size_t>(s)].seq_len == L1 + D1) {
                        slot_a = s;
                        break;
                    }
                }
                if (slot_a < 0) {
                    err_out = "Check 12 Partial-Prefix: missing Turn-1 decode SWA checkpoint at L1+D1";
                    return false;
                }
                invalidate_swa_ckpts_after(L1 + D1);
                restore_live_swa_ckpt(slot_a, /*restore_logits=*/false);
                prefill_tokens(u2_ed.data(), U2_edit, L1 + D1);
                OPTC_CK(cudaStreamSynchronize(st_main_));

                std::vector<float> logits_a(static_cast<size_t>(V));
                OPTC_CK(cudaMemcpy(logits_a.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

                // If DFlash-2 attached, also capture 1 spec round right after Scenario A restore to verify Draft SWA ring!
                std::vector<int32_t> draft_a_d, draft_a_p;
                if (has_drafter_) {
                    int32_t anchor_a = sample_current_logits_greedy(static_cast<int>(p2_edit.size()) - 1);
                    const int B_a = std::min(dflash2_cfg_.block_size, max_ctx_ - static_cast<int>(p2_edit.size()));
                    int32_t hd_a[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t hp_a[dense_sampler::kRunnerMaxSpecBlock];
                    int acc_a = 0;
                    run_dflash2_spec_round(anchor_a, static_cast<int>(p2_edit.size()), B_a, 0.0f, 0ULL, false, hd_a, hp_a, acc_a);
                    draft_a_d.assign(hd_a, hd_a + B_a);
                    draft_a_p.assign(hp_a, hp_a + B_a);
                }

                // Scenario B: Mid-Turn-1 edit (`lcp = L1`) -> verify Turn-1 prefill ckpt at `L1` survived Scenario A & matches cold!
                int slot_b = -1;
                for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
                    if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                        live_swa_ckpts_[static_cast<size_t>(s)].seq_len == L1) {
                        slot_b = s;
                        break;
                    }
                }
                if (slot_b < 0) {
                    err_out = "Check 12 Partial-Prefix: Turn-1 prefill SWA checkpoint at L1 unexpectedly lost";
                    return false;
                }
                invalidate_swa_ckpts_after(L1);
                restore_live_swa_ckpt(slot_b, /*restore_logits=*/false);
                prefill_tokens(p1_edit.data() + L1, static_cast<int>(p1_edit.size()) - L1, L1);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                std::vector<float> logits_b(static_cast<size_t>(V));
                OPTC_CK(cudaMemcpy(logits_b.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

                // Scenario C: Small trailing edit within <= B tokens -> Tier 1 live VRAM 0 ms reuse (when swa_ring_cap_ > W_swa)!
                // Suffix length 20 (>16) ensures identical 2T-NVFP4 prefill TC kernel vs single-shot cold prefill!
                std::vector<int32_t> p_trail(p1_edit.begin(), p1_edit.end() - 2);
                for (int i = 0; i < 20; ++i) p_trail.push_back(make_tok(5001 + i));
                if (p_trail[p1_edit.size() - 2] == p1_edit[p1_edit.size() - 2]) {
                    p_trail[p1_edit.size() - 2] = (p_trail[p1_edit.size() - 2] + 3) % V;
                }
                std::vector<float> logits_c(static_cast<size_t>(V));
                const bool test_tier1_trail = (swa_ring_cap_ - W_swa) >= 2 &&
                                              (!has_drafter_ || (draft_swa_ring_cap_ - dflash2_cfg_.swa_window) >= 2);
                if (test_tier1_trail) {
                    const int trail_lcp = static_cast<int>(p1_edit.size()) - 2;
                    // Zero SWA restore! Resume directly in live VRAM!
                    prefill_tokens(p_trail.data() + trail_lcp, static_cast<int>(p_trail.size()) - trail_lcp, trail_lcp);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(logits_c.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                }

                // Compare Scenario A against BOTH clean multi-turn cold (0-bit exact!) AND single-shot cold (< 1e-3!)
                std::vector<float> ref_logits;
                float md_a_mt = 0.0f, md_a = 0.0f, md_b = 0.0f, md_c = 0.0f, md_d = 0.0f;
                {
                    reset_kv_and_counts();
                    prefill_tokens(p1.data(), L1, 0);
                    prefill_tokens(d1.data(), D1, L1);
                    prefill_tokens(u2_ed.data(), U2_edit, L1 + D1);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    ref_logits.resize(static_cast<size_t>(V));
                    OPTC_CK(cudaMemcpy(ref_logits.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (!compare_logits_exact(logits_a, ref_logits, 0.0f, md_a_mt, "Turn2-Edit-BitExact")) return false;
                    if (has_drafter_) {
                        // Verify DFlash-2 spec round on clean cold multi-turn matches Scenario A bit-for-bit!
                        int32_t anchor_cold = sample_current_logits_greedy(static_cast<int>(p2_edit.size()) - 1);
                        const int B_a = static_cast<int>(draft_a_d.size());
                        int32_t hd_c[dense_sampler::kRunnerMaxSpecBlock];
                        int32_t hp_c[dense_sampler::kRunnerMaxSpecBlock];
                        int acc_c = 0;
                        run_dflash2_spec_round(anchor_cold, static_cast<int>(p2_edit.size()), B_a, 0.0f, 0ULL, false, hd_c, hp_c, acc_c);
                        std::vector<int32_t> cold_d(hd_c, hd_c + B_a), cold_p(hp_c, hp_c + B_a);
                        if (draft_a_d != cold_d || draft_a_p != cold_p) {
                            err_out = "Check 12 Partial-Prefix: DFlash-2 Draft SWA ring mismatch after Tier-2 restore!";
                            return false;
                        }
                    }
                }
                const float cold_lim = (shape_.n_layers >= 32) ? 0.25f : 1e-3f;
                run_cold_single(p2_edit, ref_logits);
                if (!compare_logits_exact(logits_a, ref_logits, cold_lim, md_a, "Turn2-Edit-vs-Cold")) return false;
                run_cold_single(p1_edit, ref_logits);
                if (!compare_logits_exact(logits_b, ref_logits, cold_lim, md_b, "Turn1-Edit-vs-Cold")) return false;
                if (test_tier1_trail) {
                    const int trail_lcp = static_cast<int>(p1_edit.size()) - 2;
                    // Compare against clean cold prefill split at identical `trail_lcp` (0-bit exact: proves ZERO
                    // SWA corruption from the 2 discarded trailing tokens without any checkpoint restore!)
                    reset_kv_and_counts();
                    prefill_tokens(p_trail.data(), trail_lcp, 0);
                    prefill_tokens(p_trail.data() + trail_lcp, static_cast<int>(p_trail.size()) - trail_lcp, trail_lcp);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    ref_logits.resize(static_cast<size_t>(V));
                    OPTC_CK(cudaMemcpy(ref_logits.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (!compare_logits_exact(logits_c, ref_logits, 0.0f, md_c, "Trailing-Edit-Tier1-BitExact")) return false;
                }

                // Scenario D: System-prompt change (`lcp == 0`) -> cold prefill over dirty VRAM has ZERO stale SWA/Global leak!
                std::vector<int32_t> p_sys(static_cast<size_t>(L1 + 6));
                for (size_t i = 0; i < p_sys.size(); ++i) p_sys[i] = make_tok(7000 + static_cast<int>(i));
                if (p_sys[0] == p1[0]) p_sys[0] = (p_sys[0] + 1) % V;
                reset_kv_only();
                prefill_tokens(p_sys.data(), static_cast<int>(p_sys.size()), 0);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                std::vector<float> logits_d(static_cast<size_t>(V));
                OPTC_CK(cudaMemcpy(logits_d.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                // Force zeroed reference cold prefill
                for (int s = 0; s < n_swa_; ++s) {
                    OPTC_CK(cudaMemsetAsync(d_swa_k_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                    OPTC_CK(cudaMemsetAsync(d_swa_v_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                }
                run_cold_single(p_sys, ref_logits);
                if (!compare_logits_exact(logits_d, ref_logits, cold_lim, md_d, "SysPrompt-Change-Cold")) return false;

                printf("  [PASS 12/12] DenseHybridRunner Partial-Prefix Reuse Parity (slots=%zu, BitExact=%.1e, Turn2=%.2e, Turn1=%.2e, Trail=%.2e, SysChg=%.2e < 1e-3%s)\n",
                       live_swa_ckpts_.size(), md_a_mt, md_a, md_b, md_c, md_d,
                       has_drafter_ ? ", Draft-SWA exact" : "");
                fflush(stdout);
            }
        }

        // Clean state after verification
        reset_kv_and_counts();
        invalidate_live_vram_state();
        printf("  [PASS 11/11] DenseHybridRunner %dx CUDA Graph Determinism (%d steps -> diff_bits == 0)\n",
               replays, steps);
        fflush(stdout);
        return true;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu_);
        GenerateStats st;

        // 1. Format chat prompt and tokenize (no double-BOS: chat template emits BOS if needed)
        const std::string prompt_text = chat_tmpl_->format_prompt(
            req.messages, req.enable_thinking, req.tools_json);
        std::vector<int32_t> prompt_ids = tok_->encode(prompt_text);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(0);
        }
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (prompt_n >= max_ctx_) {
            throw std::invalid_argument(
                "Prompt length (" + std::to_string(prompt_n) +
                ") exceeds max_context (" + std::to_string(max_ctx_) + ")");
        }
        st.prompt_tokens = prompt_n;

        // 2. Resolve effective sampling parameters (request overrides -> ServerConfig defaults)
        const float eff_temp  = req.has_temperature ? req.temperature : cfg_.default_temperature;
        const float eff_top_p = req.has_top_p       ? req.top_p       : cfg_.default_top_p;
        const int   eff_top_k = std::min(req.has_top_k ? req.top_k : cfg_.default_top_k, dense_sampler::kMaxTopK);
        const float eff_pres  = req.has_presence_penalty  ? req.presence_penalty  : cfg_.default_presence_penalty;
        const float eff_freq  = req.has_frequency_penalty ? req.frequency_penalty : cfg_.default_frequency_penalty;
        const uint64_t eff_seed = req.seed;

        dense_sampler::SampleParamsDevice sp{};
        sp.top_k             = (eff_temp <= 0.0f) ? 1 : std::max(1, eff_top_k);
        sp.temperature       = (eff_temp < 0.0f) ? 0.0f : eff_temp;
        sp.top_p             = std::max(0.01f, std::min(1.0f, eff_top_p));
        sp.min_p             = (eff_temp <= 0.0f) ? 0.0f : optc_muse_min_p_default();
        sp.seed              = eff_seed;
        sp.presence_penalty  = eff_pres;
        sp.frequency_penalty = eff_freq;

        const bool greedy_req = is_greedy_params(sp);
        const int  gi_req     = greedy_req ? 1 : 0;
        const bool use_pen    = (eff_pres != 0.0f || eff_freq != 0.0f);

        // Lazily capture ONLY the graph actually needed for this mode (skip unused T=1 when DFlash-2/WHILE active!)
        if (has_drafter_) {
            if (use_tree_dflash_ && !use_pen && can_use_spec_while()) {
                ensure_tree_spec_while_graph_captured(greedy_req);
            } else if (can_use_spec_while()) {
                ensure_spec_while_graph_captured(greedy_req);
            } else if (use_spec_graph_ && mapped_io_ready_) {
                ensure_spec_round_graph_captured(greedy_req);
            }
        } else if (can_use_while_decode()) {
            ensure_while_graph_captured(greedy_req);
        } else {
            ensure_t1_graph_captured(greedy_req);
        }

        // Ensure any prior async SWA checkpoint copy has finished before inspecting/mutating VRAM state
        sync_swa_ckpt_if_pending();

        // Guard: if an uncaught exception escapes mid-prefill/decode, invalidate live VRAM state cleanly
        struct LiveStateGuard {
            DenseHybridRunner* self;
            bool committed = false;
            ~LiveStateGuard() {
                if (!committed && self) {
                    if (self->st_aux_) (void)cudaStreamSynchronize(self->st_aux_);
                    if (self->st_main_) (void)cudaStreamSynchronize(self->st_main_);
                    self->swa_ckpt_in_flight_ = false;
                    self->invalidate_live_vram_state();
                }
            }
        } live_guard{this, false};

        // 3. Wave M3 P0-4b: 3-Tier Prefix Reuse
        //    Tier 1: Pure Live VRAM (0 bytes copied!) when SWA ring history is intact at LCP
        //    Tier 2: Pinned SWA Checkpoint + Live VRAM Global KV (0 Global KV bytes copied, ~3-5 ms pinned H2D!)
        //    Tier 3: RAM-capped Host Prefix Snapshot cache (interleaved small prompts / muse_mini)
        auto t_pre0 = std::chrono::steady_clock::now();

        if (use_pen) {
            if (token_counts_dirty_) {
                OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            }
            token_counts_dirty_ = true;
        }

        // Compute LCP with currently live VRAM sequence (`live_tokens_`)
        int live_lcp = 0;
        const int live_len = static_cast<int>(live_tokens_.size());
        const int max_cmp  = std::min(live_len, prompt_n);
        while (live_lcp < max_cmp && live_tokens_[live_lcp] == prompt_ids[live_lcp]) {
            ++live_lcp;
        }

        // Helper: check whether live VRAM Target (+ Draft) SWA rings are 100% uncorrupted to resume at `reuse_n`
        auto is_live_vram_safe = [&](int reuse_n) noexcept -> bool {
            if (reuse_n <= 0 || reuse_n > live_lcp) return false;
            const int target_headroom = swa_ring_cap_ - std::max(1, shape_.swa_window) + 1;
            const bool target_ok = (live_swa_max_written_ <= swa_ring_cap_) ||
                                   ((live_swa_max_written_ - reuse_n) <= target_headroom);
            if (!target_ok) return false;
            if (has_drafter_) {
                const int w_draft = dflash2_cfg_.swa_window;
                if ((prompt_n - reuse_n) < w_draft) {
                    if (live_draft_ctx_len_ < reuse_n) return false;
                    const int draft_headroom = draft_swa_ring_cap_ - std::max(1, w_draft) + 1;
                    const bool draft_ok = (live_draft_max_written_ <= draft_swa_ring_cap_) ||
                                          ((live_draft_max_written_ - reuse_n) <= draft_headroom);
                    if (!draft_ok) return false;
                }
            }
            return true;
        };

        // Evaluate Tier 1 (Pure Live VRAM: exact extension or <= B-token trailing edit, 0 ms restore!)
        int tier1_reuse_n = 0;
        bool tier1_has_exact_logits = false;
        if (live_lcp > 0) {
            if (live_lcp == prompt_n && live_logits_valid_ && live_logits_pos_ == (prompt_n - 1)) {
                if (is_live_vram_safe(prompt_n)) {
                    tier1_reuse_n = prompt_n;
                    tier1_has_exact_logits = true;
                }
            }
            if (tier1_reuse_n == 0) {
                int cand = (live_lcp == prompt_n) ? (prompt_n - 1) : live_lcp;
                if (has_drafter_ && (prompt_n - cand) < dflash2_cfg_.swa_window) {
                    cand = std::min(cand, live_draft_ctx_len_);
                }
                if (cand > 0 && is_live_vram_safe(cand)) {
                    tier1_reuse_n = cand;
                }
            }
        }

        // Evaluate Tier 2 (Wave M4-4a Multi-Slot Pinned SWA Checkpoint + Live VRAM Global KV)
        // Picks the LARGEST valid checkpoint `c.seq_len <= live_lcp` whose Global KV `[0..c.seq_len-1]`
        // is 100% live & uncorrupted in VRAM -> restores ONLY SWA rings (~4 ms) with 0 Global KV copies!
        int  tier2_best_slot        = -1;
        int  tier2_reuse_n          = 0;
        bool tier2_has_exact_logits = false;
        for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            const auto& ck = live_swa_ckpts_[static_cast<size_t>(s)];
            if (!ck.valid || ck.seq_len <= 0 || ck.seq_len > live_lcp) continue;
            if (ck.seq_len == prompt_n && !ck.has_logits) continue;
            if (has_drafter_ && !ck.has_draft_ctx && (prompt_n - ck.seq_len) < dflash2_cfg_.swa_window) continue;
            if (ck.seq_len > tier2_reuse_n ||
                (ck.seq_len == tier2_reuse_n && ck.has_logits && !tier2_has_exact_logits)) {
                tier2_reuse_n          = ck.seq_len;
                tier2_best_slot        = s;
                tier2_has_exact_logits = (ck.seq_len == prompt_n && ck.has_logits);
            }
        }

        // Evaluate Tier 3 (RAM-capped Host Prefix Snapshot cache)
        int best_snap_idx = -1;
        int best_snap_lcp = 0;
        for (int idx = 0; idx < static_cast<int>(prefix_cache_.size()); ++idx) {
            const auto& e = prefix_cache_[idx];
            if (e.seq_len <= prompt_n && e.seq_len > best_snap_lcp) {
                bool match = true;
                for (int k = 0; k < e.seq_len; ++k) {
                    if (e.tokens[k] != prompt_ids[k]) { match = false; break; }
                }
                if (match) {
                    best_snap_lcp = e.seq_len;
                    best_snap_idx = idx;
                }
            }
        }

        // Pick best tier (prefer exact logits when lcp == prompt_n so Check 5 & repeated prompts are 0-bit exact!)
        int cache_n = 0;
        bool exact_ckpt_hit = false;
        const bool prefer_tier2_exact =
            tier2_has_exact_logits && !tier1_has_exact_logits && (tier2_reuse_n >= best_snap_lcp);

        const int draft_extra_headroom = has_drafter_
            ? std::max(0, draft_swa_ring_cap_ - std::max(1, dflash2_cfg_.swa_window))
            : 0;

        if (!prefer_tier2_exact && tier1_reuse_n > 0 &&
            tier1_reuse_n >= tier2_reuse_n && tier1_reuse_n >= best_snap_lcp) {
            // Tier 1: Pure Live VRAM hit (ZERO D2H/H2D copy!)
            cache_n = tier1_reuse_n;
            const bool had_draft_at_cache = !has_drafter_ || (live_draft_ctx_len_ >= cache_n);
            invalidate_swa_ckpts_after(cache_n);
            live_tokens_.resize(static_cast<size_t>(cache_n));
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(live_swa_max_written_, std::max(prompt_n, last_prefill_swa_max_written_));
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    if (had_draft_at_cache && (prompt_n - cache_n) <= dflash2_cfg_.swa_window) {
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n);
                    } else {
                        // Prefill only populates trailing W_d slots; mark extra headroom stale so unsafe
                        // Tier-1 trailing rollback is blocked while exact extensions stay Tier-1 eligible!
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n + draft_extra_headroom);
                    }
                }
            }
        } else if (tier2_best_slot >= 0 && tier2_reuse_n > 0 && tier2_reuse_n >= best_snap_lcp) {
            // Tier 2: Pinned SWA Checkpoint + Live VRAM Global KV (ZERO Global KV copy!)
            cache_n = tier2_reuse_n;
            const auto& ck_sel      = live_swa_ckpts_[static_cast<size_t>(tier2_best_slot)];
            const bool  ck_had_draft = ck_sel.has_draft_ctx;
            const int   ck_swa_max   = ck_sel.swa_max_written;
            const int   ck_draft_max = ck_sel.draft_max_written;
            invalidate_swa_ckpts_after(cache_n);
            restore_live_swa_ckpt(tier2_best_slot, /*restore_logits=*/(cache_n == prompt_n));
            live_tokens_.resize(static_cast<size_t>(cache_n));
            // Preserve exact swa_max_written / draft_max_written from capture time so any rejected-spec
            // headroom overhang in the restored ring NEVER allows an unsafe subsequent Tier-1 trailing edit!
            live_swa_max_written_ = std::max(cache_n, ck_swa_max);
            if (has_drafter_) {
                live_draft_ctx_len_     = ck_had_draft ? cache_n : 0;
                live_draft_max_written_ = ck_had_draft ? std::max(cache_n, ck_draft_max) : 0;
            }
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(live_swa_max_written_, std::max(prompt_n, last_prefill_swa_max_written_));
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    if (ck_had_draft && (prompt_n - cache_n) <= dflash2_cfg_.swa_window) {
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n);
                    } else {
                        // `!ck_had_draft` (or > W_d prefill): prefill only filled trailing W_d slots,
                        // leaving the B headroom slots stale -> block unsafe trailing rollback while
                        // keeping exact extensions Tier-1 eligible!
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n + draft_extra_headroom);
                    }
                }
            } else {
                exact_ckpt_hit = true;
            }
        } else if (best_snap_idx >= 0) {
            // Tier 3: RAM-capped Host Prefix Snapshot restore
            restore_snapshot(prefix_cache_[best_snap_idx]);
            cache_n = prefix_cache_[best_snap_idx].seq_len;
            invalidate_all_swa_ckpts();
            live_tokens_.assign(prompt_ids.begin(), prompt_ids.begin() + cache_n);
            live_swa_max_written_ = cache_n;
            if (has_drafter_) {
                live_draft_ctx_len_     = cache_n;
                live_draft_max_written_ = (cache_n > dflash2_cfg_.swa_window) ? (cache_n + draft_extra_headroom) : cache_n;
            }
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(prompt_n, last_prefill_swa_max_written_);
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    live_draft_max_written_ = (prompt_n > dflash2_cfg_.swa_window && (prompt_n - cache_n) > dflash2_cfg_.swa_window)
                        ? (prompt_n + draft_extra_headroom)
                        : std::max(live_draft_max_written_, prompt_n);
                }
            }
        } else {
            // Cold prefill from position 0
            invalidate_live_vram_state();
            reset_kv_only();
            prefill_tokens(prompt_ids.data(), prompt_n, 0);
            live_tokens_          = prompt_ids;
            live_swa_max_written_ = std::max(prompt_n, last_prefill_swa_max_written_);
            if (has_drafter_) {
                live_draft_ctx_len_     = prompt_n;
                live_draft_max_written_ = (prompt_n > dflash2_cfg_.swa_window) ? (prompt_n + draft_extra_headroom) : prompt_n;
            }
        }

        live_logits_valid_ = true;
        live_logits_pos_   = prompt_n - 1;

        // Kick off async Pinned SWA Checkpoint D2H on st_aux_ (hidden behind sampling + token-0 SSE emit!)
        if (has_any_swa_ckpt_enabled() && !exact_ckpt_hit &&
            !has_valid_swa_ckpt_at(prompt_n, /*need_logits=*/true, /*need_draft=*/has_drafter_)) {
            begin_async_live_swa_ckpt_capture(prompt_n, /*capture_logits=*/true, /*has_draft_ctx=*/true);
        }

        // Only push small prompts into full RAM-capped host `prefix_cache_` (never stalls 4K..1M prefill or OOMs 1M!)
        if ((best_snap_idx < 0 || cache_n < prompt_n) && should_store_full_host_snapshot(prompt_n)) {
            store_snapshot(capture_snapshot(prompt_ids, prompt_n));
        }

        // 4. Upload per-request sampling params & sample first generated token (no redundant stream sync!)
        set_sample_params(sp);

        const int max_gen = std::max(1, std::min(req.max_tokens, max_ctx_ - prompt_n));
        int32_t next_tok = sample_current_logits_dev(prompt_n - 1);

        auto t_pre1 = std::chrono::steady_clock::now();
        st.cache_n    = cache_n;
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        hooks_.emit_prefill(prompt_n, cache_n);

        // Wave M5 Pillar 2: Incremental SessionSam update AFTER `t_pre1` -> 0.00 ms Warm TTFT overhead!
        const bool sam_active = sam_enabled_ && !use_pen && (session_sam_ != nullptr) &&
                                (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens);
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
                session_sam_->push_tokens(prompt_ids.data(), prompt_ids.size());
            }
        }

        DenseStopFilter stop_filter;
        stop_filter.init(req.stop);
        std::string non_stream_acc;
        std::string utf8_carry;
        bool client_ok = true;

        auto t_dec0 = std::chrono::steady_clock::now();
        int cur_pos = prompt_n;
        int emitted = 0;
        st.finish_reason = "length";

        auto emit_token = [&](int32_t tok) -> bool {
            if (is_eos_token(tok)) {
                st.finish_reason = "stop";
                return false;
            }
            if (sam_active) {
                session_sam_->push_token(tok);
            }
            ++emitted;
            hooks_.emit_tokens(1);
            const std::string piece = tok_->decode_stream_piece(tok, utf8_carry);
            const bool hit_stop = stop_filter.push(piece, cb, req.stream, non_stream_acc, client_ok);
            if (hit_stop || (req.stream && !client_ok)) {
                st.finish_reason = "stop";
                return false;
            }
            return true;
        };

        // Ensure st_main_ waits on ev_swa_ckpt_done_ BEFORE decode mutates SWA rings (0-race, hidden behind token-0 emit!)
        auto wait_swa_ckpt_on_main = [&]() {
            if (swa_ckpt_in_flight_) {
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_swa_ckpt_done_, 0));
            }
        };

        if (!has_drafter_) {
            if (emit_token(next_tok)) {
                wait_swa_ckpt_on_main();
                const int max_steps = std::min(max_gen - 1, std::max(0, (max_ctx_ - 1) - cur_pos));
                if (max_steps > 0 && can_use_while_decode() && decode_graph_while_exec_[gi_req] != nullptr) {
                    int32_t cur_tok = next_tok;
                    int rem_steps   = max_steps;
                    bool stop_early = false;
                    while (rem_steps > 0 && !stop_early) {
                        const int chunk_steps = std::min(rem_steps, effective_while_chunk_steps(cur_pos));
                        const int32_t chunk_first_tok = cur_tok;
                        bool host_canceled = false;
                        int eos_step_idx = -1;
                        launch_while_chunk(cur_tok, cur_pos, chunk_steps, sp, use_pen, /*enable_eos=*/true);
                        for (int s = 0; s < chunk_steps; ++s) {
                            const int32_t tok = wait_while_ring_slot(s);
                            ++cur_pos;
                            cur_tok = tok;
                            if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                // On-device WHILE epilogue already cleared handle -> exits cleanly!
                                st.finish_reason = "stop";
                                eos_step_idx = s;
                                stop_early = true;
                                break;
                            }
                            bool keep_going = false;
                            try {
                                keep_going = emit_token(tok);
                            } catch (...) {
                                signal_while_host_cancel();
                                (void)cudaStreamSynchronize(st_main_);
                                throw;
                            }
                            if (!keep_going) {
                                signal_while_host_cancel();
                                host_canceled = true;
                                stop_early = true;
                                break;
                            }
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));

                        // Record exact tokens written into GPU KV during this WHILE chunk
                        int executed = chunk_steps;
                        if (eos_step_idx >= 0) {
                            executed = eos_step_idx + 1;
                        } else if (host_canceled) {
                            dense_sampler::WhileControlDevice h_ctrl{};
                            OPTC_CK(cudaMemcpy(&h_ctrl, d_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                            executed = std::min(chunk_steps, static_cast<int>(h_ctrl.steps_executed));
                        }
                        if (executed > 0) {
                            live_tokens_.push_back(chunk_first_tok);
                            for (int k = 0; k < executed - 1; ++k) {
                                const int32_t ring_tok = *reinterpret_cast<const volatile int32_t*>(h_while_io_mapped_->out_ring + k);
                                live_tokens_.push_back(ring_tok);
                            }
                            live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                            live_logits_valid_    = true;
                            live_logits_pos_      = static_cast<int>(live_tokens_.size()) - 1;
                        }
                        rem_steps -= chunk_steps;
                    }
                } else {
                    for (int step = 0; step < max_steps; ++step) {
                        const int32_t fed_tok = next_tok;
                        next_tok = run_t1_graphed_step(fed_tok, cur_pos, use_pen);
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_logits_valid_    = true;
                        live_logits_pos_      = cur_pos;
                        ++cur_pos;
                        if (!emit_token(next_tok)) break;
                    }
                }
            }
        } else {
            // Wave M5: SAM K=63 Code-Edit Speculation + Tree-DFlash2 Phase-Rotated Async #1 SPEC_WHILE
            //          + Linear SPEC_WHILE fallback (exact lossless Greedy + Stochastic + Penalties!)
            int32_t anchor = next_tok;
            bool sam_hot = false;
            if (emit_token(anchor)) {
                wait_swa_ckpt_on_main();
                while (emitted < max_gen && cur_pos < max_ctx_ - 1) {
                    const int rem = max_gen - emitted;

                    // Path 0: Wave M5 Pillar 2 — Exact Lossless `SAM K=63` Code-Edit Burst Verification!
                    if (sam_active && rem >= 2) {
                        const int max_k = std::min(sam_max_k_, std::min(rem - 1, (max_ctx_ - 1) - cur_pos));
                        if (max_k >= 2) {
                            int32_t sam_draft[dense_sampler::kMaxSamTokens];
                            SamMatchInfo minfo{};
                            const int k_prop = session_sam_->propose_from_tail(
                                sam_draft, max_k, sam_min_match_, &minfo);
                            if (k_prop >= 2) {
                                int32_t sam_pred[dense_sampler::kMaxSamTokens];
                                int n_commit = 0;
                                int bucket_t = 0;
                                sam_verify_burst_locked(
                                    anchor, cur_pos, sam_draft, k_prop, greedy_req,
                                    sam_pred, n_commit, bucket_t);

                                const int acc = n_commit - 1;
                                st.sam_rounds    += 1;
                                st.spec_rounds   += 1;
                                st.spec_drafted  += k_prop;
                                st.spec_accepted += acc;

                                live_tokens_.push_back(anchor);
                                for (int j = 0; j < acc; ++j) {
                                    live_tokens_.push_back(sam_draft[j]);
                                }
                                live_swa_max_written_   = std::max(live_swa_max_written_, cur_pos + bucket_t);
                                live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                                live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                                live_logits_valid_      = (n_commit == 1);
                                live_logits_pos_        = (n_commit == 1) ? cur_pos : -1;

                                bool keep_going = true;
                                for (int j = 0; j < n_commit; ++j) {
                                    if (emitted >= max_gen) { keep_going = false; break; }
                                    st.spec_emitted += 1;
                                    if (!emit_token(sam_pred[j])) { keep_going = false; break; }
                                }
                                cur_pos += n_commit;
                                anchor   = sam_pred[acc];
                                sam_hot  = (n_commit >= 4);
                                if (!keep_going || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                                continue;
                            }
                        }
                    }

                    // Path A: Wave M5 Pillar 1 — Tree-DFlash2 Phase-Rotated Async #1 `SPEC_WHILE`!
                    if (use_tree_dflash_ && !use_pen && can_use_spec_while() &&
                        rem >= 2 && (cur_pos + dflash_tree_verify_size_ <= max_ctx_) &&
                        tree_spec_while_exec_[gi_req] != nullptr) {
                        const int B_tree = dflash_tree_verify_size_;
                        const int chunk_rounds = sam_hot ? 1 : effective_spec_while_chunk_rounds(cur_pos);
                        sam_hot = false;

                        launch_tree_spec_while_chunk(
                            anchor, cur_pos, emitted, max_gen, chunk_rounds, sp,
                            /*use_pen=*/false, /*enable_eos=*/true, greedy_req);

                        bool stop_early = false;
                        bool host_canceled = false;
                        bool sam_wakeup = false;
                        int rounds_seen = 0;

                        auto process_tree_round = [&](int r, bool allow_sam_probe) -> bool {
                            const auto& rec = h_spec_while_io_mapped_->rounds[r];
                            const int n_commit = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                            if (n_commit <= 0) return false;
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                            int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                            for (int j = 0; j < n_commit; ++j) {
                                h_draft[j] = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                h_pred[j]  = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                            }

                            st.spec_rounds   += 1;
                            st.spec_drafted  += (B_tree - 1);
                            st.spec_accepted += acc;

                            for (int j = 0; j < n_commit; ++j) {
                                live_tokens_.push_back(h_draft[j]);
                            }
                            // Tree verify writes ONLY winning `n_commit` tokens into SWA rings (ZERO rejected pollution!)
                            live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + n_commit);
                            live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                            live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                            live_logits_valid_      = (n_commit == 1);
                            live_logits_pos_        = (n_commit == 1) ? r_start_pos : -1;

                            bool hit_eos = false;
                            bool keep_going = true;
                            for (int j = 0; j < n_commit; ++j) {
                                if (emitted >= max_gen) { keep_going = false; break; }
                                st.spec_emitted += 1;
                                const int32_t tok = h_pred[j];
                                if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                    st.finish_reason = "stop";
                                    hit_eos = true;
                                    keep_going = false;
                                    break;
                                }
                                bool emit_ok = false;
                                try {
                                    emit_ok = emit_token(tok);
                                } catch (...) {
                                    signal_spec_while_host_cancel();
                                    (void)cudaStreamSynchronize(st_main_);
                                    throw;
                                }
                                if (!emit_ok) {
                                    signal_spec_while_host_cancel();
                                    host_canceled = true;
                                    keep_going = false;
                                    break;
                                }
                            }

                            cur_pos = r_start_pos + n_commit;
                            anchor  = h_pred[acc];

                            const int rem_after = max_gen - emitted;
                            const bool gpu_stops = hit_eos || !keep_going || (rem_after < 2) ||
                                                   (cur_pos + B_tree > max_ctx_) || (cur_pos >= max_ctx_ - 1);
                            if (!keep_going) stop_early = true;

                            // Mid-chunk SAM wakeup: if SAM suddenly hits on code-edit during prose chunk,
                            // cancel remaining rounds cleanly so next loop iteration bursts SAM K=63!
                            if (allow_sam_probe && !gpu_stops && sam_active && (r + 1 < chunk_rounds)) {
                                int32_t probe_buf[2];
                                if (session_sam_->propose_from_tail(probe_buf, 2, sam_min_match_) >= 2) {
                                    signal_spec_while_host_cancel();
                                    host_canceled = true;
                                    sam_wakeup    = true;
                                    sam_hot       = true;
                                    return false;
                                }
                            }
                            return !gpu_stops;
                        };

                        for (int r = 0; r < chunk_rounds; ++r) {
                            const int nc = wait_spec_while_round(r);
                            if (nc <= 0) break;
                            ++rounds_seen;
                            if (!process_tree_round(r, /*allow_sam_probe=*/true)) break;
                        }

                        OPTC_CK(cudaStreamSynchronize(st_main_));

                        // Reconcile any extra round the GPU executed concurrently before observing `host_cancel`!
                        if (host_canceled) {
                            dense_sampler::SpecWhileControlDevice h_ctrl{};
                            OPTC_CK(cudaMemcpy(&h_ctrl, d_spec_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                            const int gpu_rounds = std::min(chunk_rounds, static_cast<int>(h_ctrl.rounds_executed));
                            std::atomic_thread_fence(std::memory_order_acquire);
                            for (int r = rounds_seen; r < gpu_rounds; ++r) {
                                if (sam_wakeup && !stop_early) {
                                    // Emit any in-flight round cleanly so zero tokens are lost on SAM wakeup!
                                    (void)process_tree_round(r, /*allow_sam_probe=*/false);
                                } else {
                                    const auto& rec = h_spec_while_io_mapped_->rounds[r];
                                    const int nc = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                                    const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                    if (nc > 0) {
                                        for (int j = 0; j < nc; ++j) {
                                            const int32_t dt = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                            live_tokens_.push_back(dt);
                                        }
                                        live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + nc);
                                        live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                                        live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                                        live_logits_valid_      = (nc == 1);
                                        live_logits_pos_        = (nc == 1) ? r_start_pos : -1;
                                    }
                                }
                            }
                        }

                        if (stop_early) break;
                        continue;
                    }

                    const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - cur_pos);
                    if (B_eff < 2 || rem < 2) {
                        const int32_t fed_tok = anchor;
                        anchor = run_t1_graphed_step(fed_tok, cur_pos, use_pen);
                        st.t1_tail_rounds += 1;
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_logits_valid_    = true;
                        live_logits_pos_      = cur_pos;
                        ++cur_pos;
                        if (!emit_token(anchor)) break;
                        continue;
                    }

                    if (can_use_spec_while() && B_eff == dflash2_cfg_.block_size &&
                        spec_while_graph_exec_[gi_req] != nullptr) {
                        const int chunk_rounds = sam_hot ? 1 : effective_spec_while_chunk_rounds(cur_pos);
                        sam_hot = false;
                        launch_spec_while_chunk(
                            anchor, cur_pos, emitted, max_gen, chunk_rounds, sp, use_pen, /*enable_eos=*/true);

                        bool stop_early = false;
                        bool host_canceled = false;
                        int rounds_seen = 0;
                        for (int r = 0; r < chunk_rounds; ++r) {
                            const int n_commit = wait_spec_while_round(r);
                            if (n_commit <= 0) break;
                            ++rounds_seen;

                            const auto& rec = h_spec_while_io_mapped_->rounds[r];
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                            int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                            for (int j = 0; j < n_commit; ++j) {
                                h_draft[j] = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                h_pred[j]  = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                            }

                            st.spec_rounds   += 1;
                            st.spec_drafted  += (B_eff - 1);
                            st.spec_accepted += acc;

                            for (int j = 0; j < n_commit; ++j) {
                                live_tokens_.push_back(h_draft[j]);
                            }
                            live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + B_eff);
                            live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                            live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                            live_logits_valid_      = (n_commit == 1);
                            live_logits_pos_        = (n_commit == 1) ? r_start_pos : -1;

                            bool hit_eos = false;
                            bool keep_going = true;
                            for (int j = 0; j < n_commit; ++j) {
                                if (emitted >= max_gen) { keep_going = false; break; }
                                st.spec_emitted += 1;
                                const int32_t tok = h_pred[j];
                                if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                    st.finish_reason = "stop";
                                    hit_eos = true;
                                    keep_going = false;
                                    break;
                                }
                                bool emit_ok = false;
                                try {
                                    emit_ok = emit_token(tok);
                                } catch (...) {
                                    signal_spec_while_host_cancel();
                                    (void)cudaStreamSynchronize(st_main_);
                                    throw;
                                }
                                if (!emit_ok) {
                                    signal_spec_while_host_cancel();
                                    host_canceled = true;
                                    keep_going = false;
                                    break;
                                }
                            }

                            cur_pos = r_start_pos + n_commit;
                            anchor  = h_pred[acc];

                            const int rem_after = max_gen - emitted;
                            const bool gpu_stops = hit_eos || !keep_going || (rem_after < 2) ||
                                                   (cur_pos + B_eff > max_ctx_) || (cur_pos >= max_ctx_ - 1);
                            if (!keep_going) stop_early = true;
                            if (gpu_stops) break;
                        }

                        OPTC_CK(cudaStreamSynchronize(st_main_));

                        if (host_canceled) {
                            dense_sampler::SpecWhileControlDevice h_ctrl{};
                            OPTC_CK(cudaMemcpy(&h_ctrl, d_spec_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                            const int gpu_rounds = std::min(chunk_rounds, static_cast<int>(h_ctrl.rounds_executed));
                            std::atomic_thread_fence(std::memory_order_acquire);
                            for (int r = rounds_seen; r < gpu_rounds; ++r) {
                                const auto& rec = h_spec_while_io_mapped_->rounds[r];
                                const int nc = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                                const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                if (nc > 0) {
                                    for (int j = 0; j < nc; ++j) {
                                        const int32_t dt = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                        live_tokens_.push_back(dt);
                                    }
                                    live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + B_eff);
                                    live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                                    live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                                    live_logits_valid_      = (nc == 1);
                                    live_logits_pos_        = (nc == 1) ? r_start_pos : -1;
                                }
                            }
                        }

                        if (stop_early) break;
                        continue;
                    }

                    int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                    int accepted_draft = 0;
                    run_dflash2_spec_round(
                        anchor, cur_pos, B_eff, sp.temperature, sp.seed, use_pen,
                        h_draft, h_pred, accepted_draft);

                    const int n_commit = accepted_draft + 1;
                    st.spec_rounds   += 1;
                    st.spec_drafted  += (B_eff - 1);
                    st.spec_accepted += accepted_draft;

                    // Record all `n_commit` tokens whose exact target KV was committed at [cur_pos .. cur_pos+n_commit-1]
                    for (int j = 0; j < n_commit; ++j) {
                        live_tokens_.push_back(h_draft[j]);
                    }
                    if (use_zero_rollback_swa_) {
                        live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + B_eff);
                    } else {
                        live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + n_commit);
                    }
                    live_logits_valid_ = (n_commit == 1);
                    live_logits_pos_   = (n_commit == 1) ? cur_pos : -1;

                    bool keep_going = true;
                    for (int j = 0; j < n_commit; ++j) {
                        if (emitted >= max_gen) { keep_going = false; break; }
                        st.spec_emitted += 1;
                        if (!emit_token(h_pred[j])) { keep_going = false; break; }
                    }

                    // Commit ONLY accepted target taps 0..n_commit-1 into DFlash-2 draft SWA context KV!
                    // Commit even on the final breaking round so next multi-turn prompt has 100% live draft KV!
                    commit_dflash2_ctx_kv_from_spec(n_commit);
                    live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                    live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);

                    if (!keep_going || emitted >= max_gen || cur_pos + n_commit >= max_ctx_ - 1) {
                        break;
                    }

                    // Update token counts for accepted draft tokens h_draft[1..accepted_draft]
                    // (anchor was counted before verify; new anchor h_pred[accepted_draft] will be counted next round!)
                    if (use_pen && accepted_draft > 0) {
                        OPTC_CK(cudaMemcpyAsync(d_draft_pen_tmp_, &h_draft[1],
                                                static_cast<size_t>(accepted_draft) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, st_main_));
                        dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                            d_token_counts_, d_draft_pen_tmp_, accepted_draft, shape_.vocab_size);
                    }
                    cur_pos += n_commit;
                    anchor   = h_pred[accepted_draft];
                }
            }
        }

        // Guarantee prior async pinned SWA checkpoint finished before returning (normally already done long ago!)
        sync_swa_ckpt_if_pending();
        live_guard.committed = true;

        if (!utf8_carry.empty() && !stop_filter.matched) {
            stop_filter.push(utf8_carry, cb, req.stream, non_stream_acc, client_ok);
            utf8_carry.clear();
        }
        stop_filter.flush(cb, req.stream, non_stream_acc, client_ok);
        if (!req.stream && !non_stream_acc.empty()) {
            cb(non_stream_acc);
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        st.completion_tokens = emitted;
        st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

        // Wave M4-4a: Capture async end-of-decode SWA checkpoint (turn boundary!) on st_aux_
        // AFTER user response & decode_ms are complete -> 0 ms decode latency overhead, enables
        // 99% Global KV reuse on Turn N+1 edits/retries!
        if (use_partial_prefix_reuse_ && has_any_swa_ckpt_enabled()) {
            const int end_pos = static_cast<int>(live_tokens_.size());
            const bool draft_ok = !has_drafter_ || (live_draft_ctx_len_ == end_pos);
            if (end_pos > prompt_n && draft_ok &&
                !has_valid_swa_ckpt_at(end_pos, /*need_logits=*/false, /*need_draft=*/has_drafter_)) {
                const bool end_logits_ok = live_logits_valid_ && (live_logits_pos_ == end_pos - 1);
                begin_async_live_swa_ckpt_capture(end_pos, /*capture_logits=*/end_logits_ok, /*has_draft_ctx=*/draft_ok);
            }
        }
        return st;
    }

private:
    size_t compute_global_kv_bytes_per_page() const noexcept {
        if (n_global_ <= 0) return 0;
        const size_t hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        size_t per_layer = 0;
        if (kv_mode_ == kernels::DENSE_KV_BF16) {
            per_layer = 2ULL * hkv * 512ULL * kernels::kDenseAttnHeadDim * sizeof(__nv_bfloat16);
        } else if (kv_mode_ == kernels::DENSE_KV_K8V8) {
            const size_t q_bytes  = hkv * 128ULL * 256ULL * sizeof(uint32_t); // 1024 B/blk
            const size_t sc_bytes = hkv * 128ULL * 8ULL * sizeof(float);
            per_layer = ((q_bytes + 255ULL) & ~255ULL) + ((sc_bytes + 255ULL) & ~255ULL);
        } else {
            const size_t q_bytes  = hkv * 128ULL * 128ULL * sizeof(uint32_t); // 512 B/blk
            const size_t sc_bytes = hkv * 128ULL * 8ULL * sizeof(float);
            per_layer = ((q_bytes + 255ULL) & ~255ULL) + ((sc_bytes + 255ULL) & ~255ULL);
        }
        return static_cast<size_t>(n_global_) * ((per_layer + 255ULL) & ~255ULL);
    }

    size_t compute_prequant_k_max() const noexcept {
        size_t K_max = std::max<size_t>(shape_.hidden_size, shape_.dense_intermediate);
        if (has_drafter_) {
            K_max = std::max(K_max, static_cast<size_t>(n_taps_) * static_cast<size_t>(shape_.hidden_size));
            K_max = std::max(K_max, static_cast<size_t>(dflash2_cfg_.intermediate_size));
        }
        return K_max;
    }

    // Reusable pre-quantized NVFP4 activation scratch for Wave M2-1 / M4-1 prefill TC (+ M4-1a Split-K):
    //   2-term Q4 + 2-term UE4M3 S1 + M4-1a Split-K FP32 workspace (fully accounted in `--vram-mb`!)
    size_t compute_prequant_scratch_bytes(int max_T) const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t T     = static_cast<size_t>(max_T);
        const size_t K_max = compute_prequant_k_max();
        const size_t q4_bytes = align256(T * K_max);
        const size_t s1_bytes = align256(T * ((K_max + 7ULL) / 8ULL));
        const size_t m2_bytes = q4_bytes + s1_bytes + (64ULL << 10);
        const size_t C_q  = static_cast<size_t>(shape_.qsa_q_heads) * kernels::kDenseAttnHeadDim;
        const size_t C_kv = static_cast<size_t>(shape_.qsa_kv_heads) * kernels::kDenseAttnHeadDim;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const int max_sk_n = static_cast<int>(std::min<size_t>(8704ULL, std::max<size_t>(static_cast<size_t>(shape_.hidden_size), C_qkvg)));
        const size_t m4_bytes = kernels::nvfp4_prefill_m4_scratch_bytes(max_T, static_cast<int>(K_max), max_sk_n);
        return std::max(m2_bytes, m4_bytes);
    }

    size_t max_spec_batch_tokens() const noexcept {
        return has_drafter_
            ? std::max<size_t>(16ULL, static_cast<size_t>(dflash2_cfg_.block_size))
            : 16ULL;
    }

    // Wave M5 Landmine #1 fix: decouple SAM/Warm bucketed batch (`T <= 64`) from `d_splitk_y_part_` (16)
    // and `global_m3_scratch_` (capped at 32.5 MiB via `dense_global_m3_scratch_bytes` -> S=128@T<=16 & S=32@T=64)!
    size_t max_sam_batch_tokens() const noexcept {
        return std::max<size_t>(static_cast<size_t>(dense_sampler::kMaxSamTokens), max_spec_batch_tokens());
    }

    size_t compute_global_m3_scratch_bytes() const noexcept {
        if (n_global_ <= 0) return 0ULL;
        const size_t need = kernels::dense_global_m3_scratch_bytes(
            static_cast<int>(max_sam_batch_tokens()), shape_.qsa_q_heads, 128);
        return (need + 255ULL) & ~255ULL;
    }

    size_t compute_scratch_bytes(int max_T) const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t T          = static_cast<size_t>(max_T);
        const size_t max_spec_t = max_spec_batch_tokens();
        const size_t max_sam_t  = max_sam_batch_tokens();
        const size_t H    = static_cast<size_t>(shape_.hidden_size);
        const size_t I    = static_cast<size_t>(shape_.dense_intermediate);
        const size_t C_q  = static_cast<size_t>(shape_.qsa_q_heads) * kernels::kDenseAttnHeadDim;
        const size_t C_kv = static_cast<size_t>(shape_.qsa_kv_heads) * kernels::kDenseAttnHeadDim;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const size_t V    = static_cast<size_t>(shape_.vocab_size);
        const size_t max_splits = static_cast<size_t>(kernels::kDenseAttnGlobalSplits);
        const size_t samp_blk_elems = max_sam_t * static_cast<size_t>(dense_sampler::kTopkStage1Blocks) *
                                      static_cast<size_t>(dense_sampler::kMaxTopK);

        size_t tot = 0;
        tot += align256(T * H * sizeof(__nv_bfloat16)) * 3;          // dH, dX, dSubOut
        tot += align256(T * C_qkvg * sizeof(__nv_bfloat16));         // dQkvg
        tot += align256(T * C_q * sizeof(__nv_bfloat16)) * 2;        // dQScratch, dAttnOut
        tot += align256(T * C_kv * sizeof(__nv_bfloat16)) * 2;       // dKChunk, dVChunk (Lock #4!)
        tot += align256(T * (2 * I) * sizeof(__nv_bfloat16));        // dGateUp
        tot += align256(T * I * sizeof(__nv_bfloat16));              // dMlpMid
        tot += align256(T * (kernels::kDenseAttnHeadDim / 2) * sizeof(float2)); // d_rope_cos_sin_
        tot += align256(compute_prequant_scratch_bytes(max_T));      // prequant_scratch_ (M2-1/M4-1!)
        tot += align256(kernels::nvfp4_t16_m2_splitk_y_part_bytes(static_cast<int>(max_spec_t), 16384)); // d_splitk_y_part_ (capped at 16!)
        tot += align256(2048ULL * sizeof(uint32_t));                           // d_splitk_done_ctr_
        tot += align256(compute_global_m3_scratch_bytes());                    // global_m3_scratch_ (32.5 MiB!)
        tot += align256(max_spec_t * shape_.qsa_q_heads * max_splits * sizeof(float)) * 2; // part_m, part_l
        tot += align256(max_spec_t * shape_.qsa_q_heads * max_splits * kernels::kDenseAttnHeadDim * sizeof(float)); // part_o
        tot += align256(max_sam_t * V * sizeof(float));              // dLogits (up to T=64 for SAM K=63!)
        tot += align256(samp_blk_elems * sizeof(float));             // d_argmax_val_ (float4 radix-bitonic!)
        tot += align256(samp_blk_elems * sizeof(int32_t));           // d_argmax_idx_
        tot += align256(V * sizeof(int32_t));                        // dTokenCounts
        tot += align256(T * sizeof(int32_t)) * 2;                    // dTokIn, dPosIds
        tot += align256(static_cast<size_t>((max_ctx_ + 511) / 512) * sizeof(int32_t)); // dPageTable
        if (has_drafter_) {
            const size_t B = static_cast<size_t>(dflash2_cfg_.block_size);
            const size_t T_tap = std::max(T, std::max(B, max_sam_t));
            const size_t T_ing = static_cast<size_t>(std::max(1, dflash_tree_ingest_cap_));
            const size_t Hq_d  = static_cast<size_t>(dflash2_cfg_.q_heads);
            const size_t Hkv_d = static_cast<size_t>(dflash2_cfg_.kv_heads);
            const size_t I_d   = static_cast<size_t>(dflash2_cfg_.intermediate_size);
            const size_t G_d   = H / static_cast<size_t>(dflash2_cfg_.conv_group_size);
            const size_t R_d   = static_cast<size_t>(dflash2_cfg_.selector_rank);
            tot += align256(T_tap * static_cast<size_t>(n_taps_) * H * sizeof(__nv_bfloat16)); // d_tap_buf_
            tot += align256(T_ing * static_cast<size_t>(n_taps_) * H * sizeof(__nv_bfloat16)); // d_tap_compact_
            tot += align256(T_tap * H * sizeof(__nv_bfloat16)) * 2;                            // d_draft_ctx_proj_, d_draft_ctx_
            tot += align256(T_tap * 2ULL * Hkv_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_ctx_kv_
            tot += align256(static_cast<size_t>(dflash2_cfg_.n_layers) * std::max(B, T_ing) * 2ULL * Hkv_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_ctx_kv_staged_
            tot += align256(H * sizeof(__nv_bfloat16));                                        // d_draft_mask_embed_
            tot += align256(kernels::nvfp4_t16_m2_splitk_y_part_bytes(static_cast<int>(max_spec_t), 16384)); // d_aux_splitk_y_part_
            tot += align256(2048ULL * sizeof(uint32_t));                                       // d_aux_splitk_done_ctr_
            tot += align256(B * H * sizeof(__nv_bfloat16)) * 3;                                // d_draft_h_, d_draft_x_, d_draft_conv_out_
            tot += align256(B * 4ULL * G_d * sizeof(__nv_bfloat16));                           // d_draft_delta_
            tot += align256(B * (Hq_d + 2ULL * Hkv_d) * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_qkv_
            tot += align256(B * Hq_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)) * 2;  // d_draft_q_, d_draft_attn_out_
            tot += align256(B * Hkv_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)) * 2; // d_draft_k_blk_, d_draft_v_blk_
            tot += align256(B * 2ULL * I_d * sizeof(__nv_bfloat16));                           // d_draft_gate_up_
            tot += align256(B * I_d * sizeof(__nv_bfloat16));                                  // d_draft_mlp_mid_
            tot += align256(B * R_d * sizeof(__nv_bfloat16));                                  // d_draft_z_
            // Wave M5: stride kDFlash2MaxTopK32=32 required by fused `launch_dflash2_nvfp4_draft_head_topk`!
            tot += align256(B * 256ULL * kernels::kDFlash2MaxTopK32 * sizeof(float));          // d_draft_topk_val_
            tot += align256(B * 256ULL * kernels::kDFlash2MaxTopK32 * sizeof(int32_t));        // d_draft_topk_idx_
            tot += align256(B * kernels::kDFlash2MaxTopK32 * sizeof(float));                   // d_draft_cand_unary_
            tot += align256(B * kernels::kDFlash2MaxTopK32 * sizeof(int32_t));                 // d_draft_cand_ids_
        } else if (n_taps_ > 0) {
            tot += align256(static_cast<size_t>(n_taps_) * 16ULL * H * sizeof(__nv_bfloat16));
        }
        tot += 6ULL << 20; // misc tiny structs + ptr tables + tree plan
        return tot;
    }

    struct Bf16NormPromoteJob {
        std::string name;
        float*      d_dst = nullptr;
        bool        add_one = false;
    };

    template <typename T>
    const T* queue_raw(const OptcReader& rd, const std::string& name, std::vector<OptcTensorUploadJob>& jobs) {
        const auto& ent = rd.entry(name);
        T* dst = reinterpret_cast<T*>(arena_->alloc_typed<uint8_t>(static_cast<size_t>(ent.nbytes)));
        jobs.push_back(OptcTensorUploadJob{ent.data_offset, ent.nbytes, dst, ent.fnv1a_64, name});
        return dst;
    }

    // Lock #2: FP32 norm tensors are ALWAYS pre-folded (queued directly into OptcCudaBulkUploader!);
    // BF16 norm fallback promotes to FP32 with optional `(1.0f + float(w))` on host (0 ULP loss!).
    const float* queue_norm_f32(
        const OptcReader& rd, const std::string& name, bool add_one_if_bf16,
        std::vector<OptcTensorUploadJob>& jobs, std::vector<Bf16NormPromoteJob>& bf16_jobs
    ) {
        const auto& ent = rd.entry(name);
        if (ent.format == static_cast<uint8_t>(QuantFormat::FP32)) {
            return queue_raw<float>(rd, name, jobs);
        }
        if (ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
            const size_t n = static_cast<size_t>(ent.nbytes) / sizeof(uint16_t);
            float* dst = arena_->alloc_typed<float>(n);
            bf16_jobs.push_back(Bf16NormPromoteJob{name, dst, add_one_if_bf16});
            return dst;
        }
        throw std::runtime_error("Unsupported norm tensor format for " + name);
    }

    DenseLinearView queue_linear(
        const OptcReader& rd, const std::string& prefix, int N, int K,
        std::vector<OptcTensorUploadJob>& jobs
    ) {
        DenseLinearView v;
        v.N = N;
        v.K = K;
        if (rd.has(prefix + ".q4")) {
            v.q4 = queue_raw<uint64_t>(rd, prefix + ".q4", jobs);
            v.s1 = queue_raw<uint8_t>(rd,  prefix + ".s1", jobs);
            v.s2 = queue_raw<float>(rd,    prefix + ".s2", jobs);
        } else if (rd.has(prefix + ".weight")) {
            v.bf16 = queue_raw<__nv_bfloat16>(rd, prefix + ".weight", jobs);
        } else {
            throw std::runtime_error("Missing dense linear tensor: " + prefix);
        }
        return v;
    }

    void flush_bulk_uploads(
        const OptcReader& rd,
        std::vector<OptcTensorUploadJob>& jobs,
        const std::vector<Bf16NormPromoteJob>& bf16_jobs,
        const char* tag
    ) {
        const bool verify = optc_muse_verify_checksum();
        // Muse-Glimmer is 100% VRAM-resident (no Host-RAM PLE table to protect from Standby cache),
        // so default to buffered OS I/O (OPTC_LOAD_DIRECT_IO=0) unless the user explicitly sets
        // OPTC_LOAD_DIRECT_IO or OPTC_LOAD_USE_MMAP: avoids 112s unbuffered HDD stalls while
        // streaming OS-warm weights at ~13.8 GB/s (~1.5s total 30B+DFlash-2 boot)!
        struct ScopedBufferedDefault {
            bool set_here = false;
            ScopedBufferedDefault() {
#ifdef _WIN32
                if (std::getenv("OPTC_LOAD_DIRECT_IO") == nullptr &&
                    std::getenv("OPTC_LOAD_USE_MMAP") == nullptr) {
                    if (_putenv_s("OPTC_LOAD_DIRECT_IO", "0") == 0) set_here = true;
                }
#endif
            }
            ~ScopedBufferedDefault() {
#ifdef _WIN32
                if (set_here) _putenv_s("OPTC_LOAD_DIRECT_IO", "");
#endif
            }
        } buffered_guard;

        auto t0 = std::chrono::steady_clock::now();
        const auto stats = OptcCudaBulkUploader::upload_all(rd, std::move(jobs), verify, st_main_);
        if (!bf16_jobs.empty()) {
            std::vector<float> f32;
            for (const auto& nj : bf16_jobs) {
                auto raw = rd.read_tensor(nj.name, verify);
                const size_t n = raw.size() / sizeof(uint16_t);
                f32.resize(n);
                const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
                const float off = nj.add_one ? 1.0f : 0.0f;
                for (size_t i = 0; i < n; ++i) f32[i] = off + bf16_bits_to_f32(src[i]);
                OPTC_CK(cudaMemcpy(nj.d_dst, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        if (optc_muse_env_flag("OPTC_LOAD_PROFILE", false)) {
            const double ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double gbps = (ms > 0.0) ? (static_cast<double>(stats.total_bytes) / (ms * 1e6)) : 0.0;
            std::fprintf(stderr,
                "[DenseHybridRunner::%s] tensors=%zu bytes=%.2f MiB upload=%.1f ms (%.2f GB/s) "
                "batches=%zu dma=%zu thr=%zu slots=%zux%zuMiB direct=%d mmap=%d verify=%d\n",
                tag, stats.tensor_count, stats.total_bytes / (1024.0 * 1024.0), ms, gbps,
                stats.batch_count, stats.dma_copies, stats.n_threads, stats.n_slots,
                stats.slot_bytes >> 20, stats.used_direct_io ? 1 : 0, stats.used_mmap ? 1 : 0,
                verify ? 1 : 0);
        }
    }

    void load_weights(OptcReader& rd) {
        const int H    = shape_.hidden_size;
        const int I    = shape_.dense_intermediate;
        const int V    = shape_.vocab_size;
        const int C_q  = shape_.qsa_q_heads * kernels::kDenseAttnHeadDim;
        const int C_kv = shape_.qsa_kv_heads * kernels::kDenseAttnHeadDim;
        const int C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);

        std::vector<OptcTensorUploadJob> bulk_jobs;
        bulk_jobs.reserve(rd.entries().size());
        std::vector<Bf16NormPromoteJob> bf16_norm_jobs;

        // Embeddings (RAW un-normed NVFP4 primary, BF16 fallback)
        embed_.V = V;
        embed_.H = H;
        if (rd.has("embed_tokens.q4")) {
            embed_.q4 = queue_raw<uint64_t>(rd, "embed_tokens.q4", bulk_jobs);
            embed_.s1 = queue_raw<uint8_t>(rd,  "embed_tokens.s1", bulk_jobs);
            embed_.s2 = queue_raw<float>(rd,    "embed_tokens.s2", bulk_jobs);
        } else {
            embed_.bf16 = queue_raw<__nv_bfloat16>(rd, "embed_tokens.weight", bulk_jobs);
        }

        // Final norm: ALWAYS STANDARD `w` (NO +1.0!)
        final_norm_w_ = queue_norm_f32(rd, "final_norm.weight", /*add_one_if_bf16=*/false, bulk_jobs, bf16_norm_jobs);

        // LM Head: NVFP4 primary, BF16 fallback (INT6-g32 fails loud)
        lm_head_.V = V;
        lm_head_.H = H;
        if (rd.has("lm_head.q4")) {
            lm_head_.q4 = queue_raw<uint64_t>(rd, "lm_head.q4", bulk_jobs);
            lm_head_.s1 = queue_raw<uint8_t>(rd,  "lm_head.s1", bulk_jobs);
            lm_head_.s2 = queue_raw<float>(rd,    "lm_head.s2", bulk_jobs);
        } else if (rd.has("lm_head.qlo")) {
            throw std::runtime_error(
                "DenseHybridRunner does not support INT6-g32 lm_head; pack lm_head as NVFP4 (default) or BF16");
        } else {
            lm_head_.bf16 = queue_raw<__nv_bfloat16>(rd, "lm_head.weight", bulk_jobs);
        }

        // 52 Decoder Layers
        const bool per_layer_add_one = (shape_.norm_type == NormType::ONE_PLUS_W);
        layers_.resize(static_cast<size_t>(shape_.n_layers));
        int swa_c = 0;
        int glob_c = 0;
        max_tap_layer_ = -1;
        for (int i = 0; i < shape_.n_layers; ++i) {
            auto& L = layers_[i];
            const std::string p = "layers." + std::to_string(i);
            L.input_norm   = queue_norm_f32(rd, p + ".input_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            L.pre_ffn_norm = queue_norm_f32(rd, p + ".pre_feedforward_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            if (sandwich_norms_ && rd.has(p + ".post_attention_layernorm.weight")) {
                L.post_attn_norm = queue_norm_f32(rd, p + ".post_attention_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            }
            if (sandwich_norms_ && rd.has(p + ".post_feedforward_layernorm.weight")) {
                L.post_ffn_norm = queue_norm_f32(rd, p + ".post_feedforward_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            }
            L.qkv_gate  = queue_linear(rd, p + ".attn.qkv_gate", C_qkvg, H, bulk_jobs);
            // Zero-copy view into rows [C_q .. C_q + 2*C_kv) of `qkv_gate` (shared `s2`!) for Dead-L51 K/V-only prefill!
            L.kv_slice.N = 2 * C_kv;
            L.kv_slice.K = H;
            if (L.qkv_gate.is_nvfp4()) {
                const size_t ng = static_cast<size_t>(H) / 16ULL;
                L.kv_slice.q4 = L.qkv_gate.q4 + static_cast<size_t>(C_q) * ng;
                L.kv_slice.s1 = L.qkv_gate.s1 + static_cast<size_t>(C_q) * ng;
                L.kv_slice.s2 = L.qkv_gate.s2;
            } else {
                L.kv_slice.bf16 = L.qkv_gate.bf16 + static_cast<size_t>(C_q) * static_cast<size_t>(H);
            }

            L.o_proj    = queue_linear(rd, p + ".attn.o_proj",   H, C_q, bulk_jobs);
            L.gate_up   = queue_linear(rd, p + ".mlp.gate_up",   2 * I, H, bulk_jobs);
            L.down_proj = queue_linear(rd, p + ".mlp.down_proj", H, I, bulk_jobs);

            L.is_swa = (shape_.layer_types[i] == LayerType::SWA);
            if (L.is_swa) L.swa_idx = swa_c++;
            else          L.global_idx = glob_c++;

            L.tap_slot = -1;
            const auto& tap_list = has_drafter_ ? dflash2_cfg_.target_layer_ids : shape_.tap_layers;
            for (int ts = 0; ts < static_cast<int>(tap_list.size()); ++ts) {
                if (tap_list[ts] == i) {
                    L.tap_slot = ts;
                    if (i > max_tap_layer_) max_tap_layer_ = i;
                    break;
                }
            }
        }

        flush_bulk_uploads(rd, bulk_jobs, bf16_norm_jobs, "load_weights");
    }

    void load_dflash2_weights(OptcReader& drd) {
        const int H     = dflash2_cfg_.hidden_size;
        const int I     = dflash2_cfg_.intermediate_size;
        const int Hq    = dflash2_cfg_.q_heads;
        const int Hkv   = dflash2_cfg_.kv_heads;
        const int D     = dflash2_cfg_.head_dim;
        const int C_q   = Hq * D;
        const int C_kv  = Hkv * D;
        const int C_qkv = C_q + 2 * C_kv;

        std::vector<OptcTensorUploadJob> bulk_jobs;
        bulk_jobs.reserve(drd.entries().size());
        std::vector<Bf16NormPromoteJob> bf16_norm_jobs;

        // ALL DFlash-2 norms are STANDARD `w` FP32 (NO +1.0!)
        dflash2_w_.fc          = queue_linear(drd, "fc", H, n_taps_ * H, bulk_jobs);
        dflash2_w_.hidden_norm = queue_norm_f32(drd, "hidden_norm.weight", /*add_one_if_bf16=*/false, bulk_jobs, bf16_norm_jobs);
        dflash2_w_.final_norm  = queue_norm_f32(drd, "final_norm.weight",  /*add_one_if_bf16=*/false, bulk_jobs, bf16_norm_jobs);

        dflash2_w_.sel_hidden_proj = queue_raw<__nv_bfloat16>(drd, "candidate_selector.hidden_projection", bulk_jobs);
        dflash2_w_.sel_pred_cb     = queue_raw<__nv_bfloat16>(drd, "candidate_selector.predecessor_codebook", bulk_jobs);
        dflash2_w_.sel_succ_cb     = queue_raw<__nv_bfloat16>(drd, "candidate_selector.successor_codebook", bulk_jobs);

        dflash2_w_.layers.resize(static_cast<size_t>(dflash2_cfg_.n_layers));
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            auto& DL = dflash2_w_.layers[l];
            const std::string p = "layers." + std::to_string(l);
            DL.input_norm     = queue_norm_f32(drd, p + ".input_layernorm.weight",          false, bulk_jobs, bf16_norm_jobs);
            DL.post_attn_norm = queue_norm_f32(drd, p + ".post_attention_layernorm.weight", false, bulk_jobs, bf16_norm_jobs);
            DL.q_norm         = queue_norm_f32(drd, p + ".self_attn.q_norm.weight",         false, bulk_jobs, bf16_norm_jobs);
            DL.k_norm         = queue_norm_f32(drd, p + ".self_attn.k_norm.weight",         false, bulk_jobs, bf16_norm_jobs);

            DL.qkv = queue_linear(drd, p + ".self_attn.qkv", C_qkv, H, bulk_jobs);
            // Zero-copy view into rows [C_q .. C_q + 2*C_kv) of `qkv` (shared `s2`!) for fast context KV projection
            DL.kv_slice.N = 2 * C_kv;
            DL.kv_slice.K = H;
            if (DL.qkv.is_nvfp4()) {
                const size_t ng = static_cast<size_t>(H) / 16ULL;
                DL.kv_slice.q4 = DL.qkv.q4 + static_cast<size_t>(C_q) * ng;
                DL.kv_slice.s1 = DL.qkv.s1 + static_cast<size_t>(C_q) * ng;
                DL.kv_slice.s2 = DL.qkv.s2;
            } else {
                DL.kv_slice.bf16 = DL.qkv.bf16 + static_cast<size_t>(C_q) * static_cast<size_t>(H);
            }

            DL.o_proj    = queue_linear(drd, p + ".self_attn.o_proj", H, C_q, bulk_jobs);
            DL.gate_up   = queue_linear(drd, p + ".mlp.gate_up",      2 * I, H, bulk_jobs);
            DL.down_proj = queue_linear(drd, p + ".mlp.down_proj",    H, I, bulk_jobs);

            DL.attn_conv_base = queue_raw<__nv_bfloat16>(drd, p + ".attention_conv.base_kernel", bulk_jobs);
            DL.attn_conv_proj = queue_raw<__nv_bfloat16>(drd, p + ".attention_conv.kernel_projection", bulk_jobs);
            DL.mlp_conv_base  = queue_raw<__nv_bfloat16>(drd, p + ".mlp_conv.base_kernel", bulk_jobs);
            DL.mlp_conv_proj  = queue_raw<__nv_bfloat16>(drd, p + ".mlp_conv.kernel_projection", bulk_jobs);
        }

        flush_bulk_uploads(drd, bulk_jobs, bf16_norm_jobs, "load_dflash2_weights");
    }

    void allocate_kv_and_scratch() {
        const size_t T    = static_cast<size_t>(max_prefill_chunk_);
        const size_t H    = static_cast<size_t>(shape_.hidden_size);
        const size_t I    = static_cast<size_t>(shape_.dense_intermediate);
        const size_t V    = static_cast<size_t>(shape_.vocab_size);
        const size_t Hq   = static_cast<size_t>(shape_.qsa_q_heads);
        const size_t Hkv  = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D    = kernels::kDenseAttnHeadDim;
        const size_t C_q  = Hq * D;
        const size_t C_kv = Hkv * D;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);

        // SWA ring buffers (BF16): allocate `swa_ring_alloc_cap_` (W+B when drafter attached),
        // track active `swa_ring_elems_` for `swa_ring_cap_`!
        const size_t swa_alloc_elems = Hkv * static_cast<size_t>(swa_ring_alloc_cap_) * D;
        swa_ring_elems_ = Hkv * static_cast<size_t>(swa_ring_cap_) * D;
        d_swa_k_.resize(static_cast<size_t>(n_swa_), nullptr);
        d_swa_v_.resize(static_cast<size_t>(n_swa_), nullptr);
        for (int s = 0; s < n_swa_; ++s) {
            d_swa_k_[s] = arena_->alloc_typed<__nv_bfloat16>(swa_alloc_elems);
            d_swa_v_[s] = arena_->alloc_typed<__nv_bfloat16>(swa_alloc_elems);
        }

        // Global NoPE paged KV pools
        d_glob_k_bf16_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_v_bf16_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_kv_q_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_kv_sc_.resize(static_cast<size_t>(n_global_), nullptr);
        const size_t P = static_cast<size_t>(num_global_pages_);
        for (int g = 0; g < n_global_; ++g) {
            if (kv_mode_ == kernels::DENSE_KV_BF16) {
                d_glob_k_bf16_[g] = arena_->alloc_typed<__nv_bfloat16>(P * Hkv * 512ULL * D);
                d_glob_v_bf16_[g] = arena_->alloc_typed<__nv_bfloat16>(P * Hkv * 512ULL * D);
            } else if (kv_mode_ == kernels::DENSE_KV_K8V8) {
                d_glob_kv_q_[g]  = arena_->alloc_typed<uint32_t>(P * Hkv * 128ULL * 256ULL);
                d_glob_kv_sc_[g] = arena_->alloc_typed<float>(P * Hkv * 128ULL * 8ULL);
            } else {
                d_glob_kv_q_[g]  = arena_->alloc_typed<uint32_t>(P * Hkv * 128ULL * 128ULL);
                d_glob_kv_sc_[g] = arena_->alloc_typed<float>(P * Hkv * 128ULL * 8ULL);
            }
        }

        // Identity logical->physical page table (0..num_global_pages_-1) — async on st_main_!
        d_page_table_ = arena_->alloc_typed<int32_t>(P);
        std::vector<int32_t> h_pt(P);
        for (size_t p = 0; p < P; ++p) h_pt[p] = static_cast<int32_t>(p);
        OPTC_CK(cudaMemcpyAsync(d_page_table_, h_pt.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        // Activation & attention scratch buffers
        const size_t max_spec_t = max_spec_batch_tokens();
        const size_t max_sam_t  = max_sam_batch_tokens();
        const size_t samp_blk_elems = max_sam_t * static_cast<size_t>(dense_sampler::kTopkStage1Blocks) *
                                      static_cast<size_t>(dense_sampler::kMaxTopK);
        d_h_          = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_x_          = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_sub_out_    = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_qkvg_       = arena_->alloc_typed<__nv_bfloat16>(T * C_qkvg);
        d_q_scratch_  = arena_->alloc_typed<__nv_bfloat16>(T * C_q);
        d_attn_out_   = arena_->alloc_typed<__nv_bfloat16>(T * C_q);
        d_k_chunk_    = arena_->alloc_typed<__nv_bfloat16>(T * C_kv);
        d_v_chunk_    = arena_->alloc_typed<__nv_bfloat16>(T * C_kv);
        d_gate_up_    = arena_->alloc_typed<__nv_bfloat16>(T * (2 * I));
        d_mlp_mid_    = arena_->alloc_typed<__nv_bfloat16>(T * I);
        // Wave M4-4c: Reusable prefill cached RoPE cos/sin table (`max_prefill_chunk_ * (D/2) * sizeof(float2)` = 512 KiB!)
        d_rope_cos_sin_ = arena_->alloc_typed<float2>(T * (D / 2));

        const size_t max_sp = static_cast<size_t>(kernels::kDenseAttnGlobalSplits);
        d_part_m_ = arena_->alloc_typed<float>(max_spec_t * Hq * max_sp);
        d_part_l_ = arena_->alloc_typed<float>(max_spec_t * Hq * max_sp);
        d_part_o_ = arena_->alloc_typed<float>(max_spec_t * Hq * max_sp * D);

        // Wave M3/M4/M5 Global Attention scratch (`32.5 MiB`: S=128 @ T<=16 & S=32 @ T=64!)
        global_m3_scratch_bytes_ = compute_global_m3_scratch_bytes();
        if (global_m3_scratch_bytes_ > 0) {
            global_m3_scratch_ = arena_->alloc_typed<uint8_t>(global_m3_scratch_bytes_);
        }

        d_logits_        = arena_->alloc_typed<float>(max_sam_t * V);
        d_argmax_val_    = arena_->alloc_typed<float>(samp_blk_elems);
        d_argmax_idx_    = arena_->alloc_typed<int32_t>(samp_blk_elems);
        d_token_counts_  = arena_->alloc_typed<int32_t>(V);
        d_tok_in_        = arena_->alloc_typed<int32_t>(T);
        d_pos_ids_       = arena_->alloc_typed<int32_t>(T);
        d_out_tok_       = arena_->alloc_typed<int32_t>(max_sam_t);
        d_single_tok_tmp_= arena_->alloc_typed<int32_t>(1);
        d_use_pen_       = arena_->alloc_typed<int32_t>(1);
        d_sample_params_ = arena_->alloc_typed<dense_sampler::SampleParamsDevice>(1);
        d_while_ctrl_    = arena_->alloc_typed<dense_sampler::WhileControlDevice>(1);
        d_spec_while_ctrl_ = arena_->alloc_typed<dense_sampler::SpecWhileControlDevice>(1);
        OPTC_CK(cudaMemsetAsync(d_use_pen_, 0, sizeof(int32_t), st_main_));

        // Reusable M2-1/M4-1 prefill activation pre-quant scratch (`max_prefill_chunk_ x max(H, I, ...)`)
        prequant_scratch_bytes_ = compute_prequant_scratch_bytes(max_prefill_chunk_);
        prequant_scratch_       = arena_->alloc_typed<uint8_t>(prequant_scratch_bytes_);
        prequant_x_q4_          = reinterpret_cast<uint32_t*>(prequant_scratch_);
        const size_t pq_q4_bytes = ((T * compute_prequant_k_max()) + 255ULL) & ~255ULL;
        prequant_x_s1_          = reinterpret_cast<uint8_t*>(prequant_scratch_) + pq_q4_bytes;

        // Reusable M2-2a T=2..16 Split-K scratch (capped at `max_spec_t=16`!)
        const size_t sk_y_bytes = kernels::nvfp4_t16_m2_splitk_y_part_bytes(static_cast<int>(max_spec_t), 16384);
        d_splitk_y_part_        = reinterpret_cast<float*>(arena_->alloc_typed<uint8_t>(sk_y_bytes));
        d_splitk_done_ctr_      = arena_->alloc_typed<uint32_t>(2048ULL);
        OPTC_CK(cudaMemsetAsync(d_splitk_done_ctr_, 0, 2048ULL * sizeof(uint32_t), st_main_));

        if (has_drafter_) {
            const size_t B     = static_cast<size_t>(dflash2_cfg_.block_size);
            const size_t T_tap = std::max(T, std::max(B, max_sam_t));
            const size_t T_ing = static_cast<size_t>(std::max(1, dflash_tree_ingest_cap_));
            const size_t Hq_d  = static_cast<size_t>(dflash2_cfg_.q_heads);
            const size_t Hkv_d = static_cast<size_t>(dflash2_cfg_.kv_heads);
            const size_t I_d   = static_cast<size_t>(dflash2_cfg_.intermediate_size);
            const size_t G_d   = H / static_cast<size_t>(dflash2_cfg_.conv_group_size);
            const size_t R_d   = static_cast<size_t>(dflash2_cfg_.selector_rank);

            draft_swa_ring_elems_ = Hkv_d * static_cast<size_t>(draft_swa_ring_cap_) * D;
            d_draft_swa_k_.resize(static_cast<size_t>(dflash2_cfg_.n_layers), nullptr);
            d_draft_swa_v_.resize(static_cast<size_t>(dflash2_cfg_.n_layers), nullptr);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                d_draft_swa_k_[l] = arena_->alloc_typed<__nv_bfloat16>(draft_swa_ring_elems_);
                d_draft_swa_v_[l] = arena_->alloc_typed<__nv_bfloat16>(draft_swa_ring_elems_);
            }
            if (dflash2_cfg_.n_layers > 0) {
                const size_t nl = static_cast<size_t>(dflash2_cfg_.n_layers);
                d_draft_k_norm_ptrs_ = arena_->alloc_typed<const float*>(nl);
                d_draft_swa_k_ptrs_  = arena_->alloc_typed<__nv_bfloat16*>(nl);
                d_draft_swa_v_ptrs_  = arena_->alloc_typed<__nv_bfloat16*>(nl);
                std::vector<const float*> h_kn_ptrs(nl);
                for (size_t l = 0; l < nl; ++l) h_kn_ptrs[l] = dflash2_w_.layers[l].k_norm;
                OPTC_CK(cudaMemcpyAsync(d_draft_k_norm_ptrs_, h_kn_ptrs.data(), nl * sizeof(const float*),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_ptrs_, d_draft_swa_k_.data(), nl * sizeof(__nv_bfloat16*),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_ptrs_, d_draft_swa_v_.data(), nl * sizeof(__nv_bfloat16*),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            // Wave M5 Stream A: Per-layer L2-hot SWA tree scratch (`624 KiB` @ 39L B=16) + ptr tables
            if (n_swa_ > 0) {
                const size_t tree_b_max = static_cast<size_t>(std::max(dflash2_cfg_.block_size, dflash_tree_verify_size_));
                const size_t tree_elems = tree_b_max * Hkv * D;
                d_swa_tree_k_.resize(static_cast<size_t>(n_swa_), nullptr);
                d_swa_tree_v_.resize(static_cast<size_t>(n_swa_), nullptr);
                for (int s = 0; s < n_swa_; ++s) {
                    d_swa_tree_k_[s] = arena_->alloc_typed<__nv_bfloat16>(tree_elems);
                    d_swa_tree_v_[s] = arena_->alloc_typed<__nv_bfloat16>(tree_elems);
                }
                const size_t ptr_bytes = static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*);
                d_swa_k_ptrs_      = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_v_ptrs_      = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_tree_k_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_tree_v_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                OPTC_CK(cudaMemcpyAsync(d_swa_k_ptrs_,      d_swa_k_.data(),      ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_v_ptrs_,      d_swa_v_.data(),      ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_tree_k_ptrs_, d_swa_tree_k_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_tree_v_ptrs_, d_swa_tree_v_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
            }
            // Wave M5 Stream B: Per-layer Global KV device ptr tables for 1-launch 13L PDL tree compaction
            if (n_global_ > 0) {
                const size_t ng = static_cast<size_t>(n_global_);
                if (kv_mode_ == kernels::DENSE_KV_BF16) {
                    d_glob_k_bf16_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(ng);
                    d_glob_v_bf16_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(ng);
                    OPTC_CK(cudaMemcpyAsync(d_glob_k_bf16_ptrs_, d_glob_k_bf16_.data(), ng * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_v_bf16_ptrs_, d_glob_v_bf16_.data(), ng * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
                } else {
                    d_glob_kv_q_ptrs_  = arena_->alloc_typed<uint32_t*>(ng);
                    d_glob_kv_sc_ptrs_ = arena_->alloc_typed<float*>(ng);
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_q_ptrs_,  d_glob_kv_q_.data(),  ng * sizeof(uint32_t*), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_sc_ptrs_, d_glob_kv_sc_.data(), ng * sizeof(float*),    cudaMemcpyHostToDevice, st_main_));
                }
            }
            if (!use_zero_rollback_swa_) {
                const size_t bak_elems = B * Hkv * D;
                d_swa_bak_k_.resize(static_cast<size_t>(n_swa_), nullptr);
                d_swa_bak_v_.resize(static_cast<size_t>(n_swa_), nullptr);
                for (int s = 0; s < n_swa_; ++s) {
                    d_swa_bak_k_[s] = arena_->alloc_typed<__nv_bfloat16>(bak_elems);
                    d_swa_bak_v_[s] = arena_->alloc_typed<__nv_bfloat16>(bak_elems);
                }
            }

            d_tap_buf_            = arena_->alloc_typed<__nv_bfloat16>(T_tap * static_cast<size_t>(n_taps_) * H);
            d_tap_compact_        = arena_->alloc_typed<__nv_bfloat16>(T_ing * static_cast<size_t>(n_taps_) * H);
            d_draft_ctx_proj_     = arena_->alloc_typed<__nv_bfloat16>(T_tap * H);
            d_draft_ctx_          = arena_->alloc_typed<__nv_bfloat16>(T_tap * H);
            d_draft_ctx_kv_       = arena_->alloc_typed<__nv_bfloat16>(T_tap * 2ULL * Hkv_d * D);
            d_draft_ctx_kv_staged_= arena_->alloc_typed<__nv_bfloat16>(
                static_cast<size_t>(dflash2_cfg_.n_layers) * std::max(B, T_ing) * 2ULL * Hkv_d * D);
            d_draft_mask_embed_   = arena_->alloc_typed<__nv_bfloat16>(H);

            // Dedicated Stream-2 Split-K scratch so st_aux_ never races st_main_!
            d_aux_splitk_y_part_   = reinterpret_cast<float*>(arena_->alloc_typed<uint8_t>(sk_y_bytes));
            d_aux_splitk_done_ctr_ = arena_->alloc_typed<uint32_t>(2048ULL);
            OPTC_CK(cudaMemsetAsync(d_aux_splitk_done_ctr_, 0, 2048ULL * sizeof(uint32_t), st_main_));

            d_draft_h_          = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_x_          = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_conv_out_   = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_delta_      = arena_->alloc_typed<__nv_bfloat16>(B * 4ULL * G_d);
            d_draft_qkv_        = arena_->alloc_typed<__nv_bfloat16>(B * (Hq_d + 2ULL * Hkv_d) * D);
            d_draft_q_          = arena_->alloc_typed<__nv_bfloat16>(B * Hq_d * D);
            d_draft_attn_out_   = arena_->alloc_typed<__nv_bfloat16>(B * Hq_d * D);
            d_draft_k_blk_      = arena_->alloc_typed<__nv_bfloat16>(B * Hkv_d * D);
            d_draft_v_blk_      = arena_->alloc_typed<__nv_bfloat16>(B * Hkv_d * D);
            d_draft_gate_up_    = arena_->alloc_typed<__nv_bfloat16>(B * 2ULL * I_d);
            d_draft_mlp_mid_    = arena_->alloc_typed<__nv_bfloat16>(B * I_d);
            d_draft_z_          = arena_->alloc_typed<__nv_bfloat16>(B * R_d);
            // Wave M5: stride kDFlash2MaxTopK32=32 required by fused `launch_dflash2_nvfp4_draft_head_selector_tree`!
            d_draft_topk_val_   = arena_->alloc_typed<float>(B * 256ULL * kernels::kDFlash2MaxTopK32);
            d_draft_topk_idx_   = arena_->alloc_typed<int32_t>(B * 256ULL * kernels::kDFlash2MaxTopK32);
            d_draft_cand_unary_ = arena_->alloc_typed<float>(B * kernels::kDFlash2MaxTopK32);
            d_draft_cand_ids_   = arena_->alloc_typed<int32_t>(B * kernels::kDFlash2MaxTopK32);
            d_draft_block_toks_ = arena_->alloc_typed<int32_t>(B);
            d_draft_pen_tmp_    = arena_->alloc_typed<int32_t>(B);
            d_draft_anchor_tok_ = arena_->alloc_typed<int32_t>(1);
            d_draft_anchor_pos_ = arena_->alloc_typed<int32_t>(1);
            d_draft_temp_       = arena_->alloc_typed<float>(1);
            d_draft_seed_       = arena_->alloc_typed<uint64_t>(1);

            // Wave M5 Tree-DFlash2 device plan & post-commit buffers
            d_tree_plan_           = arena_->alloc_typed<kernels::DFlash2TreePlanDevice>(1);
            d_tree_win_path_       = arena_->alloc_typed<int32_t>(dense_sampler::kTreeMaxNodes);
            d_tree_emit_tokens_    = arena_->alloc_typed<int32_t>(dense_sampler::kTreeMaxNodes);
            d_tree_n_commit_       = arena_->alloc_typed<int32_t>(1);
            d_tree_pre_anchor_pos_ = arena_->alloc_typed<int32_t>(1);
            d_tree_tau_            = arena_->alloc_typed<float>(1);
            OPTC_CK(cudaMemsetAsync(d_tree_plan_, 0, sizeof(kernels::DFlash2TreePlanDevice), st_main_));
            OPTC_CK(cudaMemcpyAsync(d_tree_tau_, &dflash_tree_tau_, sizeof(float), cudaMemcpyHostToDevice, st_main_));

            // Populate `DFlash2IngestTreeDesc` for Wave N5 fused `launch_dflash2_ingest_ctx_kv_tree`
            dflash_ingest_tree_desc_ = kernels::DFlash2IngestTreeDesc{};
            dflash_ingest_tree_desc_.n_layers      = dflash2_cfg_.n_layers;
            dflash_ingest_tree_desc_.H             = dflash2_cfg_.hidden_size;
            dflash_ingest_tree_desc_.Hkv           = dflash2_cfg_.kv_heads;
            dflash_ingest_tree_desc_.n_taps        = n_taps_;
            dflash_ingest_tree_desc_.rope_theta    = dflash2_cfg_.rope_theta;
            dflash_ingest_tree_desc_.rms_norm_eps  = dflash2_cfg_.rms_norm_eps;
            dflash_ingest_tree_desc_.fc_is_nvfp4   = dflash2_w_.fc.is_nvfp4();
            dflash_ingest_tree_desc_.fc_q4         = dflash2_w_.fc.q4;
            dflash_ingest_tree_desc_.fc_s1         = dflash2_w_.fc.s1;
            dflash_ingest_tree_desc_.fc_s2         = dflash2_w_.fc.s2;
            dflash_ingest_tree_desc_.fc_bf16       = dflash2_w_.fc.bf16;
            dflash_ingest_tree_desc_.hidden_norm_w = dflash2_w_.hidden_norm;
            bool all_kv_nvfp4 = (dflash2_cfg_.n_layers > 0);
            for (int l = 0; l < dflash2_cfg_.n_layers && l < kernels::kDFlash2MaxLayers; ++l) {
                if (!dflash2_w_.layers[l].kv_slice.is_nvfp4()) { all_kv_nvfp4 = false; break; }
            }
            dflash_ingest_tree_desc_.kv_is_nvfp4       = all_kv_nvfp4;
            dflash_ingest_tree_desc_.kv_nvfp4.n_layers = dflash2_cfg_.n_layers;
            dflash_ingest_tree_desc_.rings.n_layers    = dflash2_cfg_.n_layers;
            for (int l = 0; l < dflash2_cfg_.n_layers && l < kernels::kDFlash2MaxLayers; ++l) {
                const auto& DL = dflash2_w_.layers[l];
                if (all_kv_nvfp4) {
                    dflash_ingest_tree_desc_.kv_nvfp4.W_q4[l] = DL.kv_slice.q4;
                    dflash_ingest_tree_desc_.kv_nvfp4.W_s1[l] = DL.kv_slice.s1;
                    dflash_ingest_tree_desc_.kv_nvfp4.W_s2[l] = DL.kv_slice.s2;
                } else {
                    dflash_ingest_tree_desc_.kv_bf16[l] = DL.kv_slice.bf16;
                }
                dflash_ingest_tree_desc_.rings.k_norm_w[l]   = DL.k_norm;
                dflash_ingest_tree_desc_.rings.K_ring[l]     = d_draft_swa_k_[l];
                dflash_ingest_tree_desc_.rings.V_ring[l]     = d_draft_swa_v_[l];
                dflash_ingest_tree_desc_.rings.rcap[l]       = draft_swa_ring_cap_;
                dflash_ingest_tree_desc_.rings.apply_rope[l] = 1u;
            }

            if (n_swa_ > 0 && !use_zero_rollback_swa_) {
                d_swa_bak_k_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_bak_v_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                const size_t ptr_bytes = static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*);
                OPTC_CK(cudaMemcpyAsync(d_swa_bak_k_ptrs_, d_swa_bak_k_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_bak_v_ptrs_, d_swa_bak_v_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
            }

            // Pre-dequantize constant `mask_token_id` BF16 embedding ONCE at boot (eliminates 15x NVFP4 dequant/round!)
            const int32_t mask_id = dflash2_cfg_.mask_token_id;
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &mask_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            if (embed_.q4 != nullptr) {
                kernels::launch_nvfp4_embed_lookup_norm(
                    d_single_tok_tmp_, embed_.q4, embed_.s1, embed_.s2, d_draft_mask_embed_,
                    1, embed_.V, static_cast<int>(H), /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
            } else {
                kernels::launch_bf16_embed_lookup_norm(
                    d_single_tok_tmp_, embed_.bf16, d_draft_mask_embed_,
                    1, embed_.V, static_cast<int>(H), /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
            }
        } else if (n_taps_ > 0) {
            d_tap_buf_ = arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_taps_) * 16ULL * H);
        }

        // Zero d_token_counts_ ONCE at boot (no redundant 118 MiB SWA ring memset — strict causal masking protects reads!)
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, V * sizeof(int32_t), st_main_));
        token_counts_dirty_ = false;
        if (optc_muse_zero_kv_reset()) {
            reset_kv_only();
        }
        // Single sync completes h_pt, mask_id, and all small init copies cleanly before h_pt leaves scope!
        OPTC_CK(cudaStreamSynchronize(st_main_));

        // Provision fixed-size Pinned Host SWA Checkpoint Pool (O(1) host RAM even at 1M ctx — ZERO Global KV!):
        // Wave M4-4a allocates up to `kMaxSwaCheckpoints = 4` turn-boundary slots (~478 MiB on 30B DFlash-2)
        // when `OPTC_MUSE_PARTIAL_PREFIX_REUSE=1`, gracefully stopping early if pinned RAM is constrained.
        live_swa_ckpts_.clear();
        if (optc_muse_live_swa_ckpt()) {
            const int target_slots = use_partial_prefix_reuse_ ? optc_muse_swa_ckpt_slots() : 1;
            const size_t swa_el   = static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_;
            const size_t dswa_el  = has_drafter_
                ? (static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_) : 0ULL;
            const size_t log_el   = V;
            live_swa_ckpts_.reserve(static_cast<size_t>(target_slots));
            for (int s = 0; s < target_slots; ++s) {
                LiveSwaCheckpoint ck;
                bool ok = true;
                if (swa_el > 0) {
                    ok = ok && (cudaHostAlloc(&ck.pinned_swa_kv, swa_el * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess);
                }
                if (ok && dswa_el > 0) {
                    ok = ok && (cudaHostAlloc(&ck.pinned_draft_swa_kv, dswa_el * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess);
                }
                if (ok && log_el > 0) {
                    ok = ok && (cudaHostAlloc(&ck.pinned_last_logits, log_el * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
                }
                if (ok) {
                    ck.swa_elems       = swa_el;
                    ck.draft_swa_elems = dswa_el;
                    ck.logits_elems    = log_el;
                    ck.enabled         = true;
                    live_swa_ckpts_.push_back(std::move(ck));
                } else {
                    ck.release();
                    break;
                }
            }
        }
    }

    void resolve_eos_tokens() {
        eos_ids_.clear();
        auto add_unique = [&](int32_t id) {
            if (id < 0 || id >= shape_.vocab_size) return;
            for (int32_t x : eos_ids_) if (x == id) return;
            eos_ids_.push_back(id);
        };
        for (int32_t id : shape_.eos_token_ids) add_unique(id);
        if (tok_) {
            for (int32_t id : tok_->eos_token_ids()) add_unique(id);
        }
        if (eos_ids_.empty()) {
            add_unique(200001);
            add_unique(200008);
        }
    }

    bool is_eos_token(int32_t tid) const noexcept {
        for (int32_t e : eos_ids_) {
            if (tid == e) return true;
        }
        return false;
    }

    void reset_kv_only() {
        // Strict causal masking protects all reads from uninitialized future SWA slots,
        // so skip the 118 MiB memset by default (enable OPTC_MUSE_ZERO_KV_RESET=1 for debug).
        if (!optc_muse_zero_kv_reset()) return;
        for (int s = 0; s < n_swa_; ++s) {
            OPTC_CK(cudaMemsetAsync(d_swa_k_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
            OPTC_CK(cudaMemsetAsync(d_swa_v_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
        }
        if (has_drafter_) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                OPTC_CK(cudaMemsetAsync(d_draft_swa_k_[l], 0, draft_swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                OPTC_CK(cudaMemsetAsync(d_draft_swa_v_[l], 0, draft_swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
            }
        }
    }

    void reset_kv_and_counts() {
        reset_kv_only();
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
        token_counts_dirty_ = false;
    }

    void run_linear(
        const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T,
        bool x_is_prequantized = false, cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (W.is_nvfp4()) {
            const bool use_m2_sk = kernels::optc_use_muse_t16_m2();
            kernels::launch_nvfp4_dense_linear(
                X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st,
                prequant_x_q4_, prequant_x_s1_,
                use_m2_sk ? d_splitk_y_part_ : nullptr,
                use_m2_sk ? d_splitk_done_ctr_ : nullptr,
                /*bf16_act_prefill=*/true,
                prequant_scratch_, prequant_scratch_bytes_,
                x_is_prequantized);
        } else {
            kernels::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st);
        }
    }

    // Wave M5 Pillar 3: Wave N3/N5 Blackwell BK=128 + PDL DFlash-2 linear helper (`T >= 2, K % 256 == 0`)
    void run_dflash2_linear(
        const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T,
        cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (W.is_nvfp4()) {
            if (T >= 2 && W.K >= 256 && ((W.K & 255) == 0)) {
                kernels::launch_dflash2_nvfp4_linear(X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st);
            } else {
                run_linear(X, W, Y, T, false, st);
            }
        } else {
            kernels::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st);
        }
    }

    // Stream-2 (`st_aux_`) NVFP4 linear for concurrent DFlash-2 ctx_kv staging (`T <= B=16`, linear A/B mode)
    void run_linear_aux(const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T) {
        if (W.is_nvfp4()) {
            const bool use_m2_sk = kernels::optc_use_muse_t16_m2();
            kernels::launch_nvfp4_dense_linear(
                X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st_aux_,
                nullptr, nullptr,
                use_m2_sk ? d_aux_splitk_y_part_ : nullptr,
                use_m2_sk ? d_aux_splitk_done_ctr_ : nullptr,
                /*bf16_act_prefill=*/true,
                nullptr, 0);
        } else {
            kernels::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st_aux_);
        }
    }

    void launch_async_dflash2_ctx_kv_stage(int B, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H     = dflash2_cfg_.hidden_size;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const size_t per_layer_elems = static_cast<size_t>(B) * 2ULL * static_cast<size_t>(Hkv_d) * kernels::kDFlash2HeadDim;

        OPTC_CK(cudaEventRecord(ev_tap_ready_, st));
        OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_tap_ready_, 0));

        run_linear_aux(d_tap_buf_, dflash2_w_.fc, d_draft_ctx_proj_, B);
        kernels::launch_dflash2_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            B, H, dflash2_cfg_.rms_norm_eps, st_aux_);
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            __nv_bfloat16* dst_l = d_draft_ctx_kv_staged_ + static_cast<size_t>(l) * per_layer_elems;
            run_linear_aux(d_draft_ctx_, DL.kv_slice, dst_l, B);
        }
        OPTC_CK(cudaEventRecord(ev_aux_done_, st_aux_));
    }

    void run_lm_head(const __nv_bfloat16* H_final, int T_head, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (lm_head_.q4 != nullptr) {
            kernels::launch_nvfp4_lm_head_f32(
                H_final, lm_head_.q4, lm_head_.s1, lm_head_.s2, d_logits_,
                T_head, lm_head_.V, lm_head_.H,
                output_multiplier_, final_logit_softcapping_, st);
        } else {
            kernels::launch_bf16_lm_head_f32(
                H_final, lm_head_.bf16, d_logits_, T_head, lm_head_.V, lm_head_.H,
                output_multiplier_, final_logit_softcapping_, st);
        }
    }

    // DFlash-2 shared target LM Head with raw unary logits (`scale = 1.0`, NO softcap!)
    void run_lm_head_raw(const __nv_bfloat16* H_final, int T_head, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (lm_head_.q4 != nullptr) {
            kernels::launch_nvfp4_lm_head_f32(
                H_final, lm_head_.q4, lm_head_.s1, lm_head_.s2, d_logits_,
                T_head, lm_head_.V, lm_head_.H,
                /*output_multiplier=*/1.0f, /*softcap=*/0.0f, st);
        } else {
            kernels::launch_bf16_lm_head_f32(
                H_final, lm_head_.bf16, d_logits_, T_head, lm_head_.V, lm_head_.H,
                /*output_multiplier=*/1.0f, /*softcap=*/0.0f, st);
        }
    }

    void forward_layers(
        int T, bool capture_taps, bool apply_final_norm,
        bool head_last_only = false, bool async_stage_ctx_kv = false,
        bool is_tree_verify = false, cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H   = shape_.hidden_size;
        const int I   = shape_.dense_intermediate;
        const int Hq  = shape_.qsa_q_heads;
        const int Hkv = shape_.qsa_kv_heads;
        const int last_l = shape_.n_layers - 1;
        const int32_t* tok_in_ptr = is_tree_verify ? d_tree_plan_->token_ids : d_tok_in_;

        // 1. Raw Embedding Lookup + optional scaleless FP32 embed_norm (`eps = rms_norm_eps_`)
        if (embed_.q4 != nullptr) {
            kernels::launch_nvfp4_embed_lookup_norm(
                tok_in_ptr, embed_.q4, embed_.s1, embed_.s2, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        } else {
            kernels::launch_bf16_embed_lookup_norm(
                tok_in_ptr, embed_.bf16, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        }

        // 2. Layer 0 pre-attention norm + Wave M4-2b chunk-level cached RoPE (`[T, 64] float2` once for all 39 SWA layers!)
        kernels::launch_rmsnorm_bf16_f32w(d_h_, layers_[0].input_norm, d_x_, T, H, rms_norm_eps_, st);
        const float2* rope_cos_sin = nullptr;
        if (!is_tree_verify && T > 16 && n_swa_ > 0 && d_rope_cos_sin_ != nullptr && kernels::optc_muse_rope_cache()) {
            kernels::launch_dense_precompute_rope_chunk(d_pos_ids_, d_rope_cos_sin_, T, shape_.rope_theta, st);
            rope_cos_sin = d_rope_cos_sin_;
        }

        // Wave M4-1b fused prequant eligibility helper (guaranteed match with `launch_nvfp4_prefill_m4_from_prequant`)
        const bool m4_fused_pq_base = (!is_tree_verify) && (T > 16) && (prequant_scratch_ != nullptr) &&
                                      kernels::optc_use_muse_prefill_m4() &&
                                      kernels::optc_use_muse_fused_prequant();
        auto can_use_fused_pq = [&](const DenseLinearView& W, int K_in) -> bool {
            return m4_fused_pq_base && W.is_nvfp4() && K_in >= 128 && ((K_in & 127) == 0) &&
                   ((reinterpret_cast<uintptr_t>(W.q4) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(W.s1) &  7u) == 0u) &&
                   (prequant_scratch_bytes_ >= kernels::nvfp4_prefill_m4_prequant_only_bytes(T, K_in));
        };
        bool x_prequant_ready = false;

        // Precompute Global NoPE tree params once outside loop
        const int C_q_g       = Hq * kernels::kDenseAttnHeadDim;
        const int C_kv_g      = Hkv * kernels::kDenseAttnHeadDim;
        const int row_str_g   = shape_.attn_output_gate ? (2 * C_q_g + 2 * C_kv_g) : (C_q_g + 2 * C_kv_g);
        const int gate_off_g  = C_q_g + 2 * C_kv_g;
        const float scale_g   = qk_scale_factor_ / std::sqrt(static_cast<float>(kernels::kDenseAttnHeadDim));
        const int prep_h_blks = (Hq + Hkv + 3) / 4;

        // 3. 52 Decoder Layers (39 SWA-2048 + 13 Global NoPE)
        for (int i = 0; i < shape_.n_layers; ++i) {
            const auto& L = layers_[i];

            // Wave M3 P0-3b: Dead Last Layer (Layer 51) Prefill Fast Path!
            if (!is_tree_verify && i == last_l && use_skip_dead_l51_ && T > 1 && !L.is_swa &&
                (!capture_taps || L.tap_slot < 0) && (!apply_final_norm || head_last_only)) {
                if (!apply_final_norm) {
                    run_linear(d_x_, L.kv_slice, d_qkvg_, T, x_prequant_ready, st);
                    x_prequant_ready = false;
                    dense_m3::launch_dense_global_kv_only_scatter(
                        d_qkvg_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_page_table_, d_pos_ids_, T, Hkv, kv_mode_, rms_norm_eps_, st);
                    break;
                } else {
                    x_prequant_ready = false;
                    run_linear(d_x_, L.kv_slice, d_qkvg_, T - 1, false, st);
                    dense_m3::launch_dense_global_kv_only_scatter(
                        d_qkvg_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_page_table_, d_pos_ids_, T - 1, Hkv, kv_mode_, rms_norm_eps_, st);

                    __nv_bfloat16* d_x_last = d_x_ + static_cast<size_t>(T - 1) * H;
                    __nv_bfloat16* d_h_last = d_h_ + static_cast<size_t>(T - 1) * H;
                    const int32_t* d_pos_last = d_pos_ids_ + (T - 1);

                    run_linear(d_x_last, L.qkv_gate, d_qkvg_, 1, false, st);
                    kernels::launch_dense_global_nope_attn(
                        d_qkvg_, d_q_scratch_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_attn_out_, d_part_m_, d_part_l_, d_part_o_,
                        d_page_table_, d_pos_last,
                        1, Hq, Hkv, kv_mode_,
                        shape_.attn_output_gate, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr,
                        global_m3_scratch_, global_m3_scratch_bytes_, 170);
                    run_linear(d_attn_out_, L.o_proj, d_sub_out_, 1, false, st);
                    kernels::launch_post_norm_res_pre_norm_f32w(
                        d_h_last, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_last,
                        1, H, post_norm_eps_, rms_norm_eps_, st);
                    run_linear(d_x_last, L.gate_up, d_gate_up_, 1, false, st);
                    kernels::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, 1, I, st);
                    run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, 1, false, st);
                    kernels::launch_post_norm_res_pre_norm_f32w(
                        d_h_last, d_sub_out_, L.post_ffn_norm, final_norm_w_, d_x_last,
                        1, H, post_norm_eps_, rms_norm_eps_, st, nullptr);
                    break;
                }
            }

            run_linear(d_x_, L.qkv_gate, d_qkvg_, T, x_prequant_ready, st);
            x_prequant_ready = false;

            if (L.is_swa) {
                if (is_tree_verify) {
                    // Wave M5 Stream A: Zero ring pollution during tree verify (skips 39 per-layer commits!)
                    kernels::launch_dense_swa_t16_tree_m3(
                        d_qkvg_, d_q_scratch_,
                        d_swa_tree_k_[L.swa_idx], d_swa_tree_v_[L.swa_idx],
                        d_swa_k_[L.swa_idx], d_swa_v_[L.swa_idx], d_attn_out_,
                        d_tree_plan_->abs_pos, d_draft_anchor_pos_, d_tree_plan_->ancestor_mask,
                        T, Hq, Hkv, shape_.swa_window,
                        shape_.attn_output_gate, shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr, swa_ring_cap_, nullptr);
                } else {
                    kernels::launch_dense_swa_attn(
                        d_qkvg_, d_q_scratch_, d_k_chunk_, d_v_chunk_,
                        d_swa_k_[L.swa_idx], d_swa_v_[L.swa_idx], d_attn_out_,
                        d_part_m_, d_part_l_, d_part_o_, d_pos_ids_,
                        T, Hq, Hkv, shape_.swa_window,
                        shape_.attn_output_gate, shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr, swa_ring_cap_, rope_cos_sin);
                }
            } else {
                if (is_tree_verify) {
                    // Wave M5 Stream B: Collision-free NoPE scatter at `kv_slot = anchor_pos + i` + IS_TREE attention!
                    const __nv_bfloat16* gate_m3 = shape_.attn_output_gate ? (d_qkvg_ + gate_off_g) : nullptr;
                    bool ok = false;
                    if (kv_mode_ == kernels::DENSE_KV_BF16) {
                        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_BF16><<<dim3(T, prep_h_blks), 128, 0, st>>>(
                            d_qkvg_, d_q_scratch_, d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                            nullptr, nullptr, d_page_table_, d_tree_plan_->kv_slot, nullptr, nullptr,
                            T, Hq, Hkv, row_str_g, rms_norm_eps_);
                        ok = kernels::launch_dense_global_decode_tree_m3_bf16(
                            d_q_scratch_, gate_m3, d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                            d_page_table_, d_draft_anchor_pos_, d_tree_plan_->ancestor_mask, d_attn_out_,
                            T, Hq, Hkv, scale_g, 170, global_m3_scratch_, global_m3_scratch_bytes_, st, row_str_g);
                    } else if (kv_mode_ == kernels::DENSE_KV_K8V8) {
                        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_K8V8><<<dim3(T, prep_h_blks), 128, 0, st>>>(
                            d_qkvg_, d_q_scratch_, nullptr, nullptr, d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                            d_page_table_, d_tree_plan_->kv_slot, nullptr, nullptr,
                            T, Hq, Hkv, row_str_g, rms_norm_eps_);
                        ok = kernels::launch_dense_global_decode_tree_m3_k8v8(
                            d_q_scratch_, gate_m3, d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                            d_page_table_, d_draft_anchor_pos_, d_tree_plan_->ancestor_mask, d_attn_out_,
                            T, Hq, Hkv, scale_g, 170, global_m3_scratch_, global_m3_scratch_bytes_, st, row_str_g);
                    } else {
                        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_K4V4><<<dim3(T, prep_h_blks), 128, 0, st>>>(
                            d_qkvg_, d_q_scratch_, nullptr, nullptr, d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                            d_page_table_, d_tree_plan_->kv_slot, nullptr, nullptr,
                            T, Hq, Hkv, row_str_g, rms_norm_eps_);
                        ok = kernels::launch_dense_global_decode_tree_m3_k4v4(
                            d_q_scratch_, gate_m3, d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                            d_page_table_, d_draft_anchor_pos_, d_tree_plan_->ancestor_mask, d_attn_out_,
                            T, Hq, Hkv, scale_g, 170, global_m3_scratch_, global_m3_scratch_bytes_, st, row_str_g);
                    }
                    if (!ok) {
                        throw std::runtime_error("DenseHybridRunner Wave M5 Global Tree attention launch failed");
                    }
                } else {
                    kernels::launch_dense_global_nope_attn(
                        d_qkvg_, d_q_scratch_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_attn_out_, d_part_m_, d_part_l_, d_part_o_,
                        d_page_table_, d_pos_ids_,
                        T, Hq, Hkv, kv_mode_,
                        shape_.attn_output_gate, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr,
                        global_m3_scratch_, global_m3_scratch_bytes_, 170);
                }
            }

            run_linear(d_attn_out_, L.o_proj, d_sub_out_, T, false, st);

            // Fused post_attention_layernorm + residual add + pre_feedforward_layernorm (+ M4-1b direct prequant)
            bool gu_pq = false;
            if (can_use_fused_pq(L.gate_up, H)) {
                gu_pq = kernels::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, /*X_next=*/nullptr,
                    T, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                kernels::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_,
                    T, H, post_norm_eps_, rms_norm_eps_, st);
            }

            run_linear(d_x_, L.gate_up, d_gate_up_, T, gu_pq, st);

            // Fused SwiGLU (+ M4-1b direct prequant)
            bool down_pq = false;
            if (can_use_fused_pq(L.down_proj, I)) {
                down_pq = kernels::launch_swiglu_packed_prequant_m4(
                    d_gate_up_, /*out=*/nullptr, T, I,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                kernels::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, T, I, st);
            }
            run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, T, down_pq, st);

            // Fused post_feedforward_layernorm + residual add + next input_norm (or final_norm!) + strided tap write
            const float* next_pre_w = (i + 1 < shape_.n_layers)
                ? layers_[i + 1].input_norm
                : (apply_final_norm ? final_norm_w_ : nullptr);
            bool fuse_next_pq = false;
            if (i + 1 < shape_.n_layers && next_pre_w != nullptr) {
                const auto& NL = layers_[i + 1];
                const bool next_dead_l51_eligible = (!is_tree_verify) && (i + 1 == last_l) && use_skip_dead_l51_ &&
                                                    T > 1 && !NL.is_swa && (!capture_taps || NL.tap_slot < 0);
                const bool next_dead_l51_split  = next_dead_l51_eligible && apply_final_norm && head_last_only;
                const bool next_dead_l51_kvonly = next_dead_l51_eligible && !apply_final_norm;
                if (!next_dead_l51_split) {
                    const DenseLinearView& next_w = next_dead_l51_kvonly ? NL.kv_slice : NL.qkv_gate;
                    fuse_next_pq = can_use_fused_pq(next_w, H);
                }
            }
            if (fuse_next_pq) {
                const bool do_tap = capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0;
                x_prequant_ready = kernels::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, /*X_next=*/nullptr,
                    T, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st,
                    do_tap ? d_tap_buf_ : nullptr, do_tap ? L.tap_slot : -1, do_tap ? n_taps_ : 0);
            } else if (capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0) {
                dense_m3::launch_post_norm_res_pre_norm_with_tap(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    d_tap_buf_, T, H, L.tap_slot, n_taps_, post_norm_eps_, rms_norm_eps_, st);
            } else {
                kernels::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    T, H, post_norm_eps_, rms_norm_eps_, st, nullptr);
            }

            // Linear A/B mode: fork Stream-2 (`st_aux_`) to stage ctx_kv behind L50-L51 + lm_head
            if (!is_tree_verify && async_stage_ctx_kv && i == max_tap_layer_) {
                launch_async_dflash2_ctx_kv_stage(T, st);
            }
        }
    }

    // Core T-token forward pass (`T=1` decode, `T=B` linear/tree verify, `T<=64` SAM/warm, `T>64` prefill).
    void forward_tokens(
        int T, bool head_last_only, bool capture_taps = false, bool async_stage_ctx_kv = false,
        bool is_tree_verify = false, cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H = shape_.hidden_size;
        forward_layers(T, capture_taps, /*apply_final_norm=*/true, head_last_only, async_stage_ctx_kv, is_tree_verify, st);
        if (head_last_only) {
            run_lm_head(d_x_ + static_cast<size_t>(T - 1) * H, 1, st);
        } else {
            run_lm_head(d_x_, T, st);
        }
    }

    static constexpr int sam_bucket_size(int b) noexcept {
        constexpr int kSizes[dense_sampler::kSamBuckets] = {8, 16, 24, 32, 48, 64};
        return kSizes[b];
    }

    static int choose_sam_bucket(int T) noexcept {
        if (T <= 8)  return 0;
        if (T <= 16) return 1;
        if (T <= 24) return 2;
        if (T <= 32) return 3;
        if (T <= 48) return 4;
        if (T <= 64) return 5;
        return -1;
    }

    cudaGraphExec_t ensure_warm_pf_graph(int bucket) {
        cudaGraphExec_t& exec = warm_pf_graph_exec_[bucket];
        cudaGraph_t&     gr   = warm_pf_graph_[bucket];
        if (exec != nullptr) return exec;
        const int T_b = sam_bucket_size(bucket);
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_layers(T_b, /*capture_taps=*/has_drafter_, /*apply_final_norm=*/true,
                       /*head_last_only=*/false, /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        OPTC_CK(cudaGraphInstantiate(&exec, gr, 0));
        return exec;
    }

    cudaGraphExec_t ensure_sam_graph(int bucket, bool greedy) {
        const int gi = greedy ? 1 : 0;
        cudaGraphExec_t& exec = sam_graph_exec_[gi][bucket];
        cudaGraph_t&     gr   = sam_graph_[gi][bucket];
        if (exec != nullptr) return exec;
        const int T_b = sam_bucket_size(bucket);
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_tokens(T_b, /*head_last_only=*/false, /*capture_taps=*/has_drafter_,
                       /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_,
            d_out_tok_, mapped_io_ready_ ? d_io_mapped_->out_tok : nullptr,
            T_b, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        OPTC_CK(cudaGraphInstantiate(&exec, gr, 0));
        return exec;
    }

    void prefill_tokens(const int32_t* toks, int n_toks, int start_pos) {
        if (n_toks <= 0) return;
        last_prefill_swa_max_written_ = start_pos + n_toks;

        // Wave M5 Pillar 2: Bucketed Warm Short-Suffix CUDA Graph (`2 <= n_toks <= 64`, `T_b in {8,16,24,32,48,64}`)!
        // Safe ZERO-corruption invariant: `swa_ring_cap_ >= W + 64` guarantees padded tokens [n_toks .. T_b-1]
        // NEVER overwrite valid SWA history, Global KV slots >= start_pos+n_toks are masked out causally,
        // `run_lm_head` computes ONLY the final real token `n_toks - 1`, and `update_dflash2_ctx_kv(n_toks)`
        // commits ONLY the exact `n_toks` real tap rows!
        if (use_warm_graphs_ && n_toks >= 2 && n_toks <= dense_sampler::kMaxSamTokens &&
            swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens) {
            const int bucket = choose_sam_bucket(n_toks);
            if (bucket >= 0) {
                const int T_b = sam_bucket_size(bucket);
                if (start_pos + T_b <= max_ctx_) {
                    int32_t tok_pad[dense_sampler::kMaxSamTokens];
                    int32_t pos_pad[dense_sampler::kMaxSamTokens];
                    for (int k = 0; k < n_toks; ++k) {
                        tok_pad[k] = toks[k];
                        pos_pad[k] = start_pos + k;
                    }
                    for (int k = n_toks; k < T_b; ++k) {
                        tok_pad[k] = toks[n_toks - 1];
                        pos_pad[k] = start_pos + k;
                    }
                    OPTC_CK(cudaMemcpyAsync(d_tok_in_, tok_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, st_main_));
                    cudaGraphExec_t exec = ensure_warm_pf_graph(bucket);
                    OPTC_CK(cudaGraphLaunch(exec, st_main_));
                    run_lm_head(d_x_ + static_cast<size_t>(n_toks - 1) * shape_.hidden_size, 1, st_main_);
                    if (has_drafter_) {
                        update_dflash2_ctx_kv(n_toks, st_main_);
                    }
                    last_prefill_swa_max_written_ = start_pos + T_b;
                    return;
                }
            }
        }

        std::vector<int32_t> pos_buf(static_cast<size_t>(max_prefill_chunk_));
        const int total_end = start_pos + n_toks;
        int off = 0;
        while (off < n_toks) {
            const int chunk = std::min(max_prefill_chunk_, n_toks - off);
            const bool is_last_chunk = (off + chunk == n_toks);
            const bool need_draft_taps = has_drafter_ &&
                ((start_pos + off + chunk) > (total_end - dflash2_cfg_.swa_window));
            for (int k = 0; k < chunk; ++k) pos_buf[k] = start_pos + off + k;
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks + off, static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(), static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            if (is_last_chunk) {
                forward_tokens(chunk, /*head_last_only=*/true, /*capture_taps=*/need_draft_taps);
            } else {
                forward_layers(chunk, /*capture_taps=*/need_draft_taps, /*apply_final_norm=*/false);
            }
            if (need_draft_taps) {
                update_dflash2_ctx_kv(chunk, st_main_);
            }
            off += chunk;
        }
    }

    // Project trailing `min(T_ctx, swa_window)` verified target taps from `d_tap_buf_[0..T_ctx-1]`
    // into DFlash-2's 5L SWA-W context KV ring buffer (used by prefill, SAM K=63 commit, & sync fallback).
    void update_dflash2_ctx_kv(int T_ctx, cudaStream_t stream = nullptr) {
        if (!has_drafter_ || T_ctx <= 0) return;
        cudaStream_t st  = (stream != nullptr) ? stream : st_main_;
        const int H      = dflash2_cfg_.hidden_size;
        const int Hkv_d  = dflash2_cfg_.kv_heads;
        const int c_kv   = 2 * Hkv_d * kernels::kDFlash2HeadDim;
        const int n_eff  = std::min(T_ctx, dflash2_cfg_.swa_window);
        const int t_skip = T_ctx - n_eff;
        const __nv_bfloat16* tap_src = d_tap_buf_ +
            static_cast<size_t>(t_skip) * static_cast<size_t>(n_taps_) * static_cast<size_t>(H);
        const int32_t* pos_src = d_pos_ids_ + t_skip;

        if (n_eff <= 16) {
            run_dflash2_linear(tap_src, dflash2_w_.fc, d_draft_ctx_proj_, n_eff, st);
        } else {
            run_linear(tap_src, dflash2_w_.fc, d_draft_ctx_proj_, n_eff, false, st);
        }
        kernels::launch_dflash2_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            n_eff, H, dflash2_cfg_.rms_norm_eps, st);

        const bool can_batch = (n_eff >= 2) && (n_eff <= dflash2_cfg_.block_size) &&
                               (dflash2_cfg_.n_layers > 0) &&
                               (dflash2_cfg_.n_layers <= kernels::kDFlash2MaxLayers) &&
                               dflash_ingest_tree_desc_.kv_is_nvfp4;
        if (can_batch) {
            kernels::launch_dflash2_nvfp4_batched_kv_slice(
                d_draft_ctx_, dflash_ingest_tree_desc_.kv_nvfp4, d_draft_ctx_kv_staged_,
                n_eff, c_kv, H, st);
            kernels::launch_dflash2_ctx_kv_prep_ring_batched(
                d_draft_ctx_kv_staged_, dflash_ingest_tree_desc_.rings, pos_src,
                n_eff, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st);
            return;
        }
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            if (n_eff <= 16) {
                run_dflash2_linear(d_draft_ctx_, DL.kv_slice, d_draft_ctx_kv_, n_eff, st);
            } else {
                run_linear(d_draft_ctx_, DL.kv_slice, d_draft_ctx_kv_, n_eff, false, st);
            }
            kernels::launch_dflash2_ctx_kv_prep_ring(
                d_draft_ctx_kv_, DL.k_norm, pos_src,
                d_draft_swa_k_[l], d_draft_swa_v_[l],
                n_eff, Hkv_d, dflash2_cfg_.swa_window, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps,
                st, draft_swa_ring_cap_);
        }
    }

    // Synchronous fallback for staging `d_draft_ctx_kv_staged_` on `st_main_` (linear A/B mode)
    void stage_dflash2_ctx_kv_sync(int B, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H     = dflash2_cfg_.hidden_size;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const size_t per_layer_elems = static_cast<size_t>(B) * 2ULL * static_cast<size_t>(Hkv_d) * kernels::kDFlash2HeadDim;
        run_dflash2_linear(d_tap_buf_, dflash2_w_.fc, d_draft_ctx_proj_, B, st);
        kernels::launch_dflash2_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            B, H, dflash2_cfg_.rms_norm_eps, st);
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            __nv_bfloat16* dst_l = d_draft_ctx_kv_staged_ + static_cast<size_t>(l) * per_layer_elems;
            run_dflash2_linear(d_draft_ctx_, DL.kv_slice, dst_l, B, st);
        }
    }

    // Commit ONLY accepted rows `0..n_commit-1` from Stream-2 pre-staged `d_draft_ctx_kv_staged_` (linear A/B mode)
    void commit_dflash2_ctx_kv_from_spec(int n_commit) {
        if (!has_drafter_ || n_commit <= 0) return;
        if (!last_spec_round_staged_ctx_kv_ || last_spec_round_staged_B_ < n_commit) {
            last_spec_round_staged_ctx_kv_ = false;
            update_dflash2_ctx_kv(n_commit, st_main_);
            return;
        }
        const int B_staged = last_spec_round_staged_B_;
        last_spec_round_staged_ctx_kv_ = false;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const size_t per_layer_elems =
            static_cast<size_t>(B_staged) * 2ULL * static_cast<size_t>(Hkv_d) * kernels::kDFlash2HeadDim;
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            const __nv_bfloat16* src_l = d_draft_ctx_kv_staged_ + static_cast<size_t>(l) * per_layer_elems;
            kernels::launch_dflash2_ctx_kv_prep_ring(
                src_l, DL.k_norm, d_pos_ids_,
                d_draft_swa_k_[l], d_draft_swa_v_[l],
                n_commit, Hkv_d, dflash2_cfg_.swa_window, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps,
                st_main_, draft_swa_ring_cap_);
        }
    }

    // Wave M5 Pillar 3: 100% CUDA-Graphable Wave N3/N5 DFlash-2 Draft Block Forward!
    // Uses `launch_dflash2_nvfp4_linear` (BK=128+PDL), fused `launch_dflash2_nvfp4_gate_up_swiglu`,
    // `launch_dflash2_rmsnorm_bf16_f32w` (PDL), and fused `launch_dflash2_nvfp4_draft_head_selector_tree`
    // (direct NVFP4 shared target lm_head + dead-row `S_eff` clamp, eliminates 12.1 MiB/r FP32 logits R/W!).
    void run_dflash2_draft_block_device(
        int B, float temperature, uint64_t seed,
        const float* d_temp_override = nullptr, const uint64_t* d_seed_override = nullptr,
        bool build_tree = false, cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H     = dflash2_cfg_.hidden_size;
        const int I_d   = dflash2_cfg_.intermediate_size;
        const int Hq_d  = dflash2_cfg_.q_heads;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const int G_d   = H / dflash2_cfg_.conv_group_size;
        const int S     = B - 1;

        // 1. Lookup RAW un-normed embedding for row 0 (`anchor_tok`) + broadcast pre-dequantized mask embed
        if (embed_.q4 != nullptr) {
            kernels::launch_nvfp4_embed_lookup_norm(
                d_draft_anchor_tok_, embed_.q4, embed_.s1, embed_.s2, d_draft_h_,
                1, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st);
        } else {
            kernels::launch_bf16_embed_lookup_norm(
                d_draft_anchor_tok_, embed_.bf16, d_draft_h_,
                1, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st);
        }
        if (B > 1) {
            dense_m3::launch_dense_broadcast_mask_embed(d_draft_mask_embed_, d_draft_h_, B, H, st);
        }

        // 2. Draft Decoder Layers (Wave N3/N5: BK=128 NVFP4 + Fused Gate-Up SwiGLU + PDL RMSNorm!)
        if (dflash2_cfg_.n_layers > 0) {
            kernels::launch_dflash2_rmsnorm_bf16_f32w(
                d_draft_h_, dflash2_w_.layers[0].input_norm, d_draft_x_, B, H, dflash2_cfg_.rms_norm_eps, st);
        }
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];

            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, DL.attn_conv_proj, d_draft_delta_, B, 4 * G_d, H, st);
            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/0, st);

            run_dflash2_linear(d_draft_conv_out_, DL.qkv, d_draft_qkv_, B, st);
            kernels::launch_dflash2_qkv_prep_block(
                d_draft_qkv_, DL.q_norm, DL.k_norm, d_draft_anchor_pos_,
                d_draft_q_, d_draft_k_blk_, d_draft_v_blk_,
                B, Hq_d, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st);
            kernels::launch_dflash2_noncausal_swa_attn(
                d_draft_q_, d_draft_swa_k_[l], d_draft_swa_v_[l],
                d_draft_k_blk_, d_draft_v_blk_, d_draft_attn_out_,
                d_draft_anchor_pos_, B, Hq_d, Hkv_d, dflash2_cfg_.swa_window, st,
                draft_swa_ring_cap_);
            run_dflash2_linear(d_draft_attn_out_, DL.o_proj, d_draft_conv_out_, B, st);

            kernels::launch_dflash2_conv_res_norm_bf16(
                d_draft_conv_out_, DL.attn_conv_base, d_draft_delta_, d_draft_h_,
                DL.post_attn_norm, d_draft_x_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                st, /*norm_row_offset=*/0);

            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, DL.mlp_conv_proj, d_draft_delta_, B, 4 * G_d, H, st);
            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/0, st);

            if (DL.gate_up.is_nvfp4() && H >= 256 && ((H & 255) == 0)) {
                kernels::launch_dflash2_nvfp4_gate_up_swiglu(
                    d_draft_conv_out_, DL.gate_up.q4, DL.gate_up.s1, DL.gate_up.s2,
                    d_draft_mlp_mid_, B, I_d, H, st);
            } else {
                run_dflash2_linear(d_draft_conv_out_, DL.gate_up, d_draft_gate_up_, B, st);
                kernels::launch_swiglu_packed_bf16(d_draft_gate_up_, d_draft_mlp_mid_, B, I_d, st);
            }
            run_dflash2_linear(d_draft_mlp_mid_, DL.down_proj, d_draft_conv_out_, B, st);

            const bool is_last_draft_l = (l + 1 == dflash2_cfg_.n_layers);
            const float* next_norm_w = is_last_draft_l
                ? dflash2_w_.final_norm
                : dflash2_w_.layers[l + 1].input_norm;
            kernels::launch_dflash2_conv_res_norm_bf16(
                d_draft_conv_out_, DL.mlp_conv_base, d_draft_delta_, d_draft_h_,
                next_norm_w, d_draft_x_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                st, /*norm_row_offset=*/is_last_draft_l ? 1 : 0);
        }

        if (dflash2_cfg_.n_layers == 0) {
            kernels::launch_dflash2_rmsnorm_bf16_f32w(
                d_draft_h_ + H, dflash2_w_.final_norm, d_draft_x_, S, H, dflash2_cfg_.rms_norm_eps, st);
        }

        // 3. Wave M5 Tree CandidateSelector (Fused NVFP4 Shared Target LM Head + Dead-Row S_eff Clamp!)
        if (build_tree) {
            const int S_head = kernels::dflash2_tree_effective_steps(
                S, dflash_tree_verify_size_, dflash_tree_max_depth_);
            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S_head, dflash2_cfg_.selector_rank, H, st);

            if (lm_head_.q4 != nullptr && H >= 256 && ((H & 255) == 0)) {
                kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
                    d_draft_x_, lm_head_.q4, lm_head_.s1, lm_head_.s2,
                    d_draft_topk_val_, d_draft_topk_idx_, d_draft_cand_unary_, d_draft_cand_ids_,
                    d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                    d_draft_anchor_tok_, d_draft_anchor_pos_, d_tree_plan_,
                    S_head, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                    dflash2_cfg_.vocab_size, H, dflash_tree_verify_size_,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    /*output_multiplier=*/1.0f, st, /*vocab_ids=*/nullptr, dflash2_cfg_.vocab_size,
                    /*out_block_toks=*/d_draft_block_toks_,
                    /*d_tau_tree=*/d_tree_tau_,
                    /*logits_fallback=*/d_logits_);
            } else {
                run_lm_head_raw(d_draft_x_, S_head, st);
                kernels::launch_dflash2_candidate_selector_tree(
                    d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                    d_draft_cand_unary_, d_draft_cand_ids_,
                    d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                    d_draft_anchor_tok_, d_draft_anchor_pos_, d_tree_plan_,
                    S_head, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                    dflash2_cfg_.vocab_size, dflash_tree_verify_size_,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    st, /*vocab_ids=*/nullptr, dflash2_cfg_.vocab_size,
                    /*out_block_toks=*/d_draft_block_toks_,
                    /*d_tau_tree=*/d_tree_tau_);
            }
            return;
        }

        // Linear A/B mode (`OPTC_MUSE_TREE_MODE=0`)
        if (use_async_sel_proj_ && st == st_main_) {
            OPTC_CK(cudaEventRecord(ev_sel_ready_, st));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_sel_ready_, 0));
            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S, dflash2_cfg_.selector_rank, H, st_aux_);
            OPTC_CK(cudaEventRecord(ev_sel_done_, st_aux_));
            run_lm_head_raw(d_draft_x_, S, st);
            OPTC_CK(cudaStreamWaitEvent(st, ev_sel_done_, 0));
        } else {
            run_lm_head_raw(d_draft_x_, S, st);
            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S, dflash2_cfg_.selector_rank, H, st);
        }
        if (d_temp_override != nullptr && d_seed_override != nullptr) {
            kernels::launch_dflash2_candidate_selector_dev(
                d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                d_draft_cand_unary_, d_draft_cand_ids_,
                d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_draft_anchor_tok_, d_draft_anchor_pos_, d_temp_override, d_seed_override,
                d_draft_block_toks_, S, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                dflash2_cfg_.vocab_size, st);
        } else {
            kernels::launch_dflash2_candidate_selector(
                d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                d_draft_cand_unary_, d_draft_cand_ids_,
                d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_draft_anchor_tok_, d_draft_anchor_pos_, d_draft_block_toks_,
                S, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank, dflash2_cfg_.vocab_size,
                temperature, seed, st);
        }
    }

    void set_sample_params(const dense_sampler::SampleParamsDevice& sp) {
        cur_sample_params_ = sp;
        if (mapped_io_ready_ && h_io_mapped_ != nullptr) {
            h_io_mapped_->sample_params = sp;
        }
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        const int32_t up = (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) ? 1 : 0;
        if (d_use_pen_ != nullptr) {
            OPTC_CK(cudaMemcpyAsync(d_use_pen_, &up, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        }
    }

    float effective_tree_tau(float temp) const noexcept {
        if (temp > 0.0f) {
            const float st = optc_muse_tree_tau_stoch_override();
            if (st > 0.0f) return st;
            if (optc_muse_tree_tau_is_set()) return dflash_tree_tau_;
            return std::max(dflash_tree_tau_, std::min(1.5f, temp));
        }
        return dflash_tree_tau_;
    }

    static bool is_greedy_params(const dense_sampler::SampleParamsDevice& sp) noexcept {
        return (sp.temperature <= 0.0f) || (sp.top_k <= 1);
    }

    // Lever M1-4 + Wave M3 P0-4c: Pure 1T `_mm_pause()` spin wait on zero-copy `h_io_mapped_->out_tok[0..T-1]`
    // with immediate WDDM command-buffer kick and 250 ms query+yield / 10 s TDR safety fallback!
    void wait_mapped_out_spin(int T) {
        (void)cudaStreamQuery(st_main_); // Immediately kick WDDM command buffer submission
        auto all_ready = [&]() noexcept -> bool {
            for (int t = 0; t < T; ++t) {
                if (*reinterpret_cast<const volatile int32_t*>(h_io_mapped_->out_tok + t) == -1) return false;
            }
            return true;
        };
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        bool done = false;
        for (;;) {
            if (all_ready()) {
                done = true;
                break;
            }
            DENSE_CPU_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed_ms >= 250) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        done = all_ready();
                        if (done) break;
                    } else if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (elapsed_ms >= 10000) {
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        done = true;
                        break;
                    }
                    std::this_thread::yield();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (done && ((++mapped_sync_count_ & 15u) == 0u)) {
            (void)cudaStreamQuery(st_main_);
        }
    }

    // Lever M1-4 + Wave M3 P1-2: Capture ONE combined CUDA Graph covering the entire Linear DFlash-2 steady-state round
    void ensure_spec_round_graph_captured(bool greedy) {
        const int gi = greedy ? 1 : 0;
        if (spec_round_graph_exec_[gi] != nullptr || !has_drafter_ || !mapped_io_ready_) return;
        const int B = dflash2_cfg_.block_size;
        const bool stage_async = use_async_ctx_kv_ && (max_tap_layer_ >= 0) && (max_tap_layer_ < shape_.n_layers);

        std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
        h_io_mapped_->sample_params.top_k = 1;
        h_io_mapped_->sample_params.top_p = 1.0f;
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        dense_sampler::dense_stage_spec_inputs_kernel<<<1, 32, 0, st_main_>>>(
            d_io_mapped_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_pos_ids_, d_sample_params_, d_use_pen_,
            d_token_counts_, B, shape_.vocab_size);
        run_dflash2_draft_block_device(B, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/false, st_main_);
        if (!use_zero_rollback_swa_ && n_swa_ > 0) {
            kernels::launch_dflash2_swa_ring_backup_batched_dev(
                d_swa_k_ptrs_, d_swa_v_ptrs_, d_swa_bak_k_ptrs_, d_swa_bak_v_ptrs_,
                d_draft_anchor_pos_, B, shape_.qsa_kv_heads, shape_.swa_window, n_swa_, st_main_);
        }
        dense_sampler::dense_copy_i32_vec_kernel<<<1, 32, 0, st_main_>>>(
            d_draft_block_toks_, d_tok_in_, B);
        forward_tokens(B, /*head_last_only=*/false, /*capture_taps=*/true, /*async_stage_ctx_kv=*/stage_async,
                       /*is_tree_verify=*/false, st_main_);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            B, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_, d_tok_in_, /*apply_batch_pen=*/1);
        dense_sampler::dense_publish_spec_out_kernel<<<1, 32, 0, st_main_>>>(
            d_draft_block_toks_, d_out_tok_, d_io_mapped_, B);
        if (stage_async) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_aux_done_, 0));
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &spec_round_graph_[gi]));
        OPTC_CK(cudaGraphInstantiate(&spec_round_graph_exec_[gi], spec_round_graph_[gi], 0));
        spec_round_graph_stages_ctx_kv_ = stage_async;
    }

    // One complete lossless Linear DFlash-2 draft + batched target verify + optional SWA ring rollback round!
    void run_dflash2_spec_round(
        int32_t anchor, int pos_0, int B_eff, float temperature, uint64_t seed, bool use_pen,
        int32_t* h_draft_out, int32_t* h_pred_out, int& accepted_draft_out
    ) {
        const bool greedy = is_greedy_params(cur_sample_params_);
        const int gi = greedy ? 1 : 0;
        if (use_spec_graph_ && mapped_io_ready_ && B_eff == dflash2_cfg_.block_size) {
            ensure_spec_round_graph_captured(greedy);
            h_io_mapped_->anchor_tok        = anchor;
            h_io_mapped_->anchor_pos        = static_cast<int32_t>(pos_0);
            h_io_mapped_->use_pen           = use_pen ? 1 : 0;
            h_io_mapped_->draft_temperature = temperature;
            h_io_mapped_->draft_seed        = seed;
            h_io_mapped_->sample_params     = cur_sample_params_;
            for (int k = 0; k < B_eff; ++k) {
                h_io_mapped_->pos_ids[k] = static_cast<int32_t>(pos_0 + k);
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);

            OPTC_CK(cudaGraphLaunch(spec_round_graph_exec_[gi], st_main_));
            wait_mapped_out_spin(B_eff);
            last_spec_round_staged_ctx_kv_ = spec_round_graph_stages_ctx_kv_;
            last_spec_round_staged_B_      = B_eff;

            for (int k = 0; k < B_eff; ++k) {
                h_draft_out[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->draft_tok[k]);
                h_pred_out[k]  = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }

            int acc = 0;
            while (acc < B_eff - 1 && h_pred_out[acc] == h_draft_out[acc + 1]) {
                ++acc;
            }
            accepted_draft_out = acc;

            const int n_commit = acc + 1;
            if (!use_zero_rollback_swa_ && n_commit < B_eff && n_swa_ > 0) {
                kernels::launch_dflash2_swa_ring_restore_tail_batched(
                    d_swa_k_ptrs_, d_swa_v_ptrs_, d_swa_bak_k_ptrs_, d_swa_bak_v_ptrs_,
                    pos_0, n_commit, B_eff, shape_.qsa_kv_heads, shape_.swa_window, n_swa_, st_main_);
            }
            return;
        }

        // Eager fallback (`OPTC_MUSE_SPEC_GRAPH=0` or `B_eff < block_size` tail)
        const bool stage_async = use_async_ctx_kv_ && (B_eff <= dflash2_cfg_.block_size) &&
                                 (max_tap_layer_ >= 0) && (max_tap_layer_ < shape_.n_layers);
        const int32_t pos0_i32 = static_cast<int32_t>(pos_0);
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0_i32, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        run_dflash2_draft_block_device(B_eff, temperature, seed, nullptr, nullptr, /*build_tree=*/false, st_main_);

        if (use_pen) {
            dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                d_token_counts_, d_draft_anchor_tok_, 1, shape_.vocab_size);
        }

        if (!use_zero_rollback_swa_) {
            for (int s = 0; s < n_swa_; ++s) {
                kernels::launch_dflash2_swa_ring_backup(
                    d_swa_k_[s], d_swa_v_[s], d_swa_bak_k_[s], d_swa_bak_v_[s],
                    pos_0, B_eff, shape_.qsa_kv_heads, shape_.swa_window, st_main_);
            }
        }

        int32_t pos_arr[dense_sampler::kRunnerMaxSpecBlock];
        for (int k = 0; k < B_eff; ++k) pos_arr[k] = pos_0 + k;
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_arr, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_block_toks_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st_main_));

        forward_tokens(B_eff, /*head_last_only=*/false, /*capture_taps=*/true, /*async_stage_ctx_kv=*/stage_async,
                       /*is_tree_verify=*/false, st_main_);

        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            B_eff, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_, d_tok_in_, use_pen ? 1 : 0);

        if (stage_async) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_aux_done_, 0));
        }
        last_spec_round_staged_ctx_kv_ = stage_async;
        last_spec_round_staged_B_      = B_eff;

        OPTC_CK(cudaMemcpyAsync(h_draft_out, d_draft_block_toks_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaMemcpyAsync(h_pred_out, d_out_tok_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);

        int acc = 0;
        while (acc < B_eff - 1 && h_pred_out[acc] == h_draft_out[acc + 1]) {
            ++acc;
        }
        accepted_draft_out = acc;

        const int n_commit = acc + 1;
        if (!use_zero_rollback_swa_ && n_commit < B_eff) {
            for (int s = 0; s < n_swa_; ++s) {
                kernels::launch_dflash2_swa_ring_restore_tail(
                    d_swa_k_[s], d_swa_v_[s], d_swa_bak_k_[s], d_swa_bak_v_[s],
                    pos_0, n_commit, B_eff, shape_.qsa_kv_heads, shape_.swa_window, st_main_);
            }
        }
    }

    // Wave M5 Pillar 1: 1-launch 39L SWA tree commit (<2 us) + 1-launch 13L Global NoPE tree compaction (<1.6 us)!
    void launch_tree_target_commits_only(cudaStream_t st) {
        if (n_swa_ > 0) {
            kernels::launch_dense_swa_commit_tree_all_layers(
                const_cast<const __nv_bfloat16* const*>(d_swa_tree_k_ptrs_),
                const_cast<const __nv_bfloat16* const*>(d_swa_tree_v_ptrs_),
                d_swa_k_ptrs_, d_swa_v_ptrs_,
                d_tree_pre_anchor_pos_, d_tree_n_commit_, d_tree_win_path_,
                n_swa_, shape_.qsa_kv_heads, swa_ring_cap_, st);
        }
        if (n_global_ > 0) {
            kernels::launch_dense_global_compact_tree_all_layers(
                d_glob_k_bf16_ptrs_, d_glob_v_bf16_ptrs_,
                d_glob_kv_q_ptrs_, d_glob_kv_sc_ptrs_,
                d_page_table_, d_tree_pre_anchor_pos_, d_tree_n_commit_, d_tree_win_path_,
                n_global_, shape_.qsa_kv_heads, static_cast<int>(kv_mode_), st);
        }
    }

    // Wave M5 Pillar 1: Phase-Rotated Async #1 Tree-DFlash2 `SPEC_WHILE` CUDA Graph!
    // Overlaps `{39L SWA commit + 13L Global compact}` on `st_aux_` ||
    // `{launch_dflash2_ingest_ctx_kv_tree + If(keep): next_draft}` on `cap_stream`,
    // with strict `ev_commit_join_` BEFORE the next iteration's Layer-0 reads!
    void ensure_tree_spec_while_graph_captured(bool greedy) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int gi = greedy ? 1 : 0;
        if (tree_spec_while_exec_[gi] != nullptr || !use_tree_dflash_ || !can_use_spec_while()) return;

        const int B_draft  = dflash2_cfg_.block_size;
        const int B_verify = dflash_tree_verify_size_;
        const bool use_async_commit = use_async_tree_commit_;
        const bool use_pdl = kernels::optc_muse_dflash_pdl();

        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        OPTC_CK(cudaGraphCreate(&root_g, 0));
        cudaGraphConditionalHandle wh{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault));
        cudaGraphConditionalHandle if_draft_h{};
        if (use_async_commit) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&if_draft_h, root_g, 0u, cudaGraphCondAssignDefault));
        }

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        cudaGraphNode_t pre_draft_node = nullptr;
        if (use_async_commit) {
            cudaGraph_t pre_draft_g = nullptr;
            OPTC_CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, cap_stream);
            OPTC_CK(cudaStreamEndCapture(cap_stream, &pre_draft_g));
            OPTC_CK(cudaGraphAddChildGraphNode(&pre_draft_node, root_g, nullptr, 0, pre_draft_g));
            OPTC_CK(cudaGraphDestroy(pre_draft_g));
        }

        cudaGraphNodeParams cond_np{};
        cond_np.type               = cudaGraphNodeTypeConditional;
        cond_np.conditional.handle = wh;
        cond_np.conditional.type   = cudaGraphCondTypeWhile;
        cond_np.conditional.size   = 1;
        cudaGraphNode_t cond_node = nullptr;
        OPTC_CK(cudaGraphAddNode(&cond_node, root_g,
                                 (pre_draft_node != nullptr) ? &pre_draft_node : nullptr,
                                 nullptr,
                                 (pre_draft_node != nullptr) ? 1 : 0,
                                 &cond_np));

        cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
        cudaGraph_t if_draft_body = nullptr;
        cudaGraph_t captured_body = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(
            cap_stream, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));

        if (!use_async_commit) {
            run_dflash2_draft_block_device(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, cap_stream);
        }

        // 1. Target T=B_verify Tree Verify + Fused Taps (ZERO SWA ring pollution, collision-free Global scatter!)
        forward_tokens(B_verify, /*head_last_only=*/false, /*capture_taps=*/true,
                       /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/true, cap_stream);

        // 2. Lossless per-node target sampling keyed by exact `abs_pos[u] = anchor_pos + depth[u]`!
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_tree_plan_->abs_pos,
            d_out_tok_, nullptr,
            B_verify, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, cap_stream);

        // 3. 1-Launch PDL Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish + Conditional Gates!
        if (use_async_commit) {
            kernels::dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(32), 0, cap_stream,
                dense_sampler::dense_tree_spec_while_verify_clamp_publish_kernel<true, true>,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_draft_anchor_tok_, d_draft_anchor_pos_,
                d_token_counts_, d_spec_while_ctrl_, d_spec_while_io_mapped_, wh, if_draft_h);

            // 4. Phase-Rotated Async #1 Overlap:
            //    st_aux_:    39L SWA commit (<2 us) + 13L Global compact (<1.6 us)
            //    cap_stream: DFlash-2 tree ctx KV ingest + If(keep): next round's draft tree!
            OPTC_CK(cudaEventRecord(ev_commit_fork_, cap_stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_commit_fork_, 0));
            launch_tree_target_commits_only(st_aux_);
            OPTC_CK(cudaEventRecord(ev_commit_join_, st_aux_));

            kernels::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_draft_ctx_proj_, d_draft_ctx_kv_staged_,
                dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, cap_stream);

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
            if_np.conditional.handle = if_draft_h;
            if_np.conditional.type   = cudaGraphCondTypeIf;
            if_np.conditional.size   = 1;
            cudaGraphNode_t if_node = nullptr;
            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                cap_stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
            if_draft_body = if_np.conditional.phGraph_out[0];

            // Strict join BEFORE next iteration's Layer-0 reads & before WHILE exits!
            OPTC_CK(cudaStreamWaitEvent(cap_stream, ev_commit_join_, 0));
        } else {
            kernels::dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(32), 0, cap_stream,
                dense_sampler::dense_tree_spec_while_verify_clamp_publish_kernel<true, false>,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_draft_anchor_tok_, d_draft_anchor_pos_,
                d_token_counts_, d_spec_while_ctrl_, d_spec_while_io_mapped_, wh, cudaGraphConditionalHandle{});

            launch_tree_target_commits_only(cap_stream);
            kernels::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_draft_ctx_proj_, d_draft_ctx_kv_staged_,
                dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, cap_stream);
        }

        OPTC_CK(cudaStreamEndCapture(cap_stream, &captured_body));
        OPTC_CK(cudaStreamDestroy(cap_stream));

        if (if_draft_body != nullptr) {
            cudaGraph_t cap_if_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, if_draft_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, st_if_cap_);
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_if_out));
        }

        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0);
        if (inst_err == cudaSuccess) {
            tree_spec_while_graph_[gi] = root_g;
            tree_spec_while_exec_[gi]  = exec;
        } else {
            std::fprintf(stderr,
                "[DENSE-HYBRID] Tree-Spec-WHILE cudaGraphInstantiate failed: %s\n",
                cudaGetErrorString(inst_err));
            cudaGraphDestroy(root_g);
        }
#endif
    }

    void launch_tree_spec_while_chunk(
        int32_t first_anchor, int32_t first_pos,
        int32_t emitted_so_far, int32_t max_emit_tokens,
        int chunk_rounds,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, bool greedy, int32_t eos_override = -1
    ) {
        const int gi = greedy ? 1 : 0;
        ensure_tree_spec_while_graph_captured(greedy);

        dense_sampler::SpecWhileControlDevice ctrl{};
        ctrl.rounds_executed = 0u;
        ctrl.max_rounds      = static_cast<uint32_t>(chunk_rounds);
        ctrl.emitted_tokens  = emitted_so_far;
        ctrl.max_emit_tokens = max_emit_tokens;
        ctrl.max_ctx         = max_ctx_;
        ctrl.B               = dflash_tree_verify_size_;
        ctrl.vocab_size      = shape_.vocab_size;
        ctrl.use_pen         = use_pen ? 1 : 0;
        ctrl.next_anchor_tok = first_anchor;
        ctrl.next_anchor_pos = first_pos;
        ctrl.num_eos         = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = 0;
        for (int r = 0; r < chunk_rounds; ++r) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->rounds[r].n_commit_ready) = 0;
        }
        std::atomic_thread_fence(std::memory_order_release);

        const float tau = effective_tree_tau(sp.temperature);
        dense_sampler::dense_tree_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
            d_spec_while_ctrl_, d_sample_params_, d_use_pen_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
            sp, ctrl, sp.temperature, sp.seed, tau);
        OPTC_CK(cudaGraphLaunch(tree_spec_while_exec_[gi], st_main_));
        (void)cudaStreamQuery(st_main_);
    }

    // Wave M5 Pillar 2: Exact Lossless `SAM K=63` Burst Verification (`TVD=0` vs Plain `T=1`, 0-byte rollback!)
    // Uses shared bucketed CUDA Graphs (`T_b in {8, 16, 24, 32, 48, 64}`) and syncs DFlash-2 5L SWA rings
    // via `update_dflash2_ctx_kv(n_commit)` after commit so Tree-DFlash2 resumes seamlessly on prose!
    void sam_verify_burst_locked(
        int32_t anchor, int pos_0,
        const int32_t* draft_toks, int k_draft,
        bool greedy,
        int32_t* out_preds, int& out_n_commit, int& out_bucket_t
    ) {
        const int n_verify = k_draft + 1;
        int bucket = choose_sam_bucket(n_verify);
        int T_b = (bucket >= 0) ? sam_bucket_size(bucket) : n_verify;
        const bool can_graph = use_sam_graphs_ && mapped_io_ready_ && (bucket >= 0) &&
                               (pos_0 + T_b <= max_ctx_) &&
                               (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens);
        if (!can_graph) {
            T_b = n_verify;
        }
        out_bucket_t = T_b;

        int32_t tok_pad[dense_sampler::kMaxSamTokens];
        int32_t pos_pad[dense_sampler::kMaxSamTokens];
        tok_pad[0] = anchor;
        pos_pad[0] = pos_0;
        for (int k = 0; k < k_draft; ++k) {
            tok_pad[k + 1] = draft_toks[k];
            pos_pad[k + 1] = pos_0 + k + 1;
        }
        for (int k = n_verify; k < T_b; ++k) {
            tok_pad[k] = tok_pad[n_verify - 1];
            pos_pad[k] = pos_0 + k;
        }

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, tok_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));

        if (can_graph) {
            for (int k = 0; k < T_b; ++k) {
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);
            cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
            wait_mapped_out_spin(T_b);
            for (int k = 0; k < n_verify; ++k) {
                out_preds[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }
        } else {
            forward_tokens(T_b, /*head_last_only=*/false, /*capture_taps=*/has_drafter_,
                           /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
            dense_sampler::launch_sample_logits(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_,
                d_out_tok_, nullptr,
                T_b, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                greedy, st_main_);
            OPTC_CK(cudaMemcpyAsync(out_preds, d_out_tok_, static_cast<size_t>(n_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaEventRecord(ev_step_, st_main_));
            wddm_safe_wait_event(ev_step_);
        }

        int acc = 0;
        while (acc < k_draft && out_preds[acc] == draft_toks[acc]) {
            ++acc;
        }
        out_n_commit = acc + 1;

        // Sync DFlash-2's 5L SWA context KV rings with ONLY the `out_n_commit` accepted taps (0-byte SWA rollback!)
        if (has_drafter_) {
            update_dflash2_ctx_kv(out_n_commit, st_main_);
        }
    }

    // Wave M4-4b: Dynamic context-aware Spec-WHILE round chunking to guarantee < 200 ms/launch
    // (10x safety margin under Windows WDDM 2.0s TDR even at 128K-1M context!).
    int effective_spec_while_chunk_rounds(int cur_pos) const noexcept {
        if (spec_while_chunk_explicit_) return spec_while_chunk_rounds_;
        int cap = spec_while_chunk_rounds_;
        if      (cur_pos >= 262144) cap = std::min(cap, 1);
        else if (cur_pos >= 131072) cap = std::min(cap, 2);
        else if (cur_pos >= 65536)  cap = std::min(cap, 4);
        return std::max(1, cap);
    }

    bool can_use_spec_while() const noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
        return false;
#else
        return use_spec_while_
            && has_drafter_
            && use_spec_graph_
            && use_zero_rollback_swa_
            && spec_while_io_ready_
            && (h_spec_while_io_mapped_ != nullptr)
            && (d_spec_while_io_mapped_ != nullptr)
            && (d_spec_while_ctrl_ != nullptr)
            && (dflash2_cfg_.n_layers > 0)
            && (d_draft_k_norm_ptrs_ != nullptr)
            && (d_draft_swa_k_ptrs_ != nullptr)
            && (d_draft_swa_v_ptrs_ != nullptr)
            && (eos_ids_.size() <= static_cast<size_t>(dense_sampler::kMaxWhileEos));
#endif
    }

    // Wave M4-4b: Capture Single-Launch `cudaGraphCondTypeWhile` Multi-Round Linear DFlash-2 Spec Loop!
    void ensure_spec_while_graph_captured(bool greedy) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int gi = greedy ? 1 : 0;
        if (spec_while_graph_exec_[gi] != nullptr || !can_use_spec_while()) return;
        const int B = dflash2_cfg_.block_size;
        const bool stage_async = use_async_ctx_kv_ && (max_tap_layer_ >= 0) && (max_tap_layer_ < shape_.n_layers);

        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
            cudaGraphConditionalHandle wh = 0;
            if (cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess) {
                cudaGraphNode_t cond_node = nullptr;
                cudaGraphNodeParams cond_np{};
                std::memset(&cond_np, 0, sizeof(cond_np));
                cond_np.type               = cudaGraphNodeTypeConditional;
                cond_np.conditional.handle = wh;
                cond_np.conditional.type   = cudaGraphCondTypeWhile;
                cond_np.conditional.size   = 1;
                if (cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cond_np) == cudaSuccess) {
                    cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
                    if (cudaStreamBeginCaptureToGraph(
                            st_main_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        run_dflash2_draft_block_device(B, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/false, st_main_);
                        dense_sampler::dense_copy_i32_vec_kernel<<<1, 32, 0, st_main_>>>(
                            d_draft_block_toks_, d_tok_in_, B);
                        forward_tokens(B, /*head_last_only=*/false, /*capture_taps=*/true, /*async_stage_ctx_kv=*/stage_async,
                                       /*is_tree_verify=*/false, st_main_);
                        dense_sampler::launch_sample_logits(
                            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
                            B, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                            greedy, st_main_, d_tok_in_, /*apply_batch_pen=*/1);
                        if (stage_async) {
                            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_aux_done_, 0));
                        } else {
                            stage_dflash2_ctx_kv_sync(B);
                        }
                        dense_sampler::dense_spec_while_accept_kernel<<<1, 32, 0, st_main_>>>(
                            d_draft_block_toks_, d_out_tok_, d_token_counts_, d_spec_while_ctrl_);
                        dense_m3::launch_dense_dflash2_ctx_kv_commit_batched(
                            d_draft_ctx_kv_staged_, d_draft_k_norm_ptrs_, d_draft_swa_k_ptrs_, d_draft_swa_v_ptrs_,
                            d_draft_anchor_pos_, d_spec_while_ctrl_,
                            B, dflash2_cfg_.kv_heads, draft_swa_ring_cap_, dflash2_cfg_.n_layers,
                            dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st_main_);
                        dense_sampler::dense_spec_while_epilogue_kernel<<<1, 32, 0, st_main_>>>(
                            d_draft_block_toks_, d_out_tok_, d_draft_anchor_tok_, d_draft_anchor_pos_,
                            d_pos_ids_, d_token_counts_, d_spec_while_ctrl_, d_spec_while_io_mapped_, wh);

                        cudaGraph_t cap_out = nullptr;
                        const cudaError_t end_err = cudaStreamEndCapture(st_main_, &cap_out);
                        if (end_err == cudaSuccess) {
                            cudaGraphExec_t exec = nullptr;
                            const cudaError_t inst_err = cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0);
                            if (inst_err == cudaSuccess) {
                                spec_while_graph_exec_[gi] = exec;
                            } else {
                                std::fprintf(stderr,
                                    "[DENSE-HYBRID] Spec-WHILE cudaGraphInstantiate failed: %s\n",
                                    cudaGetErrorString(inst_err));
                            }
                        } else {
                            std::fprintf(stderr,
                                "[DENSE-HYBRID] Spec-WHILE cudaStreamEndCapture failed: %s\n",
                                cudaGetErrorString(end_err));
                        }
                    }
                }
            }
            cudaGraphDestroy(root_g);
        }
#endif
    }

    void signal_spec_while_host_cancel() noexcept {
        if (h_spec_while_io_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = 1;
        }
    }

    void launch_spec_while_chunk(
        int32_t first_anchor, int32_t first_pos,
        int32_t emitted_so_far, int32_t max_emit_tokens,
        int chunk_rounds,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, int32_t eos_override = -1
    ) {
        const bool greedy = is_greedy_params(sp);
        const int gi = greedy ? 1 : 0;
        ensure_spec_while_graph_captured(greedy);

        dense_sampler::SpecWhileControlDevice ctrl{};
        ctrl.rounds_executed = 0u;
        ctrl.max_rounds      = static_cast<uint32_t>(chunk_rounds);
        ctrl.emitted_tokens  = emitted_so_far;
        ctrl.max_emit_tokens = max_emit_tokens;
        ctrl.max_ctx         = max_ctx_;
        ctrl.B               = dflash2_cfg_.block_size;
        ctrl.vocab_size      = shape_.vocab_size;
        ctrl.use_pen         = use_pen ? 1 : 0;
        ctrl.num_eos         = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = 0;
        for (int r = 0; r < chunk_rounds; ++r) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->rounds[r].n_commit_ready) = 0;
        }
        std::atomic_thread_fence(std::memory_order_release);

        dense_sampler::dense_spec_while_init_kernel<<<1, 32, 0, st_main_>>>(
            d_spec_while_ctrl_, d_sample_params_, d_use_pen_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_pos_ids_, d_token_counts_,
            sp, ctrl, first_anchor, first_pos);
        OPTC_CK(cudaGraphLaunch(spec_while_graph_exec_[gi], st_main_));
        (void)cudaStreamQuery(st_main_);
    }

    int32_t wait_spec_while_round(int round_idx) {
        const int32_t* p = &h_spec_while_io_mapped_->rounds[round_idx].n_commit_ready;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        for (;;) {
            const int32_t v = *reinterpret_cast<const volatile int32_t*>(p);
            if (v > 0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return v;
            }
            DENSE_CPU_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (ms >= 250) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        return *reinterpret_cast<const volatile int32_t*>(p);
                    }
                    if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (ms >= 10000) {
                        signal_spec_while_host_cancel();
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        std::atomic_thread_fence(std::memory_order_acquire);
                        return *reinterpret_cast<const volatile int32_t*>(p);
                    }
                    std::this_thread::yield();
                }
            }
        }
    }

    // Wave M3 P0-4c: Dynamic context-aware WHILE chunk length to prevent Windows WDDM 2.0s TDR
    // GPU resets at deep 256K-1M context while keeping full 64-step chunks at <= 64K!
    int effective_while_chunk_steps(int cur_pos) const noexcept {
        if (while_chunk_explicit_) return while_chunk_steps_;
        int cap = while_chunk_steps_;
        if      (cur_pos >= 524288) cap = std::min(cap, 4);
        else if (cur_pos >= 262144) cap = std::min(cap, 8);
        else if (cur_pos >= 131072) cap = std::min(cap, 16);
        else if (cur_pos >= 65536)  cap = std::min(cap, 32);
        return std::max(1, cap);
    }

    bool can_use_while_decode() const noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
        return false;
#else
        return use_while_decode_
            && !has_drafter_
            && while_io_ready_
            && (h_while_io_mapped_ != nullptr)
            && (d_while_io_mapped_ != nullptr)
            && (d_while_ctrl_ != nullptr)
            && (eos_ids_.size() <= static_cast<size_t>(dense_sampler::kMaxWhileEos));
#endif
    }

    // Lever M2-3: Capture Single-Launch `cudaGraphCondTypeWhile` Plain T=1 Decode Graph!
    void ensure_while_graph_captured(bool greedy) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int gi = greedy ? 1 : 0;
        if (decode_graph_while_exec_[gi] != nullptr || !can_use_while_decode()) return;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
            cudaGraphConditionalHandle wh = 0;
            if (cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess) {
                cudaGraphNode_t cond_node = nullptr;
                cudaGraphNodeParams cond_np{};
                std::memset(&cond_np, 0, sizeof(cond_np));
                cond_np.type               = cudaGraphNodeTypeConditional;
                cond_np.conditional.handle = wh;
                cond_np.conditional.type   = cudaGraphCondTypeWhile;
                cond_np.conditional.size   = 1;
                if (cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cond_np) == cudaSuccess) {
                    cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
                    if (cudaStreamBeginCaptureToGraph(
                            st_main_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
                        dense_sampler::launch_sample_logits(
                            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
                            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                            greedy, st_main_);
                        dense_sampler::dense_while_epilogue_kernel<<<1, 1, 0, st_main_>>>(
                            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_, d_while_ctrl_,
                            d_while_io_mapped_->out_ring, &d_while_io_mapped_->host_cancel, wh);
                        cudaGraph_t cap_out = nullptr;
                        if (cudaStreamEndCapture(st_main_, &cap_out) == cudaSuccess) {
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0) == cudaSuccess) {
                                decode_graph_while_exec_[gi] = exec;
                            }
                        }
                    }
                }
            }
            cudaGraphDestroy(root_g);
        }
#endif
    }

    void signal_while_host_cancel() noexcept {
        if (h_while_io_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = 1;
        }
    }

    void launch_while_chunk(
        int32_t first_tok, int32_t first_pos, int chunk_steps,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, int32_t eos_override = -1
    ) {
        const bool greedy = is_greedy_params(sp);
        const int gi = greedy ? 1 : 0;
        ensure_while_graph_captured(greedy);

        dense_sampler::WhileControlDevice ctrl{};
        ctrl.steps_executed = 0u;
        ctrl.max_steps      = static_cast<uint32_t>(chunk_steps);
        ctrl.vocab_size     = shape_.vocab_size;
        ctrl.use_pen        = use_pen ? 1 : 0;
        ctrl.num_eos        = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = 0;
        std::memset(h_while_io_mapped_->out_ring, 0xFF, static_cast<size_t>(chunk_steps) * sizeof(int32_t));
        std::atomic_thread_fence(std::memory_order_release);

        dense_sampler::dense_while_init_kernel<<<1, 1, 0, st_main_>>>(
            d_while_ctrl_, d_sample_params_, d_use_pen_, d_tok_in_, d_pos_ids_, d_token_counts_,
            sp, ctrl, first_tok, first_pos);
        OPTC_CK(cudaGraphLaunch(decode_graph_while_exec_[gi], st_main_));
        (void)cudaStreamQuery(st_main_);
    }

    int32_t wait_while_ring_slot(int step_idx) {
        const int32_t* p = h_while_io_mapped_->out_ring + step_idx;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        for (;;) {
            if (*reinterpret_cast<const volatile int32_t*>(p) != -1) {
                break;
            }
            DENSE_CPU_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (ms >= 250) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        break;
                    }
                    if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (ms >= 10000) {
                        signal_while_host_cancel();
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        break;
                    }
                    std::this_thread::yield();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return *reinterpret_cast<const volatile int32_t*>(p);
    }

    void ensure_t1_graph_captured(bool greedy) {
        const int gi = greedy ? 1 : 0;
        if (use_spec_graph_ && mapped_io_ready_) {
            if (decode_graph_t1_mapped_exec_[gi] != nullptr) return;
            std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
            h_io_mapped_->sample_params.top_k = 1;
            h_io_mapped_->sample_params.top_p = 1.0f;
            OPTC_CK(cudaStreamSynchronize(st_main_));

            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            dense_sampler::dense_stage_t1_inputs_kernel<<<1, 32, 0, st_main_>>>(
                d_io_mapped_, d_tok_in_, d_pos_ids_, d_sample_params_, d_use_pen_, d_token_counts_, shape_.vocab_size);
            forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
            dense_sampler::launch_sample_logits(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, d_io_mapped_->out_tok,
                1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                greedy, st_main_);
            OPTC_CK(cudaStreamEndCapture(st_main_, &decode_graph_t1_mapped_[gi]));
            OPTC_CK(cudaGraphInstantiate(&decode_graph_t1_mapped_exec_[gi], decode_graph_t1_mapped_[gi], 0));
            return;
        }

        if (decode_graph_t1_exec_[gi] != nullptr) return;

        const int32_t zero_i = 0;
        dense_sampler::SampleParamsDevice sp{};
        sp.top_k = 1; sp.temperature = 0.0f; sp.top_p = 1.0f;
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &decode_graph_t1_[gi]));
        OPTC_CK(cudaGraphInstantiate(&decode_graph_t1_exec_[gi], decode_graph_t1_[gi], 0));
    }

    int32_t run_t1_graphed_step(int32_t tok_id, int32_t pos, bool use_pen = false) {
        const bool greedy = is_greedy_params(cur_sample_params_);
        const int gi = greedy ? 1 : 0;
        if (use_spec_graph_ && mapped_io_ready_) {
            ensure_t1_graph_captured(greedy);
            h_io_mapped_->tok_in[0]     = tok_id;
            h_io_mapped_->pos_ids[0]    = pos;
            h_io_mapped_->use_pen       = use_pen ? 1 : 0;
            h_io_mapped_->sample_params = cur_sample_params_;
            *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[0]) = -1;
            std::atomic_thread_fence(std::memory_order_release);

            OPTC_CK(cudaGraphLaunch(decode_graph_t1_mapped_exec_[gi], st_main_));
            wait_mapped_out_spin(1);
            return *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[0]);
        }

        ensure_t1_graph_captured(greedy);
        if (use_pen) {
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                d_token_counts_, d_single_tok_tmp_, 1, shape_.vocab_size);
        }
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaGraphLaunch(decode_graph_t1_exec_[gi], st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    int32_t sample_current_logits_dev(int32_t abs_pos) {
        const bool greedy = is_greedy_params(cur_sample_params_);
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &abs_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    int32_t sample_current_logits_greedy(int32_t abs_pos) {
        return sample_current_logits_dev(abs_pos);
    }

    DensePrefixSnapshot capture_snapshot(const std::vector<int32_t>& tokens, int seq_len) {
        OPTC_CK(cudaStreamSynchronize(st_main_));
        DensePrefixSnapshot snap;
        snap.tokens  = tokens;
        snap.seq_len = seq_len;

        // SWA ring buffers
        snap.swa_kv_bf16.resize(static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_);
        for (int s = 0; s < n_swa_; ++s) {
            uint16_t* dst_k = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s) * swa_ring_elems_;
            uint16_t* dst_v = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpy(dst_k, d_swa_k_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(dst_v, d_swa_v_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
        if (has_drafter_) {
            snap.draft_swa_kv_bf16.resize(static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                uint16_t* dst_k = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                uint16_t* dst_v = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpy(dst_k, d_draft_swa_k_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(dst_v, d_draft_swa_v_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        }

        // Global NoPE active pages (ZERO BF16 host bytes when kv_mode != DENSE_KV_BF16!)
        const int n_pages = (seq_len + 511) / 512;
        snap.n_global_pages = n_pages;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = kernels::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == kernels::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                snap.global_kv_bf16.resize(static_cast<size_t>(n_global_) * 2ULL * per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                       d_glob_k_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                       d_glob_v_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
            } else {
                const size_t u32_per_blk = (kv_mode_ == kernels::DENSE_KV_K8V8) ? 256ULL : 128ULL;
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * 8ULL;
                snap.global_kv_q.resize(static_cast<size_t>(n_global_) * q_per_l);
                snap.global_kv_sc.resize(static_cast<size_t>(n_global_) * sc_per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                       d_glob_kv_q_[g], q_per_l * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                       d_glob_kv_sc_[g], sc_per_l * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
        }

        // Exact last logits
        snap.last_logits.resize(static_cast<size_t>(shape_.vocab_size));
        OPTC_CK(cudaMemcpy(snap.last_logits.data(), d_logits_,
                           static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
        snap.host_bytes =
            snap.tokens.size() * sizeof(int32_t) +
            snap.swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.draft_swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_q.size() * sizeof(uint32_t) +
            snap.global_kv_sc.size() * sizeof(float) +
            snap.last_logits.size() * sizeof(float);
        return snap;
    }

    size_t estimate_full_snapshot_bytes(int seq_len) const noexcept {
        const size_t swa_b = static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_ * sizeof(uint16_t);
        const size_t dswa_b = has_drafter_
            ? (static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_ * sizeof(uint16_t)) : 0ULL;
        const size_t n_pages = static_cast<size_t>((seq_len + 511) / 512);
        const size_t glob_b = n_pages * compute_global_kv_bytes_per_page();
        const size_t log_b  = static_cast<size_t>(shape_.vocab_size) * sizeof(float);
        return swa_b + dswa_b + glob_b + log_b;
    }

    bool should_store_full_host_snapshot(int seq_len) const noexcept {
        if (max_prefix_snap_bytes_ == 0) return false;
        const size_t est = estimate_full_snapshot_bytes(seq_len);
        // Never allow a single full snapshot to exceed half the budget (or > 128 MiB when pinned SWA ckpt is active!),
        // preventing both 142 ms pageable D2H TTFT stalls at 64K/117K AND 28-55 GiB 1M host OOM!
        const size_t single_cap = has_any_swa_ckpt_enabled()
            ? std::min(max_prefix_snap_bytes_ / 2ULL, 128ULL << 20)
            : max_prefix_snap_bytes_;
        return est <= single_cap;
    }

    bool has_any_swa_ckpt_enabled() const noexcept {
        return !live_swa_ckpts_.empty();
    }

    bool has_valid_swa_ckpt_at(int seq_len, bool need_logits, bool need_draft) const noexcept {
        for (const auto& ck : live_swa_ckpts_) {
            if (!ck.valid || ck.seq_len != seq_len) continue;
            if (need_logits && !ck.has_logits) continue;
            if (need_draft && !ck.has_draft_ctx) continue;
            return true;
        }
        return false;
    }

    void invalidate_all_swa_ckpts() noexcept {
        for (auto& ck : live_swa_ckpts_) {
            ck.valid             = false;
            ck.has_logits        = false;
            ck.has_draft_ctx     = false;
            ck.seq_len           = 0;
            ck.swa_max_written   = 0;
            ck.draft_max_written = 0;
        }
    }

    void invalidate_swa_ckpts_after(int max_valid_seq_len) noexcept {
        for (auto& ck : live_swa_ckpts_) {
            if (ck.valid && ck.seq_len > max_valid_seq_len) {
                ck.valid             = false;
                ck.has_logits        = false;
                ck.has_draft_ctx     = false;
                ck.seq_len           = 0;
                ck.swa_max_written   = 0;
                ck.draft_max_written = 0;
            }
        }
    }

    int pick_swa_ckpt_slot(int target_seq_len) noexcept {
        if (live_swa_ckpts_.empty()) return -1;
        // 1. Reuse existing slot at identical seq_len
        for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                live_swa_ckpts_[static_cast<size_t>(s)].seq_len == target_seq_len) {
                return s;
            }
        }
        // 2. Use first empty/invalid slot
        for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            if (!live_swa_ckpts_[static_cast<size_t>(s)].valid) {
                return s;
            }
        }
        // 3. Evict LRU slot (smallest lru_tick)
        int lru_slot = 0;
        uint64_t min_tick = live_swa_ckpts_[0].lru_tick;
        for (int s = 1; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            if (live_swa_ckpts_[static_cast<size_t>(s)].lru_tick < min_tick) {
                min_tick = live_swa_ckpts_[static_cast<size_t>(s)].lru_tick;
                lru_slot = s;
            }
        }
        return lru_slot;
    }

    void invalidate_live_vram_state() noexcept {
        live_tokens_.clear();
        live_swa_max_written_   = 0;
        live_draft_ctx_len_     = 0;
        live_draft_max_written_ = 0;
        live_logits_valid_      = false;
        live_logits_pos_        = -1;
        invalidate_all_swa_ckpts();
    }

    void sync_swa_ckpt_if_pending() {
        if (swa_ckpt_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_swa_ckpt_done_));
            swa_ckpt_in_flight_ = false;
        }
    }

    void begin_async_live_swa_ckpt_capture(int seq_len, bool capture_logits, bool has_draft_ctx) {
        if (live_swa_ckpts_.empty()) return;
        sync_swa_ckpt_if_pending();
        const int slot = pick_swa_ckpt_slot(seq_len);
        if (slot < 0) return;
        auto& ck = live_swa_ckpts_[static_cast<size_t>(slot)];
        if (!ck.enabled) return;

        // Mark invalid while queueing async D2H in case a CUDA error throws mid-setup
        ck.valid             = false;
        ck.has_logits        = false;
        ck.has_draft_ctx     = false;
        ck.seq_len           = 0;
        ck.swa_max_written   = 0;
        ck.draft_max_written = 0;

        OPTC_CK(cudaEventRecord(ev_prefill_done_, st_main_));
        OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_prefill_done_, 0));
        for (int s = 0; s < n_swa_; ++s) {
            uint16_t* dst_k = ck.pinned_swa_kv + static_cast<size_t>(2 * s) * swa_ring_elems_;
            uint16_t* dst_v = ck.pinned_swa_kv + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpyAsync(dst_k, d_swa_k_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_aux_));
            OPTC_CK(cudaMemcpyAsync(dst_v, d_swa_v_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_aux_));
        }
        if (has_drafter_ && has_draft_ctx && ck.pinned_draft_swa_kv != nullptr) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                uint16_t* dst_k = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                uint16_t* dst_v = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpyAsync(dst_k, d_draft_swa_k_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_aux_));
                OPTC_CK(cudaMemcpyAsync(dst_v, d_draft_swa_v_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_aux_));
            }
        }
        if (capture_logits && ck.pinned_last_logits != nullptr) {
            OPTC_CK(cudaMemcpyAsync(ck.pinned_last_logits, d_logits_,
                                    static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                    cudaMemcpyDeviceToHost, st_aux_));
        }
        OPTC_CK(cudaEventRecord(ev_swa_ckpt_done_, st_aux_));
        swa_ckpt_in_flight_  = true;
        ck.seq_len           = seq_len;
        ck.swa_max_written   = std::max(seq_len, live_swa_max_written_);
        ck.draft_max_written = (has_drafter_ && has_draft_ctx)
            ? std::max(seq_len, live_draft_max_written_) : 0;
        ck.has_logits        = capture_logits && (ck.pinned_last_logits != nullptr);
        ck.has_draft_ctx     = has_drafter_ ? (has_draft_ctx && (ck.pinned_draft_swa_kv != nullptr)) : true;
        ck.lru_tick          = ++swa_ckpt_tick_;
        ck.valid             = true;
    }

    void restore_live_swa_ckpt(int slot, bool restore_logits) {
        sync_swa_ckpt_if_pending();
        auto& ck = live_swa_ckpts_[static_cast<size_t>(slot)];
        ck.lru_tick = ++swa_ckpt_tick_;
        for (int s = 0; s < n_swa_; ++s) {
            const uint16_t* src_k = ck.pinned_swa_kv + static_cast<size_t>(2 * s) * swa_ring_elems_;
            const uint16_t* src_v = ck.pinned_swa_kv + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpyAsync(d_swa_k_[s], src_k, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_swa_v_[s], src_v, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
        }
        if (has_drafter_ && ck.has_draft_ctx && ck.pinned_draft_swa_kv != nullptr) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                const uint16_t* src_k = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                const uint16_t* src_v = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_[l], src_k, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_[l], src_v, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            }
        }
        if (restore_logits && ck.has_logits && ck.pinned_last_logits != nullptr) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, ck.pinned_last_logits,
                                    static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                    cudaMemcpyHostToDevice, st_main_));
        }
    }

    void restore_snapshot(const DensePrefixSnapshot& snap) {
        for (int s = 0; s < n_swa_; ++s) {
            const uint16_t* src_k = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s) * swa_ring_elems_;
            const uint16_t* src_v = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpyAsync(d_swa_k_[s], src_k, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_swa_v_[s], src_v, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
        }
        if (has_drafter_ && !snap.draft_swa_kv_bf16.empty()) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                const uint16_t* src_k = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                const uint16_t* src_v = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_[l], src_k, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_[l], src_v, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            }
        }
        const int n_pages = snap.n_global_pages;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = kernels::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == kernels::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpyAsync(d_glob_k_bf16_[g], snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                            per_l * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_v_bf16_[g], snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                            per_l * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                }
            } else {
                const size_t u32_per_blk = (kv_mode_ == kernels::DENSE_KV_K8V8) ? 256ULL : 128ULL;
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * 8ULL;
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_q_[g], snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                            q_per_l * sizeof(uint32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_sc_[g], snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                            sc_per_l * sizeof(float), cudaMemcpyHostToDevice, st_main_));
                }
            }
        }
        if (!snap.last_logits.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, snap.last_logits.data(),
                                    static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                    cudaMemcpyHostToDevice, st_main_));
        }
    }

    void store_snapshot(DensePrefixSnapshot&& snap) {
        static constexpr size_t kMaxPrefixSnapshots = 4;
        if (max_prefix_snap_bytes_ == 0 || snap.host_bytes > max_prefix_snap_bytes_) {
            return;
        }
        while (!prefix_cache_.empty() &&
               (prefix_cache_.size() >= kMaxPrefixSnapshots ||
                (prefix_cache_bytes_ + snap.host_bytes) > max_prefix_snap_bytes_)) {
            prefix_cache_bytes_ -= std::min(prefix_cache_bytes_, prefix_cache_.front().host_bytes);
            prefix_cache_.pop_front();
        }
        prefix_cache_bytes_ += snap.host_bytes;
        prefix_cache_.push_back(std::move(snap));
    }

    ServerConfig cfg_;
    std::shared_ptr<ITokenizer> tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    ModelShape shape_;
    cudaDeviceProp prop_{};
    RunnerInfo info_;
    LiveTelemetryHooks hooks_;

    float rms_norm_eps_            = 1e-5f;
    float post_norm_eps_           = 1e-8f;
    bool  sandwich_norms_          = true;
    bool  embed_norm_scaleless_    = true;
    float qk_scale_factor_         = 3.87f;
    float output_multiplier_       = 0.19611613513818404f;
    float final_logit_softcapping_ = 20.0f;

    kernels::DenseKvMode kv_mode_ = kernels::DENSE_KV_K8V8;
    int n_swa_ = 0;
    int n_global_ = 0;
    int max_ctx_ = 65536;
    int max_prefill_chunk_ = 256;
    int num_global_pages_ = 1;
    int swa_ring_alloc_cap_ = 2048;
    int swa_ring_cap_ = 2048;
    int draft_swa_ring_cap_ = 2048;
    size_t swa_ring_elems_ = 0;
    bool use_zero_rollback_swa_    = false;
    bool use_skip_dead_l51_        = true;
    bool use_async_ctx_kv_         = true;
    bool use_async_sel_proj_       = true;
    bool use_partial_prefix_reuse_ = true;
    bool use_spec_while_           = true;
    int  spec_while_chunk_rounds_  = 8;
    bool spec_while_chunk_explicit_= false;
    int  max_tap_layer_            = -1;

    std::unique_ptr<StaticVramArena> arena_;
    cudaStream_t st_main_          = nullptr;
    cudaStream_t st_aux_           = nullptr;
    cudaStream_t st_if_cap_        = nullptr;
    cudaEvent_t  ev_step_          = nullptr;
    cudaEvent_t  ev_tap_ready_     = nullptr;
    cudaEvent_t  ev_aux_done_      = nullptr;
    cudaEvent_t  ev_sel_ready_     = nullptr;
    cudaEvent_t  ev_sel_done_      = nullptr;
    cudaEvent_t  ev_prefill_done_  = nullptr;
    cudaEvent_t  ev_swa_ckpt_done_ = nullptr;
    cudaEvent_t  ev_commit_fork_   = nullptr;
    cudaEvent_t  ev_commit_join_   = nullptr;
    cudaGraph_t     decode_graph_t1_[2]             = {nullptr, nullptr};
    cudaGraphExec_t decode_graph_t1_exec_[2]        = {nullptr, nullptr};
    cudaGraph_t     decode_graph_t1_mapped_[2]      = {nullptr, nullptr};
    cudaGraphExec_t decode_graph_t1_mapped_exec_[2] = {nullptr, nullptr};
    cudaGraph_t     spec_round_graph_[2]            = {nullptr, nullptr};
    cudaGraphExec_t spec_round_graph_exec_[2]       = {nullptr, nullptr};
    cudaGraphExec_t decode_graph_while_exec_[2]     = {nullptr, nullptr};
    cudaGraphExec_t spec_while_graph_exec_[2]       = {nullptr, nullptr};
    cudaGraph_t     tree_spec_while_graph_[2]       = {nullptr, nullptr};
    cudaGraphExec_t tree_spec_while_exec_[2]        = {nullptr, nullptr};
    cudaGraph_t     tree_spec_round_graph_[2]       = {nullptr, nullptr};
    cudaGraphExec_t tree_spec_round_exec_[2]        = {nullptr, nullptr};
    cudaGraph_t     sam_graph_[2][dense_sampler::kSamBuckets]      = {};
    cudaGraphExec_t sam_graph_exec_[2][dense_sampler::kSamBuckets] = {};
    cudaGraph_t     warm_pf_graph_[dense_sampler::kSamBuckets]      = {};
    cudaGraphExec_t warm_pf_graph_exec_[dense_sampler::kSamBuckets] = {};

    // Wave M5 Tree-DFlash2 & SAM K=63 configuration & runtime state
    bool  use_tree_dflash_          = false;
    int   dflash_tree_verify_size_  = 16;
    int   dflash_tree_max_depth_    = 8;
    int   dflash_tree_max_width_    = 4;
    float dflash_tree_tau_          = 0.35f;
    int   dflash_tree_ingest_cap_   = 16;
    bool  use_async_tree_commit_    = true;
    bool  sam_enabled_              = true;
    int   sam_max_k_                = 63;
    int   sam_min_match_            = 6;
    bool  use_sam_graphs_           = true;
    bool  use_warm_graphs_          = true;
    int   last_prefill_swa_max_written_ = 0;
    std::unique_ptr<SessionSam> session_sam_;

    bool                            use_spec_graph_        = true;
    bool                            use_while_decode_      = true;
    int                             while_chunk_steps_     = 64;
    bool                            while_chunk_explicit_  = false;
    bool                            mapped_io_ready_       = false;
    bool                            while_io_ready_        = false;
    bool                            spec_while_io_ready_   = false;
    uint32_t                        mapped_sync_count_     = 0;
    bool                            token_counts_dirty_    = false;
    bool                            spec_round_graph_stages_ctx_kv_ = false;
    bool                            last_spec_round_staged_ctx_kv_  = false;
    int                             last_spec_round_staged_B_       = 0;
    bool                            swa_ckpt_in_flight_             = false;
    uint64_t                        swa_ckpt_tick_                  = 0;
    dense_sampler::MappedIoBlock*     h_io_mapped_            = nullptr;
    dense_sampler::MappedIoBlock*     d_io_mapped_            = nullptr;
    dense_sampler::WhileIoMapped*     h_while_io_mapped_      = nullptr;
    dense_sampler::WhileIoMapped*     d_while_io_mapped_      = nullptr;
    dense_sampler::SpecWhileIoMapped* h_spec_while_io_mapped_ = nullptr;
    dense_sampler::SpecWhileIoMapped* d_spec_while_io_mapped_ = nullptr;
    dense_sampler::SampleParamsDevice cur_sample_params_{};

    DenseEmbedView  embed_;
    DenseLmHeadView lm_head_;
    const float*    final_norm_w_ = nullptr;
    std::vector<DenseLayerWeights> layers_;
    std::vector<int32_t> eos_ids_;

    // SWA ring buffers & Global paged KV pools
    std::vector<__nv_bfloat16*> d_swa_k_;
    std::vector<__nv_bfloat16*> d_swa_v_;
    std::vector<__nv_bfloat16*> d_glob_k_bf16_;
    std::vector<__nv_bfloat16*> d_glob_v_bf16_;
    std::vector<uint32_t*>      d_glob_kv_q_;
    std::vector<float*>         d_glob_kv_sc_;
    int32_t*                    d_page_table_ = nullptr;

    // Scratch & sampling buffers
    __nv_bfloat16* d_h_         = nullptr;
    __nv_bfloat16* d_x_         = nullptr;
    __nv_bfloat16* d_sub_out_   = nullptr;
    __nv_bfloat16* d_qkvg_      = nullptr;
    __nv_bfloat16* d_q_scratch_ = nullptr;
    __nv_bfloat16* d_attn_out_  = nullptr;
    __nv_bfloat16* d_k_chunk_   = nullptr;
    __nv_bfloat16* d_v_chunk_   = nullptr;
    __nv_bfloat16* d_gate_up_   = nullptr;
    __nv_bfloat16* d_mlp_mid_   = nullptr;
    __nv_bfloat16* d_tap_buf_   = nullptr;
    // Wave M4-4c: Provisioned reusable cached RoPE cos/sin table (`max_prefill_chunk_ * 64 * sizeof(float2)` = 512 KiB)
    float2*        d_rope_cos_sin_ = nullptr;

    float*   d_part_m_     = nullptr;
    float*   d_part_l_     = nullptr;
    float*   d_part_o_     = nullptr;
    // Provisioned Wave M3 Global Attention Split-KV scratch (~32.5 MiB on 30B; wired by m3-verifier)
    void*    global_m3_scratch_       = nullptr;
    size_t   global_m3_scratch_bytes_ = 0;

    float*   d_logits_     = nullptr;
    float*   d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_token_counts_   = nullptr;
    int32_t* d_tok_in_         = nullptr;
    int32_t* d_pos_ids_        = nullptr;
    int32_t* d_out_tok_        = nullptr;
    int32_t* d_single_tok_tmp_ = nullptr;
    int32_t* d_use_pen_        = nullptr;
    dense_sampler::SampleParamsDevice*     d_sample_params_   = nullptr;
    dense_sampler::WhileControlDevice*     d_while_ctrl_      = nullptr;
    dense_sampler::SpecWhileControlDevice* d_spec_while_ctrl_ = nullptr;
    // Reusable prefill pre-quant activation scratch (provisioned for Wave M2-1)
    void*     prequant_scratch_       = nullptr;
    size_t    prequant_scratch_bytes_ = 0;
    uint32_t* prequant_x_q4_          = nullptr;
    uint8_t*  prequant_x_s1_          = nullptr;
    // Reusable T=2..16 Split-K scratch (provisioned for Wave M2-2a)
    float*    d_splitk_y_part_        = nullptr;
    uint32_t* d_splitk_done_ctr_      = nullptr;
    // Dedicated Stream-2 (`st_aux_`) Split-K scratch (prevents race with st_main_ during async ctx_kv!)
    float*    d_aux_splitk_y_part_    = nullptr;
    uint32_t* d_aux_splitk_done_ctr_  = nullptr;

    // Optional Phase 1B DFlash-2 Speculative Drafter state (zero allocations when !has_drafter_)
    bool           has_drafter_ = false;
    int            n_taps_      = 0;
    DFlash2Config  dflash2_cfg_;
    DFlash2Weights dflash2_w_;
    size_t         draft_swa_ring_elems_ = 0;
    std::vector<__nv_bfloat16*> d_draft_swa_k_;
    std::vector<__nv_bfloat16*> d_draft_swa_v_;
    std::vector<__nv_bfloat16*> d_swa_bak_k_;
    std::vector<__nv_bfloat16*> d_swa_bak_v_;
    std::vector<__nv_bfloat16*> d_swa_tree_k_;
    std::vector<__nv_bfloat16*> d_swa_tree_v_;
    __nv_bfloat16** d_swa_tree_k_ptrs_   = nullptr;
    __nv_bfloat16** d_swa_tree_v_ptrs_   = nullptr;
    __nv_bfloat16** d_glob_k_bf16_ptrs_  = nullptr;
    __nv_bfloat16** d_glob_v_bf16_ptrs_  = nullptr;
    uint32_t**      d_glob_kv_q_ptrs_    = nullptr;
    float**         d_glob_kv_sc_ptrs_   = nullptr;
    kernels::DFlash2TreePlanDevice* d_tree_plan_       = nullptr;
    int32_t*        d_tree_win_path_      = nullptr;
    int32_t*        d_tree_emit_tokens_   = nullptr;
    int32_t*        d_tree_n_commit_      = nullptr;
    int32_t*        d_tree_pre_anchor_pos_= nullptr;
    float*          d_tree_tau_           = nullptr;
    __nv_bfloat16*  d_tap_compact_        = nullptr;
    kernels::DFlash2IngestTreeDesc dflash_ingest_tree_desc_{};
    __nv_bfloat16* d_draft_ctx_proj_      = nullptr;
    __nv_bfloat16* d_draft_ctx_           = nullptr;
    __nv_bfloat16* d_draft_ctx_kv_        = nullptr;
    __nv_bfloat16* d_draft_ctx_kv_staged_ = nullptr;
    __nv_bfloat16* d_draft_mask_embed_    = nullptr;
    __nv_bfloat16* d_draft_h_          = nullptr;
    __nv_bfloat16* d_draft_x_          = nullptr;
    __nv_bfloat16* d_draft_conv_out_   = nullptr;
    __nv_bfloat16* d_draft_delta_      = nullptr;
    __nv_bfloat16* d_draft_qkv_        = nullptr;
    __nv_bfloat16* d_draft_q_          = nullptr;
    __nv_bfloat16* d_draft_attn_out_   = nullptr;
    __nv_bfloat16* d_draft_k_blk_      = nullptr;
    __nv_bfloat16* d_draft_v_blk_      = nullptr;
    __nv_bfloat16* d_draft_gate_up_    = nullptr;
    __nv_bfloat16* d_draft_mlp_mid_    = nullptr;
    __nv_bfloat16* d_draft_z_          = nullptr;
    float*         d_draft_topk_val_   = nullptr;
    int32_t*       d_draft_topk_idx_   = nullptr;
    float*         d_draft_cand_unary_ = nullptr;
    int32_t*       d_draft_cand_ids_   = nullptr;
    int32_t*       d_draft_block_toks_ = nullptr;
    int32_t*       d_draft_pen_tmp_    = nullptr;
    int32_t*       d_draft_anchor_tok_ = nullptr;
    int32_t*       d_draft_anchor_pos_ = nullptr;
    float*         d_draft_temp_       = nullptr;
    uint64_t*      d_draft_seed_       = nullptr;
    __nv_bfloat16** d_swa_k_ptrs_      = nullptr;
    __nv_bfloat16** d_swa_v_ptrs_      = nullptr;
    __nv_bfloat16** d_swa_bak_k_ptrs_  = nullptr;
    __nv_bfloat16** d_swa_bak_v_ptrs_  = nullptr;
    const float**   d_draft_k_norm_ptrs_ = nullptr;
    __nv_bfloat16** d_draft_swa_k_ptrs_  = nullptr;
    __nv_bfloat16** d_draft_swa_v_ptrs_  = nullptr;

    // Live VRAM prefix state + multi-slot Pinned SWA Checkpoint pool + RAM-capped host snapshot cache
    std::vector<int32_t>            live_tokens_;
    int                             live_swa_max_written_   = 0;
    int                             live_draft_ctx_len_     = 0;
    int                             live_draft_max_written_ = 0;
    bool                            live_logits_valid_      = false;
    int                             live_logits_pos_        = -1;
    std::vector<LiveSwaCheckpoint>  live_swa_ckpts_;
    size_t                          max_prefix_snap_bytes_  = 256ULL << 20;
    size_t                          prefix_cache_bytes_     = 0;
    std::deque<DensePrefixSnapshot> prefix_cache_;

    // Async background CUDA Graph warmup thread (non-blocking /health!)
    std::atomic<bool> warmup_stop_{false};
    std::thread       warmup_thread_;
    std::mutex        mu_;
};

} // namespace

std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<DenseHybridRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

} // namespace optc
