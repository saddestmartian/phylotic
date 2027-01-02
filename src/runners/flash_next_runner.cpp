// Phase 3B — Qwen 3.8 Flash-Next (125B 512E EXL3 1.66 bpw + ng3 Direct-NVMe PLE
//            + K4V4 Rolling FP16 Tail + DFlash-2 Linear/Tree + SessionSam K=63)
// Complete Standalone Blackwell sm_120a Production Runner Host Orchestration TU (`src/runners/flash_next_runner.cpp`)
//
// Invariants:
//   - Standalone `/MT` build (`WS2_32.dll + KERNEL32.dll` only), 0 warnings.
//   - 0 B spills / 0 B stack / 0 B lmem across all kernels (`ptxas -v`), <= 48 KiB static SMEM.
//   - Exact `ADD_ONE = false` for all pre-folded `.jane` norms (HC, PLE, QSA Q/K, Indexer Q/K).
//   - Exact `ple_ngram_row_ids_euclid` (signed Euclidean modulo) + `<= 2.0 GiB` Direct NVMe CLOCK cache.
//   - 0-ULP GDN + PLE conv + QSA rolling-tail speculative rollback & Tree-DFlash2 commit.

#include "optc/model_runner.hpp"
#include "optc/runner_factory.hpp"
#include "optc/model_metadata.hpp"
#include "optc/container.hpp"
#include "optc/arena.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/session_sam.hpp"
#include "optc/bayesian_spec_controller.hpp"
#include "optc/vmm_kv_arena.hpp"
#include "optc/paged_kv_pool.hpp"
#include "optc/disk_kv_cache.hpp"
#include "optc/disk_kv_dma.hpp"
#include "optc/radix_prefix_pool.hpp"
#include "optc/fsm_gpu_runtime.hpp"
#include "optc/hydra_drafter_runtime.hpp"
#include "optc/tier_c_codesign.hpp"
#include "optc/thinkingless.hpp"
#include "optc/l2_persist_window.hpp"

#include "flash_next_launchers.hpp"
#include "flash_next_batch_launchers.hpp"
#include "flash_next_tiered_moe.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#include <emmintrin.h>
#define FN_CPU_PAUSE() _mm_pause()
#else
#include <sys/sysinfo.h>
#if defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#define FN_CPU_PAUSE() _mm_pause()
#else
#define FN_CPU_PAUSE() std::this_thread::yield()
#endif
#endif

#ifndef OPTC_CK
#define OPTC_CK(expr)                                                                     \
    do {                                                                                  \
        cudaError_t _fn_err = (expr);                                                     \
        if (_fn_err != cudaSuccess) {                                                     \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +     \
                                     std::to_string(__LINE__) + " (" + #expr + "): " +    \
                                     cudaGetErrorString(_fn_err));                        \
        }                                                                                 \
    } while (0)
#endif

namespace optc {
namespace {

static inline size_t fn_align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

static inline int fn_env_int(const char* name, int def_val) noexcept {
    const char* s = std::getenv(name);
    if (!s || !*s) return def_val;
    return std::atoi(s);
}

static inline float fn_env_float(const char* name, float def_val) noexcept {
    const char* s = std::getenv(name);
    if (!s || !*s) return def_val;
    return static_cast<float>(std::atof(s));
}

static inline bool fn_env_bool(const char* name, bool def_val) noexcept {
    const char* s = std::getenv(name);
    if (!s || !*s) return def_val;
    return std::atoi(s) != 0;
}

static inline bool fn_while_decode_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_WHILE_DECODE", true);
}

static inline bool fn_spec_while_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_SPEC_WHILE", true);
}

static inline bool fn_tree_dflash_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_TREE_DFLASH", true);
}

static inline int fn_tree_verify_size(int block_size) noexcept {
    const int def_sz = (std::max)(2, (std::min)(block_size, 16));
    const int v = fn_env_int("OPTC_FLASH_NEXT_TREE_SIZE", def_sz);
    return (std::max)(2, (std::min)(v, 16));
}

static inline int fn_tree_max_depth() noexcept {
    const int v = fn_env_int("OPTC_FLASH_NEXT_TREE_DEPTH", 5);
    return (std::max)(1, (std::min)(v, 7));
}

static inline int fn_tree_max_width() noexcept {
    const int v = fn_env_int("OPTC_FLASH_NEXT_TREE_WIDTH", 4);
    return (std::max)(1, (std::min)(v, 8));
}

static inline float fn_tree_tau_default() noexcept {
    const float v = fn_env_float("OPTC_FLASH_NEXT_TREE_TAU", 0.18f);
    return (std::max)(0.0f, (std::min)(v, 1.0f));
}

static inline int fn_tail_pages_default() noexcept {
    const int v = fn_env_int("OPTC_FLASH_NEXT_TAIL_PAGES", 2);
    if (v <= 0) return 0;
    if (v == 1) return 1;
    if (v <= 2) return 2;
    return 4;
}

static inline bool fn_prefill_chunk_explicit() noexcept {
    const char* s = std::getenv("OPTC_FLASH_NEXT_PREFILL_CHUNK");
    return (s != nullptr && s[0] != '\0');
}

static inline bool fn_prefill_chunk_auto_4096_enabled() noexcept {
    // Wave F5-P2 verified winner (with -357 MiB VRAM salvage): default ON (`=0` rolls back cleanly to T_chunk=2048).
    const bool f5_all = fn_env_bool("OPTC_FN_F5_ALL", true);
    return fn_env_bool("OPTC_FN_PREFILL_CHUNK_AUTO", f5_all);
}

static inline int fn_prefill_chunk_default() noexcept {
    const int def_chunk = fn_prefill_chunk_auto_4096_enabled() ? 4096 : 2048;
    const int v = fn_env_int("OPTC_FLASH_NEXT_PREFILL_CHUNK", def_chunk);
    return (std::max)(64, (std::min)(v, 4096));
}

static inline bool fn_layer_prefill_transient_enabled() noexcept {
    static const bool enabled = fn_env_bool("OPTC_FLASH_NEXT_LAYER_PREFILL_TRANSIENT", true);
    return enabled;
}

static inline size_t fn_layer_prefill_vram_headroom_bytes() noexcept {
    const int mb = fn_env_int("OPTC_LAYER_PREFILL_VRAM_HEADROOM_MB", 512);
    return static_cast<size_t>((std::max)(64, mb)) << 20;
}

static inline int fn_while_chunk_steps() noexcept {
    const int v = fn_env_int("OPTC_FLASH_NEXT_WHILE_STEPS", 64);
    return (std::max)(2, (std::min)(v, 256));
}

static inline int fn_spec_while_chunk_rounds() noexcept {
    const int v = fn_env_int("OPTC_FLASH_NEXT_SPEC_WHILE_ROUNDS", 32);
    return (std::max)(1, (std::min)(v, 64));
}

static inline size_t fn_snap_max_bytes() noexcept {
    const int mb = fn_env_int("OPTC_FLASH_NEXT_SNAP_MAX_MB", 384);
    if (mb <= 0) return 0ULL;
    return static_cast<size_t>(mb) << 20;
}

static inline bool fn_verify_checksum() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_VERIFY_CHECKSUM", false);
}

static inline bool fn_dsa_graph_if_enabled(bool default_on = false) noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_IDX_GRAPH_IF", default_on);
}

static inline bool fn_ple_fast_enabled() noexcept {
    // Promoted default ON in Wave F3 Iter 3; PR #64 FN-2 extends to T=1 via `OPTC_FN_PLE_FAST_T1=1`!
    static const bool enabled = fn_env_bool("OPTC_FLASH_NEXT_PLE_FAST", true);
    return enabled;
}

static inline bool fn_ple_early_publish_enabled() noexcept {
    // PR #64 FN-2: Publish PLE request immediately after Drafter/Hydra (before GDN commit + QSA compact + embed)
    // and in T=1 WHILE init/epilogue, hiding NVMe ack latency for free (TVD=0)!
    static const bool enabled = fn_env_bool("OPTC_FN_EARLY_PLE_PUBLISH", true);
    return enabled;
}

static inline bool fn_ple_fast_t1_enabled() noexcept {
    // PR #64 FN-2: Opt-in `PLE_FAST` on T=1 (default OFF per RTX 5090 ablation: -0.72% vs baseline).
    static const bool enabled = fn_env_bool("OPTC_FN_PLE_FAST_T1", false);
    return enabled;
}

static inline bool fn_ple_no_norm_copy_enabled() noexcept {
    // PR #64 FN-2: Write Layer-1 PLE normed buffer directly into `d_ple_normed_spec_` on spec verify (zero D2D copy)!
    static const bool enabled = fn_env_bool("OPTC_FN_PLE_NO_NORM_COPY", true);
    return enabled;
}

static inline bool fn_fuse_qsa_v_cast_enabled() noexcept {
    // PR #64 FN-3: Opt-in fused QSA V cast (default OFF per RTX 5090 ablation: -3.80% on DFlash-2).
    static const bool enabled = fn_env_bool("OPTC_FN_FUSE_QSA_V_CAST", false);
    return enabled;
}

static inline bool fn_fuse_shared_gate_enabled() noexcept {
    // PR #64 FN-3: Opt-in fused shared_gate_scale (default OFF per RTX 5090 ablation: -5.11% on DFlash-2).
    static const bool enabled = fn_env_bool("OPTC_FN_FUSE_SHARED_GATE", false);
    return enabled;
}

static inline bool fn_sam_gdn_ck16_ro_enabled() noexcept {
    // Wave F3-1c: 0-bit exact Read-Only `ck16` GDN for SAM K<=63 (`-339.6 MB/burst` HBM, promoted default ON!)
    static const bool enabled = fn_env_bool("OPTC_FLASH_NEXT_SAM_GDN_CK16_RO", true);
    return enabled;
}

static inline bool fn_sam_sampled_enabled() noexcept {
    static const bool enabled = fn_env_bool("OPTC_FLASH_NEXT_SAM_SAMPLED", true);
    return enabled;
}

static inline bool fn_fused_moe_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_FUSED_MOE", true);
}

static inline bool fn_gdn_v2_prefill_enabled() noexcept {
    static const bool enabled = fn_env_bool("OPTC_FN_GDN_V2", true);
    return enabled;
}

// Bitmask for 2-stream shared_expert || routed_MoE overlap:
//   bit 0 (1): T == 1
//   bit 1 (2): T in [2..16] (DFlash-2 B=8/16)
//   bit 2 (4): T in [17..64] (SAM / Warm suffix)
//   bit 3 (8): T > 64 (Prefill)
static inline int fn_shared_overlap_mask() noexcept {
    return fn_env_int("OPTC_FLASH_NEXT_SHARED_OVERLAP_MASK", 0xF);
}

static inline bool fn_fused_hc_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_FUSED_HC", true);
}

static inline bool fn_qsa_tc_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_QSA_TC", true);
}

static inline bool fn_gdn_fused_t1_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_GDN_FUSED_T1", true);
}

static inline bool fn_phase_rotate_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_PHASE_ROTATE", true);
}

static inline bool fn_sam_graphs_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_SAM_GRAPHS", true);
}

static inline bool fn_sam_gdn_tc_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_SAM_GDN_TC", true);
}

static inline bool fn_vram_ckpt_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_VRAM_CKPT", true);
}

static inline bool fn_async_ckpt_restore_enabled() noexcept {
    return optc::optc_env_bool_flag("OPTC_FLASH_NEXT_ASYNC_CKPT_RESTORE", true);
}

static inline bool fn_ple_async_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_PLE_ASYNC", true);
}

static inline bool fn_ple_split_root_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_PLE_SPLIT_ROOT", true);
}

static inline bool fn_ple_bg_warm_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_PLE_BG_WARM", true);
}

static inline bool fn_short_pf_graphs_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_SHORT_PF_GRAPHS", true);
}

static inline int fn_gdn_commit_max_ctas() noexcept {
    // PR #64 FN-5: Sweepable GDN persistent commit width (`OPTC_FN_GDN_COMMIT_MAX_CTAS`, default 64!
    // Paired RTX 5090 A/B verified 64 beats 160 by +18.1% (+8.41% vs -9.70% vs control) with 4/4 TVD=0).
    const char* v_new = std::getenv("OPTC_FN_GDN_COMMIT_MAX_CTAS");
    if (v_new && v_new[0]) return (std::max)(0, std::atoi(v_new));
    const char* v_old = std::getenv("OPTC_FLASH_NEXT_GDN_COMMIT_CTAS");
    if (v_old && v_old[0]) return (std::max)(0, std::atoi(v_old));
    return 64;
}

static inline bool fn_prewarm_graphs_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_PREWARM_GRAPHS", true);
}

static inline bool fn_boot_overlap_enabled() noexcept {
    // Wave F5-B1 (promoted default ON; =0 to rollback): Overlap pointer-only boot init + 15+ CUDA graph captures behind 4.47s NVMe weight streaming!
    static const bool enabled = fn_env_bool("OPTC_FN_BOOT_OVERLAP", true);
    return enabled;
}

static inline bool fn_boot_prewarm_spec_enabled() noexcept {
    // Wave F5-B1 Step 5b: Default OFF so SPEC_WHILE graphs capture cleanly AFTER streaming H2D finishes
    // (preserves ~-500 ms boot win from overlapping reset_live_state + pinned pool + vckpt + 14 SAM graphs with 0.0% decode delta).
    static const bool enabled = fn_env_bool("OPTC_FN_BOOT_PREWARM_SPEC", false);
    return enabled;
}

static inline bool fn_ple_dedc_trim_enabled() noexcept {
    // Wave F5-D1: Trim PLE publish/copy to `d_tree_plan_->size` when DEDC or tree geometry can short-circuit.
    static const bool enabled = fn_env_bool("OPTC_FN_PLE_DEDC_TRIM", true);
    return enabled;
}

static inline bool fn_dedc_greedy_enabled() noexcept {
    // Wave F5-D1 Step 5b Salvage: Flash-Next greedy uses tau=0.18 (5.56x sharpened) + flat ~0.16 ms/node slope.
    // Default OFF on greedy graphs -> 0% greedy regression & 100% greedy_eq=TRUE while retaining sampled DEDC wins!
    return fn_env_bool("OPTC_DFLASH_TREE_DEDC_GREEDY", false);
}

static inline bool fn_dedc_propagate_ops_enabled() noexcept {
    // Wave F5-D2 (promoted default ON; =0 to rollback): Propagate `d_tree_plan_->size` into HC read/write/collapse, GDN ab_proj, router_proj, moe_csr_reduce
    // so pruned tree rounds cut an extra ~340-460 us/r (-4..5% ms/r) beyond MoE+GDN+QSA+PLE!
    static const bool enabled = fn_env_bool("OPTC_FN_DEDC_PROPAGATE_OPS", true);
    return enabled;
}

static inline bool fn_gdn_commit_fast_enabled() noexcept {
    // Wave F5-D3a (promoted default ON; =0 to rollback): Full-width streaming `gdn_commit_tree_all_layers_fast_kernel` when uncontested on `cap_stream`
    // (cuts `298 us/r` @ 64 CTAs -> `~150-165 us/r` across 170 SMs, 0-ULP bit-exact!).
    static const bool enabled = fn_env_bool("OPTC_FN_GDN_COMMIT_FAST", true);
    return enabled;
}

static inline bool fn_vmm_kv_enabled() noexcept {
    return fn_env_bool("OPTC_VMM_KV", true);
}

static inline bool fn_hydra_overlap_enabled() noexcept {
    return fn_env_bool("OPTC_HYDRA_OVERLAP", true);
}

static inline int fn_hydra_copy_window() noexcept {
    return (std::max)(16, (std::min)(4096, fn_env_int("OPTC_HYDRA_COPY_WINDOW", 512)));
}

static_assert(kNumBatchGraphBuckets == fn_batch::kFnBatchNumBuckets,
              "kNumBatchGraphBuckets must match kFnBatchNumBuckets");
static_assert(kMaxBatchSlots == fn_batch::kFnBatchMaxSlots,
              "kMaxBatchSlots must match kFnBatchMaxSlots");
static_assert(kKvPageTokens == fn_batch::kFnBatchKvPageTokens,
              "kKvPageTokens must match kFnBatchKvPageTokens");

static inline size_t fn_probe_host_avail_ram_bytes() noexcept {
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

static inline size_t fn_cow_gdn_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const size_t avail_ram = fn_probe_host_avail_ram_bytes();
        const size_t ram_cap   = (avail_ram > 0ULL) ? (avail_ram / 4ULL) : (2ULL << 30);
        const char* v = std::getenv("OPTC_FLASH_NEXT_COW_GDN_MAX_MB");
        if (v && *v) {
            const long long mb = std::strtoll(v, nullptr, 10);
            if (mb <= 0) return 0ULL;
            const size_t req_bytes = static_cast<size_t>((std::min)(mb, 65536LL)) << 20;
            return (std::min)(req_bytes, ram_cap);
        }
        constexpr size_t kDefaultBytes = 2048ULL << 20; // 2048 MiB default, clamped <= 25% avail RAM
        return (std::min)(kDefaultBytes, ram_cap);
    }();
    return val;
}

static inline bool fn_batch_no_graph() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_BATCH_NO_GRAPH", false);
}

static inline bool fn_batch_draft_graph() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_BATCH_DRAFT_GRAPH", true);
}

static inline bool fn_batch_spec_graph() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_BATCH_SPEC_GRAPH", true);
}

struct FnSoloRecurrentSlabInfo {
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
};

struct FnBatchSlotState {
    bool                                      active             = false;
    int32_t                                   slot_id            = -1;
    uint64_t                                  req_id             = 0;
    int32_t                                   prompt_n           = 0;
    int32_t                                   cur_pos            = 0;
    int32_t                                   num_qsa_pages      = 0;
    uint64_t                                  lease_id           = 0;
    int32_t                                   lease_reserved     = 0;
    int32_t                                   lease_materialized = 0;
    int32_t                                   hashed_blocks      = 0;
    int32_t                                   registered_blocks  = 0;
    uint64_t                                  last_block_hash    = 0;
    fn_batch::FlashNextBatchSampleParamsDevice sample_params{};
    bool                                      use_pen            = false;
    std::map<int32_t, int32_t>                pen_counts;
    std::vector<int32_t>                      prompt_tokens;

    // Per-slot `<think>` answer-room wrap & loop detection (matches solo `generate()`)
    bool                                      use_think_wrap     = false;
    bool                                      in_think           = false;
    bool                                      wrap_triggered     = false;
    int32_t                                   max_gen            = 0;
    int32_t                                   gen_n              = 0;
    int32_t                                   think_budget       = 0;
    std::string                               think_tail_text;
    std::vector<int32_t>                      think_gen_ids;
    std::vector<int32_t>                      pending_wrap_ids;
    size_t                                    pending_wrap_pos   = 0;

    // PR #39 Batched DFlash-2 Speculation per-slot draft KV lifecycle
    bool                                      draft_kv_allocated = false;
    bool                                      draft_kv_valid     = false;
    int32_t                                   draft_kv_pos_base  = 0;
    int32_t                                   draft_kv_len       = 0;

    // Track D5 TVD=0 JSON Schema FSM (nullptr when response_format == Text -> 0% overhead)
    std::unique_ptr<JsonSchemaFsm>            fsm;

    // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering
    float                                     tl_scale           = 0.0f;
    uint64_t                                  steering_salt      = 0ULL;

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
        sample_params      = fn_batch::FlashNextBatchSampleParamsDevice{};
        use_pen            = false;
        pen_counts.clear();
        prompt_tokens.clear();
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
        draft_kv_allocated = false;
        draft_kv_valid     = false;
        draft_kv_pos_base  = 0;
        draft_kv_len       = 0;
    }
};

// WDDM-safe non-blocking wait (prevents 10-15 ms OS timer stall on Windows!)
static inline void fn_wddm_safe_wait(cudaEvent_t ev) {
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        cudaError_t st = cudaEventQuery(ev);
        if (st == cudaSuccess) return;
        if (st != cudaErrorNotReady) OPTC_CK(st);
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count() > 60) {
            std::this_thread::yield();
            t0 = now;
        } else {
            FN_CPU_PAUSE();
        }
    }
}


// ============================================================================
// Section 3: Weight, State, and Prefix Snapshot Structs
// ============================================================================

struct FnUploadJob {
    uint64_t    data_offset = 0;
    uint64_t    nbytes      = 0;
    void*       dst         = nullptr;
    uint64_t    fnv1a_64    = 0;
    std::string name;
};

static inline void fn_bulk_upload_all(
    const OptcReader& rd,
    const std::vector<FnUploadJob>& jobs,
    bool verify_checksum,
    cudaStream_t stream
) {
    if (jobs.empty()) return;
    std::vector<fn_launch::BulkUploadJobPod> pods;
    pods.reserve(jobs.size());
    for (const auto& j : jobs) {
        pods.push_back(fn_launch::BulkUploadJobPod{
            j.data_offset, j.nbytes, j.dst, j.fnv1a_64, j.name.c_str()});
    }
    fn_launch::bulk_upload_optc_tensors(&rd, pods.data(), pods.size(), verify_checksum, stream);
}

struct Exl3LinearW {
    const uint16_t* trellis = nullptr;
    const __half*   suh     = nullptr;
    const __half*   svh     = nullptr;
    int K = 0;
    int N = 0;
    int bits_x2 = 0;
};

struct Exl3ExpertBankW {
    const uint16_t* trellis = nullptr;
    const __half*   suh     = nullptr;
    const __half*   svh     = nullptr;
    int E = 0;
    int K = 0;
    int N = 0;
    int bits_x2 = 0;
    size_t trellis_expert_stride_u16 = 0;
};

struct HcMixerW {
    const float* gamma = nullptr; // [4, H] FP32 (pre-folded 1+w -> ADD_ONE = false!)
    fn_launch::HcWeightViewPod w_down{};
    fn_launch::HcWeightViewPod w_up{};
    fn_launch::HcWeightViewPod w_inj{};
};

struct PleWeights {
    const __half* head_bias   = nullptr; // [16, 160] FP16
    const __half* key_proj    = nullptr; // [4H, 2560] FP16
    const __half* value_proj  = nullptr; // [H, 2560] FP16
    const float*  norm_key    = nullptr; // [4, H] FP32 (pre-folded 1+w)
    const float*  norm_query  = nullptr; // [4, H] FP32 (pre-folded 1+w)
    const float*  norm_conv   = nullptr; // [4, H] FP32 (pre-folded 1+w)
    const __half* conv_w      = nullptr; // [4H, 4] FP16
};

struct FlashNextLayerW {
    bool is_qsa = false;
    int  gdn_idx = -1;
    int  qsa_idx = -1;

    HcMixerW attn_hc{};
    HcMixerW mlp_hc{};

    // GDN weights
    Exl3LinearW          gdn_in_qkv{};
    Exl3LinearW          gdn_in_z{};
    Exl3LinearW          gdn_out_proj{};
    const __half*        gdn_in_a    = nullptr; // [Hv, H] FP16
    const __half*        gdn_in_b    = nullptr; // [Hv, H] FP16
    const __nv_bfloat16* gdn_conv_w  = nullptr; // [C_qkv, 4] BF16
    const float*         gdn_A_log   = nullptr; // [Hv] FP32
    const float*         gdn_dt_bias = nullptr; // [Hv] FP32
    const float*         gdn_norm_w  = nullptr; // [128] FP32 (standard w, NO +1)

    // QSA + Indexer weights
    Exl3LinearW   qsa_q_proj{};
    Exl3LinearW   qsa_k_proj{};
    Exl3LinearW   qsa_v_proj{};
    Exl3LinearW   qsa_o_proj{};
    const float*  qsa_q_norm = nullptr; // [256] FP32 (pre-folded 1+w)
    const float*  qsa_k_norm = nullptr; // [256] FP32 (pre-folded 1+w)
    Exl3LinearW   idx_qk_proj{};
    const float*  idx_q_norm = nullptr; // [128] FP32 (pre-folded 1+w)
    const float*  idx_k_norm = nullptr; // [128] FP32 (pre-folded 1+w)

    // MoE + Shared Expert weights
    const __half*   moe_gate_w        = nullptr; // [E, H] FP16
    const __half*   shared_gate_w     = nullptr; // [H] FP16
    Exl3LinearW     shared_gate_proj{};
    Exl3LinearW     shared_up_proj{};
    Exl3LinearW     shared_down_proj{};
    Exl3ExpertBankW experts_gate{};
    Exl3ExpertBankW experts_up{};
    Exl3ExpertBankW experts_down{};

    // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering vectors (nullptr when --thinkingless OFF)
    const float* tl_a_o    = nullptr;
    const float* tl_b_o    = nullptr;
    const float* tl_a_gate = nullptr;
    const float* tl_b_gate = nullptr;
    const float* tl_a_res  = nullptr;
    const float* tl_b_res  = nullptr;

    inline bool has_tl_o()    const noexcept { return tl_a_o != nullptr && tl_b_o != nullptr; }
    inline bool has_tl_gate() const noexcept { return tl_a_gate != nullptr && tl_b_gate != nullptr; }
    inline bool has_tl_res()  const noexcept { return tl_a_res != nullptr && tl_b_res != nullptr; }
};

struct DFlash2LinearW {
    bool is_nvfp4 = false;
    int  N = 0;
    int  K = 0;
    const uint8_t*       q4     = nullptr;
    const uint8_t*       s1     = nullptr;
    const float*         s2     = nullptr;
    const __nv_bfloat16* bf16_w = nullptr;
};

struct DFlash2LayerW {
    int  window       = 2048;
    int  ring_cap     = 2056;
    bool is_full_attn = false;
    bool apply_rope   = true;

    const float*         input_norm_w    = nullptr;
    const float*         post_attn_norm_w = nullptr;
    const float*         q_norm_w        = nullptr;
    const float*         k_norm_w        = nullptr;
    const __nv_bfloat16* attn_conv_base  = nullptr;
    const __nv_bfloat16* attn_conv_proj  = nullptr;
    const __nv_bfloat16* mlp_conv_base   = nullptr;
    const __nv_bfloat16* mlp_conv_proj   = nullptr;

    DFlash2LinearW qkv{};
    DFlash2LinearW o_proj{};
    DFlash2LinearW gate_up{};
    DFlash2LinearW down_proj{};
};

struct DFlash2Config {
    int   n_layers              = 0;
    int   H                     = 0;
    int   I                     = 0;
    int   Hq                    = 0;
    int   Hkv                   = 0;
    int   D                     = 128;
    int   swa_window            = 2048;
    float rope_theta            = 10000.0f;
    float rms_norm_eps          = 1e-6f;
    int   block_size            = 8;
    int   mask_token_id         = 248077;
    int   conv_kernel_size      = 2;
    int   conv_group_size       = 16;
    int   selector_rank         = 256;
    int   selector_top_k        = 16;
    bool  has_draft_head        = false;
    int   draft_head_vocab_size = 0;
    std::vector<int> target_layer_ids;
};

struct QsaKvLayerState {
    uint8_t* KV_pages_k4v4 = nullptr; // [num_pages, Hkv, 128, 256*4]
    float*   KV_pages_sc   = nullptr; // [num_pages, Hkv, 128, 8]
    __half*  K_tail        = nullptr; // [tail_pages, Hkv, 512, 256]
    __half*  V_tail        = nullptr; // [tail_pages, Hkv, 512, 256]
    int32_t* tail_page_ids = nullptr; // [tail_pages]
    float*   k_raw_cache   = nullptr; // [raw_ring_cap, 128] FP32
    int32_t* k_blk_i8x4    = nullptr; // [max_blocks, 32]
    float*   k_blk_sc      = nullptr; // [max_blocks]
    // Tree-DFlash2 per-layer verify scratch (K/V/idx_raw of current T<=16 nodes before commit)
    __nv_bfloat16* K_tree_spec   = nullptr; // [16, Hkv, 256]
    __nv_bfloat16* V_tree_spec   = nullptr; // [16, Hkv, 256]
    float*         idx_raw_tree  = nullptr; // [16, 128]
    // Track E8-1: Optional DEFECT Track 2 Mode 1 DKM1 codebook `[Hkv, 128, 16]` __half2 (nullptr = Mode 0 Zero-Cal)
    const __half2* defect_cb_k   = nullptr;
};

struct PendingIdxIfCapture {
    int         layer_idx            = 0;
    cudaGraph_t body_graph           = nullptr;
    bool        is_l3_prefetch       = false;
    int         target_qsa_layer_idx = -1;
};

struct FnPinnedBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    FnPinnedBuf() = default;
    ~FnPinnedBuf() { free_buf(); }
    FnPinnedBuf(const FnPinnedBuf&) = delete;
    FnPinnedBuf& operator=(const FnPinnedBuf&) = delete;
    FnPinnedBuf(FnPinnedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    FnPinnedBuf& operator=(FnPinnedBuf&& o) noexcept {
        if (this != &o) { free_buf(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }
    bool alloc(size_t nb) {
        free_buf();
        if (nb == 0) return true;
        if (cudaHostAlloc(&ptr, nb, cudaHostAllocDefault) != cudaSuccess) {
            ptr = nullptr;
            bytes = 0;
            return false;
        }
        bytes = nb;
        return true;
    }
    void free_buf() {
        if (ptr) { cudaFreeHost(ptr); ptr = nullptr; }
        bytes = 0;
    }
    uint8_t* raw() const noexcept { return static_cast<uint8_t*>(ptr); }
};

static inline void* fn_aligned_host_alloc(size_t bytes, size_t alignment = 4096) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, alignment);
    if (!p) throw std::bad_alloc();
    return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, bytes) != 0 || !p) throw std::bad_alloc();
    return p;
#endif
}

static inline void fn_aligned_host_free(void* p) noexcept {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct FnBatchCowGdnEntry {
    uint64_t                      block_hash = 0;
    int32_t                       seq_len    = 0;
    uint64_t                      lru_tick   = 0;
    uint32_t                      hit_count  = 0;
    fn_launch::PleNgramHistoryPod ple_history{};
    FnPinnedBuf                   slab_buf;
};

struct FnPrefixSnapshot {
    std::vector<int32_t> tokens;
    int                  prefix_len = 0;
    uint64_t             steering_salt = 0ULL; // KV prefix isolation salt (0 = unsteered)
    int32_t              greedy_next_tok = 0;
    bool                 has_greedy_next_tok = false;
    bool                 has_drafter = false;
    bool                 has_logits = true;
    bool                 disk_persisted = false;
    fn_launch::PleNgramHistoryPod      ple_hist{};
    size_t               used_bytes = 0;
    size_t               host_bytes = 0;
    FnPinnedBuf          buf;

    size_t off_gdn_S      = 0;
    size_t off_gdn_conv   = 0;
    size_t off_ple_conv   = 0;
    size_t off_logits     = 0;
    size_t qsa_k4v4_bytes = 0;
    size_t qsa_sc_bytes   = 0;
    size_t qsa_tail_bytes = 0;
    size_t qsa_tpid_bytes = 0;
    size_t qsa_blk_i8_b   = 0;
    size_t qsa_blk_sc_b   = 0;
    size_t qsa_raw_b      = 0;
    int    qsa_raw_rem    = 0; // <= 3 trailing rows (`plen & 3`) — trims 24 MiB -> <= 24 KiB!
    std::vector<size_t> off_qsa_k4v4;
    std::vector<size_t> off_qsa_sc;
    std::vector<size_t> off_qsa_ktail;
    std::vector<size_t> off_qsa_vtail;
    std::vector<size_t> off_qsa_tpid;
    std::vector<size_t> off_qsa_blki8;
    std::vector<size_t> off_qsa_blksc;
    std::vector<size_t> off_qsa_raw;
    std::vector<size_t> off_dflash_k;
    std::vector<size_t> off_dflash_v;
    std::vector<int>    dflash_saved_slots;
};

struct FnDiskSnapHeader {
    static constexpr uint32_t kMagic   = 0x504E4646u; // "FFNP"
    static constexpr uint32_t kVersion = 1u;

    uint32_t magic            = kMagic;
    uint32_t version          = kVersion;
    int32_t  n_layers         = 0;
    int32_t  n_gdn_layers     = 0;
    int32_t  n_qsa_layers     = 0;
    int32_t  H                = 0;
    int32_t  V                = 0;
    int32_t  gdn_hk           = 0;
    int32_t  gdn_hv           = 0;
    int32_t  gdn_d            = 0;
    int32_t  qsa_hkv          = 0;
    int32_t  qsa_d            = 0;
    int32_t  tail_pages       = 0;
    int32_t  prefix_len       = 0;
    int32_t  greedy_next_tok  = 0;
    uint32_t flags            = 0; // bit 0: has_greedy, bit 1: has_drafter, bit 2: has_logits
    int32_t  ple_hist_prev1   = 0;
    int32_t  ple_hist_prev2   = 0;
    int32_t  dflash_n_layers  = 0;
    int32_t  dflash_hkv       = 0;
    int32_t  dflash_d         = 0;
    int32_t  qsa_raw_rem      = 0;
    uint64_t raw_buf_bytes    = 0;
};
static_assert(std::is_trivially_copyable_v<FnDiskSnapHeader>, "FnDiskSnapHeader must be trivially copyable");

// 1-Slot VRAM Mutable Checkpoint (`~135 MiB` Plain / `~167 MiB` DFlash-2):
// Saves ONLY mutable decode state (GDN S/conv, PLE conv, QSA tail + 24 KiB k_raw rem, logits, DFlash SWA rings)
// so consecutive multi-turn restores take `< 0.15 ms` D2D with ZERO PCIe traffic and ZERO host alloc stall!
struct FnVramCheckpoint {
    std::unique_ptr<StaticVramArena> arena;
    bool                 allocated          = false;
    bool                 valid              = false;
    bool                 has_logits         = false;
    bool                 has_greedy         = false;
    int32_t              greedy_tok         = 0;
    int                  prefix_len         = 0;
    uint64_t             steering_salt      = 0ULL;
    int                  qsa_raw_rem        = 0;
    fn_launch::PleNgramHistoryPod      ple_hist{};
    std::vector<int32_t> tokens;

    float*         d_gdn_S      = nullptr;
    __nv_bfloat16* d_gdn_conv   = nullptr;
    __half*        d_ple_conv   = nullptr;
    float*         d_logits     = nullptr;
    std::vector<__half*>        d_qsa_ktail;
    std::vector<__half*>        d_qsa_vtail;
    std::vector<int32_t*>       d_qsa_tpid;
    std::vector<float*>         d_qsa_raw_rem; // [3, 128] per layer
    std::vector<__nv_bfloat16*> d_dflash_swa_k;
    std::vector<__nv_bfloat16*> d_dflash_swa_v;
};

struct FnStopStringFilter {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string buf;

    void init(const std::vector<std::string>& s) {
        stops.clear();
        max_len = 0;
        buf.clear();
        for (const auto& x : s) {
            if (!x.empty()) {
                stops.push_back(x);
                if (x.size() > max_len) max_len = x.size();
            }
        }
    }
    bool feed(const std::string& piece, std::string& emit_out) {
        emit_out.clear();
        if (stops.empty()) { emit_out = piece; return false; }
        buf += piece;
        size_t earliest = std::string::npos;
        for (const auto& st : stops) {
            size_t p = buf.find(st);
            if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                earliest = p;
            }
        }
        if (earliest != std::string::npos) {
            emit_out = buf.substr(0, earliest);
            buf.clear();
            return true;
        }
        if (buf.size() >= max_len) {
            const size_t keep = max_len - 1;
            const size_t emit_n = buf.size() - keep;
            emit_out = buf.substr(0, emit_n);
            buf.erase(0, emit_n);
        }
        return false;
    }
    void flush(std::string& emit_out) {
        emit_out = std::move(buf);
        buf.clear();
    }
};

// ============================================================================
// Section 4: FlashNextRunner (`IModelRunner`)
// ============================================================================
class FlashNextRunner final : public IModelRunner {
public:
    FlashNextRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta
    )
        : cfg_(cfg),
          tok_(std::move(tok)),
          chat_tmpl_(std::move(chat_tmpl)),
          meta_(parsed_meta),
          shape_(parsed_meta.shape)
    {
        auto t_boot0 = std::chrono::steady_clock::now();

        // 1) Extract Flash-Next architecture dimensions from metadata
        n_layers_       = (shape_.n_layers > 0) ? shape_.n_layers : 48;
        H_              = (shape_.hidden_size > 0) ? shape_.hidden_size : 2560;
        V_              = (shape_.vocab_size > 0) ? shape_.vocab_size : 248320;
        hc_count_       = (shape_.hc_count > 0) ? shape_.hc_count : 4;
        hc_lowrank_     = (shape_.hc_lowrank > 0) ? shape_.hc_lowrank : 320;
        ple_layer_idx_  = (shape_.ple_layer_idx >= 0) ? shape_.ple_layer_idx : 1;
        ple_embed_dim_  = (shape_.ple_embed_dim > 0) ? shape_.ple_embed_dim : 2560;
        rms_norm_eps_   = (shape_.rms_norm_eps > 0.0f) ? shape_.rms_norm_eps : 1e-6f;

        gdn_hk_         = (shape_.gdn_k_heads > 0) ? shape_.gdn_k_heads : 16;
        gdn_hv_         = (shape_.gdn_v_heads > 0) ? shape_.gdn_v_heads : 48;
        gdn_d_          = (shape_.gdn_head_dim > 0) ? shape_.gdn_head_dim : 128;
        gdn_c_qkv_      = (2 * gdn_hk_ + gdn_hv_) * gdn_d_;
        gdn_c_z_        = gdn_hv_ * gdn_d_;

        qsa_hq_         = (shape_.qsa_q_heads > 0) ? shape_.qsa_q_heads : 24;
        qsa_hkv_        = (shape_.qsa_kv_heads > 0) ? shape_.qsa_kv_heads : 2;
        qsa_d_          = (shape_.qsa_head_dim > 0) ? shape_.qsa_head_dim : 256;
        qsa_rope_theta_ = (shape_.rope_theta > 0.0f) ? shape_.rope_theta : 10000000.0f;

        idx_h_          = (shape_.idx_n_heads > 0) ? shape_.idx_n_heads : 4;
        idx_d_          = (shape_.idx_head_dim > 0) ? shape_.idx_head_dim : 128;
        idx_cr_         = (shape_.idx_compress_ratio > 0) ? shape_.idx_compress_ratio : 4;
        idx_budget_     = (shape_.idx_budget > 0) ? shape_.idx_budget : 2048;

        E_              = (shape_.n_experts > 0) ? shape_.n_experts : 512;
        top_k_          = 10;
        for (int tk : shape_.layer_top_k) {
            if (tk > 0) { top_k_ = tk; break; }
        }
        moe_inter_      = (shape_.moe_intermediate > 0) ? shape_.moe_intermediate : 640;
        shared_inter_   = (shape_.shared_intermediate > 0) ? shape_.shared_intermediate : 640;

        use_fast_ops_   = (H_ == 2560 && hc_lowrank_ == 320);

        if (hc_count_ != 4 || gdn_d_ != 128 || qsa_d_ != 256 || idx_h_ != 4 || idx_d_ != 128 || idx_cr_ != 4) {
            throw std::runtime_error("FlashNextRunner: unsupported kernel geometry in container metadata");
        }

        // Track E8-0/E8-2/E8-3: Fail-closed KV mode validation (k4v4, defect, nvfp4, k6v4)
        const RequestedKvMode req_kv = effective_requested_kv_mode(cfg_);
        switch (req_kv) {
            case RequestedKvMode::Auto:
            case RequestedKvMode::K4v4:
                kv_mode_ = KvMode::K4v4;
                break;
            case RequestedKvMode::Defect:
                if (shape_.rope_factor > 1.0f) {
                    throw std::runtime_error(
                        "FlashNextRunner: KV mode 'defect' is not yet supported with YaRN RoPE (rope_factor > 1.0); "
                        "use 'k4v4', 'k6v4', or 'nvfp4'.");
                }
                kv_mode_ = KvMode::Defect;
                break;
            case RequestedKvMode::Nvfp4:
                kv_mode_ = KvMode::Nvfp4;
                break;
            case RequestedKvMode::K6v4:
                kv_mode_ = KvMode::K6v4;
                break;
            default:
                throw std::runtime_error(
                    std::string("FlashNextRunner: unsupported KV mode '") + kv_mode_name(req_kv) +
                    "' (supported modes for flash_next_exl3: k4v4, defect, nvfp4, k6v4)");
        }

        // Context, Rolling Tail, Prefill chunk, SessionSam config
        const int default_ctx = (meta_.default_max_ctx > 0) ? meta_.default_max_ctx : 262144;
        max_ctx_ = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : default_ctx;
        if (max_ctx_ < 128) max_ctx_ = 128;
        num_kv_pages_   = (max_ctx_ + 511) / 512;
        tail_pages_     = fn_tail_pages_default();
        max_idx_blocks_ = (max_ctx_ + 3) / 4;
        prefill_chunk_explicit_ = (cfg_.prefill_chunk_override > 0) || fn_prefill_chunk_explicit();
        prefill_chunk_ = (cfg_.prefill_chunk_override > 0)
            ? (std::max)(32, (std::min)(cfg_.prefill_chunk_override, 4096))
            : fn_prefill_chunk_default();
        if (prefill_chunk_ > max_ctx_) prefill_chunk_ = max_ctx_;

        sam_enabled_   = !cfg_.no_sam && fn_env_bool("OPTC_FLASH_NEXT_SAM", true);
        const int env_sam_k = fn_env_int("OPTC_FLASH_NEXT_SAM_MAX_K", 63);
        sam_max_k_     = cfg_.sam_max_k_explicit
            ? (std::max)(1, (std::min)(cfg_.sam_max_k, 63))
            : (cfg_.sam_k_explicit ? (std::max)(1, (std::min)(cfg_.sam_k, 63))
                                   : (std::max)(1, (std::min)(env_sam_k, 63)));
        sam_min_match_ = cfg_.sam_min_match_explicit ? cfg_.sam_min_match : 6;
        vmm_kv_enabled_     = fn_vmm_kv_enabled();
        defect_kv_          = (kv_mode_ == KvMode::Defect);
        cold_kv_prefetch_   = cfg_.cold_kv_prefetch || fn_env_bool("OPTC_COLD_KV_PREFETCH", false);
        if ((cfg_.cold_kv_enabled || cold_kv_prefetch_) && kv_mode_ != KvMode::K4v4) {
            fprintf(stderr,
                    "[flash-next] Warning: Cold-KV on Flash-Next requires K4V4 KV mode (active mode=%s); disabling Cold-KV.\n",
                    kv_mode_short_name());
        }
        cold_kv_enabled_    = (cfg_.cold_kv_enabled || cold_kv_prefetch_) && (kv_mode_ == KvMode::K4v4);
        kv_retrieve_stride_ = (std::max)(1, (cfg_.kv_retrieve_stride > 1)
            ? cfg_.kv_retrieve_stride : fn_env_int("OPTC_KV_RETRIEVE_STRIDE", 1));
        if (cold_kv_enabled_) {
            const int req_hot = (cfg_.cold_kv_hot_blocks > 0)
                ? cfg_.cold_kv_hot_blocks
                : fn_env_int("OPTC_COLD_KV_HOT_BLOCKS", 4096);
            const int min_hot = (idx_budget_ <= 128) ? 128 : 1024;
            cold_kv_hot_blocks_ = (std::max)(min_hot, ((req_hot + 127) / 128) * 128);
        }

        moe_prune_cfg_ = parse_moe_prune_from_env();
#ifdef OPTC_SERVER_CONFIG_HAS_MOE_PRUNE
        if (cfg_.moe_topp_explicit || (cfg_.moe_topp > 0.0f && cfg_.moe_topp < 1.0f)) {
            moe_prune_cfg_.topp = cfg_.moe_topp;
        }
        if (cfg_.moe_min_rel_w_explicit || (cfg_.moe_min_rel_w > 0.0f && cfg_.moe_min_rel_w < 1.0f)) {
            moe_prune_cfg_.min_rel_w = cfg_.moe_min_rel_w;
        }
        if (cfg_.moe_min_k_explicit || cfg_.moe_min_k > 0) {
            moe_prune_cfg_.min_k = (std::max)(0, (std::min)(cfg_.moe_min_k, 64));
        }
        if (cfg_.moe_prune_min_t_explicit || cfg_.moe_prune_min_t != 2) {
            moe_prune_cfg_.min_t = (std::max)(1, (std::min)(cfg_.moe_prune_min_t, 64));
        }
#endif
        sticky_router_tel_enabled_ = fn_env_bool("OPTC_STICKY_ROUTER_TELEMETRY", false);
        sticky_router_tel_per_req_ = fn_env_bool("OPTC_STICKY_ROUTER_TELEMETRY_PER_REQ", true);
        if (sticky_router_tel_enabled_) {
            OPTC_CK(cudaMalloc(&d_sticky_accum_, sizeof(fn_launch::Exl3StickyRouterAccumPod)));
            OPTC_CK(cudaMemset(d_sticky_accum_, 0, sizeof(fn_launch::Exl3StickyRouterAccumPod)));
        }
        sparse_pp_cfg_ = optc::tier_c::sparse_prefill_moe_config_from_env();
        if (sparse_pp_cfg_.enabled()) {
            const int eff_lmax = (sparse_pp_cfg_.layer_max < 0)
                ? (n_layers_ + sparse_pp_cfg_.layer_max)
                : ((sparse_pp_cfg_.layer_max == 0 || sparse_pp_cfg_.layer_max > n_layers_) ? n_layers_ : sparse_pp_cfg_.layer_max);
            fprintf(stderr,
                    "[FLASH-NEXT] Prefill-only adaptive sparse MoE enabled: mode=%d k_low=%d tau=%.3f beta_tau=%.3f sink=%d tail=%d min_prompt=%d layers=[%d,%d) qsa_policy=%d\n",
                    sparse_pp_cfg_.mode, sparse_pp_cfg_.k_low, sparse_pp_cfg_.tau, sparse_pp_cfg_.beta_tau,
                    sparse_pp_cfg_.sink_tokens, sparse_pp_cfg_.tail_tokens, sparse_pp_cfg_.min_prompt,
                    sparse_pp_cfg_.layer_min, eff_lmax, sparse_pp_cfg_.qsa_policy);
            if (optc::tier_c::sparse_prefill_stats_enabled()) {
                OPTC_CK(cudaMalloc(&d_sparse_pp_stats_, sizeof(fn_launch::SparsePrefillStatsAccumPod)));
                OPTC_CK(cudaMemset(d_sparse_pp_stats_, 0, sizeof(fn_launch::SparsePrefillStatsAccumPod)));
            }
        }

        auto ms_since = [](auto a, auto b) -> double {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        // 2) Open .jane (+ optional DFlash-2 .jane) & launch overlapped Win32 Direct IOCP pre-read!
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
            !fn_verify_checksum() &&
            fast_boot::parse_boot_io_mode() != fast_boot::BootIoMode::LEGACY &&
            tgt_contig && drf_contig &&
            (tgt_payload >= (4ULL << 20));
        std::unique_ptr<fn_launch::FastBootHandle, decltype(&fn_launch::fast_boot_destroy)>
            fast_loader(use_fast_boot ? fn_launch::fast_boot_create() : nullptr, &fn_launch::fast_boot_destroy);
        if (use_fast_boot) {
            std::vector<fn_launch::FastBootSegPod> segs;
            segs.push_back(fn_launch::FastBootSegPod{cfg_.model_path.c_str(), tgt_fstart, tgt_fend});
            if (draft_rd) {
                segs.push_back(fn_launch::FastBootSegPod{cfg_.drafter_path.c_str(), drf_fstart, drf_fend});
            }
            fn_launch::fast_boot_start_preread(fast_loader.get(), segs.data(), segs.size());
        }
#else
        const bool use_fast_boot = false;
#endif
        auto t_open1 = std::chrono::steady_clock::now();

        // 3) Auto-discover & open ng3 PLE Direct-NVMe CLOCK store (strictly <= 2.0 GiB default!)
        //    Runs while NVMe IOCP pre-read is already in flight!
        auto t_ple0 = std::chrono::steady_clock::now();
        open_ple_store_from_config(target_rd.metadata_json());
        auto t_ple1 = std::chrono::steady_clock::now();

        // 4) Initialize CUDA context, streams & events
        auto t_cu0 = std::chrono::steady_clock::now();
        cudaDeviceProp prop{};
        OPTC_CK(cudaGetDeviceProperties(&prop, 0));
        gpu_name_ = prop.name;
        OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_shared_, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_ple_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_snap_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_hydra_,  cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_done_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ple_ready_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_mlp_fork_,    cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_shared_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_join_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_start_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_p1_,         cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_all_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_restore_start_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_restore_target_,  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_restore_dflash_,  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_hydra_h0_,        cudaEventDisableTiming));
        // Configure YaRN RoPE constant tables (factor <= 1.0f sets active=0 -> 100% exact legacy bit-for-bit!)
        OPTC_CK(fn_launch::set_yarn_rope_params(qsa_rope_theta_, shape_.rope_factor, shape_.rope_orig_max_pos));
        OPTC_CK(fn_batch::set_yarn_rope_params(qsa_rope_theta_, shape_.rope_factor, shape_.rope_orig_max_pos));
        auto t_cu1 = std::chrono::steady_clock::now();

        // 5) Allocate weight arenas + bind pointers + stream weights overlapped with runtime arena!
        double vram_alloc_ms = 0.0;
        double rt_init_ms    = 0.0;
        double prewarm_ms    = 0.0;
        double io_wait_ms    = 0.0;
        fast_boot::FastBootStats fb_stats{};
#if defined(_WIN32)
        if (use_fast_boot) {
            auto t_va0 = std::chrono::steady_clock::now();
            weight_arena_ = std::make_unique<StaticVramArena>(static_cast<size_t>(tgt_payload) + 4096ULL);
            uint8_t* d_tgt_base = weight_arena_->alloc_typed<uint8_t>(static_cast<size_t>(tgt_payload));
            load_target_weights(target_rd, d_tgt_base, tgt_fstart);

            std::vector<uint8_t*> d_dsts;
            d_dsts.push_back(d_tgt_base);
            if (draft_rd) {
                drafter_weight_arena_ = std::make_unique<StaticVramArena>(static_cast<size_t>(drf_payload) + 4096ULL);
                uint8_t* d_drf_base = drafter_weight_arena_->alloc_typed<uint8_t>(static_cast<size_t>(drf_payload));
                load_drafter_weights(*draft_rd, d_drf_base, drf_fstart, static_cast<size_t>(drf_payload));
                d_dsts.push_back(d_drf_base);
            }
            auto t_va1 = std::chrono::steady_clock::now();
            vram_alloc_ms = ms_since(t_va0, t_va1);
            fn_launch::fast_boot_start_streaming_async(fast_loader.get(), d_dsts.data(), d_dsts.size());

            auto t_rt0 = std::chrono::steady_clock::now();
            allocate_runtime_arena();
            allocate_mapped_io();
            auto t_rt1 = std::chrono::steady_clock::now();
            rt_init_ms = ms_since(t_rt0, t_rt1);
        } else
#endif
        {
            auto t_va0 = std::chrono::steady_clock::now();
            load_target_weights(target_rd, nullptr, 0ULL);
            if (draft_rd) {
                load_drafter_weights(*draft_rd, nullptr, 0ULL);
            }
            auto t_va1 = std::chrono::steady_clock::now();
            vram_alloc_ms = ms_since(t_va0, t_va1);
            auto t_rt0 = std::chrono::steady_clock::now();
            allocate_runtime_arena();
            allocate_mapped_io();
            auto t_rt1 = std::chrono::steady_clock::now();
            rt_init_ms = ms_since(t_rt0, t_rt1);
        }

        // 6) Finish tokenizer load (overlapped!)
        auto t_tok0 = std::chrono::steady_clock::now();
        if (finish_tok_load) finish_tok_load();
        if (!tok_) throw std::runtime_error("FlashNextRunner requires a valid ITokenizer");
        if (!chat_tmpl_) {
            chat_tmpl_ = cfg_.reasoning_effort.empty()
                ? create_chat_template(shape_.chat_template.empty() ? "qwen4" : shape_.chat_template)
                : std::static_pointer_cast<const IChatTemplate>(
                      std::make_shared<Qwen4ChatTemplate>(cfg_.reasoning_effort));
        }

        eos_ids_.clear();
        for (int id : shape_.eos_token_ids) {
            if (id >= 0 && id < V_) eos_ids_.push_back(id);
        }
        if (eos_ids_.empty()) eos_ids_.push_back((V_ > 248044) ? 248044 : 2);

        const ChatTemplateTags tags = chat_tmpl_->tags();
        supports_think_   = tags.supports_thinking;
        think_close_tag_  = tags.think_close;
        answer_room_mode_ = cfg_.answer_room_mode;
        if (!tags.think_close.empty()) {
            const auto ids = tok_->encode(tags.think_close);
            if (ids.size() == 1 && ids[0] >= 0 && ids[0] < V_) think_end_tok_ = ids[0];
        }
        if (supports_think_) {
            const auto sids = tok_->encode("<think>");
            if (sids.size() == 1 && sids[0] >= 0 && sids[0] < V_) think_start_tok_ = sids[0];
        }
        if (supports_think_ && !tags.answer_room_wrap_phrase.empty()) {
            think_wrap_str_     = tags.answer_room_wrap_phrase;
            think_wrap_raw_ids_ = tok_->encode(think_wrap_str_);
        }
        auto t_tok1 = std::chrono::steady_clock::now();

        const bool overlap_boot_prewarm = use_fast_boot && fn_boot_overlap_enabled();
        auto run_post_arena_init_and_prewarm = [&]() {
            auto t_pw0 = std::chrono::steady_clock::now();
            reset_live_state_locked();
            allocate_vram_checkpoint();
            preallocate_snapshot_pool();
            OPTC_CK(cudaStreamSynchronize(st_main_));
            init_batch_resources();

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            // Wave F2 + SS-2: Pre-warm bucketed greedy SAM / Hydra / Warm-Suffix graphs (`T={4,8,16,24,32,48,64}`)
            // & VRAM-ckpt restore graph on real models (`V >= 4096`) so first hit pays 0 ms `cudaGraphInstantiate` stall!
            // Skip graph pre-warm when M5 Tiered-MoE is active (host-driven PCIe expert streaming runs eagerly).
            if (!tiered_moe_enabled_ && fn_prewarm_graphs_enabled() && V_ >= 4096 && use_fast_ops_) {
                if (vram_ckpt_.allocated) {
                    ensure_vckpt_restore_graph();
                }
                if (fn_sam_graphs_enabled()) {
                    for (int b = 0; b < kSamBuckets; ++b) {
                        (void)ensure_sam_graph(b, /*greedy=*/true);
                        if (fn_sam_sampled_enabled()) {
                            (void)ensure_sam_graph(b, /*greedy=*/false);
                        }
                    }
                }
                // Wave F5-B1: When overlapping behind 4.47s NVMe streaming, also pre-warm DFlash-2 SPEC_WHILE graphs
                // for free so the first request pays 0 ms graph capture stall!
                if (overlap_boot_prewarm && fn_boot_prewarm_spec_enabled() && drafter_enabled_) {
                    ensure_spec_graph_impl(/*greedy=*/true,  /*is_while=*/true);
                    ensure_spec_graph_impl(/*greedy=*/false, /*is_while=*/true);
                }
            }
#endif
            auto t_pw1 = std::chrono::steady_clock::now();
            prewarm_ms = ms_since(t_pw0, t_pw1);
        };

        if (overlap_boot_prewarm) {
            run_post_arena_init_and_prewarm();
        }

#if defined(_WIN32)
        if (use_fast_boot) {
            auto t_io0 = std::chrono::steady_clock::now();
            fb_stats = fn_launch::fast_boot_wait_streaming_stats(fast_loader.get(), /*defer_cleanup_async=*/false);
            auto t_io1 = std::chrono::steady_clock::now();
            io_wait_ms = ms_since(t_io0, t_io1);
        }
#endif

        if (!overlap_boot_prewarm) {
            run_post_arena_init_and_prewarm();
        }

        // 6b) Start lightweight non-blocking PLE vocab unigram pre-warm (strictly <= ple_cache_bytes_!)
        start_ple_background_warm();

        auto t_boot1 = std::chrono::steady_clock::now();
        boot_ms_ = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

        if (fast_boot::boot_profile_enabled()) {
            const double tot_gb = static_cast<double>(tgt_payload + drf_payload) / 1e9;
            const double eff_gbps = (boot_ms_ > 0.0) ? (tot_gb / (boot_ms_ * 1e-3)) : 0.0;
            std::fprintf(stderr,
                "[flash-next-boot] fast=%d overlap=%d mode=%s chunk=%zuMiB qd=%zu slots=%zu | "
                "open=%.1fms ple=%.1fms cuda=%.1fms vram=%.1fms rt=%.1fms tok=%.1fms prewarm=%.1fms io_wait=%.1fms | "
                "iocp=%.1fms preread=%.1fMiB pin_alloc=%.1fms h2d_tail=%.1fms cleanup=%.1fms dma=%zu | "
                "total=%.1fms (%.2f GB/s)\n",
                use_fast_boot ? 1 : 0,
                overlap_boot_prewarm ? 1 : 0,
                use_fast_boot ? fast_boot::boot_io_mode_name(fb_stats.chosen_mode) : "LEGACY",
                fb_stats.chunk_bytes >> 20, fb_stats.qd, fb_stats.n_slots,
                ms_since(t_open0, t_open1), ms_since(t_ple0, t_ple1), ms_since(t_cu0, t_cu1),
                vram_alloc_ms, rt_init_ms, ms_since(t_tok0, t_tok1), prewarm_ms, io_wait_ms,
                fb_stats.iocp_ms, static_cast<double>(fb_stats.preread_bytes) / 1048576.0,
                fb_stats.pin_alloc_ms, fb_stats.h2d_tail_ms, fb_stats.cleanup_ms, fb_stats.dma_copies,
                boot_ms_, eff_gbps);
        }

        // 7) Initialize M5 2-Tier VRAM+RAM EXL3 Routed Experts (when backbone .jane delegates experts to .opme!)
        if (tiered_moe_enabled_) {
            const std::string opme_path = resolve_tiered_opme_path();
            const int tiered_max_T = (std::max)(prefill_chunk_, fn_launch::kMaxSpecCap);
            tiered_moe_ = std::make_unique<fn_tiered::FnTieredExl3Moe>();
            tiered_moe_->init(opme_path, n_layers_, E_, top_k_, H_, moe_inter_, tiered_max_T);
            const auto ms = tiered_moe_->stats();
            std::printf(
                "[FLASH-NEXT] M5 Tiered-EXL3 ACTIVE (%s, bits_x2=%d): hot=%d/%d/L VRAM (%.2f GiB), "
                "ram=%d slots (%.2f GiB, pinned=%d/%d %.2f GiB, chunks=%d), nvme=%d, zipf=%d | eager DFlash-2/SAM mode\n",
                opme_path.c_str(), ms.bits_x2, ms.hot_slots_per_layer, ms.num_experts, ms.vram_gib,
                ms.ram_slots, ms.ram_gib, ms.ram_pinned_slots, ms.ram_slots, ms.ram_pinned_gib,
                ms.ram_chunks, ms.nvme_open ? 1 : 0, ms.zipf_enabled ? 1 : 0);
        }

        // 7b) Initialize Online Bayesian Speculation Controller & Persistent NVMe Disk KV Cache
        init_bayesian_spec_controller();

        // 8) Populate RunnerInfo
        const bool ple_ram = ple_loaded_ && fn_launch::ple_store_is_ram_resident(ple_store_.get());
        info_.model_id      = cfg_.model_id_override.empty() ? shape_.name : cfg_.model_id_override;
        info_.arch_family   = "flash_next_exl3";
        info_.max_context   = max_ctx_;
        info_.vocab_size    = V_;
        info_.is_gpu_engine = true;
        info_.gpu_label     = gpu_name_;
        if (shape_.rope_factor > 1.0f) {
            info_.supported_kv_modes = {"k4v4", "nvfp4", "k6v4"};
        } else {
            info_.supported_kv_modes = {"k4v4", "defect", "nvfp4", "k6v4"};
        }
        auto kv_base_label = [&]() -> std::string {
            const bool vmm = vmm_kv_active_any();
            const std::string pfx = vmm ? "VMM-Lazy " : "";
            switch (kv_mode_) {
                case KvMode::Defect:
                    return pfx + (d_defect_kv_cb_ ? "DEFECT-544 DKM1 (2.13 BPE) + FP16 Rolling Tail ("
                                                  : "DEFECT-544 (2.13 BPE) + FP16 Rolling Tail (");
                case KvMode::Nvfp4:
                    return pfx + "NVFP4-G16 (4.63 BPE) + FP16 Rolling Tail (";
                case KvMode::K6v4:
                    return pfx + "K6V4 (5.13 BPE) + FP16 Rolling Tail (";
                case KvMode::K4v4:
                default:
                    return pfx + "K4V4 + FP16 Rolling Tail (";
            }
        };
        info_.kv_label      = std::string(cold_kv_enabled_
                                  ? ("Cold-KV DeepSelect-v2 (" + std::to_string(cold_kv_hot_blocks_) + " hot blks/L, UVA" +
                                     (fn_launch::cold_kv_v2_tier3_enabled(cold_kv_v2_.get()) ? "+Tier3-NVMe" : "") +
                                     ") + FP16 Rolling Tail (")
                                  : kv_base_label()) +
                              std::to_string(tail_pages_ * 512) +
                              "t)" +
                              (kv_retrieve_stride_ > 1 ? (" + StrideKV(s=" + std::to_string(kv_retrieve_stride_) + ")") : "") +
                              " + " + std::to_string(n_gdn_layers_) + "L GDN + " +
                              (ple_ram ? "RAM-Resident PLE (" : "Direct-NVMe PLE (") +
                              std::to_string(ple_cache_bytes_ >> 20) +
                              (ple_ram ? " MiB RAM)" : " MiB CLOCK)");
        info_.drafter_label = drafter_enabled_
            ? ((use_tree_dflash_ ? "DFlash-2 Tree (" : "DFlash-2 Linear (") +
               std::to_string(dflash_cfg_.n_layers) + "L, B=" +
               std::to_string(use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) +
               (sam_enabled_ ? (" + SAM K=" + std::to_string(sam_max_k_)) : "") +
               (bayesian_spec_.config().bayesian_enabled ? " + Bayes" : "") + ")")
            : (hydra_enabled_
                ? (hydra_.label() + (sam_enabled_ ? (" + SAM K=" + std::to_string(sam_max_k_)) : ""))
                : (sam_enabled_ ? ("SessionSam K=" + std::to_string(sam_max_k_)) : "OFF"));

        init_disk_kv_cache();

        // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering adapter (0 B when --thinkingless not set)
        if (!cfg_.thinkingless_path.empty()) {
            load_thinkingless_adapter_locked();
        }
        if (cfg_.mid_edit_heal_enabled) {
            std::fprintf(stderr,
                "[FLASH-NEXT] Note: --mid-edit-heal is not yet wired for Flash-Next (GDN+QSA parity path pending); "
                "using exact prefix cache.\n");
        }

        std::printf(
            "[FLASH-NEXT] Ready in %.1f ms | %dL (%d GDN + %d QSA) H=%d V=%d E=%d top-%d | "
            "ctx=%d tail=%dt vmm=%s (%.1f/%.1f MiB) | PLE=%s (%.0f MiB %s) | Drafter=%s | DiskKV=%s\n",
            boot_ms_, n_layers_, n_gdn_layers_, n_qsa_layers_, H_, V_, E_, top_k_,
            max_ctx_, tail_pages_ * 512,
            vmm_kv_active_any() ? "ON" : "OFF",
            static_cast<double>(vmm_kv_committed_bytes()) / 1048576.0,
            static_cast<double>(vmm_kv_reserved_bytes()) / 1048576.0,
            ple_loaded_ ? ple_path_resolved_.c_str() : "NONE",
            static_cast<double>(ple_cache_bytes_) / (1024.0 * 1024.0),
            ple_ram ? "RAM" : "CLOCK",
            info_.drafter_label.c_str(),
            disk_kv_cache_ ? cfg_.kv_cache_dir.c_str() : "OFF");
    }

    ~FlashNextRunner() override {
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        if (st_hydra_)  (void)cudaStreamSynchronize(st_hydra_);
        if (st_shared_) (void)cudaStreamSynchronize(st_shared_);
        if (st_main_)   (void)cudaStreamSynchronize(st_main_);
        if (tiered_moe_) {
            tiered_moe_->release();
            tiered_moe_.reset();
        }
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (ple_store_) {
            fn_launch::ple_store_stop(ple_store_.get());
            ple_prefetcher_running_ = false;
        }
        auto destroy_exec = [](cudaGraphExec_t& e) {
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        };
        destroy_exec(g_dec_greedy_exec_);
        destroy_exec(g_dec_sample_exec_);
        destroy_exec(g_while_greedy_exec_);
        destroy_exec(g_while_sample_exec_);
        destroy_exec(g_spec_greedy_exec_);
        destroy_exec(g_spec_sample_exec_);
        destroy_exec(g_spec_while_greedy_exec_);
        destroy_exec(g_spec_while_sample_exec_);
        for (int b = 0; b < kSamBuckets; ++b) {
            destroy_exec(g_sam_greedy_exec_[b]);
            destroy_exec(g_sam_sample_exec_[b]);
        }
        for (auto& spg : short_pf_graphs_) {
            destroy_exec(spg.exec);
        }
        short_pf_graphs_.clear();
        destroy_exec(g_vckpt_restore_exec_);

        free_batch_spec_arena_locked();
        destroy_batch_draft_graphs();
        draft_kv_slab_.reset();
        free_batch_engine_scratch();
        free_gpu_logprobs_scratch();
        batch_cow_gdn_cache_.clear();
        batch_cow_pinned_pool_.clear();
        qsa_kv_pool_.reset();
        state_slab_.reset();

        prefix_pool_.clear();
        snap_free_pool_.clear();
        disk_kv_dma_ring_.release();
        vram_ckpt_.arena.reset();
        cold_kv_v2_.reset();
        batch_cold_kv_v2_.reset();
        vmm_qsa_k4v4_.clear();
        vmm_qsa_sc_.clear();
        vmm_qsa_blk_i8_.clear();
        vmm_qsa_blk_sc_.clear();
        runtime_arena_.reset();
        drafter_weight_arena_.reset();
        weight_arena_.reset();

        if (h_mapped_io_)     cudaFreeHost(h_mapped_io_);
        if (h_while_io_)      cudaFreeHost(h_while_io_);
        if (h_spec_while_io_) cudaFreeHost(h_spec_while_io_);
        if (h_ple_io_)        cudaFreeHost(h_ple_io_);
        if (d_sticky_accum_)             cudaFree(d_sticky_accum_);
        if (d_sparse_beta_score_)        { cudaFree(d_sparse_beta_score_); d_sparse_beta_score_ = nullptr; }
        if (d_sparse_beta_sum_)          { cudaFree(d_sparse_beta_sum_);   d_sparse_beta_sum_   = nullptr; }
        sparse_beta_cap_ = 0;
        if (d_sparse_pp_stats_)          { cudaFree(d_sparse_pp_stats_);   d_sparse_pp_stats_   = nullptr; }
        if (d_tl_vecs_)                  cudaFree(d_tl_vecs_);
        if (d_tl_solo_scale_)            cudaFree(d_tl_solo_scale_);
        if (d_tl_batch_row_scales_)      cudaFree(d_tl_batch_row_scales_);
        if (h_tl_batch_row_scales_pinned_) cudaFreeHost(h_tl_batch_row_scales_pinned_);

        if (ev_hydra_h0_)       cudaEventDestroy(ev_hydra_h0_);
        if (ev_restore_dflash_) cudaEventDestroy(ev_restore_dflash_);
        if (ev_restore_target_) cudaEventDestroy(ev_restore_target_);
        if (ev_restore_start_)  cudaEventDestroy(ev_restore_start_);
        if (ev_snap_all_)       cudaEventDestroy(ev_snap_all_);
        if (ev_snap_p1_)     cudaEventDestroy(ev_snap_p1_);
        if (ev_snap_start_)  cudaEventDestroy(ev_snap_start_);
        if (ev_commit_join_) cudaEventDestroy(ev_commit_join_);
        if (ev_commit_fork_) cudaEventDestroy(ev_commit_fork_);
        if (ev_shared_done_) cudaEventDestroy(ev_shared_done_);
        if (ev_mlp_fork_)    cudaEventDestroy(ev_mlp_fork_);
        if (ev_ple_ready_)   cudaEventDestroy(ev_ple_ready_);
        if (ev_done_)        cudaEventDestroy(ev_done_);
        if (st_hydra_)       cudaStreamDestroy(st_hydra_);
        if (st_snap_)        cudaStreamDestroy(st_snap_);
        if (st_if_cap_)      cudaStreamDestroy(st_if_cap_);
        if (st_ple_)         cudaStreamDestroy(st_ple_);
        if (st_shared_)      cudaStreamDestroy(st_shared_);
        if (st_main_)        cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override { hooks_ = hooks; }

    std::string router_telemetry_json_fragment() const {
        if (!sticky_router_tel_enabled_) return {};
        fn_launch::Exl3StickyRouterAccumPod acc{};
        {
            std::lock_guard<std::mutex> rlk(router_tel_mu_);
            acc = last_router_tel_;
        }
        const double mean_t = (acc.sample_count > 0)
            ? (static_cast<double>(acc.sum_tokens) / static_cast<double>(acc.sample_count)) : 0.0;
        const double mean_u = (acc.sample_count > 0)
            ? (static_cast<double>(acc.sum_unique_experts) / static_cast<double>(acc.sample_count)) : 0.0;
        const double k_eff = (acc.sum_tokens > 0)
            ? (static_cast<double>(acc.sum_active_slots) / static_cast<double>(acc.sum_tokens)) : 0.0;
        const double pruned_pct = (acc.sum_nominal_slots > 0)
            ? (100.0 * (1.0 - static_cast<double>(acc.sum_active_slots) / static_cast<double>(acc.sum_nominal_slots))) : 0.0;
        const double jacc = (acc.sample_count > 0)
            ? (acc.sum_jaccard / static_cast<double>(acc.sample_count)) : 0.0;
        const double hbm_r = (acc.sample_count > 0)
            ? (acc.sum_hbm_ratio / static_cast<double>(acc.sample_count)) : 0.0;
        char rbuf[512];
        std::snprintf(rbuf, sizeof(rbuf),
            ",\"router_telemetry\":{\"enabled\":true,\"samples\":%llu,\"mean_t\":%.2f,\"mean_u\":%.2f,"
            "\"k_eff\":%.2f,\"nominal_top_k\":%d,\"pruned_pct\":%.1f,\"jaccard\":%.3f,\"hbm_ratio\":%.3f}",
            static_cast<unsigned long long>(acc.sample_count),
            mean_t, mean_u, k_eff, top_k_, pruned_pct, jacc, hbm_r);
        return std::string(rbuf);
    }

    std::string health_extra_json() const override {
        const double vmm_solo_mb = static_cast<double>(vmm_kv_committed_bytes()) / 1048576.0;
        const double vmm_bkv_mb  = qsa_kv_pool_.is_valid()
            ? (static_cast<double>(qsa_kv_pool_.stats().committed_bytes) / 1048576.0) : 0.0;
        const double vmm_bslb_mb = state_slab_.is_valid()
            ? (static_cast<double>(state_slab_.stats().committed_bytes) / 1048576.0) : 0.0;
        const auto pstats_h = ple_loaded_ ? fn_launch::ple_store_stats(ple_store_.get()) : fn_launch::PleCacheStatsPod{};
        char buf[1280];
        std::snprintf(buf, sizeof(buf),
            "\"solospec_lora\":false,\"solospec_mode\":\"off\",\"drafter_v3\":false,\"drafter_dmtp\":false,"
            "\"drafter_dflash2\":%s,\"drafter_arch\":\"%s\",\"spec_tree_size\":%d,\"sam_max_k\":%d,"
            "\"tail_pages\":%d,\"ple_cache_mb\":%zu,\"ple_hot_tier\":%s,\"ple_hot_rows\":%zu,\"ple_hot_mib\":%.1f,\"ple_hot_load_ms\":%.1f,\"boot_ms\":%.1f,"
            "\"vmm_kv\":%s,\"vmm_kv_committed_mb\":%.2f,\"vmm_batch_kv_mb\":%.2f,\"vmm_batch_slab_mb\":%.2f,"
            "\"batch_max_slots\":%d,\"batch_kv_pages\":%d,"
            "\"spec_bayesian\":%s,\"sam_short_hit\":%s,\"disk_kv_cache\":%s",
            drafter_enabled_ ? "true" : "false",
            drafter_enabled_ ? "flash_next_dflash2" : (hydra_enabled_ ? "hydra_eagle_archc_v1" : "none"),
            drafter_enabled_ ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size)
                             : (hydra_enabled_ ? hydra_.block_size() : 1),
            sam_enabled_ ? sam_max_k_ : 0,
            tail_pages_,
            ple_cache_bytes_ >> 20,
            pstats_h.hot_tier_active ? "true" : "false",
            pstats_h.hot_tier_rows,
            static_cast<double>(pstats_h.hot_tier_bytes) / 1048576.0,
            pstats_h.hot_tier_load_ms,
            boot_ms_,
            vmm_kv_active_any() ? "true" : "false",
            vmm_solo_mb,
            vmm_bkv_mb,
            vmm_bslb_mb,
            batch_max_slots_configured_,
            batch_caps_.total_kv_pages,
            bayesian_spec_.config().bayesian_enabled ? "true" : "false",
            bayesian_spec_.config().sam_short_hit_enabled ? "true" : "false",
            disk_kv_cache_ ? "true" : "false");
        std::string out(buf);
        if (tl_loaded_) {
            char tlbuf[256];
            std::snprintf(tlbuf, sizeof(tlbuf),
                ",\"thinkingless\":true,\"thinkingless_layers\":%zu,\"thinkingless_default_scale\":%.4f,\"thinkingless_effort_gate\":\"%s\"",
                tl_entry_count_, static_cast<double>(tl_default_scale_), thinkingless_effort_gate_name(tl_gate_));
            out += tlbuf;
        }
        out += router_telemetry_json_fragment();
        return out;
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const double used_mib = static_cast<double>(tot_b - free_b) / 1048576.0;
        const double tot_mib  = static_cast<double>(tot_b) / 1048576.0;
        const auto pstats = ple_loaded_ ? fn_launch::ple_store_stats(ple_store_.get()) : fn_launch::PleCacheStatsPod{};
        const double vmm_bkv_mib  = qsa_kv_pool_.is_valid()
            ? (static_cast<double>(qsa_kv_pool_.stats().committed_bytes) / 1048576.0) : 0.0;
        const double vmm_bslb_mib = state_slab_.is_valid()
            ? (static_cast<double>(state_slab_.stats().committed_bytes) / 1048576.0) : 0.0;
        char buf[2048];
        const auto ptree_stats = prefix_pool_.stats();
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"kv_mode_key\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"boot_ms\":%.1f,"
            "\"ple_hit_rate\":%.4f,\"ple_cache_mib\":%.1f,"
            "\"ple_hot_tier\":%s,\"ple_hot_rows\":%zu,\"ple_hot_mib\":%.1f,\"ple_hot_load_ms\":%.1f,"
            "\"ple_hot_hit_rate\":%.4f,\"ple_nvme_reads\":%llu,\"ple_nvme_bytes_mib\":%.2f,\"ple_lookups\":%llu,"
            "\"vmm_kv\":%s,\"vmm_kv_committed_mib\":%.1f,\"vmm_kv_reserved_mib\":%.1f,"
            "\"vmm_batch_kv_mb\":%.2f,\"vmm_batch_slab_mb\":%.2f,\"batch_max_slots\":%d,\"batch_kv_pages\":%d,"
            "\"spec_bayesian\":%s,\"sam_short_rounds\":%llu,\"sam_burst_rounds\":%llu,\"spec_while_hijacks\":%llu,"
            "\"layer_prefill_passes\":%d,\"layer_prefill_width\":%d,\"layer_prefill_readbacks\":%llu,"
            "\"cold_kv_tier3\":%s,\"prefix_pool_nodes\":%zu,\"prefix_pool_ram_mib\":%.1f,"
            "\"disk_kv_enabled\":%s,\"disk_kv_dma_ring_mib\":%.1f,\"disk_kv_writes\":%llu,\"disk_kv_hits\":%llu,\"disk_kv_warm_loads\":%llu",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            kv_mode_short_name(),
            json_escape(info_.drafter_label).c_str(),
            max_ctx_, used_mib, tot_mib, boot_ms_,
            pstats.hit_rate,
            static_cast<double>(pstats.cache_allocated_bytes) / 1048576.0,
            pstats.hot_tier_active ? "true" : "false",
            pstats.hot_tier_rows,
            static_cast<double>(pstats.hot_tier_bytes) / 1048576.0,
            pstats.hot_tier_load_ms,
            pstats.hot_tier_hit_rate,
            static_cast<unsigned long long>(pstats.nvme_read_ops),
            static_cast<double>(pstats.nvme_bytes_read) / 1048576.0,
            static_cast<unsigned long long>(pstats.lookups),
            vmm_kv_active_any() ? "true" : "false",
            static_cast<double>(vmm_kv_committed_bytes()) / 1048576.0,
            static_cast<double>(vmm_kv_reserved_bytes()) / 1048576.0,
            vmm_bkv_mib,
            vmm_bslb_mib,
            batch_max_slots_configured_,
            batch_caps_.total_kv_pages,
            bayesian_spec_.config().bayesian_enabled ? "true" : "false",
            static_cast<unsigned long long>(bayesian_sam_short_rounds_),
            static_cast<unsigned long long>(bayesian_sam_burst_rounds_),
            static_cast<unsigned long long>(bayesian_spec_while_hijacks_),
            last_layer_prefill_passes_,
            last_layer_prefill_width_,
            static_cast<unsigned long long>(last_layer_prefill_readbacks_),
            fn_launch::cold_kv_v2_tier3_enabled(cold_kv_v2_.get()) ? "true" : "false",
            ptree_stats.node_count,
            static_cast<double>(ptree_stats.total_ram_bytes) / 1048576.0,
            disk_kv_cache_ ? "true" : "false",
            static_cast<double>(disk_kv_dma_ring_.allocated_bytes()) / 1048576.0,
            static_cast<unsigned long long>(disk_kv_writes_),
            static_cast<unsigned long long>(disk_kv_hits_),
            static_cast<unsigned long long>(disk_kv_warm_loads_));
        std::string out(buf);
        if (tiered_moe_enabled_ && tiered_moe_) {
            const auto ms = tiered_moe_->stats();
            char m5buf[384];
            std::snprintf(m5buf, sizeof(m5buf),
                ",\"m5_tiered_moe\":true,\"m5_bits_x2\":%d,\"m5_hot_slots_per_layer\":%d,\"m5_num_experts\":%d,"
                "\"m5_ram_slots\":%d,\"m5_hot_hits\":%llu,\"m5_cold_streams\":%llu,\"m5_nvme_faults\":%llu,"
                "\"m5_zipf_swaps\":%llu,\"yarn_factor\":%.2f",
                ms.bits_x2, ms.hot_slots_per_layer, ms.num_experts, ms.ram_slots,
                static_cast<unsigned long long>(ms.hot_hits),
                static_cast<unsigned long long>(ms.cold_streams),
                static_cast<unsigned long long>(ms.nvme_faults),
                static_cast<unsigned long long>(ms.zipf_swaps),
                static_cast<double>(shape_.rope_factor));
            out += m5buf;
        }
        out += router_telemetry_json_fragment();
        return out;
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (tiered_moe_) tiered_moe_->reset_conversation();
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        prefix_pool_.clear([&](auto& evicted) {
            if (evicted.payload && evicted.payload->buf.ptr) {
                snap_free_pool_.push_back(std::move(evicted.payload->buf));
            }
        });
        snap_in_flight_node_ = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
        vram_ckpt_.valid = false;
        vram_ckpt_.tokens.clear();
        vram_ckpt_.steering_salt = 0ULL;
        vram_append_tokens_.clear();
        vram_append_steering_salt_ = 0ULL;
        live_tokens_.clear();
        live_valid_ = false;
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        live_steering_salt_ = 0ULL;
        session_sam_.reset();
        bayesian_spec_.reset();
        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
        trim_vmm_kv_to_initial_locked();
        if (batch_ready_ && !any_batch_slot_active_locked()) {
            if (state_slab_.is_valid()) {
                (void)state_slab_.trim_unused_tail();
            }
            if (qsa_kv_pool_.is_valid()) {
                qsa_kv_pool_.evict_all_prefix_cache();
                (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
            recycle_all_cow_gdn_cache_locked();
        }
        if (!any_batch_slot_active_locked() && optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
    }

    // Opt-in Elastic Desktop VRAM Yielding (`--auto-vram-yield`):
    // Reclaims idle solo VMM QSA KV backing up to `target_reclaim_bytes` while zero requests
    // are active, invalidating live/in-place VRAM prefix state while preserving host-RAM
    // `prefix_pool_` and `session_sam_`. Uses `try_to_lock` so active requests never block!
    size_t yield_idle_vram_for_pressure(size_t target_reclaim_bytes) override {
        if (target_reclaim_bytes == 0ULL || !vmm_kv_enabled_) return 0ULL;
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock() || solo_promoted_pending_) return 0ULL;
        if (any_batch_slot_active_locked()) return 0ULL;
        if (vmm_kv_committed_bytes() == 0ULL) return 0ULL;
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        size_t reclaimed = 0ULL;
        auto reclaim_vec = [&](std::vector<VmmLazyKvArena>& vec) noexcept {
            for (auto& a : vec) {
                if (reclaimed >= target_reclaim_bytes) break;
                if (a.is_valid()) {
                    reclaimed += a.yield_to_reclaimed_bytes(0ULL, target_reclaim_bytes - reclaimed);
                }
            }
        };
        reclaim_vec(vmm_qsa_k4v4_);
        reclaim_vec(vmm_qsa_sc_);
        reclaim_vec(vmm_qsa_blk_i8_);
        reclaim_vec(vmm_qsa_blk_sc_);
        if (reclaimed > 0ULL) {
            invalidate_solo_live_state_locked();
            live_tokens_.clear();
            cur_pos_ = 0;
        }
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        return reclaimed;
    }

    size_t flush_prefix_cache_to_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        size_t flushed = 0;
        const size_t cap = prefix_pool_.arena_capacity();
        for (size_t id = 1; id < cap; ++id) {
            FnPrefixSnapshot* snap = prefix_pool_.get_payload(static_cast<RadixPrefixPool<FnPrefixSnapshot>::NodeId>(id));
            if (!snap || snap->prefix_len <= 0 || !snap->buf.ptr) continue;
            if (snap->disk_persisted) {
                const std::string key = DiskKvCache::hash_tokens_hex(snap->tokens);
                const std::string fp  = disk_kv_fp_for_salt(snap->steering_salt);
                std::error_code ec;
                if (std::filesystem::exists(disk_kv_cache_->entry_path(fp, key), ec)) {
                    ++flushed;
                    continue;
                }
            }
            if (write_snapshot_to_disk_locked(*snap)) {
                (void)prefix_pool_.set_disk_hash(
                    static_cast<RadixPrefixPool<FnPrefixSnapshot>::NodeId>(id),
                    thinkingless_disk_cache_key(snap->steering_salt, DiskKvCache::hash_tokens_hex(snap->tokens)));
                ++flushed;
            }
        }
        return flushed;
    }

    size_t warm_prefix_cache_from_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        const size_t max_ram = effective_prefix_ram_bytes();
        if (max_ram == 0) return 0;

        const auto entries = disk_kv_cache_->list_entries(disk_kv_model_fp_);
        size_t loaded = 0;
        for (const auto& meta : entries) {
            if (meta.kv_mode != disk_kv_mode_) continue;
            if (meta.token_count == 0 || meta.token_count > static_cast<uint64_t>(max_ctx_)) continue;
            const int plen = static_cast<int>(meta.token_count);
            const size_t need_b = compute_snapshot_layout(plen, nullptr);
            if (need_b == 0 || need_b > max_ram) continue;
            if (prefix_pool_.node_count() > 0 && prefix_pool_.total_ram_bytes() + need_b > max_ram) break;

            FnPrefixSnapshot snap{};
            if (!load_snapshot_from_disk_via_dma_to_host_locked(
                    meta.prefix_hash_hex, plen, snap, /*use_ram_pool=*/true, /*prefer_exact_alloc=*/entries.size() > 1)) {
                continue;
            }

            const auto match = prefix_pool_.match_longest(snap.tokens);
            if (match.matched_payload_tokens == snap.tokens.size() &&
                match.deepest_with_payload_node != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) {
                const FnPrefixSnapshot* ex = prefix_pool_.get_payload(match.deepest_with_payload_node);
                if (ex && ex->has_drafter == snap.has_drafter) {
                    if (snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                    continue;
                }
            }
            if (prefix_pool_.total_ram_bytes() + snap.host_bytes > max_ram && prefix_pool_.node_count() > 0) {
                if (snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                break;
            }
            snap.disk_persisted = true;
            const size_t hb = snap.host_bytes;
            const std::vector<int32_t> toks = snap.tokens;
            const auto nid = prefix_pool_.insert(
                toks, std::move(snap), hb, /*vram_bytes=*/0, /*kv_page_id=*/-1, meta.prefix_hash_hex);
            if (nid != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) {
                ++loaded;
                ++disk_kv_warm_loads_;
            }
        }
        return loaded;
    }

    RunnerDiagnostics diagnostics() override {
        RunnerDiagnostics d{};
        d.k8v8_or_k4v4_only = true;
        d.leaked_bf16_snapshot_bytes = 0;
        return d;
    }

    void start_background_warmup() override {}
    void stop_background_warmup() override {}

private:
    static int infer_exl3_bits_x2(const OptcTensorEntry& e) {
        if (e.ndim == 3) {
            const int b = static_cast<int>(e.shape[2]) / 8;
            if (b > 0) return b;
        } else if (e.ndim == 4) {
            const int b = static_cast<int>(e.shape[3]) / 8;
            if (b > 0) return b;
        }
        throw std::runtime_error(std::string("FlashNextRunner: cannot infer EXL3 bits_x2 for: ") + e.name);
    }

    template <typename T>
    T* queue_tensor(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<FnUploadJob>& jobs,
        const std::string& name, bool optional = false,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        if (!rd.has(name)) {
            if (optional) return nullptr;
            throw std::runtime_error("FlashNextRunner: missing required tensor: " + name);
        }
        const OptcTensorEntry& e = rd.entry(name);
        if (contiguous_base != nullptr) {
            return reinterpret_cast<T*>(contiguous_base + (e.data_offset - contiguous_fstart));
        }
        void* dst = arena.alloc(static_cast<size_t>(e.nbytes));
        jobs.push_back(FnUploadJob{e.data_offset, e.nbytes, dst, e.fnv1a_64, name});
        return static_cast<T*>(dst);
    }

    Exl3LinearW queue_exl3_linear(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<FnUploadJob>& jobs,
        const std::string& prefix, int K, int N,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        Exl3LinearW w{};
        w.K = K;
        w.N = N;
        const std::string t_name = prefix + ".trellis";
        w.bits_x2 = infer_exl3_bits_x2(rd.entry(t_name));
        w.trellis = queue_tensor<uint16_t>(rd, arena, jobs, t_name, false, contiguous_base, contiguous_fstart);
        w.suh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".suh", true, contiguous_base, contiguous_fstart);
        w.svh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".svh", true, contiguous_base, contiguous_fstart);
        return w;
    }

    Exl3ExpertBankW queue_exl3_bank(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<FnUploadJob>& jobs,
        const std::string& prefix, int E, int K, int N,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        Exl3ExpertBankW w{};
        w.E = E;
        w.K = K;
        w.N = N;
        const std::string t_name = prefix + ".trellis";
        w.bits_x2 = infer_exl3_bits_x2(rd.entry(t_name));
        w.trellis = queue_tensor<uint16_t>(rd, arena, jobs, t_name, false, contiguous_base, contiguous_fstart);
        w.suh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".suh", true, contiguous_base, contiguous_fstart);
        w.svh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".svh", true, contiguous_base, contiguous_fstart);
        w.trellis_expert_stride_u16 =
            static_cast<size_t>(K >> 4) * static_cast<size_t>(N >> 4) * static_cast<size_t>(8 * w.bits_x2);
        return w;
    }

    fn_launch::HcWeightViewPod queue_hc_weight(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<FnUploadJob>& jobs,
        const std::string& prefix, bool optional = false,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        fn_launch::HcWeightViewPod v{};
        if (rd.has(prefix + ".q8")) {
            v.q8 = queue_tensor<int8_t>(rd, arena, jobs, prefix + ".q8", false, contiguous_base, contiguous_fstart);
            v.sc = queue_tensor<float>(rd, arena, jobs, prefix + ".sc", false, contiguous_base, contiguous_fstart);
            return v;
        }
        if (rd.has(prefix)) {
            const auto& e = rd.entry(prefix);
            if (e.format == static_cast<uint8_t>(QuantFormat::FP16)) {
                v.f16 = queue_tensor<__half>(rd, arena, jobs, prefix, false, contiguous_base, contiguous_fstart);
            } else {
                v.bf16 = queue_tensor<__nv_bfloat16>(rd, arena, jobs, prefix, false, contiguous_base, contiguous_fstart);
            }
            return v;
        }
        if (rd.has(prefix + ".weight")) {
            const auto& e = rd.entry(prefix + ".weight");
            if (e.format == static_cast<uint8_t>(QuantFormat::FP16)) {
                v.f16 = queue_tensor<__half>(rd, arena, jobs, prefix + ".weight", false, contiguous_base, contiguous_fstart);
            } else {
                v.bf16 = queue_tensor<__nv_bfloat16>(rd, arena, jobs, prefix + ".weight", false, contiguous_base, contiguous_fstart);
            }
            return v;
        }
        if (!optional) {
            throw std::runtime_error("FlashNextRunner: missing required HC weight: " + prefix);
        }
        return v;
    }

    HcMixerW queue_hc_mixer(
        const OptcReader& rd, StaticVramArena& arena,
        std::vector<FnUploadJob>& jobs,
        const std::string& prefix, bool has_inj,
        uint8_t* contiguous_base = nullptr, uint64_t contiguous_fstart = 0ULL
    ) {
        HcMixerW m{};
        m.gamma  = queue_tensor<float>(rd, arena, jobs, prefix + ".gamma", false, contiguous_base, contiguous_fstart);
        m.w_down = queue_hc_weight(rd, arena, jobs, prefix + ".w_down", false, contiguous_base, contiguous_fstart);
        m.w_up   = queue_hc_weight(rd, arena, jobs, prefix + ".w_up", false, contiguous_base, contiguous_fstart);
        if (has_inj) {
            m.w_inj = queue_hc_weight(rd, arena, jobs, prefix + ".w_inj", false, contiguous_base, contiguous_fstart);
        }
        return m;
    }

    DFlash2LinearW queue_dflash2_linear(
        const OptcReader& drd, StaticVramArena& arena,
        std::vector<FnUploadJob>& jobs,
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

    void open_ple_store_from_config(const std::string& meta_json) {
        namespace fs = std::filesystem;
        std::string ple_path = cfg_.ple_path;
        if (ple_path.empty()) {
            const fs::path model_dir = fs::path(cfg_.model_path).parent_path();
            JsonVal root;
            if (parse_json_root_public(meta_json, root) && root.kind == JsonVal::JObj) {
                if (const auto* pf = root.get("ple_file"); pf && pf->kind == JsonVal::JStr && !pf->str.empty()) {
                    const fs::path cand = model_dir / pf->str;
                    if (fs::exists(cand)) ple_path = cand.string();
                }
            }
            if (ple_path.empty()) {
                for (const char* cand_name : {"flash-next-125b-ng3.ple", "flash_next_mini_ng3.ple"}) {
                    const fs::path cand = model_dir / cand_name;
                    if (fs::exists(cand)) { ple_path = cand.string(); break; }
                }
            }
            if (ple_path.empty() && !model_dir.empty() && fs::exists(model_dir)) {
                for (const auto& ent : fs::directory_iterator(model_dir)) {
                    if (ent.is_regular_file() && ent.path().extension() == ".ple") {
                        ple_path = ent.path().string();
                        break;
                    }
                }
            }
        }

        if (ple_path.empty()) {
            throw std::runtime_error(
                "FlashNextRunner: cannot find ng3 .ple file (pass --ple-file / --ple-path or place .ple next to .jane)");
        }

        const int env_mb = fn_env_int("OPTC_PLE_CACHE_MB", 0);
        const char* low_ram_env = std::getenv("OPTC_PLE_LOW_RAM");
        const bool env_low_ram_set = (low_ram_env != nullptr && *low_ram_env != '\0');
        const bool env_low_ram_val = env_low_ram_set && fn_env_bool("OPTC_PLE_LOW_RAM", false);
        uint64_t total_phys_ram = 0ULL;
#ifdef _WIN32
        {
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms)) total_phys_ram = static_cast<uint64_t>(ms.ullTotalPhys);
        }
#else
        {
            struct sysinfo si{};
            if (sysinfo(&si) == 0) total_phys_ram = static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
        }
#endif
        const bool auto_low_ram = (total_phys_ram > 0ULL) && (total_phys_ram <= (28ULL << 30));
        const bool want_low_ram = cfg_.ple_low_ram_explicit
            ? cfg_.ple_low_ram
            : (env_low_ram_set ? env_low_ram_val : auto_low_ram);
        const size_t default_mb = want_low_ram ? 96ULL : 2048ULL; // <128 MB strictly on 16-24 GB RAM hosts!
        const size_t cache_mb = (cfg_.ple_cache_mb > 0)
            ? cfg_.ple_cache_mb
            : ((env_mb > 0) ? static_cast<size_t>(env_mb) : default_mb);
        ple_cache_bytes_ = cache_mb << 20;

        // Resolve optional contiguous Zipf-Hot PLE tier (`OPZHv001`) sidecar
        auto parse_hot_auto_bool = [](const char* v) noexcept -> bool {
            if (!v || !*v) return true;
            if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
            if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
            return true;
        };
        std::string ple_hot_path;
        bool ple_hot_explicit = false;
        if (!cfg_.ple_hot_disabled) {
            if (!cfg_.ple_hot_path.empty()) {
                ple_hot_path = cfg_.ple_hot_path;
                ple_hot_explicit = true;
            } else if (const char* eh = std::getenv("OPTC_PLE_HOT_FILE"); eh && *eh) {
                ple_hot_path = eh;
                ple_hot_explicit = true;
            } else if (!want_low_ram && parse_hot_auto_bool(std::getenv("OPTC_PLE_HOT_AUTO"))) {
                const std::string auto_cand = ple_path + ".hot";
                std::error_code ec;
                if (std::filesystem::exists(auto_cand, ec) && std::filesystem::is_regular_file(auto_cand, ec)) {
                    ple_hot_path = auto_cand;
                }
            }
        }

        const size_t staging_max_rows =
            (std::max)(static_cast<size_t>(8192ULL), static_cast<size_t>((std::max)(prefill_chunk_, 64)) * 16ULL);
        ple_store_.reset(fn_launch::ple_store_create());
        ple_prefetcher_running_ = fn_launch::ple_store_open_ng3(
            ple_store_.get(), ple_path.c_str(), ple_cache_bytes_, staging_max_rows, fn_ple_async_enabled(),
            ple_hot_path.empty() ? nullptr : ple_hot_path.c_str(), ple_hot_explicit);
        if (fn_launch::ple_store_has_hot_tier(ple_store_.get())) {
            const auto hs = fn_launch::ple_store_stats(ple_store_.get());
            std::fprintf(stderr,
                "[FlashNext] Loaded Zipf-Hot PLE Tier '%s': %zu rows (%.1f MiB) in %.1f ms (0-ULP lossless)\n",
                ple_hot_path.c_str(), hs.hot_tier_rows,
                static_cast<double>(hs.hot_tier_bytes) / 1048576.0, hs.hot_tier_load_ms);
        }
        ple_loaded_        = true;
        ple_path_resolved_ = ple_path;
    }

    void start_ple_background_warm() {
        if (!ple_loaded_ || !fn_ple_bg_warm_enabled()) return;
        // Skip tiny random 4 KiB warm sweep when a contiguous Zipf-Hot Tier is already loaded!
        if (fn_launch::ple_store_has_hot_tier(ple_store_.get())) return;
        // Skip tiny synthetic mini models or sub-16 MiB cache caps; allow <128 MiB low-RAM Zipf pinning!
        if (ple_cache_bytes_ < (16ULL << 20) || V_ < 4096) return;
        std::vector<int32_t> hot_toks;
        hot_toks.reserve(256);
        for (int32_t t = 0; t < 128 && t < V_; ++t) hot_toks.push_back(t);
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
                    if (id >= 0 && id < V_) hot_toks.push_back(id);
                }
            }
        }
        std::sort(hot_toks.begin(), hot_toks.end());
        hot_toks.erase(std::unique(hot_toks.begin(), hot_toks.end()), hot_toks.end());
        if (hot_toks.size() > 256) hot_toks.resize(256);
        std::vector<int32_t> hot_prev;
        hot_prev.push_back(fn_launch::ple_store_eos(ple_store_.get()));
        for (size_t i = 0; i < hot_toks.size() && i < 64; ++i) hot_prev.push_back(hot_toks[i]);
        // Cap to min(262,144, cache_capacity/4) and permanently pin top Zipf unigrams/bigrams
        // so streaming prefill sweeps NEVER evict hot decode rows even on <128 MB low-RAM caches!
        const size_t cap_rows = fn_launch::ple_store_cache_capacity_rows(ple_store_.get());
        const size_t max_rows = (cap_rows > 0)
            ? (std::min)(static_cast<size_t>(262144ULL), (std::max)(static_cast<size_t>(1024ULL), cap_rows / 4ULL))
            : 262144ULL;
        const bool pin_hot = fn_env_bool("OPTC_PLE_ZIPF_PIN", true);
        fn_launch::ple_store_start_bg_warm(
            ple_store_.get(), hot_toks.data(), hot_toks.size(),
            hot_prev.data(), hot_prev.size(), max_rows, pin_hot);
    }

    void load_target_weights(
        const OptcReader& rd,
        uint8_t* contiguous_base = nullptr,
        uint64_t contiguous_fstart = 0ULL
    ) {
        if (contiguous_base == nullptr) {
            size_t total_vram = 0;
            for (const auto& e : rd.entries()) total_vram += fn_align256(static_cast<size_t>(e.nbytes));
            total_vram += (2ULL << 20);
            weight_arena_ = std::make_unique<StaticVramArena>(total_vram);
        }

        std::vector<FnUploadJob> jobs;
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

        embed_trellis_ = qt.template operator()<uint16_t>("embed_tokens.trellis");
        embed_signs_   = qt.template operator()<__half>("embed_tokens.signs", /*opt=*/true);
        final_hc_      = queue_hc_mixer(rd, *weight_arena_, jobs, "final_hc", /*has_inj=*/false, contiguous_base, contiguous_fstart);
        lm_head_       = ql("lm_head", H_, V_);

        ple_w_.head_bias  = qt.template operator()<__half>("ple.head_bias", /*opt=*/true);
        ple_w_.key_proj   = qt.template operator()<__half>("ple.key_proj.weight");
        ple_w_.value_proj = qt.template operator()<__half>("ple.value_proj.weight");
        ple_w_.norm_key   = qt.template operator()<float>("ple.norm_key.weight");
        ple_w_.norm_query = qt.template operator()<float>("ple.norm_query.weight");
        ple_w_.norm_conv  = qt.template operator()<float>("ple.norm_conv.weight");
        ple_w_.conv_w     = qt.template operator()<__half>("ple.conv_w");

        layers_.resize(static_cast<size_t>(n_layers_));
        n_gdn_layers_ = 0;
        n_qsa_layers_ = 0;

        for (int l = 0; l < n_layers_; ++l) {
            const std::string lp = "layers." + std::to_string(l);
            FlashNextLayerW& L = layers_[static_cast<size_t>(l)];

            L.attn_hc = queue_hc_mixer(rd, *weight_arena_, jobs, lp + ".attn_hc", /*has_inj=*/true, contiguous_base, contiguous_fstart);
            L.mlp_hc  = queue_hc_mixer(rd, *weight_arena_, jobs, lp + ".mlp_hc",  /*has_inj=*/true, contiguous_base, contiguous_fstart);

            L.is_qsa = rd.has(lp + ".qsa.q_proj.trellis");
            if (L.is_qsa) {
                L.qsa_idx     = n_qsa_layers_++;
                L.qsa_q_proj  = ql(lp + ".qsa.q_proj", H_, qsa_hq_ * 2 * qsa_d_);
                L.qsa_k_proj  = ql(lp + ".qsa.k_proj", H_, qsa_hkv_ * qsa_d_);
                L.qsa_v_proj  = ql(lp + ".qsa.v_proj", H_, qsa_hkv_ * qsa_d_);
                L.qsa_o_proj  = ql(lp + ".qsa.o_proj", qsa_hq_ * qsa_d_, H_);
                L.qsa_q_norm  = qt.template operator()<float>(lp + ".qsa.q_norm");
                L.qsa_k_norm  = qt.template operator()<float>(lp + ".qsa.k_norm");
                L.idx_qk_proj = ql(lp + ".qsa.indexer.index_qk_proj", H_, (idx_h_ + 1) * idx_d_);
                L.idx_q_norm  = qt.template operator()<float>(lp + ".qsa.indexer.q_layernorm.weight");
                L.idx_k_norm  = qt.template operator()<float>(lp + ".qsa.indexer.k_layernorm.weight");
            } else {
                L.gdn_idx      = n_gdn_layers_++;
                L.gdn_in_qkv   = ql(lp + ".gdn.in_proj_qkv", H_, gdn_c_qkv_);
                L.gdn_in_z     = ql(lp + ".gdn.in_proj_z",   H_, gdn_c_z_);
                L.gdn_out_proj = ql(lp + ".gdn.out_proj",    gdn_c_z_, H_);
                L.gdn_in_a     = qt.template operator()<__half>(lp + ".gdn.in_proj_a.weight");
                L.gdn_in_b     = qt.template operator()<__half>(lp + ".gdn.in_proj_b.weight");
                L.gdn_conv_w   = qt.template operator()<__nv_bfloat16>(lp + ".gdn.conv_w");
                L.gdn_A_log    = qt.template operator()<float>(lp + ".gdn.A_log");
                L.gdn_dt_bias  = qt.template operator()<float>(lp + ".gdn.dt_bias");
                L.gdn_norm_w   = qt.template operator()<float>(lp + ".gdn.norm_w");
            }

            L.moe_gate_w       = qt.template operator()<__half>(lp + ".mlp.gate.weight");
            L.shared_gate_w    = qt.template operator()<__half>(lp + ".mlp.shared_expert_gate.weight");
            L.shared_gate_proj = ql(lp + ".mlp.shared_expert.gate_proj", H_, shared_inter_);
            L.shared_up_proj   = ql(lp + ".mlp.shared_expert.up_proj",   H_, shared_inter_);
            L.shared_down_proj = ql(lp + ".mlp.shared_expert.down_proj", shared_inter_, H_);
            if (l == 0 && !rd.has(lp + ".mlp.experts_gate.trellis")) {
                tiered_moe_enabled_ = true;
            }
            if (!tiered_moe_enabled_) {
                L.experts_gate = qb(lp + ".mlp.experts_gate", E_, H_, moe_inter_);
                L.experts_up   = qb(lp + ".mlp.experts_up",   E_, H_, moe_inter_);
                L.experts_down = qb(lp + ".mlp.experts_down", E_, moe_inter_, H_);
            }
        }

        if (contiguous_base == nullptr && !jobs.empty()) {
            fn_bulk_upload_all(rd, jobs, fn_verify_checksum(), st_main_);
        }
    }

    void load_drafter_weights(
        const OptcReader& drd,
        uint8_t* contiguous_base = nullptr,
        uint64_t contiguous_fstart = 0ULL,
        size_t contiguous_payload_bytes = 0ULL
    ) {
        if (is_hydra_archc_metadata(drd.metadata_json())) {
            hydra_.load(drd, H_, V_, "hc_mean", contiguous_base, contiguous_fstart, contiguous_payload_bytes, st_main_);
            hydra_enabled_ = true;
            drafter_enabled_ = false;
            return;
        }
        JsonVal jroot;
        if (!parse_json_root_public(drd.metadata_json(), jroot) || jroot.kind != JsonVal::JObj) {
            throw std::runtime_error("FlashNextRunner: invalid DFlash-2 drafter metadata JSON");
        }
        auto jint = [&](const char* k, int def) -> int {
            if (const auto* v = jroot.get(k); v && v->kind == JsonVal::JNum) return static_cast<int>(v->num);
            return def;
        };
        auto jflt = [&](const char* k, float def) -> float {
            if (const auto* v = jroot.get(k); v && v->kind == JsonVal::JNum) return static_cast<float>(v->num);
            return def;
        };
        auto jbool = [&](const char* k, bool def) -> bool {
            if (const auto* v = jroot.get(k); v && v->kind == JsonVal::JBool) return v->b;
            return def;
        };

        dflash_cfg_.n_layers              = jint("n_layers", 5);
        dflash_cfg_.H                     = jint("hidden_size", H_);
        dflash_cfg_.I                     = jint("intermediate_size", 7680);
        dflash_cfg_.Hq                    = jint("q_heads", 32);
        dflash_cfg_.Hkv                   = jint("kv_heads", 8);
        dflash_cfg_.D                     = jint("head_dim", 128);
        dflash_cfg_.swa_window            = jint("swa_window", 2048);
        dflash_cfg_.rope_theta            = jflt("rope_theta", 10000.0f);
        dflash_cfg_.rms_norm_eps          = jflt("rms_norm_eps", 1e-6f);
        dflash_cfg_.block_size            = (cfg_.k_draft_override > 0)
            ? (std::max)(2, (std::min)(cfg_.k_draft_override, 16))
            : jint("block_size", 8);
        dflash_cfg_.mask_token_id         = jint("mask_token_id", 248077);
        dflash_cfg_.conv_kernel_size      = jint("conv_kernel_size", 2);
        dflash_cfg_.conv_group_size       = jint("conv_group_size", 16);
        dflash_cfg_.selector_rank         = jint("selector_rank", 256);
        dflash_cfg_.selector_top_k        = jint("selector_top_k", 16);
        dflash_cfg_.has_draft_head        = jbool("has_draft_head", false);
        dflash_cfg_.draft_head_vocab_size = jint("draft_head_vocab_size", 0);

        dflash_cfg_.target_layer_ids.clear();
        if (const auto* tids = jroot.get("target_layer_ids"); tids && tids->kind == JsonVal::JArr) {
            for (const auto& item : tids->arr) {
                if (item.kind == JsonVal::JNum) dflash_cfg_.target_layer_ids.push_back(static_cast<int>(item.num));
            }
        }
        if (dflash_cfg_.target_layer_ids.empty()) {
            dflash_cfg_.target_layer_ids = {5, 15, 25, 35, 45};
        }

        if (dflash_cfg_.H != H_ || dflash_cfg_.D != 128) {
            throw std::runtime_error("FlashNextRunner: DFlash-2 H/D mismatch with target model");
        }

        if (contiguous_base == nullptr) {
            size_t total_vram = 0;
            for (const auto& e : drd.entries()) total_vram += fn_align256(static_cast<size_t>(e.nbytes));
            total_vram += (2ULL << 20);
            drafter_weight_arena_ = std::make_unique<StaticVramArena>(total_vram);
        }
        std::vector<FnUploadJob> jobs;
        if (contiguous_base == nullptr) jobs.reserve(drd.entries().size());

        auto qt = [&]<typename T>(const std::string& name, bool opt = false) -> T* {
            return queue_tensor<T>(drd, *drafter_weight_arena_, jobs, name, opt, contiguous_base, contiguous_fstart);
        };
        auto ql = [&](const std::string& pfx, int N, int K) -> DFlash2LinearW {
            return queue_dflash2_linear(drd, *drafter_weight_arena_, jobs, pfx, N, K, contiguous_base, contiguous_fstart);
        };

        const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
        dflash_fc_          = ql("fc", dflash_cfg_.H, n_taps * dflash_cfg_.H);
        dflash_hidden_norm_ = qt.template operator()<float>("hidden_norm.weight");
        dflash_final_norm_  = qt.template operator()<float>("final_norm.weight");

        dflash_sel_hidden_proj_ = qt.template operator()<__nv_bfloat16>("candidate_selector.hidden_projection");
        dflash_sel_pred_cb_     = qt.template operator()<__nv_bfloat16>("candidate_selector.predecessor_codebook");
        dflash_sel_succ_cb_     = qt.template operator()<__nv_bfloat16>("candidate_selector.successor_codebook");

        if (dflash_cfg_.has_draft_head && drd.has("draft_head.q4")) {
            dflash_draft_head_q4_        = reinterpret_cast<const uint64_t*>(
                qt.template operator()<uint8_t>("draft_head.q4"));
            dflash_draft_head_s1_        = qt.template operator()<uint8_t>("draft_head.s1");
            dflash_draft_head_s2_        = qt.template operator()<float>("draft_head.s2");
            dflash_draft_head_vocab_ids_ = qt.template operator()<int32_t>("draft_head.vocab_ids");
        } else {
            dflash_cfg_.has_draft_head = false;
        }

        std::vector<std::string> ltypes;
        if (const auto* lt = jroot.get("layer_types"); lt && lt->kind == JsonVal::JArr) {
            for (const auto& s : lt->arr) {
                if (s.kind == JsonVal::JStr) ltypes.push_back(s.str);
            }
        }
        std::vector<int> no_rope;
        if (const auto* nr = jroot.get("no_rope_layers"); nr && nr->kind == JsonVal::JArr) {
            for (const auto& x : nr->arr) {
                if (x.kind == JsonVal::JNum) no_rope.push_back(static_cast<int>(x.num));
            }
        }

        const int G_d = dflash_cfg_.H / dflash_cfg_.conv_group_size;
        const int c_qkv = (dflash_cfg_.Hq + 2 * dflash_cfg_.Hkv) * dflash_cfg_.D;
        dflash_layers_.resize(static_cast<size_t>(dflash_cfg_.n_layers));
        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            const std::string lp = "layers." + std::to_string(l);
            DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
            DL.is_full_attn = (l < static_cast<int>(ltypes.size()) && ltypes[static_cast<size_t>(l)] == "FULL");
            const int fn_full_cap = (max_ctx_ <= 68000)
                ? max_ctx_
                : ((max_ctx_ <= 262144 && !defect_kv_) ? max_ctx_ : ((max_ctx_ <= 262144) ? 16384 : 8192));
            if (DL.is_full_attn && defect_kv_ && max_ctx_ > 68000 && fn_full_cap < max_ctx_) {
                std::fprintf(stderr, "[flash_next] DEFECT-544 KV active: capping DFlash-2 FULL-attn layer %d ring %d -> %d to preserve GPU KV headroom\n",
                             l, max_ctx_, fn_full_cap);
            }
            DL.window       = DL.is_full_attn ? fn_full_cap : dflash_cfg_.swa_window;
            DL.ring_cap     = DL.is_full_attn ? fn_full_cap : (dflash_cfg_.swa_window + 16);
            DL.apply_rope   = (std::find(no_rope.begin(), no_rope.end(), l) == no_rope.end());

            DL.input_norm_w     = qt.template operator()<float>(lp + ".input_layernorm.weight");
            DL.post_attn_norm_w = qt.template operator()<float>(lp + ".post_attention_layernorm.weight");
            DL.q_norm_w         = qt.template operator()<float>(lp + ".self_attn.q_norm.weight");
            DL.k_norm_w         = qt.template operator()<float>(lp + ".self_attn.k_norm.weight");
            DL.attn_conv_base   = qt.template operator()<__nv_bfloat16>(lp + ".attention_conv.base_kernel");
            DL.attn_conv_proj   = qt.template operator()<__nv_bfloat16>(lp + ".attention_conv.kernel_projection");
            DL.mlp_conv_base    = qt.template operator()<__nv_bfloat16>(lp + ".mlp_conv.base_kernel");
            DL.mlp_conv_proj    = qt.template operator()<__nv_bfloat16>(lp + ".mlp_conv.kernel_projection");
            (void)G_d;

            DL.qkv       = ql(lp + ".self_attn.qkv",      c_qkv, dflash_cfg_.H);
            DL.o_proj    = ql(lp + ".self_attn.o_proj",   dflash_cfg_.H, dflash_cfg_.Hq * dflash_cfg_.D);
            DL.gate_up   = ql(lp + ".mlp.gate_up",        2 * dflash_cfg_.I, dflash_cfg_.H);
            DL.down_proj = ql(lp + ".mlp.down_proj",      dflash_cfg_.H, dflash_cfg_.I);
        }

        if (contiguous_base == nullptr && !jobs.empty()) {
            fn_bulk_upload_all(drd, jobs, fn_verify_checksum(), st_main_);
        }

        drafter_enabled_        = true;
        use_tree_dflash_        = fn_tree_dflash_enabled();
        dflash_tree_verify_size_ = fn_tree_verify_size(dflash_cfg_.block_size);
        dflash_tree_max_depth_  = fn_tree_max_depth();
        dflash_tree_max_width_  = fn_tree_max_width();
        dflash_tree_tau_        = fn_tree_tau_default();
        dflash_tree_ingest_cap_ = (std::min)(dflash_tree_verify_size_, dflash_tree_max_depth_ + 1);

        tap_slot_for_layer_.assign(static_cast<size_t>(n_layers_), -1);
        for (size_t s = 0; s < dflash_cfg_.target_layer_ids.size(); ++s) {
            const int lid = dflash_cfg_.target_layer_ids[s];
            if (lid >= 0 && lid < n_layers_) tap_slot_for_layer_[static_cast<size_t>(lid)] = static_cast<int>(s);
        }
    }

    void allocate_runtime_arena() {
        const int n_taps = drafter_enabled_ ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;

        // Track E8-1: Optional calibrated DEFECT Track 2 Mode 1 DKM1 codebook (`192 KiB` for 12L x 2 Hkv x 8 KiB)
        // Validate & load on host ONCE before sizing runtime_arena_ (survives VMM auto-shrink iterations!).
        std::vector<__half2> h_defect_cb;
        std::string resolved_dkm_path;
        defect_kv_cb_hash_ = 0ULL;
        d_defect_kv_cb_    = nullptr;
        if (defect_kv_ && n_qsa_layers_ > 0) {
            resolved_dkm_path = cfg_.defect_kv_codebook_path;
            if (resolved_dkm_path.empty()) {
                if (const char* env_dkm = std::getenv("OPTC_DEFECT_KV_CODEBOOK")) {
                    if (env_dkm[0] != '\0') resolved_dkm_path = env_dkm;
                }
            }
            if (!resolved_dkm_path.empty()) {
                std::ifstream f(resolved_dkm_path, std::ios::binary);
                if (!f) {
                    throw std::runtime_error("FlashNextRunner DEFECT Main KV: cannot open DKM1 codebook: " + resolved_dkm_path);
                }
                char magic[4] = {};
                uint32_t hdr_u[6] = {};
                float cb_theta = 0.0f;
                uint32_t res[4] = {};
                f.read(magic, 4);
                f.read(reinterpret_cast<char*>(hdr_u), sizeof(hdr_u));
                f.read(reinterpret_cast<char*>(&cb_theta), sizeof(float));
                f.read(reinterpret_cast<char*>(res), sizeof(res));
                if (!f || std::memcmp(magic, "DKM1", 4) != 0 || hdr_u[0] != 1u ||
                    hdr_u[1] != static_cast<uint32_t>(n_qsa_layers_) ||
                    hdr_u[2] != static_cast<uint32_t>(qsa_hkv_) ||
                    hdr_u[3] != 256u || hdr_u[4] != 64u || hdr_u[5] != 16u ||
                    !std::isfinite(cb_theta) ||
                    std::fabs(cb_theta - qsa_rope_theta_) > 1e-3f * (std::max)(1.0f, qsa_rope_theta_)) {
                    throw std::runtime_error(
                        "FlashNextRunner DEFECT Main KV: invalid or mismatched DKM1 codebook header/rope_theta in " +
                        resolved_dkm_path);
                }
                constexpr size_t kCodebookElemsPerHkv = 128ULL * 16ULL;
                const size_t n_h2 = static_cast<size_t>(n_qsa_layers_) * static_cast<size_t>(qsa_hkv_) * kCodebookElemsPerHkv;
                h_defect_cb.resize(n_h2);
                f.read(reinterpret_cast<char*>(h_defect_cb.data()), static_cast<std::streamsize>(n_h2 * sizeof(__half2)));
                if (!f) {
                    throw std::runtime_error(
                        "FlashNextRunner DEFECT Main KV: truncated DKM1 centroid payload in " + resolved_dkm_path);
                }
                uint64_t h64 = 14695981039346656037ULL;
                const uint8_t* cb_bytes = reinterpret_cast<const uint8_t*>(h_defect_cb.data());
                for (size_t bi = 0; bi < n_h2 * sizeof(__half2); ++bi) {
                    h64 ^= static_cast<uint64_t>(cb_bytes[bi]);
                    h64 *= 1099511628211ULL;
                }
                defect_kv_cb_hash_ = (h64 == 0ULL) ? 1ULL : h64;
            }
        }

        // Wave F5-P2: VMM-aware arena sizing loop (`4096 -> 2048 -> 1024 -> 512` auto-shrink when
        // `OPTC_FN_PREFILL_CHUNK_AUTO=1` / `OPTC_FN_F5_ALL=1` and VRAM + future VMM KV is tight!).
        int    max_T               = 0;
        int    max_slots           = 0;
        size_t total               = 0;
        size_t gdn_S_one           = 0;
        size_t gdn_s_layer_b       = 0;
        size_t gdn_conv_layer_b    = 0;
        size_t ple_conv_b          = 0;
        size_t idx_k_raw_layer_b   = 0;
        size_t slab_off_gdn_S      = 0;
        size_t slab_off_gdn_conv   = 0;
        size_t slab_off_ple_conv   = 0;
        size_t slab_off_idx_k_raw  = 0;
        size_t slab_total_b        = 0;
        int    eff_kv_pages        = 0;
        size_t k4v4_page_bytes     = 0;
        size_t k4v4_sc_bytes       = 0;
        size_t tail_one_bytes      = 0;
        size_t idx_raw_bytes       = 0;
        size_t idx_i8_bytes        = 0;
        size_t idx_sc_bytes        = 0;
        bool   use_vmm_k4v4        = false;
        bool   use_vmm_sc          = false;
        bool   use_vmm_blk_i8      = false;
        bool   use_vmm_blk_sc      = false;
        bool   use_contig_cold_pool = false;
        bool   need_d3b_scratch    = false;
        size_t dflash_ctx_kv_elems = 0;

        bool   need_moe_gate_up_fallback = !fn_fused_moe_enabled();
        if (!need_moe_gate_up_fallback) {
            for (const auto& L : layers_) {
                if (L.experts_gate.bits_x2 != L.experts_up.bits_x2) {
                    need_moe_gate_up_fallback = true;
                    break;
                }
            }
        }
        int    sub_T               = 0;

        for (;;) {
        max_T            = (std::max)(prefill_chunk_, 64);
        // Wave F5-P2 Step 5b Salvage: keep MoE + Shared Expert at full `max_T` (4096) while sub-chunking
        // PLE, GDN, QSA, HC, and DFlash-2 KV ingest at `<= 2048` -> reclaims ~357 MiB VRAM at T=4096 so
        // `32K..120K` stays strictly below the ~30.3 GiB Windows WDDM paging cliff!
        sub_T            = (std::min)(max_T, 2048);
        prefill_sub_cap_ = sub_T;
        raw_ring_cap_    = 4096; // Power of 2 >= sub_T (<= 2048) + 64
        raw_ring_mask_   = raw_ring_cap_ - 1;
        max_slots        = max_T * top_k_;

        // Compute disjoint sublayer scratch union size (`PLE | GDN | QSA | MoE+Shared` NEVER run concurrently!)
        ple_ws_bytes_ = (std::max)(
            fn_launch::ple_workspace_bytes(sub_T, H_),
            fn_align256(static_cast<size_t>(sub_T) * 2560 * 2) +
            fn_align256(static_cast<size_t>(sub_T) * 4 * H_ * 2) +
            fn_align256(static_cast<size_t>(sub_T) * H_ * 2) +
            fn_align256(static_cast<size_t>(sub_T) * 4 * H_ * 4) +
            fn_align256(static_cast<size_t>(sub_T) * 4 * H_ * 2));

        gdn_tc_ws_bytes_ = (std::max)(
            fn_launch::gdn_tc_prefill_workspace_bytes(sub_T, gdn_hv_),
            fn_launch::gdn_ck64_v2_workspace_bytes(sub_T, gdn_hv_));
        size_t gdn_phase_bytes = 0;
        {
            auto gadd = [&](size_t nb) { gdn_phase_bytes += fn_align256(nb); };
            gadd(static_cast<size_t>(sub_T) * gdn_c_qkv_ * sizeof(__half));                 // d_gdn_qkv_raw_
            gadd(static_cast<size_t>(sub_T) * gdn_c_z_ * sizeof(__half));                   // d_gdn_z_
            gadd(static_cast<size_t>(fn_launch::kMaxSpecCap) * gdn_c_qkv_ * sizeof(__nv_bfloat16)); // d_gdn_qkv_silu_ (T<16 fallback)
            gadd(static_cast<size_t>(sub_T) * gdn_hk_ * gdn_d_ * sizeof(__nv_bfloat16));    // d_gdn_Q_
            gadd(static_cast<size_t>(sub_T) * gdn_hk_ * gdn_d_ * sizeof(__nv_bfloat16));    // d_gdn_K_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * gdn_d_ * sizeof(__nv_bfloat16));    // d_gdn_V_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * sizeof(__half));                    // d_gdn_a_raw_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * sizeof(__half));                    // d_gdn_b_raw_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * sizeof(float));                     // d_gdn_decay_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * sizeof(float));                     // d_gdn_beta_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * gdn_d_ * sizeof(float));            // d_gdn_Y_raw_
            gadd(static_cast<size_t>(sub_T) * gdn_hv_ * gdn_d_ * sizeof(__half));           // d_gdn_Y_out_
            gadd(gdn_tc_ws_bytes_);                                                         // d_gdn_tc_ws_
        }

        // Wave F2: Size `d_idx_scores_` to 64 MiB (`16M` FP32 scores -> fits inside `gdn_phase_bytes` 262.75 MiB union
        // for 0.00 MiB peak VRAM delta at 262,144 ctx! Gives batch_cap = 256 @ 256K, 512 @ 128K, 1024 @ 64K, 2048 @ <=32K!)
        const size_t max_score_floats = 16ULL * 1024ULL * 1024ULL;
        const int cap_from_budget = (max_idx_blocks_ > 0)
            ? static_cast<int>(max_score_floats / static_cast<size_t>(max_idx_blocks_))
            : sub_T;
        idx_score_batch_cap_ = (std::min)(sub_T, (std::max)(64, cap_from_budget));
        idx_score_buf_floats_ = static_cast<size_t>(idx_score_batch_cap_) * static_cast<size_t>(max_idx_blocks_);
        qsa_splits_ = 16;
        qsa_tree_splits_ = 32;
        qsa_tree_ws_bytes_ = fn_launch::qsa_tree_decode_workspace_bytes(
            fn_launch::kSpecMaxB, qsa_hq_, qsa_tree_splits_, qsa_d_);
        size_t qsa_phase_bytes = 0;
        {
            auto qadd = [&](size_t nb) { qsa_phase_bytes += fn_align256(nb); };
            qadd(static_cast<size_t>(sub_T) * qsa_hq_ * 2 * qsa_d_ * sizeof(__half));       // d_qsa_qg_raw_
            qadd(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_ * sizeof(__half));          // d_qsa_k_raw_
            qadd(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_ * sizeof(__half));          // d_qsa_v_raw_
            qadd(static_cast<size_t>(sub_T) * qsa_hq_ * qsa_d_ * sizeof(__nv_bfloat16));    // d_qsa_Q_
            qadd(static_cast<size_t>(sub_T) * qsa_hq_ * qsa_d_ * sizeof(__nv_bfloat16));    // d_qsa_gate_
            qadd(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));   // d_qsa_K_
            qadd(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));   // d_qsa_V_
            qadd(static_cast<size_t>(sub_T) * qsa_hq_ * qsa_d_ * sizeof(__nv_bfloat16));    // d_qsa_Y_
            qadd(static_cast<size_t>(sub_T) * (idx_h_ + 1) * idx_d_ * sizeof(__half));      // d_idx_qk_raw_
            qadd(static_cast<size_t>(sub_T) * idx_h_ * 32 * sizeof(int32_t));               // d_idx_q_i8x4_
            qadd(static_cast<size_t>(sub_T) * idx_h_ * sizeof(float));                      // d_idx_q_sc_
            qadd(idx_score_buf_floats_ * sizeof(float));                                    // d_idx_scores_
            qadd(static_cast<size_t>(sub_T) * fn_launch::kIdxSlotCap * sizeof(int32_t));    // d_idx_sparse_blks_
            qadd(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_ * sizeof(float));
            qadd(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_ * sizeof(float));
            qadd(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_ * qsa_d_ * sizeof(float));
            qadd(qsa_tree_ws_bytes_);                                                       // d_qsa_tree_ws_
        }

        router_ws_bytes_ = fn_launch::nemochonk_router_workspace_bytes(max_T, E_);
        size_t moe_phase_bytes = 0;
        {
            auto madd = [&](size_t nb) { moe_phase_bytes += fn_align256(nb); };
            madd(router_ws_bytes_);                                                         // d_router_ws_
            madd(static_cast<size_t>(max_slots) * sizeof(int32_t));                         // d_moe_raw_exp_
            madd(static_cast<size_t>(max_slots) * sizeof(float));                           // d_moe_raw_w_
            madd(sizeof(int32_t));                                                          // d_moe_U_active_
            madd(static_cast<size_t>(E_) * sizeof(int32_t));                                // d_moe_active_exp_
            madd(static_cast<size_t>(E_ + 1) * sizeof(int32_t));                            // d_moe_tok_offsets_
            madd(static_cast<size_t>(max_slots) * sizeof(int32_t));                         // d_moe_tok_ids_
            madd(static_cast<size_t>(max_slots) * sizeof(float));                           // d_moe_tok_weights_
            madd(static_cast<size_t>(max_slots) * sizeof(int32_t));                         // d_moe_slot_map_
            madd(static_cast<size_t>(max_slots) * sizeof(float));                           // d_moe_w1_row_amax_
            madd(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half));             // d_moe_act_
            madd(static_cast<size_t>(max_slots) * H_ * sizeof(__half));                     // d_moe_down_
            if (need_moe_gate_up_fallback) {
                madd(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half));         // d_moe_gate_ (ablation fallback)
                madd(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half));         // d_moe_up_   (ablation fallback)
            }
            madd(static_cast<size_t>(max_T) * shared_inter_ * sizeof(__half));              // d_sh_gate_
            madd(static_cast<size_t>(max_T) * shared_inter_ * sizeof(__half));              // d_sh_up_
            madd(static_cast<size_t>(max_T) * shared_inter_ * sizeof(__half));              // d_sh_act_
        }
        size_t post_layer_phase_bytes = 0;
        {
            auto padd = [&](size_t nb) { post_layer_phase_bytes += fn_align256(nb); };
            const size_t samp_elems = static_cast<size_t>(fn_batch::kFnBatchMaxSlots) *
                                      static_cast<size_t>(fn_batch::kFnBatchSamplerStage1Blks) *
                                      static_cast<size_t>(fn_batch::kFnBatchSamplerMaxTopK);
            padd(static_cast<size_t>(fn_batch::kFnBatchMaxSlots) * 4ULL * static_cast<size_t>(H_) * sizeof(__nv_bfloat16)); // d_batch_x_emit_hc4_
            padd(samp_elems * sizeof(float));   // d_batch_samp_blk_val_
            padd(samp_elems * sizeof(int32_t)); // d_batch_samp_blk_idx_
        }
        phase_scratch_bytes_ = (std::max)({ple_ws_bytes_, gdn_phase_bytes, qsa_phase_bytes, moe_phase_bytes, post_layer_phase_bytes});
        max_batch_cap_ = (std::min)(fn_batch::kFnBatchMaxTokBudget, max_T);

        // Compute exact persistent + union arena size
        total = 0;
        auto add = [&](size_t nb) { total += fn_align256(nb); };

        // Core tokens/positions/streams/activations
        add(static_cast<size_t>(max_T) * sizeof(int32_t));                                  // d_tok_in_
        add(static_cast<size_t>(max_T) * sizeof(int32_t));                                  // d_pos_ids_
        add(static_cast<size_t>(max_T) * 4 * H_ * sizeof(__nv_bfloat16));                   // d_x_hc4_
        add(static_cast<size_t>(max_T) * H_ * sizeof(__half));                              // d_h_in_
        add(static_cast<size_t>(max_T) * 4 * sizeof(float));                                // d_post_w_
        add(static_cast<size_t>(max_T) * H_ * sizeof(__half));                              // d_sub_out_
        add(static_cast<size_t>(max_T) * H_ * sizeof(__half));                              // d_shared_out_

        // PLE persistent scratch (NOTE: `d_ple_conv_state_` lives inside contiguous SoloRecurrentSlab below!)
        add(static_cast<size_t>(max_T) * 16 * 31 * sizeof(uint16_t));                       // d_ple_raw_u16_
        add(static_cast<size_t>(4 * H_) * 9 * sizeof(__half));                              // d_ple_conv_snap_
        add(static_cast<size_t>(fn_launch::kMaxSpecCap) * 4 * H_ * sizeof(__half));        // d_ple_normed_spec_
        add(sizeof(uint32_t));                                                              // d_ple_wait_seq_

        // HC workspace (capped at `sub_T <= 2048` via sub-chunked HC helpers -> saves 63.8 MiB @ T=4096!)
        hc_ws_bytes_ = use_fast_ops_
            ? fn_launch::hc_workspace_bytes(sub_T, H_, hc_lowrank_)
            : (std::max)(
                  fn_launch::hc_workspace_bytes(sub_T, H_, hc_lowrank_),
                  fn_align256(static_cast<size_t>(sub_T) * 4 * H_ * sizeof(float)) +
                  fn_align256(static_cast<size_t>(sub_T) * hc_lowrank_ * sizeof(float)));
        add(hc_ws_bytes_);

        // EXL3 workspaces: 64 MiB main (i8tc_bm64/bm128 + MXFP4!) + dedicated shared-stream WS (16 MiB @ T=4096!)
        exl3_ws_bytes_ = 64ULL << 20;
        add(exl3_ws_bytes_);
        exl3_ws_shared_bytes_ = (max_T >= 4096) ? (16ULL << 20) : ((max_T >= 1024) ? (12ULL << 20) : (8ULL << 20));
        add(exl3_ws_shared_bytes_);

        // Disjoint-lifetime sublayer scratch union (saves >500 MiB VRAM at pf_chunk=2048!)
        add(phase_scratch_bytes_);

        // Persistent MoE identity slots (`[0..max_slots-1]`, initialized once at boot)
        add(static_cast<size_t>(max_slots) * sizeof(int32_t));                              // d_moe_identity_slots_

        // Contiguous SoloRecurrentSlab (`Slot[0]` zero-copy alias for `LazySlotStateSlab` = exact 110.30 MiB on 125B!):
        //   [d_gdn_S_all_, d_gdn_conv_all_, d_ple_conv_state_, d_solo_idx_k_raw_rem_] (each 256B-aligned!)
        gdn_S_one          = static_cast<size_t>(gdn_hv_) * gdn_d_ * gdn_d_;
        gdn_s_layer_b      = gdn_S_one * sizeof(float);
        gdn_conv_layer_b   = 3ULL * static_cast<size_t>(gdn_c_qkv_) * sizeof(__nv_bfloat16);
        ple_conv_b         = static_cast<size_t>(4 * H_) * fn_batch::kFnBatchPleConvStateLen * sizeof(__half);
        idx_k_raw_layer_b  = static_cast<size_t>(fn_batch::kFnBatchIdxKRawRows) * static_cast<size_t>(idx_d_) * sizeof(float);
        slab_off_gdn_S     = 0ULL;
        slab_off_gdn_conv  = fn_align256(slab_off_gdn_S + static_cast<size_t>(n_gdn_layers_) * gdn_s_layer_b);
        slab_off_ple_conv  = fn_align256(slab_off_gdn_conv + static_cast<size_t>(n_gdn_layers_) * gdn_conv_layer_b);
        slab_off_idx_k_raw = fn_align256(slab_off_ple_conv + ple_conv_b);
        slab_total_b       = fn_align256(slab_off_idx_k_raw + static_cast<size_t>(n_qsa_layers_) * idx_k_raw_layer_b);
        add(slab_total_b);                                                                  // solo_recurrent_slab_base_
        add(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hk_ * gdn_d_ * sizeof(__nv_bfloat16)); // d_gdn_K_spec_
        add(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hv_ * gdn_d_ * sizeof(__nv_bfloat16)); // d_gdn_V_spec_
        add(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hv_ * sizeof(float));                  // d_gdn_dec_spec_
        add(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hv_ * sizeof(float));                  // d_gdn_beta_spec_
        add(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_c_qkv_ * sizeof(__nv_bfloat16));       // d_gdn_raw_spec_
        gdn_fork_stack_bytes_ = (std::max)(
            fn_launch::gdn_tree_fork_stack_bytes(fn_launch::kSpecMaxB, gdn_hv_, gdn_d_),
            gdn_S_one * sizeof(float));
        add(gdn_fork_stack_bytes_);                                                         // d_gdn_S_fork_stack_
        gdn_t1_ws_bytes_ = fn_launch::gdn_t1_workspace_bytes(gdn_hk_, gdn_hv_, gdn_d_);
        add(gdn_t1_ws_bytes_);                                                              // d_gdn_t1_ws_

        // QSA KV + Rolling FP16 Tail + Indexer state across all QSA layers
        add(static_cast<size_t>(num_kv_pages_) * sizeof(int32_t));                          // d_page_table_
        eff_kv_pages    = cold_kv_enabled_ ? ((cold_kv_hot_blocks_ + 127) / 128) : num_kv_pages_;
        eff_kv_pages_   = eff_kv_pages;
        k4v4_page_bytes = static_cast<size_t>(eff_kv_pages) * qsa_hkv_ * 128ULL * qsa_blk_data_bytes();
        k4v4_sc_bytes   = static_cast<size_t>(eff_kv_pages) * qsa_hkv_ * 128ULL * qsa_blk_sc_bytes();
        if (!h_defect_cb.empty()) {
            add(h_defect_cb.size() * sizeof(__half2)); // d_defect_kv_cb_
        }
        tail_one_bytes  = static_cast<size_t>((std::max)(tail_pages_, 1)) * qsa_hkv_ * 512ULL * qsa_d_ * sizeof(__half);
        idx_raw_bytes   = static_cast<size_t>(raw_ring_cap_) * 128ULL * sizeof(float);
        idx_i8_bytes    = static_cast<size_t>(max_idx_blocks_) * 32ULL * sizeof(int32_t);
        idx_sc_bytes    = static_cast<size_t>(max_idx_blocks_) * sizeof(float);

        // Wave 2B Lever #4: Per-layer CUDA VMM lazy backing for linearly-indexed QSA KV pages/scales/blocks.
        // Guarded by OPTC_VMM_KV (default ON=1; =0 reverts cleanly to static StaticVramArena allocation!).
        // Track D3b (`A7-v2`): Under Cold-KV, allocate 1 contiguous GPU Hot-LRU pool (`qsa_KV_k4v4_pool_` / `qsa_KV_sc_pool_`)
        // sliced evenly across `n_qsa_layers_` (0 B extra VRAM!) to enable 100% pool sharing during Row-Major `layer_prefill`!
        use_vmm_k4v4   = vmm_kv_enabled_ && !cold_kv_enabled_;
        use_vmm_sc     = vmm_kv_enabled_ && !cold_kv_enabled_ && (k4v4_sc_bytes > VmmLazyKvArena::kDefaultChunkBytes);
        use_vmm_blk_i8 = vmm_kv_enabled_ && (idx_i8_bytes  > VmmLazyKvArena::kDefaultChunkBytes);
        use_vmm_blk_sc = vmm_kv_enabled_ && (idx_sc_bytes  > VmmLazyKvArena::kDefaultChunkBytes);
        use_contig_cold_pool = cold_kv_enabled_ && !defect_kv_ && n_qsa_layers_ > 0;
        if (use_contig_cold_pool) {
            add(static_cast<size_t>(n_qsa_layers_) * k4v4_page_bytes); // qsa_KV_k4v4_pool_
            if (k4v4_sc_bytes > 0ULL) {
                add(static_cast<size_t>(n_qsa_layers_) * k4v4_sc_bytes); // qsa_KV_sc_pool_
            }
        }

        // Track D3b (`A7-v2`): Dedicated Cold-KV / StrideKV persistent scratch (disjoint from `d_phase_scratch_` union!)
        need_d3b_scratch = cold_kv_enabled_ || (kv_retrieve_stride_ > 1);
        if (need_d3b_scratch && n_qsa_layers_ > 0) {
            add(static_cast<size_t>(fn_launch::kMaxSpecCap) * H_ * sizeof(__half));                              // d_pf_h_in_
            add(static_cast<size_t>(n_qsa_layers_) * idx_h_ * idx_d_ * sizeof(__half));                          // d_idx_q_prev_
            add(static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t));                                           // d_idx_q_prev_valid_
            add(static_cast<size_t>(n_qsa_layers_) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap * sizeof(int32_t)); // d_prev_sparse_blks_
            add(sizeof(int32_t));                                                                                // d_stride_step_
            add(static_cast<size_t>(fn_launch::kMaxSpecCap) * sizeof(int32_t));                                  // d_pf_row_lens_
            add(static_cast<size_t>(fn_launch::kMaxSpecCap) * sizeof(int32_t));                                  // d_pf_valid_k_
            add(static_cast<size_t>(fn_launch::kIdxTopKBlk) * sizeof(int32_t));                                  // d_pf_dense_ids_
            add(sizeof(int32_t));                                                                                // d_pf_dense_valid_k_
        }

        for (int q = 0; q < n_qsa_layers_; ++q) {
            if (!use_vmm_k4v4 && !use_contig_cold_pool) add(k4v4_page_bytes);
            if (!use_vmm_sc   && !use_contig_cold_pool) add(k4v4_sc_bytes);
            add(tail_one_bytes); // K_tail
            add(tail_one_bytes); // V_tail
            add(static_cast<size_t>((std::max)(tail_pages_, 1)) * sizeof(int32_t));
            add(idx_raw_bytes);
            if (!use_vmm_blk_i8) add(idx_i8_bytes);
            if (!use_vmm_blk_sc) add(idx_sc_bytes);
            if (drafter_enabled_) {
                add(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));
                add(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));
                add(static_cast<size_t>(fn_launch::kSpecMaxB) * 128ULL * sizeof(float));
            }
        }
        add(static_cast<size_t>((std::max)(n_qsa_layers_, 1)) * sizeof(fn_launch::QsaTreeLayerDescPod)); // d_qsa_tree_descs_
        add(3ULL * 128ULL * sizeof(float));                                                                     // d_qsa_raw_rem_tmp_
        if (drafter_enabled_) {
            add(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));
            add(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));
            add(static_cast<size_t>(fn_launch::kSpecMaxB) * sizeof(int32_t));
        }

        // Logits & Sampler buffers (`kMaxSpecCap = 64` rows for SAM K=63!)
        add(static_cast<size_t>(fn_launch::kMaxSpecCap) * V_ * sizeof(float));             // d_logits_
        add(static_cast<size_t>(V_) * sizeof(int32_t));                                     // d_token_counts_
        add(sizeof(fn_launch::SampleParamsDevice));                                        // d_sp_
        add(sizeof(int32_t));                                                               // d_use_pen_
        add(static_cast<size_t>(fn_launch::kMaxSpecCap) * 256 * sizeof(float));            // d_samp_blk_val_
        add(static_cast<size_t>(fn_launch::kMaxSpecCap) * 256 * sizeof(int32_t));          // d_samp_blk_idx_
        add(static_cast<size_t>(fn_launch::kMaxSpecCap) * sizeof(int32_t));                // d_out_tok_
        add(sizeof(fn_launch::WhileControlDevice));                                        // d_while_ctrl_
        add(sizeof(fn_launch::SpecWhileControlDevice));                                    // d_spec_ctrl_
        add(sizeof(fn_launch::PleHistDevice));                                             // d_ple_hist_
        add(sizeof(int32_t));                                                               // d_n_commit_tmp_

        // DFlash-2 Runtime Scratch + KV Rings
        dflash_ctx_kv_elems = 0;
        if (drafter_enabled_) {
            const int B_max = fn_launch::kSpecMaxB;
            const int H_d   = dflash_cfg_.H;
            const int I_d   = dflash_cfg_.I;
            const int Hq_d  = dflash_cfg_.Hq;
            const int Hkv_d = dflash_cfg_.Hkv;
            const int D_d   = dflash_cfg_.D;
            const int G_d   = H_d / dflash_cfg_.conv_group_size;

            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const size_t ring_b = static_cast<size_t>(Hkv_d) * dflash_layers_[static_cast<size_t>(l)].ring_cap * D_d * sizeof(__nv_bfloat16);
                add(ring_b); // K ring
                add(ring_b); // V ring
            }
            add(static_cast<size_t>(max_T) * n_taps * H_d * sizeof(__nv_bfloat16));         // d_tap_buf_
            add(static_cast<size_t>(B_max) * n_taps * H_d * sizeof(__nv_bfloat16));         // d_tap_compact_
            add(static_cast<size_t>(sub_T) * H_d * sizeof(__nv_bfloat16));                  // d_ctx_proj_
            // Batched KV ingest only runs for `T <= block_size <= 16`; prefill (`T > 16`) runs layer-by-layer in `<= sub_T` chunks!
            dflash_ctx_kv_elems = (std::max)(
                static_cast<size_t>(sub_T),
                static_cast<size_t>(dflash_cfg_.n_layers) * static_cast<size_t>(B_max)) * 2ULL * Hkv_d * D_d;
            add(dflash_ctx_kv_elems * sizeof(__nv_bfloat16));                               // d_ctx_kv_
            add(static_cast<size_t>(B_max) * sizeof(int32_t));                              // d_draft_in_tok_
            add(static_cast<size_t>(B_max) * sizeof(int32_t));                              // d_draft_out_tok_
            add(static_cast<size_t>(B_max) * H_d * sizeof(__nv_bfloat16));                  // d_draft_h_
            add(static_cast<size_t>(B_max) * H_d * sizeof(__nv_bfloat16));                  // d_draft_norm_
            add(static_cast<size_t>(B_max) * 2 * dflash_cfg_.conv_kernel_size * G_d * sizeof(__nv_bfloat16)); // d_draft_delta_
            add(static_cast<size_t>(B_max) * H_d * sizeof(__nv_bfloat16));                  // d_draft_conv_out_
            add(static_cast<size_t>(B_max) * (Hq_d + 2 * Hkv_d) * D_d * sizeof(__nv_bfloat16)); // d_draft_qkv_
            add(static_cast<size_t>(B_max) * Hq_d * D_d * sizeof(__nv_bfloat16));           // d_draft_q_
            add(static_cast<size_t>(B_max) * Hkv_d * D_d * sizeof(__nv_bfloat16));          // d_draft_k_
            add(static_cast<size_t>(B_max) * Hkv_d * D_d * sizeof(__nv_bfloat16));          // d_draft_v_
            add(static_cast<size_t>(B_max) * Hq_d * D_d * sizeof(__nv_bfloat16));           // d_draft_attn_out_
            add(static_cast<size_t>(B_max) * H_d * sizeof(__nv_bfloat16));                  // d_draft_sub_out_
            add(static_cast<size_t>(B_max) * 2 * I_d * sizeof(__nv_bfloat16));              // d_draft_gu_
            add(static_cast<size_t>(B_max) * I_d * sizeof(__nv_bfloat16));                  // d_draft_act_
            add(static_cast<size_t>(B_max) * dflash_cfg_.selector_rank * sizeof(__nv_bfloat16)); // d_sel_z_
            add(static_cast<size_t>(B_max) * 256 * 32 * sizeof(float));                     // d_sel_blk_val_
            add(static_cast<size_t>(B_max) * 256 * 32 * sizeof(int32_t));                   // d_sel_blk_idx_
            add(static_cast<size_t>(B_max) * 32 * sizeof(float));                           // d_sel_cand_unary_
            add(static_cast<size_t>(B_max) * 32 * sizeof(int32_t));                         // d_sel_cand_ids_
            add(sizeof(int32_t));                                                           // d_anchor_tok_
            add(sizeof(int32_t));                                                           // d_anchor_pos_
            add(sizeof(float));                                                             // d_draft_temp_
            add(sizeof(uint64_t));                                                          // d_draft_seed_
            add(sizeof(float));                                                             // d_tree_tau_
            add(sizeof(fn_launch::DFlash2TreePlanPod));                                    // d_tree_plan_
            add(static_cast<size_t>(B_max) * sizeof(int32_t));                              // d_tree_win_path_
            add(sizeof(int32_t));                                                           // d_tree_n_commit_
            add(sizeof(int32_t));                                                           // d_tree_pre_anchor_pos_
        }

        total += (4ULL << 20);

        if (!prefill_chunk_explicit_ && fn_prefill_chunk_auto_4096_enabled() && prefill_chunk_ > 256) {
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                size_t vmm_future_kv_bytes = 0ULL;
                if (vmm_kv_enabled_ && n_qsa_layers_ > 0) {
                    constexpr size_t kVmmGran = VmmLazyKvArena::kDefaultChunkBytes;
                    auto align_vmm = [](size_t b) -> size_t {
                        return (b == 0ULL) ? 0ULL : ((b + kVmmGran - 1ULL) & ~(kVmmGran - 1ULL));
                    };
                    size_t pl_b = 0ULL;
                    if (use_vmm_k4v4)   pl_b += align_vmm(k4v4_page_bytes);
                    if (use_vmm_sc)     pl_b += align_vmm(k4v4_sc_bytes);
                    if (use_vmm_blk_i8) pl_b += align_vmm(idx_i8_bytes);
                    if (use_vmm_blk_sc) pl_b += align_vmm(idx_sc_bytes);
                    const size_t vmm_headroom = (tot_b >= (20ULL << 30)) ? (96ULL << 20) : (64ULL << 20);
                    vmm_future_kv_bytes = static_cast<size_t>(n_qsa_layers_) * pl_b + vmm_headroom;
                }
                const size_t vram_reserve = (tot_b >= (20ULL << 30)) ? (1180ULL << 20) : (256ULL << 20);
                const size_t eff_reserve  = (std::max)(vram_reserve, vmm_future_kv_bytes);
                if (total + eff_reserve > free_b) {
                    prefill_chunk_ /= 2;
                    continue;
                }
            }
        }
        break;
        } // end VMM-aware prefill_chunk auto-shrink loop

        runtime_arena_ = std::make_unique<StaticVramArena>(total);
        auto& A = *runtime_arena_;

        d_tok_in_      = A.alloc_typed<int32_t>(static_cast<size_t>(max_T));
        d_pos_ids_     = A.alloc_typed<int32_t>(static_cast<size_t>(max_T));
        d_x_hc4_       = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_T) * 4 * H_);
        d_h_in_        = A.alloc_typed<__half>(static_cast<size_t>(max_T) * H_);
        d_post_w_      = A.alloc_typed<float>(static_cast<size_t>(max_T) * 4);
        d_sub_out_     = A.alloc_typed<__half>(static_cast<size_t>(max_T) * H_);
        d_shared_out_  = A.alloc_typed<__half>(static_cast<size_t>(max_T) * H_);

        d_ple_raw_u16_     = A.alloc_typed<uint16_t>(static_cast<size_t>(max_T) * 16 * 31);
        d_ple_conv_snap_   = A.alloc_typed<__half>(static_cast<size_t>(4 * H_) * 9);
        d_ple_normed_spec_ = A.alloc_typed<__half>(static_cast<size_t>(fn_launch::kMaxSpecCap) * 4 * H_);
        d_ple_wait_seq_    = A.alloc_typed<uint32_t>(1);
        d_hc_ws_           = A.alloc(hc_ws_bytes_);
        d_exl3_ws_         = A.alloc(exl3_ws_bytes_);
        d_exl3_ws_shared_  = A.alloc(exl3_ws_shared_bytes_);

        // Bind disjoint sublayer scratch union pointers
        d_phase_scratch_ = A.alloc(phase_scratch_bytes_);
        auto* pbase = static_cast<uint8_t*>(d_phase_scratch_);
        d_ple_ws_ = pbase;
        {
            size_t off = 0;
            auto slice = [&]<typename T>(size_t count) -> T* {
                T* p = reinterpret_cast<T*>(pbase + off);
                off += fn_align256(count * sizeof(T));
                return p;
            };
            d_gdn_qkv_raw_  = slice.template operator()<__half>(static_cast<size_t>(sub_T) * gdn_c_qkv_);
            d_gdn_z_        = slice.template operator()<__half>(static_cast<size_t>(sub_T) * gdn_c_z_);
            d_gdn_qkv_silu_ = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(fn_launch::kMaxSpecCap) * gdn_c_qkv_);
            d_gdn_Q_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * gdn_hk_ * gdn_d_);
            d_gdn_K_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * gdn_hk_ * gdn_d_);
            d_gdn_V_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * gdn_hv_ * gdn_d_);
            d_gdn_a_raw_    = slice.template operator()<__half>(static_cast<size_t>(sub_T) * gdn_hv_);
            d_gdn_b_raw_    = slice.template operator()<__half>(static_cast<size_t>(sub_T) * gdn_hv_);
            d_gdn_decay_    = slice.template operator()<float>(static_cast<size_t>(sub_T) * gdn_hv_);
            d_gdn_beta_     = slice.template operator()<float>(static_cast<size_t>(sub_T) * gdn_hv_);
            d_gdn_Y_raw_    = slice.template operator()<float>(static_cast<size_t>(sub_T) * gdn_hv_ * gdn_d_);
            d_gdn_Y_out_    = slice.template operator()<__half>(static_cast<size_t>(sub_T) * gdn_hv_ * gdn_d_);
            d_gdn_tc_ws_    = static_cast<void*>(pbase + off);
        }
        {
            size_t off = 0;
            auto slice = [&]<typename T>(size_t count) -> T* {
                T* p = reinterpret_cast<T*>(pbase + off);
                off += fn_align256(count * sizeof(T));
                return p;
            };
            d_qsa_qg_raw_      = slice.template operator()<__half>(static_cast<size_t>(sub_T) * qsa_hq_ * 2 * qsa_d_);
            d_qsa_k_raw_       = slice.template operator()<__half>(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_);
            d_qsa_v_raw_       = slice.template operator()<__half>(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_);
            d_qsa_Q_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * qsa_hq_ * qsa_d_);
            d_qsa_gate_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * qsa_hq_ * qsa_d_);
            d_qsa_K_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_);
            d_qsa_V_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * qsa_hkv_ * qsa_d_);
            d_qsa_Y_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(sub_T) * qsa_hq_ * qsa_d_);
            d_idx_qk_raw_      = slice.template operator()<__half>(static_cast<size_t>(sub_T) * (idx_h_ + 1) * idx_d_);
            d_idx_q_i8x4_      = slice.template operator()<int32_t>(static_cast<size_t>(sub_T) * idx_h_ * 32);
            d_idx_q_sc_        = slice.template operator()<float>(static_cast<size_t>(sub_T) * idx_h_);
            d_idx_scores_      = slice.template operator()<float>(idx_score_buf_floats_);
            d_idx_sparse_blks_ = slice.template operator()<int32_t>(static_cast<size_t>(sub_T) * fn_launch::kIdxSlotCap);
            d_qsa_part_m_      = slice.template operator()<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_);
            d_qsa_part_l_      = slice.template operator()<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_);
            d_qsa_part_o_      = slice.template operator()<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_ * qsa_d_);
            d_qsa_tree_ws_     = static_cast<void*>(pbase + off);
            // Zero-byte alias for batched QSA Split-KV scratch (disjoint from solo `d_qsa_part_*`/`d_qsa_tree_ws_`)
            d_batch_qsa_split_ws_     = static_cast<void*>(d_qsa_part_m_);
            batch_qsa_split_ws_bytes_ = phase_scratch_bytes_ -
                static_cast<size_t>(reinterpret_cast<uint8_t*>(d_qsa_part_m_) - pbase);
        }
        {
            size_t off = 0;
            auto slice = [&]<typename T>(size_t count) -> T* {
                T* p = reinterpret_cast<T*>(pbase + off);
                off += fn_align256(count * sizeof(T));
                return p;
            };
            d_router_ws_       = static_cast<void*>(pbase + off);
            off += fn_align256(router_ws_bytes_);
            d_moe_raw_exp_     = slice.template operator()<int32_t>(static_cast<size_t>(max_slots));
            d_moe_raw_w_       = slice.template operator()<float>(static_cast<size_t>(max_slots));
            d_moe_U_active_    = slice.template operator()<int32_t>(1);
            d_moe_active_exp_  = slice.template operator()<int32_t>(static_cast<size_t>(E_));
            d_moe_tok_offsets_ = slice.template operator()<int32_t>(static_cast<size_t>(E_ + 1));
            d_moe_tok_ids_     = slice.template operator()<int32_t>(static_cast<size_t>(max_slots));
            d_moe_tok_weights_ = slice.template operator()<float>(static_cast<size_t>(max_slots));
            d_moe_slot_map_    = slice.template operator()<int32_t>(static_cast<size_t>(max_slots));
            d_moe_w1_row_amax_ = slice.template operator()<float>(static_cast<size_t>(max_slots));
            d_moe_act_         = slice.template operator()<__half>(static_cast<size_t>(max_slots) * moe_inter_);
            d_moe_down_        = slice.template operator()<__half>(static_cast<size_t>(max_slots) * H_);
            if (need_moe_gate_up_fallback) {
                d_moe_gate_    = slice.template operator()<__half>(static_cast<size_t>(max_slots) * moe_inter_);
                d_moe_up_      = slice.template operator()<__half>(static_cast<size_t>(max_slots) * moe_inter_);
            } else {
                d_moe_gate_    = nullptr;
                d_moe_up_      = nullptr;
            }
            d_sh_gate_         = slice.template operator()<__half>(static_cast<size_t>(max_T) * shared_inter_);
            d_sh_up_           = slice.template operator()<__half>(static_cast<size_t>(max_T) * shared_inter_);
            d_sh_act_          = slice.template operator()<__half>(static_cast<size_t>(max_T) * shared_inter_);
        }
        {
            // Zero-byte alias for post-Layer-47 batch emit gather & 2-stage sampler scratch (disjoint from layer phases!)
            size_t off = 0;
            auto slice = [&]<typename T>(size_t count) -> T* {
                T* p = reinterpret_cast<T*>(pbase + off);
                off += fn_align256(count * sizeof(T));
                return p;
            };
            const size_t samp_elems = static_cast<size_t>(fn_batch::kFnBatchMaxSlots) *
                                      static_cast<size_t>(fn_batch::kFnBatchSamplerStage1Blks) *
                                      static_cast<size_t>(fn_batch::kFnBatchSamplerMaxTopK);
            d_batch_x_emit_hc4_   = slice.template operator()<__nv_bfloat16>(
                static_cast<size_t>(fn_batch::kFnBatchMaxSlots) * 4ULL * static_cast<size_t>(H_));
            d_batch_samp_blk_val_ = slice.template operator()<float>(samp_elems);
            d_batch_samp_blk_idx_ = slice.template operator()<int32_t>(samp_elems);
        }

        d_moe_identity_slots_ = A.alloc_typed<int32_t>(static_cast<size_t>(max_slots));
        {
            std::vector<int32_t> h_id(static_cast<size_t>(max_slots));
            for (int i = 0; i < max_slots; ++i) h_id[static_cast<size_t>(i)] = i;
            OPTC_CK(cudaMemcpyAsync(d_moe_identity_slots_, h_id.data(),
                                    h_id.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        }

        // Allocate contiguous SoloRecurrentSlab for zero-copy `Slot[0]` aliasing!
        solo_recurrent_slab_base_ = static_cast<uint8_t*>(A.alloc(slab_total_b));
        d_gdn_S_all_              = reinterpret_cast<float*>(solo_recurrent_slab_base_ + slab_off_gdn_S);
        d_gdn_conv_all_           = reinterpret_cast<__nv_bfloat16*>(solo_recurrent_slab_base_ + slab_off_gdn_conv);
        d_ple_conv_state_         = reinterpret_cast<__half*>(solo_recurrent_slab_base_ + slab_off_ple_conv);
        d_solo_idx_k_raw_rem_     = reinterpret_cast<float*>(solo_recurrent_slab_base_ + slab_off_idx_k_raw);

        solo_slab_info_.base_ptr              = solo_recurrent_slab_base_;
        solo_slab_info_.total_bytes           = slab_total_b;
        solo_slab_info_.off_gdn_S             = slab_off_gdn_S;
        solo_slab_info_.gdn_s_layer_bytes     = gdn_s_layer_b;
        solo_slab_info_.off_gdn_conv          = slab_off_gdn_conv;
        solo_slab_info_.gdn_conv_layer_bytes  = gdn_conv_layer_b;
        solo_slab_info_.off_ple_conv          = slab_off_ple_conv;
        solo_slab_info_.off_idx_k_raw         = slab_off_idx_k_raw;
        solo_slab_info_.idx_k_raw_layer_bytes = idx_k_raw_layer_b;
        solo_slab_info_.n_gdn_layers          = n_gdn_layers_;
        solo_slab_info_.n_qsa_layers          = n_qsa_layers_;
        d_gdn_K_spec_       = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hk_ * gdn_d_);
        d_gdn_V_spec_       = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hv_ * gdn_d_);
        d_gdn_dec_spec_     = A.alloc_typed<float>(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hv_);
        d_gdn_beta_spec_    = A.alloc_typed<float>(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_hv_);
        d_gdn_raw_spec_     = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_layers_) * fn_launch::kMaxSpecCap * gdn_c_qkv_);
        d_gdn_S_fork_stack_ = reinterpret_cast<float*>(A.alloc(gdn_fork_stack_bytes_));
        d_gdn_t1_ws_        = A.alloc(gdn_t1_ws_bytes_);

        d_page_table_ = A.alloc_typed<int32_t>(static_cast<size_t>(num_kv_pages_));
        std::vector<int32_t> h_pt(static_cast<size_t>(num_kv_pages_));
        for (int p = 0; p < num_kv_pages_; ++p) h_pt[static_cast<size_t>(p)] = p;
        OPTC_CK(cudaMemcpyAsync(d_page_table_, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        qsa_kv_.resize(static_cast<size_t>(n_qsa_layers_));
        vmm_qsa_k4v4_.clear();
        vmm_qsa_sc_.clear();
        vmm_qsa_blk_i8_.clear();
        vmm_qsa_blk_sc_.clear();
        if (use_vmm_k4v4)   vmm_qsa_k4v4_.resize(static_cast<size_t>(n_qsa_layers_));
        if (use_vmm_sc)     vmm_qsa_sc_.resize(static_cast<size_t>(n_qsa_layers_));
        if (use_vmm_blk_i8) vmm_qsa_blk_i8_.resize(static_cast<size_t>(n_qsa_layers_));
        if (use_vmm_blk_sc) vmm_qsa_blk_sc_.resize(static_cast<size_t>(n_qsa_layers_));

        auto reserve_vmm_or_throw = [](VmmLazyKvArena& arena, size_t bytes, const char* tag) {
            if (!arena.reserve(bytes, /*device=*/0)) {
                throw std::runtime_error(
                    std::string("FlashNextRunner VMM reserve(") + tag + ") failed: " + arena.last_error());
            }
        };

        qsa_KV_k4v4_pool_ = nullptr;
        qsa_KV_sc_pool_   = nullptr;
        if (!h_defect_cb.empty()) {
            d_defect_kv_cb_ = A.alloc_typed<__half2>(h_defect_cb.size());
            OPTC_CK(cudaMemcpyAsync(
                d_defect_kv_cb_, h_defect_cb.data(),
                h_defect_cb.size() * sizeof(__half2), cudaMemcpyHostToDevice, st_main_));
            std::printf("[FLASH-NEXT] DEFECT Track 2 Main KV (544 B/blk, 2.13 BPE) loaded calibrated DKM1 codebook: %s (%.1f KiB)\n",
                        resolved_dkm_path.c_str(),
                        static_cast<double>(h_defect_cb.size() * sizeof(__half2)) / 1024.0);
        }
        if (use_contig_cold_pool) {
            qsa_KV_k4v4_pool_ = A.alloc_typed<uint8_t>(static_cast<size_t>(n_qsa_layers_) * k4v4_page_bytes);
            qsa_KV_sc_pool_   = (k4v4_sc_bytes > 0ULL)
                ? A.alloc_typed<float>(static_cast<size_t>(n_qsa_layers_) * (k4v4_sc_bytes / sizeof(float)))
                : nullptr;
        }

        for (int q = 0; q < n_qsa_layers_; ++q) {
            const size_t qs = static_cast<size_t>(q);
            QsaKvLayerState& kv = qsa_kv_[qs];
            if (use_contig_cold_pool) {
                kv.KV_pages_k4v4 = qsa_KV_k4v4_pool_ + qs * k4v4_page_bytes;
            } else if (use_vmm_k4v4) {
                reserve_vmm_or_throw(vmm_qsa_k4v4_[qs], k4v4_page_bytes, "KV_pages_k4v4");
                kv.KV_pages_k4v4 = vmm_qsa_k4v4_[qs].data_as<uint8_t>();
            } else {
                kv.KV_pages_k4v4 = A.alloc_typed<uint8_t>(k4v4_page_bytes);
            }
            if (k4v4_sc_bytes == 0ULL) {
                kv.KV_pages_sc = nullptr;
            } else if (use_contig_cold_pool) {
                kv.KV_pages_sc = qsa_KV_sc_pool_ + qs * (k4v4_sc_bytes / sizeof(float));
            } else if (use_vmm_sc) {
                reserve_vmm_or_throw(vmm_qsa_sc_[qs], k4v4_sc_bytes, "KV_pages_sc");
                kv.KV_pages_sc = vmm_qsa_sc_[qs].data_as<float>();
            } else {
                kv.KV_pages_sc = A.alloc_typed<float>(k4v4_sc_bytes / sizeof(float));
            }
            kv.K_tail        = A.alloc_typed<__half>(tail_one_bytes / sizeof(__half));
            kv.V_tail        = A.alloc_typed<__half>(tail_one_bytes / sizeof(__half));
            kv.tail_page_ids = A.alloc_typed<int32_t>(static_cast<size_t>((std::max)(tail_pages_, 1)));
            kv.k_raw_cache   = A.alloc_typed<float>(static_cast<size_t>(raw_ring_cap_) * 128ULL);
            if (use_vmm_blk_i8) {
                reserve_vmm_or_throw(vmm_qsa_blk_i8_[qs], idx_i8_bytes, "k_blk_i8x4");
                kv.k_blk_i8x4 = vmm_qsa_blk_i8_[qs].data_as<int32_t>();
            } else {
                kv.k_blk_i8x4 = A.alloc_typed<int32_t>(static_cast<size_t>(max_idx_blocks_) * 32ULL);
            }
            if (use_vmm_blk_sc) {
                reserve_vmm_or_throw(vmm_qsa_blk_sc_[qs], idx_sc_bytes, "k_blk_sc");
                kv.k_blk_sc = vmm_qsa_blk_sc_[qs].data_as<float>();
            } else {
                kv.k_blk_sc = A.alloc_typed<float>(static_cast<size_t>(max_idx_blocks_));
            }
            if (drafter_enabled_) {
                kv.K_tree_spec  = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_);
                kv.V_tree_spec  = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_);
                kv.idx_raw_tree = A.alloc_typed<float>(static_cast<size_t>(fn_launch::kSpecMaxB) * 128ULL);
            }
            constexpr size_t kCodebookElemsPerHkv = 128ULL * 16ULL;
            kv.defect_cb_k = (d_defect_kv_cb_ != nullptr)
                ? (d_defect_kv_cb_ + qs * static_cast<size_t>(qsa_hkv_) * kCodebookElemsPerHkv)
                : nullptr;
        }
        // Commit initial >= 1 page/chunk (2 MiB) per VMM arena BEFORE any graph capture or kernel launch!
        if (vmm_kv_enabled_) {
            ensure_vmm_kv_committed_for_len_locked(512);
        }

        // Track D3b (`A7-v2`): Allocate dedicated Cold-KV / StrideKV scratch & initialize Host-RAM UVA ColdKvStore v2
        tap_target_qsa_layer_.assign(static_cast<size_t>(n_layers_), -1);
        has_prefetch_tap_.assign(static_cast<size_t>((std::max)(n_qsa_layers_, 1)), false);
        if (need_d3b_scratch && n_qsa_layers_ > 0) {
            d_pf_h_in_          = A.alloc_typed<__half>(static_cast<size_t>(fn_launch::kMaxSpecCap) * H_);
            d_idx_q_prev_       = A.alloc_typed<__half>(static_cast<size_t>(n_qsa_layers_) * idx_h_ * idx_d_);
            d_idx_q_prev_valid_ = A.alloc_typed<int32_t>(static_cast<size_t>(n_qsa_layers_));
            d_prev_sparse_blks_ = A.alloc_typed<int32_t>(static_cast<size_t>(n_qsa_layers_) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap);
            d_stride_step_      = A.alloc_typed<int32_t>(1);
            d_pf_row_lens_      = A.alloc_typed<int32_t>(static_cast<size_t>(fn_launch::kMaxSpecCap));
            d_pf_valid_k_       = A.alloc_typed<int32_t>(static_cast<size_t>(fn_launch::kMaxSpecCap));
            d_pf_dense_ids_     = A.alloc_typed<int32_t>(static_cast<size_t>(fn_launch::kIdxTopKBlk));
            d_pf_dense_valid_k_ = A.alloc_typed<int32_t>(1);
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_, 0, static_cast<size_t>(n_qsa_layers_) * idx_h_ * idx_d_ * sizeof(__half), st_main_));
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t), st_main_));
            OPTC_CK(cudaMemsetAsync(d_prev_sparse_blks_, 0xFF, static_cast<size_t>(n_qsa_layers_) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap * sizeof(int32_t), st_main_));
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (cold_kv_enabled_ && n_qsa_layers_ > 0) {
            cold_kv_v2_.reset(fn_launch::cold_kv_v2_create());
            const fn_launch::ColdKvTier3ConfigPod t3_cfg = build_cold_kv_tier3_config();
            fn_launch::cold_kv_v2_init_k4v4(
                cold_kv_v2_.get(), n_qsa_layers_, qsa_hkv_, max_idx_blocks_,
                cold_kv_hot_blocks_, fn_launch::kMaxSpecCap, fn_launch::kIdxSlotCap,
                /*io_depth=*/256, kv_retrieve_stride_, t3_cfg.enabled ? &t3_cfg : nullptr);
            int prev_qsa_l = -1;
            for (int l = 0; l < n_layers_; ++l) {
                if (!layers_[static_cast<size_t>(l)].is_qsa) continue;
                const int q = layers_[static_cast<size_t>(l)].qsa_idx;
                const int l_tap = (std::max)(prev_qsa_l + 1, l - 3);
                if (l_tap >= 0 && l_tap < l && tap_target_qsa_layer_[static_cast<size_t>(l_tap)] < 0) {
                    tap_target_qsa_layer_[static_cast<size_t>(l_tap)] = l;
                    has_prefetch_tap_[static_cast<size_t>(q)] = true;
                }
                prev_qsa_l = l;
            }
            std::printf("[FLASH-NEXT] Cold-KV DeepSelect v2 ACTIVE: %d QSA layers x %d hot blks/L (%.1f MiB VRAM Hot-LRU), "
                        "UVA Host-RAM %d blks/L (%.2f GiB), StrideKV s=%d\n",
                        n_qsa_layers_, cold_kv_hot_blocks_,
                        static_cast<double>(n_qsa_layers_) * static_cast<double>(k4v4_page_bytes + k4v4_sc_bytes) / (1024.0 * 1024.0),
                        max_idx_blocks_,
                        static_cast<double>(n_qsa_layers_) * static_cast<double>(max_idx_blocks_) *
                            static_cast<double>(qsa_hkv_) * (1024.0 + 32.0) / (1024.0 * 1024.0 * 1024.0),
                        kv_retrieve_stride_);
        }

        d_qsa_tree_descs_ = A.alloc_typed<fn_launch::QsaTreeLayerDescPod>(static_cast<size_t>((std::max)(n_qsa_layers_, 1)));
        if (n_qsa_layers_ > 0) {
            std::vector<fn_launch::QsaTreeLayerDescPod> h_descs(static_cast<size_t>(n_qsa_layers_));
            for (int l = 0; l < n_layers_; ++l) {
                const FlashNextLayerW& L = layers_[static_cast<size_t>(l)];
                if (!L.is_qsa) continue;
                const auto& kv = qsa_kv_[static_cast<size_t>(L.qsa_idx)];
                auto& d = h_descs[static_cast<size_t>(L.qsa_idx)];
                d.KV_pages_k4v4 = kv.KV_pages_k4v4;
                d.KV_pages_sc   = kv.KV_pages_sc;
                d.K_tail        = kv.K_tail;
                d.V_tail        = kv.V_tail;
                d.tail_page_ids = kv.tail_page_ids;
                d.k_raw_cache   = kv.k_raw_cache;
                d.k_blk_i8x4    = kv.k_blk_i8x4;
                d.k_blk_sc      = kv.k_blk_sc;
                d.idx_k_norm_w  = L.idx_k_norm;
                d.K_tree_spec   = kv.K_tree_spec;
                d.V_tree_spec   = kv.V_tree_spec;
                d.idx_raw_tree  = kv.idx_raw_tree;
                if (cold_kv_enabled_ && cold_kv_v2_) {
                    d.d_host_kv_uva = fn_launch::cold_kv_v2_d_host_kv_uva(cold_kv_v2_.get(), L.qsa_idx);
                    d.d_host_sc_uva = fn_launch::cold_kv_v2_d_host_sc_uva(cold_kv_v2_.get(), L.qsa_idx);
                    d.d_blk_to_slot = fn_launch::cold_kv_v2_d_blk_to_slot(cold_kv_v2_.get(), L.qsa_idx);
                }
                d.defect_cb_k = kv.defect_cb_k;
            }
            OPTC_CK(cudaMemcpyAsync(d_qsa_tree_descs_, h_descs.data(),
                                    h_descs.size() * sizeof(fn_launch::QsaTreeLayerDescPod),
                                    cudaMemcpyHostToDevice, st_main_));
        }
        d_qsa_raw_rem_tmp_ = A.alloc_typed<float>(3ULL * 128ULL);
        if (drafter_enabled_) {
            d_qsa_K_compact_   = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_);
            d_qsa_V_compact_   = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(fn_launch::kSpecMaxB) * qsa_hkv_ * qsa_d_);
            d_qsa_pos_compact_ = A.alloc_typed<int32_t>(static_cast<size_t>(fn_launch::kSpecMaxB));
        }

        d_logits_       = A.alloc_typed<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * V_);
        d_token_counts_ = A.alloc_typed<int32_t>(static_cast<size_t>(V_));
        d_sp_           = A.alloc_typed<fn_launch::SampleParamsDevice>(1);
        d_use_pen_      = A.alloc_typed<int32_t>(1);
        d_samp_blk_val_ = A.alloc_typed<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * 256);
        d_samp_blk_idx_ = A.alloc_typed<int32_t>(static_cast<size_t>(fn_launch::kMaxSpecCap) * 256);
        d_out_tok_      = A.alloc_typed<int32_t>(static_cast<size_t>(fn_launch::kMaxSpecCap));
        d_while_ctrl_   = A.alloc_typed<fn_launch::WhileControlDevice>(1);
        d_spec_ctrl_    = A.alloc_typed<fn_launch::SpecWhileControlDevice>(1);
        d_ple_hist_     = A.alloc_typed<fn_launch::PleHistDevice>(1);
        d_n_commit_tmp_ = A.alloc_typed<int32_t>(1);

        if (drafter_enabled_) {
            const int B_max = fn_launch::kSpecMaxB;
            const int H_d   = dflash_cfg_.H;
            const int I_d   = dflash_cfg_.I;
            const int Hq_d  = dflash_cfg_.Hq;
            const int Hkv_d = dflash_cfg_.Hkv;
            const int D_d   = dflash_cfg_.D;
            const int G_d   = H_d / dflash_cfg_.conv_group_size;

            dflash_k_rings_.resize(static_cast<size_t>(dflash_cfg_.n_layers));
            dflash_v_rings_.resize(static_cast<size_t>(dflash_cfg_.n_layers));
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const size_t n_el = static_cast<size_t>(Hkv_d) * dflash_layers_[static_cast<size_t>(l)].ring_cap * D_d;
                dflash_k_rings_[static_cast<size_t>(l)] = A.alloc_typed<__nv_bfloat16>(n_el);
                dflash_v_rings_[static_cast<size_t>(l)] = A.alloc_typed<__nv_bfloat16>(n_el);
            }
            d_tap_buf_           = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_T) * n_taps * H_d);
            d_tap_compact_       = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * n_taps * H_d);
            d_ctx_proj_          = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sub_T) * H_d);
            d_ctx_kv_            = A.alloc_typed<__nv_bfloat16>(dflash_ctx_kv_elems);
            d_draft_in_tok_      = A.alloc_typed<int32_t>(static_cast<size_t>(B_max));
            d_draft_out_tok_     = A.alloc_typed<int32_t>(static_cast<size_t>(B_max));
            d_draft_h_           = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * H_d);
            d_draft_norm_        = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * H_d);
            d_draft_delta_       = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * 2 * dflash_cfg_.conv_kernel_size * G_d);
            d_draft_conv_out_    = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * H_d);
            d_draft_qkv_         = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * (Hq_d + 2 * Hkv_d) * D_d);
            d_draft_q_           = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * Hq_d * D_d);
            d_draft_k_           = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * Hkv_d * D_d);
            d_draft_v_           = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * Hkv_d * D_d);
            d_draft_attn_out_    = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * Hq_d * D_d);
            d_draft_sub_out_     = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * H_d);
            d_draft_gu_          = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * 2 * I_d);
            d_draft_act_         = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * I_d);
            d_sel_z_             = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_max) * dflash_cfg_.selector_rank);
            d_sel_blk_val_       = A.alloc_typed<float>(static_cast<size_t>(B_max) * 256 * 32);
            d_sel_blk_idx_       = A.alloc_typed<int32_t>(static_cast<size_t>(B_max) * 256 * 32);
            d_sel_cand_unary_    = A.alloc_typed<float>(static_cast<size_t>(B_max) * 32);
            d_sel_cand_ids_      = A.alloc_typed<int32_t>(static_cast<size_t>(B_max) * 32);
            d_anchor_tok_        = A.alloc_typed<int32_t>(1);
            d_anchor_pos_        = A.alloc_typed<int32_t>(1);
            d_draft_temp_        = A.alloc_typed<float>(1);
            d_draft_seed_        = A.alloc_typed<uint64_t>(1);
            d_tree_tau_          = A.alloc_typed<float>(1);
            d_tree_plan_         = A.alloc_typed<fn_launch::DFlash2TreePlanPod>(1);
            d_tree_win_path_     = A.alloc_typed<int32_t>(static_cast<size_t>(B_max));
            d_tree_n_commit_     = A.alloc_typed<int32_t>(1);
            d_tree_pre_anchor_pos_ = A.alloc_typed<int32_t>(1);

            build_dflash2_ingest_tree_desc();
        }
    }

    // Wave 2B Lever #4: VMM Lazy KV Commit / Trim / Telemetry Helpers
    void ensure_vmm_kv_committed_for_len_locked(int target_seq_len) {
        if (!vmm_kv_enabled_ || n_qsa_layers_ <= 0) return;
        const int eff_len = (std::max)(1, (std::min)(target_seq_len, max_ctx_));
        const size_t used_pages = static_cast<size_t>((eff_len + 511) / 512);
        const size_t need_k4v4  = used_pages * static_cast<size_t>(qsa_hkv_) * 128ULL * qsa_blk_data_bytes();
        const size_t need_sc    = used_pages * static_cast<size_t>(qsa_hkv_) * 128ULL * qsa_blk_sc_bytes();
        const size_t used_blks  = static_cast<size_t>((eff_len + 3) / 4);
        const size_t need_bi8   = used_blks * 32ULL * sizeof(int32_t);
        const size_t need_bsc   = used_blks * sizeof(float);

        // Solo VMM growth guard: when idle (0 active batch slots), evict batch CoW caches & trim batch VMM
        // to 0 B so `solo_only` long-context reaches full `max_ctx_` (256K); when batch slots are active,
        // enforce the unified VRAM ceiling.
        if (batch_ready_) {
            size_t delta_bytes = 0ULL;
            auto add_delta = [&](const std::vector<VmmLazyKvArena>& vec, size_t need_b) {
                for (const auto& a : vec) {
                    if (!a.is_valid()) continue;
                    const size_t cur_c = a.committed_bytes();
                    if (need_b > cur_c) {
                        const size_t gran = (a.granularity_bytes() > 0ULL)
                            ? a.granularity_bytes() : VmmLazyKvArena::kDefaultChunkBytes;
                        const size_t target = (std::min)(a.reserved_bytes(), paged_kv_align_up_any(need_b, gran));
                        if (target > cur_c) delta_bytes += (target - cur_c);
                    }
                }
            };
            add_delta(vmm_qsa_k4v4_,   need_k4v4);
            add_delta(vmm_qsa_sc_,     need_sc);
            add_delta(vmm_qsa_blk_i8_, need_bi8);
            add_delta(vmm_qsa_blk_sc_, need_bsc);

            if (delta_bytes > 0ULL && !check_unified_vram_headroom_locked(delta_bytes)) {
                if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
                if (state_slab_.is_valid()) (void)state_slab_.trim_unused_tail();
                if (qsa_kv_pool_.is_valid()) {
                    qsa_kv_pool_.evict_all_prefix_cache();
                    (void)qsa_kv_pool_.trim_unused_vmm_tail();
                }
                recycle_all_cow_gdn_cache_locked();
                if (any_batch_slot_active_locked() && !check_unified_vram_headroom_locked(delta_bytes)) {
                    throw std::runtime_error("FlashNextRunner solo VMM commit exceeds unified VRAM budget ceiling");
                }
            }
        }

        for (int q = 0; q < n_qsa_layers_; ++q) {
            const size_t qs = static_cast<size_t>(q);
            if (qs < vmm_qsa_k4v4_.size() && vmm_qsa_k4v4_[qs].is_valid()) {
                if (!vmm_qsa_k4v4_[qs].ensure_committed(need_k4v4)) {
                    throw std::runtime_error("FlashNextRunner VMM k4v4 commit failed: " + vmm_qsa_k4v4_[qs].last_error());
                }
            }
            if (qs < vmm_qsa_sc_.size() && vmm_qsa_sc_[qs].is_valid()) {
                if (!vmm_qsa_sc_[qs].ensure_committed(need_sc)) {
                    throw std::runtime_error("FlashNextRunner VMM sc commit failed: " + vmm_qsa_sc_[qs].last_error());
                }
            }
            if (qs < vmm_qsa_blk_i8_.size() && vmm_qsa_blk_i8_[qs].is_valid()) {
                if (!vmm_qsa_blk_i8_[qs].ensure_committed(need_bi8)) {
                    throw std::runtime_error("FlashNextRunner VMM idx_i8 commit failed: " + vmm_qsa_blk_i8_[qs].last_error());
                }
            }
            if (qs < vmm_qsa_blk_sc_.size() && vmm_qsa_blk_sc_[qs].is_valid()) {
                if (!vmm_qsa_blk_sc_[qs].ensure_committed(need_bsc)) {
                    throw std::runtime_error("FlashNextRunner VMM idx_sc commit failed: " + vmm_qsa_blk_sc_[qs].last_error());
                }
            }
        }
    }

    // Caller must synchronize all GPU streams touching QSA KV before trimming trailing VMM chunks.
    void trim_vmm_kv_to_initial_locked() noexcept {
        if (!vmm_kv_enabled_) return;
        const size_t keep = VmmLazyKvArena::kDefaultChunkBytes;
        for (auto& a : vmm_qsa_k4v4_)   { if (a.is_valid()) (void)a.trim_to(keep); }
        for (auto& a : vmm_qsa_sc_)     { if (a.is_valid()) (void)a.trim_to(keep); }
        for (auto& a : vmm_qsa_blk_i8_) { if (a.is_valid()) (void)a.trim_to(keep); }
        for (auto& a : vmm_qsa_blk_sc_) { if (a.is_valid()) (void)a.trim_to(keep); }
    }

    // Phase 4b: Trim all solo VMM QSA KV backing to 0 B (called on batch admit & after Slot[0] promote migration!).
    // Caller must synchronize all GPU streams touching solo QSA KV first.
    void trim_vmm_kv_to_zero_locked() noexcept {
        if (!vmm_kv_enabled_) return;
        for (auto& a : vmm_qsa_k4v4_)   { if (a.is_valid()) (void)a.trim_to(0); }
        for (auto& a : vmm_qsa_sc_)     { if (a.is_valid()) (void)a.trim_to(0); }
        for (auto& a : vmm_qsa_blk_i8_) { if (a.is_valid()) (void)a.trim_to(0); }
        for (auto& a : vmm_qsa_blk_sc_) { if (a.is_valid()) (void)a.trim_to(0); }
    }

    bool vmm_kv_active_any() const noexcept {
        for (const auto& a : vmm_qsa_k4v4_)   if (a.is_vmm_active()) return true;
        for (const auto& a : vmm_qsa_sc_)     if (a.is_vmm_active()) return true;
        for (const auto& a : vmm_qsa_blk_i8_) if (a.is_vmm_active()) return true;
        for (const auto& a : vmm_qsa_blk_sc_) if (a.is_vmm_active()) return true;
        return false;
    }

    size_t vmm_kv_committed_bytes() const noexcept {
        size_t s = 0;
        for (const auto& a : vmm_qsa_k4v4_)   s += a.committed_bytes();
        for (const auto& a : vmm_qsa_sc_)     s += a.committed_bytes();
        for (const auto& a : vmm_qsa_blk_i8_) s += a.committed_bytes();
        for (const auto& a : vmm_qsa_blk_sc_) s += a.committed_bytes();
        return s;
    }

    size_t vmm_kv_reserved_bytes() const noexcept {
        size_t s = 0;
        for (const auto& a : vmm_qsa_k4v4_)   s += a.reserved_bytes();
        for (const auto& a : vmm_qsa_sc_)     s += a.reserved_bytes();
        for (const auto& a : vmm_qsa_blk_i8_) s += a.reserved_bytes();
        for (const auto& a : vmm_qsa_blk_sc_) s += a.reserved_bytes();
        return s;
    }

    // Wave 2B Lever #3: Configure Online Bayesian Speculation Controller (`OPTC_SPEC_BAYESIAN`, `OPTC_SAM_SHORT_HIT`)
    void init_bayesian_spec_controller() {
        BayesianSpecConfig bcfg = BayesianSpecConfig::from_env();
        const int drafter_k = drafter_enabled_
            ? (std::max)(1, (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) - 1)
            : 0;
        if (drafter_k > 0) {
            bcfg.drafter_widths = {drafter_k};
            bcfg.default_static_drafter_width = drafter_k;
        } else {
            bcfg.drafter_widths.clear();
            bcfg.default_static_drafter_width = 0;
        }
        bcfg.sam_short_max_k = (std::min)(15, sam_max_k_);
        bcfg.sam_burst_max_k = (std::min)(63, sam_max_k_);
        bcfg.sam_burst_min_match_len = (std::max)(1, sam_min_match_);
        bcfg.sam_strong_match_len    = (std::min)(bcfg.sam_strong_match_len, (std::max)(4, sam_min_match_));
        if (cfg_.sam_min_match_explicit) {
            bcfg.sam_short_min_match_len = (std::max)(1, (std::min)(cfg_.sam_min_match, 4));
        } else if (drafter_enabled_) {
            bcfg.sam_short_min_match_len = bcfg.sam_strong_match_len;
        }
        // Flash-Next 125B Blackwell initial latency priors (continuously refined online via EWMA!)
        bcfg.base_verify_ms     = 6.80;
        bcfg.verify_per_tok_ms  = 0.25;
        bcfg.drafter_fixed_ms   = 1.20;
        bcfg.drafter_per_tok_ms = 0.05;
        bayesian_spec_.set_config(bcfg);
        bayesian_spec_.reset();
    }

    // Wave 2B Lever #5: Configure Persistent NVMe Disk KV Cache when `--kv-cache-dir` / `OPTC_KV_CACHE_DIR` is set
    void init_disk_kv_cache() {
        if (cfg_.kv_cache_dir.empty()) return;
        uint64_t model_file_bytes = 0;
        {
            std::error_code ec;
            const uint64_t sz = std::filesystem::file_size(cfg_.model_path, ec);
            if (!ec) model_file_bytes = sz;
        }
        const std::string fp_id = !info_.model_id.empty()
            ? info_.model_id
            : std::filesystem::path(cfg_.model_path).filename().string();
        disk_kv_model_fp_ = DiskKvCache::make_model_fingerprint(fp_id, info_.arch_family, model_file_bytes);
        std::string defect_cb_tag;
        if (defect_kv_ && defect_kv_cb_hash_ != 0ULL) {
            char hbuf[32];
            std::snprintf(hbuf, sizeof(hbuf), "_dkm1_%016llx", static_cast<unsigned long long>(defect_kv_cb_hash_));
            defect_cb_tag = hbuf;
        }
        const char* mode_prefix = "fn_k4v4_tail";
        switch (kv_mode_) {
            case KvMode::Defect: mode_prefix = "fn_defect_tail"; break;
            case KvMode::Nvfp4:  mode_prefix = "fn_nvfp4_tail";  break;
            case KvMode::K6v4:   mode_prefix = "fn_k6v4_tail";   break;
            case KvMode::K4v4:
            default:             mode_prefix = "fn_k4v4_tail";   break;
        }
        disk_kv_mode_ = std::string(mode_prefix) + std::to_string(tail_pages_) +
                        defect_cb_tag +
                        (drafter_enabled_ ? ("_df2L" + std::to_string(dflash_cfg_.n_layers)) : "_plain");
        const uint64_t eff_gb = static_cast<uint64_t>((std::max)(static_cast<size_t>(1), cfg_.kv_cache_max_gb));
        disk_kv_cache_ = std::make_unique<DiskKvCache>(
            std::filesystem::path(cfg_.kv_cache_dir), eff_gb * 1024ULL * 1024ULL * 1024ULL);
    }

    // Allocate 1-slot VRAM mutable checkpoint (~135 MiB Plain / ~167 MiB DFlash-2) if headroom permits!
    void allocate_vram_checkpoint() {
        if (!fn_vram_ckpt_enabled()) return;
        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);
        const size_t logits_b   = static_cast<size_t>(V_) * sizeof(float);
        const size_t tail_one_b = static_cast<size_t>((std::max)(tail_pages_, 1)) * qsa_hkv_ * 512ULL * qsa_d_ * sizeof(__half);
        const size_t tpid_one_b = static_cast<size_t>((std::max)(tail_pages_, 1)) * sizeof(int32_t);
        const size_t raw_rem_b  = 3ULL * 128ULL * sizeof(float);

        size_t need = 0;
        auto add = [&](size_t nb) { need += fn_align256(nb); };
        add(gdn_S_b);
        add(gdn_conv_b);
        add(ple_conv_b);
        add(logits_b);
        for (int q = 0; q < n_qsa_layers_; ++q) {
            add(tail_one_b);
            add(tail_one_b);
            add(tpid_one_b);
            add(raw_rem_b);
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (dflash_layers_[static_cast<size_t>(l)].is_full_attn) continue; // FULL ring is append-only!
                const size_t rb = static_cast<size_t>(dflash_cfg_.Hkv) * dflash_layers_[static_cast<size_t>(l)].ring_cap * dflash_cfg_.D * sizeof(__nv_bfloat16);
                add(rb);
                add(rb);
            }
        }
        need += (1ULL << 20);

        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return;
        // Keep >= 384 MiB safety headroom for CUDA Graphs + WDDM (and honor `--vram-mb` downward ceiling!)
        if (free_b < need + (384ULL << 20)) return;
        if (cfg_.vram_mb_override > 0) {
            const size_t cap_b  = static_cast<size_t>(cfg_.vram_mb_override) << 20;
            const size_t used_b = (tot_b > free_b) ? (tot_b - free_b) : 0ULL;
            if (used_b + need + (384ULL << 20) > cap_b) return;
        }

        try {
            vram_ckpt_.arena = std::make_unique<StaticVramArena>(need);
            auto& C = *vram_ckpt_.arena;
            vram_ckpt_.d_gdn_S    = C.alloc_typed<float>(gdn_S_b / sizeof(float));
            vram_ckpt_.d_gdn_conv = C.alloc_typed<__nv_bfloat16>(gdn_conv_b / sizeof(__nv_bfloat16));
            vram_ckpt_.d_ple_conv = C.alloc_typed<__half>(ple_conv_b / sizeof(__half));
            vram_ckpt_.d_logits   = C.alloc_typed<float>(static_cast<size_t>(V_));
            vram_ckpt_.d_qsa_ktail.resize(static_cast<size_t>(n_qsa_layers_));
            vram_ckpt_.d_qsa_vtail.resize(static_cast<size_t>(n_qsa_layers_));
            vram_ckpt_.d_qsa_tpid.resize(static_cast<size_t>(n_qsa_layers_));
            vram_ckpt_.d_qsa_raw_rem.resize(static_cast<size_t>(n_qsa_layers_));
            for (int q = 0; q < n_qsa_layers_; ++q) {
                const size_t qs = static_cast<size_t>(q);
                vram_ckpt_.d_qsa_ktail[qs]   = C.alloc_typed<__half>(tail_one_b / sizeof(__half));
                vram_ckpt_.d_qsa_vtail[qs]   = C.alloc_typed<__half>(tail_one_b / sizeof(__half));
                vram_ckpt_.d_qsa_tpid[qs]    = C.alloc_typed<int32_t>(static_cast<size_t>((std::max)(tail_pages_, 1)));
                vram_ckpt_.d_qsa_raw_rem[qs] = C.alloc_typed<float>(3ULL * 128ULL);
            }
            if (drafter_enabled_) {
                vram_ckpt_.d_dflash_swa_k.assign(static_cast<size_t>(dflash_cfg_.n_layers), nullptr);
                vram_ckpt_.d_dflash_swa_v.assign(static_cast<size_t>(dflash_cfg_.n_layers), nullptr);
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    if (dflash_layers_[static_cast<size_t>(l)].is_full_attn) continue;
                    const size_t n_el = static_cast<size_t>(dflash_cfg_.Hkv) * dflash_layers_[static_cast<size_t>(l)].ring_cap * dflash_cfg_.D;
                    vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)] = C.alloc_typed<__nv_bfloat16>(n_el);
                    vram_ckpt_.d_dflash_swa_v[static_cast<size_t>(l)] = C.alloc_typed<__nv_bfloat16>(n_el);
                }
            }
            vram_ckpt_.allocated = true;
            vram_ckpt_.valid     = false;
        } catch (...) {
            vram_ckpt_.arena.reset();
            vram_ckpt_.allocated = false;
            vram_ckpt_.valid     = false;
        }
    }

    // Pre-allocate ONE reusable pinned host snapshot buffer at boot (eliminates mid-prefill cudaHostAlloc/FreeHost stall
    // while strictly honoring <= 2.5 GiB Host RSS!)
    void preallocate_snapshot_pool() {
        const size_t max_ram = effective_prefix_ram_bytes();
        if (max_ram == 0) return;
        const size_t target_b = (std::min)(max_ram, 352ULL << 20);
        FnPinnedBuf buf;
        if (buf.alloc(target_b)) {
            snap_free_pool_.push_back(std::move(buf));
        }
    }

    void build_dflash2_ingest_tree_desc() {
        auto& d = dflash_ingest_tree_desc_;
        std::memset(&d, 0, sizeof(d));
        d.n_layers      = dflash_cfg_.n_layers;
        d.H             = dflash_cfg_.H;
        d.Hkv           = dflash_cfg_.Hkv;
        d.n_taps        = static_cast<int>(dflash_cfg_.target_layer_ids.size());
        d.rope_theta    = dflash_cfg_.rope_theta;
        d.rms_norm_eps  = dflash_cfg_.rms_norm_eps;
        d.fc_is_nvfp4   = dflash_fc_.is_nvfp4;
        d.fc_q4         = reinterpret_cast<const uint64_t*>(dflash_fc_.q4);
        d.fc_s1         = dflash_fc_.s1;
        d.fc_s2         = dflash_fc_.s2;
        d.fc_bf16       = dflash_fc_.bf16_w;
        d.hidden_norm_w = dflash_hidden_norm_;

        bool all_nvfp4 = true;
        const int c_q = dflash_cfg_.Hq * dflash_cfg_.D;
        d.kv_nvfp4.n_layers = dflash_cfg_.n_layers;
        d.rings.n_layers    = dflash_cfg_.n_layers;
        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
            if (!DL.qkv.is_nvfp4) all_nvfp4 = false;
            if (DL.qkv.is_nvfp4) {
                d.kv_nvfp4.W_q4[l] = reinterpret_cast<const uint64_t*>(
                    DL.qkv.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(DL.qkv.K >> 1));
                d.kv_nvfp4.W_s1[l] = DL.qkv.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(DL.qkv.K >> 4);
                d.kv_nvfp4.W_s2[l] = DL.qkv.s2;
            } else {
                d.kv_bf16[l] = DL.qkv.bf16_w + static_cast<size_t>(c_q) * DL.qkv.K;
            }
            d.rings.k_norm_w[l]   = DL.k_norm_w;
            d.rings.K_ring[l]     = dflash_k_rings_[static_cast<size_t>(l)];
            d.rings.V_ring[l]     = dflash_v_rings_[static_cast<size_t>(l)];
            d.rings.rcap[l]       = DL.ring_cap;
            d.rings.apply_rope[l] = DL.apply_rope ? 1u : 0u;
        }
        d.kv_is_nvfp4 = all_nvfp4;
    }

    void allocate_mapped_io() {
        OPTC_CK(cudaHostAlloc(&h_mapped_io_,     sizeof(fn_launch::MappedStepIO),       cudaHostAllocMapped));
        OPTC_CK(cudaHostAlloc(&h_while_io_,      sizeof(fn_launch::WhileMappedIO),      cudaHostAllocMapped));
        OPTC_CK(cudaHostAlloc(&h_spec_while_io_, sizeof(fn_launch::SpecWhileMappedIO),  cudaHostAllocMapped));
        OPTC_CK(cudaHostAlloc(&h_ple_io_,        sizeof(fn_launch::PleServiceMappedIO), cudaHostAllocMapped));
        std::memset(h_mapped_io_,     0, sizeof(fn_launch::MappedStepIO));
        std::memset(h_while_io_,      0, sizeof(fn_launch::WhileMappedIO));
        std::memset(h_spec_while_io_, 0, sizeof(fn_launch::SpecWhileMappedIO));
        std::memset(h_ple_io_,        0, sizeof(fn_launch::PleServiceMappedIO));
        OPTC_CK(cudaHostGetDevicePointer(&d_mapped_io_,     h_mapped_io_,     0));
        OPTC_CK(cudaHostGetDevicePointer(&d_while_io_,      h_while_io_,      0));
        OPTC_CK(cudaHostGetDevicePointer(&d_spec_while_io_, h_spec_while_io_, 0));
        OPTC_CK(cudaHostGetDevicePointer(&d_ple_io_,        h_ple_io_,        0));
    }

    int32_t normalize_tok_id(int32_t id) const noexcept {
        if (id < 0 || id >= V_) return 0;
        return id;
    }

    bool is_eos_token(int32_t id) const noexcept {
        for (int e : eos_ids_) {
            if (id == e) return true;
        }
        return false;
    }

    int compute_answer_room_reserve(int max_gen) const noexcept {
        if (answer_room_mode_ == "0" || answer_room_mode_ == "off") return 0;
        if (answer_room_mode_ != "auto" && !answer_room_mode_.empty()) {
            return (std::max)(0, std::atoi(answer_room_mode_.c_str()));
        }
        if (max_gen < 32) return 0;
        return (std::max)(16, (std::min)(128, max_gen / 4));
    }

    float effective_tree_tau(float temp) const noexcept {
        return (temp <= 0.0f) ? dflash_tree_tau_ : (std::max)(dflash_tree_tau_, temp);
    }

    // Serve pending mapped-host PLE request from GPU (`WHILE` / `SPEC_WHILE`) via DirectNvmeAsyncPrefetcher!
    // Supports Split Root + Children Prefetch (`submit_ng3_root` hidden behind Drafter 5L, then `start_idx=1`!).
    void poll_service_ple_request() {
        if (!ple_loaded_) return;

        // 1) Check Split-Root early prefetch request (published at verify epilogue, hidden behind Drafter 5L!)
        if (ple_prefetcher_running_ && fn_ple_split_root_enabled()) {
            const uint32_t rrseq = std::atomic_ref<uint32_t>(
                *const_cast<uint32_t*>(&h_ple_io_->root_req_seq)).load(std::memory_order_acquire);
            if (rrseq != last_serviced_root_seq_) {
                const int32_t rtok = h_ple_io_->root_tok;
                const fn_launch::PleNgramHistoryPod rhist{h_ple_io_->root_hist_prev1, h_ple_io_->root_hist_prev2};
                last_root_ticket_ = fn_launch::ple_store_submit_ng3_root(
                    ple_store_.get(), rtok, rhist, const_cast<uint16_t*>(h_ple_io_->raw_u16));
                last_root_tok_         = rtok;
                last_root_hist_        = rhist;
                last_root_valid_       = true;
                last_serviced_root_seq_ = rrseq;
            }
        }

        // 2) Check full/children batch request (published right before embed + Layer 0)
        const uint32_t rseq = std::atomic_ref<uint32_t>(
            *const_cast<uint32_t*>(&h_ple_io_->req_seq)).load(std::memory_order_acquire);
        if (rseq == last_serviced_ple_seq_) return;

        const bool is_tree = (h_ple_io_->req_is_tree != 0);
        const int max_T    = is_tree ? fn_launch::kPleTreeMaxT : fn_launch::kMaxSpecCap;
        const int T        = (std::max)(1, (std::min)(static_cast<int>(h_ple_io_->req_T), max_T));
        const int32_t hp1  = h_ple_io_->hist_prev1;
        const int32_t hp2  = h_ple_io_->hist_prev2;
        const fn_launch::PleNgramHistoryPod hist{hp1, hp2};

        int32_t toks[fn_launch::kMaxSpecCap];
        int32_t pars[fn_launch::kPleTreeMaxT];
        for (int i = 0; i < T; ++i) {
            toks[i] = h_ple_io_->tok_ids[i];
            if (is_tree) pars[i] = h_ple_io_->parent_idx[i];
        }

        if (ple_prefetcher_running_) {
            const bool root_hit = last_root_valid_ && (toks[0] == last_root_tok_) &&
                                  (hist.prev1 == last_root_hist_.prev1) && (hist.prev2 == last_root_hist_.prev2);
            last_root_valid_ = false;
            if (T == 1) {
                fn_launch::ple_store_fetch_ng3_inline(
                    ple_store_.get(), toks, 1, hist,
                    const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, &h_ple_io_->ack_seq);
            } else if (T >= 2 && T <= 16 && fn_ple_fast_enabled()) {
                // Wave F3-0 (Scoped `T in [2..16]`): Zero-hop inline children fetch on hot polling thread!
                if (T > 1 && root_hit) {
                    fn_launch::ple_store_fetch_ng3_tree_tokens_inline(
                        ple_store_.get(), toks, is_tree ? pars : nullptr, T, hist,
                        const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, /*start_idx=*/1, &h_ple_io_->ack_seq);
                } else if (is_tree) {
                    fn_launch::ple_store_fetch_ng3_tree_tokens_inline(
                        ple_store_.get(), toks, pars, T, hist,
                        const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, /*start_idx=*/0, &h_ple_io_->ack_seq);
                } else {
                    fn_launch::ple_store_fetch_ng3_inline(
                        ple_store_.get(), toks, T, hist,
                        const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, &h_ple_io_->ack_seq);
                }
            } else if (T > 1 && root_hit) {
                fn_launch::ple_store_submit_ng3_tree_tokens(
                    ple_store_.get(), toks, is_tree ? pars : nullptr, T, hist,
                    const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, /*start_idx=*/1, &h_ple_io_->ack_seq);
            } else if (is_tree) {
                fn_launch::ple_store_submit_ng3_tree_tokens(
                    ple_store_.get(), toks, pars, T, hist,
                    const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, /*start_idx=*/0, &h_ple_io_->ack_seq);
            } else {
                fn_launch::ple_store_submit_ng3_tokens(
                    ple_store_.get(), toks, T, hist,
                    const_cast<uint16_t*>(h_ple_io_->raw_u16), rseq, &h_ple_io_->ack_seq);
            }
            last_serviced_ple_seq_ = rseq;
            if (rseq > ple_seq_counter_) ple_seq_counter_ = rseq;
            return;
        }

        // Synchronous fallback when async prefetcher is disabled
        fn_launch::ple_store_fetch_sync_batch(
            ple_store_.get(), toks, is_tree ? pars : nullptr, T, is_tree, hist,
            const_cast<uint16_t*>(h_ple_io_->raw_u16));
        std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(&h_ple_io_->ack_seq))
            .store(rseq, std::memory_order_release);
        last_serviced_ple_seq_ = rseq;
        if (rseq > ple_seq_counter_) ple_seq_counter_ = rseq;
    }

    // Submit host-known tokens (`T <= 64`) asynchronously to DirectNvmeAsyncPrefetcher -> mapped `h_ple_io_->raw_u16`
    // and upload monotonic `seq` to `d_ple_wait_seq_` so GPU overlaps embed+Layer 0 with 4-lane NVMe fetch!
    // SS-2: When `T_pad > T` (bucketed verify/prefill padding), ONLY real tokens `[0..T-1]` are fetched from
    // the PLE store; padded dummy slots `[T..T_pad-1]` are zeroed in mapped host RAM (zero fake NVMe/CLOCK fetches!).
    bool submit_async_ple_direct_locked(
        const int32_t* toks, int T, const fn_launch::PleNgramHistoryPod& hist, cudaStream_t stream,
        int T_pad = 0
    ) {
        if (!ple_loaded_ || !ple_prefetcher_running_ || T <= 0 || T > fn_launch::kMaxSpecCap) return false;
        const int eff_pad = (T_pad > T) ? (std::min)(T_pad, fn_launch::kMaxSpecCap) : T;
        if (eff_pad > T) {
            constexpr size_t kPleTokU16 = 16ULL * 31ULL;
            std::memset(
                const_cast<uint16_t*>(h_ple_io_->raw_u16) + static_cast<size_t>(T) * kPleTokU16,
                0,
                static_cast<size_t>(eff_pad - T) * kPleTokU16 * sizeof(uint16_t));
            std::atomic_thread_fence(std::memory_order_release);
        }
        ple_direct_seq_tmp_ = ++ple_seq_counter_;
        last_root_valid_ = false;
        OPTC_CK(cudaMemcpyAsync(d_ple_wait_seq_, &ple_direct_seq_tmp_, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        fn_launch::ple_store_submit_ng3_tokens(
            ple_store_.get(), toks, T, hist, const_cast<uint16_t*>(h_ple_io_->raw_u16),
            ple_direct_seq_tmp_, &h_ple_io_->ack_seq);
        return true;
    }

    // Upload PLE rows asynchronously for host-known tokens (prefill, T=1 single-step, SAM).
    // SS-2: When `T_pad > T`, only `[0..T-1]` are fetched and `[T..T_pad-1]` are zeroed in VRAM (zero fake fetches!).
    void prefetch_ple_host_tokens(
        const int32_t* toks, int T, const fn_launch::PleNgramHistoryPod& hist, cudaStream_t stream,
        int T_pad = 0
    ) {
        if (!ple_loaded_ || T <= 0) return;
        fn_launch::ple_store_prefetch_host_async_h2d(ple_store_.get(), toks, T, hist, d_ple_raw_u16_, stream);
        const int max_cap = (std::max)(prefill_chunk_, fn_launch::kMaxSpecCap);
        const int eff_pad = (T_pad > T) ? (std::min)(T_pad, max_cap) : T;
        if (eff_pad > T) {
            constexpr size_t kPleTokU16 = 16ULL * 31ULL;
            OPTC_CK(cudaMemsetAsync(
                d_ple_raw_u16_ + static_cast<size_t>(T) * kPleTokU16,
                0,
                static_cast<size_t>(eff_pad - T) * kPleTokU16 * sizeof(uint16_t),
                stream));
        }
    }

    void extract_hydra_h0_locked(int row_idx, int max_rows, cudaStream_t stream) {
        if (!hydra_enabled_) return;
        OPTC_CK(hydra_launch::extract_hc4_mean_row_bf16(
            d_x_hc4_, row_idx, max_rows, hydra_.d_h0_bf16(), H_, stream));
        if (ev_hydra_h0_) {
            OPTC_CK(cudaEventRecord(ev_hydra_h0_, stream));
        }
        hydra_.set_h0_valid(true);
    }

    void reset_live_state_locked() {
        fence_pending_dflash_restore_on_main_locked();
        if (solo_recurrent_slab_base_ != nullptr && solo_slab_info_.total_bytes > 0ULL) {
            OPTC_CK(cudaMemsetAsync(solo_recurrent_slab_base_, 0, solo_slab_info_.total_bytes, st_main_));
        } else {
            const size_t gdn_S_all_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
            const size_t gdn_conv_all_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
            OPTC_CK(cudaMemsetAsync(d_gdn_S_all_, 0, gdn_S_all_b, st_main_));
            OPTC_CK(cudaMemsetAsync(d_gdn_conv_all_, 0, gdn_conv_all_b, st_main_));
            OPTC_CK(cudaMemsetAsync(d_ple_conv_state_, 0, static_cast<size_t>(4 * H_) * 9 * sizeof(__half), st_main_));
        }
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            auto& kv = qsa_kv_[static_cast<size_t>(q)];
            fn_launch::RollingTailViewPod tv{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};
            fn_launch::qsa_k4v4_tail_reset(tv, st_main_);
        }
        if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t), st_main_));
        }
        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (cold_kv_enabled_ && cold_kv_v2_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
            fn_launch::cold_kv_v2_reset(cold_kv_v2_.get());
        }
        cur_pos_ = 0;
        vram_append_tokens_.clear();
        hydra_.invalidate_h0();
        const int32_t ple_eos = ple_loaded_ ? fn_launch::ple_store_eos(ple_store_.get()) : eos_ids_.front();
        ple_hist_.prev1 = ple_eos;
        ple_hist_.prev2 = ple_eos;
    }

    static inline void advance_ple_hist(fn_launch::PleNgramHistoryPod& h, int32_t tok) noexcept {
        h.prev2 = h.prev1;
        h.prev1 = tok;
    }

    // ========================================================================
    // Section 4b: Target Forward Pass (48L / 4L Mini, T=1..2048, Linear & Tree)
    // ========================================================================
    void run_hc_read(
        const HcMixerW& M,
        __half* h_out,
        float* post_out,
        int T,
        cudaStream_t stream,
        const int32_t* d_active_T = nullptr
    ) {
        if (use_fast_ops_ && d_active_T != nullptr) {
            OPTC_CK(fn_launch::hc_read_fast_active(
                d_x_hc4_, M.gamma, M.w_down, M.w_up, M.w_inj,
                h_out, post_out, d_hc_ws_, T, rms_norm_eps_, stream, d_active_T));
            return;
        }
        const int sub = (std::max)(1, prefill_sub_cap_);
        for (int t0 = 0; t0 < T; t0 += sub) {
            const int tc = (std::min)(sub, T - t0);
            __nv_bfloat16* x_sub = d_x_hc4_ + static_cast<size_t>(t0) * 4 * H_;
            __half*        h_sub = h_out    + static_cast<size_t>(t0) * H_;
            float*         p_sub = post_out ? (post_out + static_cast<size_t>(t0) * 4) : nullptr;
            if (use_fast_ops_) {
                OPTC_CK(fn_launch::hc_read_fast(
                    x_sub, M.gamma, M.w_down, M.w_up, M.w_inj,
                    h_sub, p_sub, d_hc_ws_, tc, rms_norm_eps_, stream));
            } else {
                fn_launch::hc_read_generic(
                    x_sub, M.gamma, M.w_down, M.w_up, M.w_inj,
                    h_sub, p_sub, d_hc_ws_, tc, H_, hc_lowrank_, rms_norm_eps_, stream);
            }
        }
    }

    void run_hc_write(
        const __half* y_out,
        const __half* y_add,
        int T,
        __nv_bfloat16* tap_out,
        int tap_slot,
        int tap_n_taps,
        cudaStream_t stream,
        const __half* y_add_gate_x = nullptr,
        const __half* y_add_gate_w = nullptr,
        const int32_t* d_active_T = nullptr
    ) {
        if (use_fast_ops_) {
            if (d_active_T != nullptr) {
                OPTC_CK(fn_launch::hc_write_fast_active(
                    d_x_hc4_, y_out, d_post_w_, T, y_add, tap_out, tap_slot, tap_n_taps, stream,
                    y_add_gate_x, y_add_gate_w, d_active_T));
                return;
            }
            OPTC_CK(fn_launch::hc_write_fast(
                d_x_hc4_, y_out, d_post_w_, T, y_add, tap_out, tap_slot, tap_n_taps, stream,
                y_add_gate_x, y_add_gate_w));
            return;
        }
        fn_launch::hc_write_generic(
            d_x_hc4_, y_out, y_add, d_post_w_, tap_out, tap_slot, tap_n_taps, T, H_, stream);
    }

    void run_hc_write_and_read(
        const __half* y_out,
        const __half* y_add,
        const HcMixerW& next_M,
        __half* next_h_out,
        float* next_post_out,
        int T,
        __nv_bfloat16* tap_out,
        int tap_slot,
        int tap_n_taps,
        cudaStream_t stream,
        const __half* y_add_gate_x = nullptr,
        const __half* y_add_gate_w = nullptr,
        const int32_t* d_active_T = nullptr
    ) {
        if (use_fast_ops_) {
            if (d_active_T != nullptr) {
                OPTC_CK(fn_launch::hc_write_and_read_fast_active(
                    d_x_hc4_, y_out, d_post_w_, next_M.gamma, next_M.w_down, next_M.w_up, next_M.w_inj,
                    next_h_out, next_post_out, d_hc_ws_, T, y_add, tap_out, tap_slot, tap_n_taps, rms_norm_eps_, stream,
                    y_add_gate_x, y_add_gate_w, d_active_T));
                return;
            }
            const int sub = (std::max)(1, prefill_sub_cap_);
            for (int t0 = 0; t0 < T; t0 += sub) {
                const int tc = (std::min)(sub, T - t0);
                __nv_bfloat16* x_sub   = d_x_hc4_  + static_cast<size_t>(t0) * 4 * H_;
                const __half*  y_sub   = y_out     + static_cast<size_t>(t0) * H_;
                const float*   pw_sub  = d_post_w_ + static_cast<size_t>(t0) * 4;
                __half*        nh_sub  = next_h_out + static_cast<size_t>(t0) * H_;
                float*         np_sub  = next_post_out ? (next_post_out + static_cast<size_t>(t0) * 4) : nullptr;
                const __half*  ya_sub  = y_add ? (y_add + static_cast<size_t>(t0) * H_) : nullptr;
                __nv_bfloat16* tap_sub = tap_out
                    ? (tap_out + static_cast<size_t>(t0) * static_cast<size_t>(tap_n_taps) * static_cast<size_t>(H_))
                    : nullptr;
                const __half*  ygx_sub = y_add_gate_x ? (y_add_gate_x + static_cast<size_t>(t0) * H_) : nullptr;
                OPTC_CK(fn_launch::hc_write_and_read_fast(
                    x_sub, y_sub, pw_sub, next_M.gamma, next_M.w_down, next_M.w_up, next_M.w_inj,
                    nh_sub, np_sub, d_hc_ws_, tc, ya_sub, tap_sub, tap_slot, tap_n_taps, rms_norm_eps_, stream,
                    ygx_sub, y_add_gate_w));
            }
            return;
        }
        run_hc_write(y_out, y_add, T, tap_out, tap_slot, tap_n_taps, stream, y_add_gate_x, y_add_gate_w, d_active_T);
        run_hc_read(next_M, next_h_out, next_post_out, T, stream, d_active_T);
    }

    void run_hc_final_collapse(
        const __nv_bfloat16* x_src,
        __half* lm_in_out,
        int T_lm,
        cudaStream_t stream,
        const int32_t* d_active_T = nullptr
    ) {
        if (use_fast_ops_ && d_active_T != nullptr) {
            OPTC_CK(fn_launch::hc_final_collapse_fast_active(
                x_src, final_hc_.gamma, final_hc_.w_down, final_hc_.w_up,
                lm_in_out, d_hc_ws_, T_lm, rms_norm_eps_, stream, d_active_T));
            return;
        }
        const int sub = (std::max)(1, prefill_sub_cap_);
        for (int t0 = 0; t0 < T_lm; t0 += sub) {
            const int tc = (std::min)(sub, T_lm - t0);
            const __nv_bfloat16* x_sub = x_src     + static_cast<size_t>(t0) * 4 * H_;
            __half*              y_sub = lm_in_out + static_cast<size_t>(t0) * H_;
            if (use_fast_ops_) {
                OPTC_CK(fn_launch::hc_final_collapse_fast(
                    x_sub, final_hc_.gamma, final_hc_.w_down, final_hc_.w_up,
                    y_sub, d_hc_ws_, tc, rms_norm_eps_, stream));
            } else {
                fn_launch::hc_final_collapse_generic(
                    x_sub, final_hc_.gamma, final_hc_.w_down, final_hc_.w_up,
                    y_sub, d_hc_ws_, tc, H_, hc_lowrank_, rms_norm_eps_, stream);
            }
        }
    }

    void run_ple_layer1(
        int T,
        bool is_spec_verify,
        bool is_tree_verify,
        bool wait_mapped_ple,
        bool wait_direct_ple,
        cudaStream_t stream,
        const int32_t* ple_active_T = nullptr
    ) {
        if (!ple_loaded_) return;
        if (wait_mapped_ple || wait_direct_ple) {
            // PR #64 FN-2: Enable `PLE_FAST` (`LDG.E.128.STRONG.SYS` wait+copy) on `T == 1` (`OPTC_FN_PLE_FAST_T1=1`)
            // as well as `T in [2..16]` (keep legacy path for SAM `T > 16`!).
            const bool use_ple_fast_wait = fn_ple_fast_enabled() &&
                ((T >= 2 && T <= 16) || (T == 1 && fn_ple_fast_t1_enabled()));
            if (ple_active_T != nullptr && !wait_direct_ple) {
                fn_launch::ple_wait_copy_active(
                    d_ple_hist_, d_ple_io_, d_ple_raw_u16_, T,
                    nullptr, ple_active_T, stream, use_ple_fast_wait);
            } else {
                fn_launch::ple_wait_copy(
                    d_ple_hist_, d_ple_io_, d_ple_raw_u16_, T,
                    wait_direct_ple ? d_ple_wait_seq_ : nullptr, stream,
                    use_ple_fast_wait);
            }
        }

        const int32_t* parent_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->parent_idx : nullptr;
        const bool write_state = !is_spec_verify;
        __half* snap_ptr = is_spec_verify ? d_ple_conv_snap_ : nullptr;
        const bool direct_norm_spec = is_spec_verify && fn_ple_no_norm_copy_enabled() && (T <= fn_launch::kMaxSpecCap);
        __half* norm_override = direct_norm_spec ? d_ple_normed_spec_ : nullptr;

        const int sub = (std::max)(1, prefill_sub_cap_);
        for (int t0 = 0; t0 < T; t0 += sub) {
            const int tc = (std::min)(sub, T - t0);
            const uint16_t* raw_sub = d_ple_raw_u16_ + static_cast<size_t>(t0) * 16 * 31;
            __nv_bfloat16*  x_sub   = d_x_hc4_       + static_cast<size_t>(t0) * 4 * H_;
            if (use_fast_ops_) {
                OPTC_CK(fn_launch::ple_ng3_decode_conv_fast(
                    raw_sub, ple_w_.head_bias, ple_w_.key_proj, ple_w_.value_proj,
                    ple_w_.norm_key, ple_w_.norm_query, ple_w_.norm_conv, ple_w_.conv_w,
                    d_ple_conv_state_, x_sub, d_ple_ws_, tc, rms_norm_eps_,
                    write_state, snap_ptr, parent_ptr, stream, norm_override));
            } else {
                OPTC_CK(fn_launch::ple_ng3_generic(
                    raw_sub, ple_w_.head_bias, ple_w_.key_proj, ple_w_.value_proj,
                    ple_w_.norm_key, ple_w_.norm_query, ple_w_.norm_conv, ple_w_.conv_w,
                    d_ple_conv_state_, x_sub, d_ple_ws_, tc, H_, rms_norm_eps_,
                    write_state, snap_ptr, parent_ptr, stream, norm_override));
            }
        }
        if (is_spec_verify && !direct_norm_spec) {
            const size_t emb_b  = fn_align256(static_cast<size_t>(T) * 2560 * sizeof(__half));
            const size_t key_b  = fn_align256(static_cast<size_t>(T) * 4 * H_ * sizeof(__half));
            const size_t val_b  = fn_align256(static_cast<size_t>(T) * H_ * sizeof(__half));
            const size_t gate_b = fn_align256(static_cast<size_t>(T) * 4 * H_ * sizeof(float));
            const __half* normed_src = reinterpret_cast<const __half*>(
                reinterpret_cast<const uint8_t*>(d_ple_ws_) + emb_b + key_b + val_b + gate_b);
            OPTC_CK(cudaMemcpyAsync(
                d_ple_normed_spec_, normed_src,
                static_cast<size_t>(T) * 4 * H_ * sizeof(__half),
                cudaMemcpyDeviceToDevice, stream));
        }
    }

    // Wave F2: Wide Split-K `flash_next_router_proj` (1..2048+ tokens) + Fast `T=1` PDL `flash_next_router_topk_csr_t1`
    // + existing SM120 cluster/PDL Top-K CSR compaction for `T > 1` (zero redundant `small_fp16_proj_gemm`!).
    void run_router_topk_csr(
        const __half* X, const __half* W_gate, int T, cudaStream_t stream,
        const int32_t* d_active_T = nullptr,
        const fn_launch::SparsePrefillMoePod& sparse_pp = {}
    ) {
        OPTC_CK(fn_launch::router_topk_csr(
            X, W_gate, d_router_ws_, d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_, d_moe_active_exp_,
            d_moe_tok_offsets_, d_moe_tok_ids_, d_moe_tok_weights_, d_moe_slot_map_,
            T, H_, E_, top_k_, stream, d_active_T, moe_prune_cfg_, sparse_pp));
        if (sparse_pp.mode > 0 && sparse_pp.bulk_end > sparse_pp.bulk_beg && d_sparse_pp_stats_ != nullptr) {
            fn_launch::sparse_pp_stats_accum(
                d_moe_U_active_, d_moe_tok_offsets_, T, top_k_,
                sparse_pp.bulk_end - sparse_pp.bulk_beg, d_sparse_pp_stats_, stream);
        }
        if (d_sticky_accum_ != nullptr) {
            fn_launch::exl3_sticky_router_accum(
                d_moe_raw_exp_, T, top_k_, E_, d_active_T, d_sticky_accum_, stream);
        }
    }

    void run_l3_prefetch_body_locked(
        int target_l, int T, bool is_tree_verify, int eff_stride, const int32_t* eff_step_ptr, cudaStream_t stream
    ) {
        const FlashNextLayerW& TL = layers_[static_cast<size_t>(target_l)];
        const int tq = TL.qsa_idx;
        QsaKvLayerState& tkv = qsa_kv_[static_cast<size_t>(tq)];
        const int32_t* pos_ptr  = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->abs_pos : d_pos_ids_;
        const int32_t* pref_ptr = (is_tree_verify && drafter_enabled_) ? d_anchor_pos_ : nullptr;

        run_hc_read(TL.attn_hc, d_pf_h_in_, /*post_out=*/nullptr, T, stream);
        OPTC_CK(fn_launch::exl3_gemm_f16_f16(
            d_pf_h_in_, TL.idx_qk_proj.trellis, TL.idx_qk_proj.suh, TL.idx_qk_proj.svh,
            d_idx_qk_raw_, T, H_, (idx_h_ + 1) * idx_d_, TL.idx_qk_proj.bits_x2,
            d_exl3_ws_, exl3_ws_bytes_, stream));
        fn_launch::indexer_q_norm_rope_lerp_quant(
            d_idx_qk_raw_, TL.idx_q_norm, pos_ptr, d_idx_q_i8x4_, d_idx_q_sc_,
            /*k_raw_ring=*/nullptr,
            d_idx_q_prev_ + static_cast<size_t>(tq) * idx_h_ * idx_d_,
            d_idx_q_prev_valid_ + tq,
            T, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_,
            /*fold_scale=*/true, /*lerp_prev=*/true, /*save_prev=*/false, stream);
        const int idx_gx = (std::min)((max_idx_blocks_ + 7) / 8, (T >= 16) ? 64 : 256);
        fn_launch::idx_score_dev_pos_mask_tail(
            d_idx_q_i8x4_, d_idx_q_sc_, tkv.k_blk_i8x4, tkv.k_blk_sc,
            pos_ptr, tkv.tail_page_ids, tail_pages_, d_idx_scores_, d_pf_row_lens_,
            T, max_idx_blocks_, idx_gx, pref_ptr, stream);
        fn_launch::deepselect_v2_residency_bonus(
            cold_kv_v2_.get(), tq, d_idx_scores_, d_pf_row_lens_,
            T, max_idx_blocks_, max_idx_blocks_, /*base_scale=*/0.05f, stream);
        OPTC_CK(fn_launch::indexer_topk_or_identity(
            d_idx_scores_, pos_ptr, d_idx_sparse_blks_, T, max_idx_blocks_,
            fn_launch::kIdxTopKBlk, pref_ptr, stream));
        fn_launch::deepselect_v2_prefetch_plan_solo(
            cold_kv_v2_.get(), tq, tkv.KV_pages_k4v4, tkv.KV_pages_sc,
            d_idx_sparse_blks_, pos_ptr, pref_ptr, d_pf_valid_k_, tail_pages_,
            T, fn_launch::kIdxSlotCap, eff_stride, eff_step_ptr,
            /*record_reqs_ready_ev=*/false, stream);
    }

    void forward_target(
        int T,
        bool is_spec_verify,
        bool compute_all_logits,
        bool capture_taps,
        cudaStream_t stream,
        int prefill_kv_len = 0,
        bool compute_logits = true,
        bool is_tree_verify = false,
        bool wait_mapped_ple = false,
        const fn_launch::IdxCondHandleArray* idx_cond_handles = nullptr,
        std::vector<PendingIdxIfCapture>* pending_idx_ifs = nullptr,
        bool wait_direct_ple = false,
        bool allow_stride_skip = false,
        int layer_beg = 0,
        int layer_end = -1,
        bool bypass_cold_kv = false,
        bool skip_embed = false,
        bool skip_ple_publish = false,
        bool is_greedy_graph = false
    ) {
        const int32_t* tok_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->token_ids : d_tok_in_;
        const int32_t* pos_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->abs_pos   : d_pos_ids_;
        const int eff_stride = (allow_stride_skip && kv_retrieve_stride_ > 1) ? kv_retrieve_stride_ : 1;
        const int32_t* eff_step_ptr = (eff_stride > 1) ? d_stride_step_ : nullptr;
        const int eff_l_beg = (std::max)(0, layer_beg);
        const int eff_l_end = (layer_end < 0 || layer_end > n_layers_) ? n_layers_ : layer_end;
        const bool use_cold_kv = cold_kv_enabled_ && cold_kv_v2_ && !bypass_cold_kv;

        const bool tree_dedc_active_fwd = is_tree_verify && drafter_enabled_ && (d_tree_plan_ != nullptr) &&
            build_dflash_tree_dedc_params(T, is_greedy_graph).active_for(T);
        const bool tree_tau_can_prune_fwd = is_tree_verify && drafter_enabled_ && (d_tree_plan_ != nullptr) &&
            tree_geom_can_short(dflash_cfg_.block_size - 1, T, dflash_tree_max_depth_, dflash_tree_max_width_);
        const int32_t* ple_active_T_fwd = (fn_ple_dedc_trim_enabled() && (tree_dedc_active_fwd || tree_tau_can_prune_fwd))
                                              ? &d_tree_plan_->size : nullptr;
        const int32_t* ops_active_T_fwd = (fn_dedc_propagate_ops_enabled() && (tree_dedc_active_fwd || tree_tau_can_prune_fwd))
                                              ? &d_tree_plan_->size : nullptr;

        // If running inside WHILE / SPEC_WHILE CUDA Graph, publish PLE request IMMEDIATELY so host services it during Layer 0!
        // (Skipped when Wave F3-0 early publish already issued `req_seq` in `while_epilogue` / `if_draft_body`!)
        if (wait_mapped_ple && !wait_direct_ple && !skip_ple_publish && ple_loaded_) {
            const int32_t* par_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->parent_idx : nullptr;
            if (ple_active_T_fwd != nullptr) {
                fn_launch::ple_req_publish_active(tok_ptr, par_ptr, d_ple_hist_, d_ple_io_, T, ple_active_T_fwd, stream);
            } else {
                fn_launch::ple_req_publish(tok_ptr, par_ptr, d_ple_hist_, d_ple_io_, T, stream);
            }
        }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (idx_cond_handles != nullptr && idx_cond_handles->count > 0) {
            fn_launch::set_idx_cond_handles(pos_ptr, T, idx_budget_, *idx_cond_handles, stream, eff_stride, eff_step_ptr);
        }
#endif

        // 0) EXL3 K=4 Embedding Lookup + 256-pt WHT -> 4-stream HC4 `[T, 4, H]`
        if (!skip_embed) {
            OPTC_CK(fn_launch::embed_exl3_k4_bf16(
                tok_ptr, embed_trellis_, embed_signs_, d_x_hc4_, T, V_, H_, /*expand_hc4=*/true, stream));
        }

        const int  n_taps         = drafter_enabled_ ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        const bool use_fused_hc   = fn_fused_hc_enabled() && use_fast_ops_;
        const bool use_fused_moe  = fn_fused_moe_enabled();
        const bool use_qsa_tc     = fn_qsa_tc_enabled();
        const int  regime_bit     = (T == 1) ? 1 : ((T <= 16) ? 2 : ((T <= 64) ? 4 : 8));
        const bool overlap_shared = (fn_shared_overlap_mask() & regime_bit) != 0;
        const float gdn_q_scale   = use_fast_ops_ ? fn_launch::kGdnQScale : 1.0f;

        bool need_attn_hc_read    = true;
        bool fused_final_collapse = false;
        const bool sparse_pp_fwd_allowed = !is_spec_verify && !is_tree_verify && (prefill_kv_len >= T)
            && sparse_pp_cfg_.enabled() && (T > 16)
            && (active_prefill_prompt_len_ >= sparse_pp_cfg_.min_prompt);
        const int sparse_chunk_pos_beg = sparse_pp_fwd_allowed ? (prefill_kv_len - T) : 0;
        bool sparse_beta_valid_in_chunk = false;

        for (int l = eff_l_beg; l < eff_l_end; ++l) {
            const FlashNextLayerW& L = layers_[static_cast<size_t>(l)];

            // Layer 1 PLE Injection (`ple_layer_idx == 1`) — MUST run before Layer 1 Attn HC Read!
            if (l == ple_layer_idx_) {
                run_ple_layer1(T, is_spec_verify, is_tree_verify, wait_mapped_ple, wait_direct_ple, stream, ple_active_T_fwd);
            }

            // A) Attention / GDN Sublayer HC Read (only when not fused into previous layer's MLP HC write!)
            if (need_attn_hc_read) {
                run_hc_read(L.attn_hc, d_h_in_, d_post_w_, T, stream, ops_active_T_fwd);
                need_attn_hc_read = false;
            }

            if (!L.is_qsa) {
                // ============================================================
                // GDN Layer (`Hk=16, Hv=48, D=128, k=4`, sigmoid gate)
                // Wave F5-P2 Step 5b: sub-chunk at `<= prefill_sub_cap_` (`2048`) to save `262.75 MiB` VRAM @ T=4096!
                // ============================================================
                const int g = L.gdn_idx;
                const size_t gdn_S_one = static_cast<size_t>(gdn_hv_) * gdn_d_ * gdn_d_;
                float* S_live = d_gdn_S_all_ + static_cast<size_t>(g) * gdn_S_one;
                __nv_bfloat16* conv_live = d_gdn_conv_all_ + static_cast<size_t>(g) * 3 * gdn_c_qkv_;

                const int gdn_sub = (std::max)(1, prefill_sub_cap_);
                for (int g_t0 = 0; g_t0 < T; g_t0 += gdn_sub) {
                const int tc = (std::min)(gdn_sub, T - g_t0);
                const __half* h_in_sub    = d_h_in_    + static_cast<size_t>(g_t0) * H_;
                __half*       sub_out_sub = d_sub_out_ + static_cast<size_t>(g_t0) * H_;

                fn_launch::Exl3BatchedProjItemPod qkvz_items[2] = {
                    {L.gdn_in_qkv.trellis, L.gdn_in_qkv.suh, L.gdn_in_qkv.svh, nullptr, d_gdn_qkv_raw_, gdn_c_qkv_, L.gdn_in_qkv.bits_x2},
                    {L.gdn_in_z.trellis,   L.gdn_in_z.suh,   L.gdn_in_z.svh,   nullptr, d_gdn_z_,       gdn_c_z_,   L.gdn_in_z.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    h_in_sub, qkvz_items, 2, tc, H_, d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_gate()) {
                    fn_launch::rank1_add_f16_inplace(
                        h_in_sub, d_gdn_z_, L.tl_a_gate, L.tl_b_gate,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        tc, H_, gdn_c_z_, H_, gdn_c_z_, 0, stream);
                }

                if (ops_active_T_fwd != nullptr && g_t0 == 0 && tc == T) {
                    OPTC_CK(fn_launch::gdn_ab_proj_active(
                        h_in_sub, L.gdn_in_a, d_gdn_a_raw_, gdn_hv_, L.gdn_in_b, d_gdn_b_raw_, gdn_hv_,
                        tc, H_, stream, ops_active_T_fwd));
                } else {
                    OPTC_CK(fn_launch::gdn_ab_proj(
                        h_in_sub, L.gdn_in_a, d_gdn_a_raw_, gdn_hv_, L.gdn_in_b, d_gdn_b_raw_, gdn_hv_, tc, H_, stream));
                }

                __nv_bfloat16* K_dst    = is_spec_verify ? (d_gdn_K_spec_    + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hk_ * gdn_d_) : d_gdn_K_;
                __nv_bfloat16* V_dst    = is_spec_verify ? (d_gdn_V_spec_    + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hv_ * gdn_d_) : d_gdn_V_;
                float*         dec_dst  = is_spec_verify ? (d_gdn_dec_spec_  + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hv_)          : d_gdn_decay_;
                float*         beta_dst = is_spec_verify ? (d_gdn_beta_spec_ + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hv_)          : d_gdn_beta_;
                __nv_bfloat16* raw_save = is_spec_verify ? (d_gdn_raw_spec_  + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_c_qkv_)       : nullptr;

                if (is_tree_verify && drafter_enabled_) {
                    OPTC_CK(fn_launch::gdn_conv1d_silu_tree_plan(
                        d_gdn_qkv_raw_, L.gdn_conv_w, conv_live, raw_save, d_tree_plan_,
                        d_gdn_Q_, K_dst, V_dst, tc, gdn_hk_, gdn_hv_, gdn_q_scale, stream));
                    OPTC_CK(fn_launch::gdn_step_tree_dfs_plan(
                        S_live, d_gdn_S_fork_stack_, d_gdn_Q_, K_dst, V_dst,
                        d_tree_plan_, d_gdn_z_, L.gdn_norm_w, d_gdn_Y_out_, tc, gdn_hk_, gdn_hv_, rms_norm_eps_,
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias, dec_dst, beta_dst, stream));
                } else if (!is_spec_verify && tc == 1 && fn_gdn_fused_t1_enabled()) {
                    OPTC_CK(fn_launch::gdn_decode_fused_t1(
                        d_gdn_qkv_raw_, L.gdn_conv_w, conv_live,
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias,
                        d_gdn_z_, L.gdn_norm_w, S_live, d_gdn_Y_out_,
                        d_gdn_t1_ws_, /*write_state=*/true, gdn_hk_, gdn_hv_, gdn_q_scale, rms_norm_eps_, stream));
                } else {
                    if (gdn_d_ == fn_launch::kGdnD) {
                        OPTC_CK(fn_launch::gdn_conv1d_silu_qkv_l2norm(
                            d_gdn_qkv_raw_, L.gdn_conv_w, conv_live,
                            d_gdn_Q_, K_dst, V_dst, tc, /*write_state=*/!is_spec_verify,
                            gdn_hk_, gdn_hv_, gdn_q_scale, raw_save, stream));
                    } else {
                        fn_launch::gdn_conv1d_silu_split_l2norm_generic(
                            d_gdn_qkv_raw_, L.gdn_conv_w, conv_live, d_gdn_qkv_silu_, raw_save,
                            d_gdn_Q_, K_dst, V_dst, /*write_state=*/!is_spec_verify,
                            tc, gdn_c_qkv_, gdn_hk_, gdn_hv_, gdn_q_scale, stream);
                    }

                    fn_launch::gdn_ab_gate(
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias, dec_dst, beta_dst, tc, gdn_hv_, stream);

                    if (sparse_pp_fwd_allowed && sparse_pp_cfg_.uses_beta()) {
                        const bool need_beta_here = sparse_pp_cfg_.layer_eligible(l, n_layers_)
                            || ((l + 1 < eff_l_end) && layers_[static_cast<size_t>(l + 1)].is_qsa
                                && sparse_pp_cfg_.effective_qsa_policy() == 1
                                && sparse_pp_cfg_.layer_eligible(l + 1, n_layers_));
                        int b0 = 0, b1 = 0;
                        if (need_beta_here && sparse_pp_cfg_.chunk_bulk_range(sparse_chunk_pos_beg, T, active_prefill_prompt_len_, b0, b1)) {
                            ensure_sparse_beta_buf(T);
                            fn_launch::sparse_pp_reduce_gdn_beta(
                                beta_dst, d_sparse_beta_score_, d_sparse_beta_sum_,
                                tc, gdn_hv_, g_t0, b0, b1, /*reset_sum=*/(g_t0 == 0), stream);
                            if (g_t0 + tc >= T) sparse_beta_valid_in_chunk = true;
                        }
                    }

                    bool gdn_out_fused_done = false;
                    if (is_spec_verify) {
                        if (tc >= 16 && tc <= 64 && fn_sam_gdn_tc_enabled() && fn_sam_gdn_ck16_ro_enabled()) {
                            // Wave F3-1c: 0-bit exact Read-Only `ck16` GDN (`0` D2D copy, `0` S writeback!)
                            fn_launch::gdn_tc_prefill_ck16_ro(
                                S_live, d_gdn_tc_ws_, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst,
                                d_gdn_Y_raw_, tc, gdn_hk_, gdn_hv_, stream);
                        } else if (tc >= 16 && fn_sam_gdn_tc_enabled()) {
                            OPTC_CK(cudaMemcpyAsync(d_gdn_S_fork_stack_, S_live, gdn_S_one * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, stream));
                            fn_launch::gdn_tc_prefill_ck16(
                                d_gdn_S_fork_stack_, d_gdn_tc_ws_, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst,
                                d_gdn_Y_raw_, tc, gdn_hk_, gdn_hv_, stream);
                        } else {
                            fn_launch::gdn_step_splitdv(
                                S_live, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst, d_gdn_Y_raw_,
                                tc, gdn_hk_, gdn_hv_, /*write_state=*/false, stream);
                        }
                    } else if (tc <= 16) {
                        fn_launch::gdn_step_splitdv(
                            S_live, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst, d_gdn_Y_raw_,
                            tc, gdn_hk_, gdn_hv_, /*write_state=*/true, stream);
                    } else if (tc >= 64 && gdn_d_ == fn_launch::kGdnD &&
                               gdn_hk_ > 0 && gdn_hv_ > 0 && (gdn_hv_ % gdn_hk_) == 0 &&
                               fn_gdn_v2_prefill_enabled()) {
                        fn_launch::gdn_prefill_ck64_v2_sigmoid(
                            S_live, d_gdn_tc_ws_, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst,
                            d_gdn_z_, L.gdn_norm_w, reinterpret_cast<__nv_bfloat16*>(d_gdn_Y_raw_),
                            d_gdn_Y_out_, tc, gdn_hk_, gdn_hv_, rms_norm_eps_, stream);
                        gdn_out_fused_done = true;
                    } else {
                        fn_launch::gdn_tc_prefill_ck16(
                            S_live, d_gdn_tc_ws_, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst,
                            d_gdn_Y_raw_, tc, gdn_hk_, gdn_hv_, stream);
                    }

                    if (!gdn_out_fused_done) {
                        fn_launch::gdn_norm_sigmoid_gate(
                            d_gdn_Y_raw_, d_gdn_z_, L.gdn_norm_w, d_gdn_Y_out_, tc, gdn_hv_, rms_norm_eps_, stream);
                    }
                }

                OPTC_CK(fn_launch::exl3_gemm_f16_f16(
                    d_gdn_Y_out_, L.gdn_out_proj.trellis, L.gdn_out_proj.suh, L.gdn_out_proj.svh,
                    sub_out_sub, tc, gdn_c_z_, H_, L.gdn_out_proj.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_o()) {
                    fn_launch::rank1_add_f16_inplace(
                        d_gdn_Y_out_, sub_out_sub, L.tl_a_o, L.tl_b_o,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        tc, gdn_c_z_, H_, gdn_c_z_, H_, 0, stream);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    fn_launch::rank1_add_f16_inplace(
                        h_in_sub, sub_out_sub, L.tl_a_res, L.tl_b_res,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        tc, H_, H_, H_, H_, 0, stream);
                }
                } // end GDN sub-chunk loop
            } else {
                // ============================================================
                // QSA Layer (`24Q/2KV HD=256`, Rolling FP16 Tail + Indexer 4Q/1KV)
                // Wave F5-P2 Step 5b: sub-chunk at `<= prefill_sub_cap_` (`2048`) to save `135.6 MiB` scratch
                // + `24.0 MiB` `k_raw_cache` (`raw_ring_cap_=4096`) and preserve exact T=2048 tail cadence!
                // ============================================================
                const int q = L.qsa_idx;
                QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(q)];
                fn_launch::RollingTailViewPod      tail_rw{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};
                fn_launch::RollingTailConstViewPod tail_ro{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};

                const int qsa_sub = (std::max)(1, prefill_sub_cap_);
                for (int q_t0 = 0; q_t0 < T; q_t0 += qsa_sub) {
                const int tc = (std::min)(qsa_sub, T - q_t0);
                const __half*  h_in_sub    = d_h_in_    + static_cast<size_t>(q_t0) * H_;
                __half*        sub_out_sub = d_sub_out_ + static_cast<size_t>(q_t0) * H_;
                const int32_t* pos_sub     = pos_ptr + q_t0;
                const int      sub_kv_len  = (prefill_kv_len > 0) ? (prefill_kv_len - T + q_t0 + tc) : 0;

                fn_launch::Exl3BatchedProjItemPod qsa_projs[4] = {
                    {L.qsa_q_proj.trellis,  L.qsa_q_proj.suh,  L.qsa_q_proj.svh,  nullptr, d_qsa_qg_raw_, qsa_hq_ * 2 * qsa_d_,  L.qsa_q_proj.bits_x2},
                    {L.qsa_k_proj.trellis,  L.qsa_k_proj.suh,  L.qsa_k_proj.svh,  nullptr, d_qsa_k_raw_,  qsa_hkv_ * qsa_d_,     L.qsa_k_proj.bits_x2},
                    {L.qsa_v_proj.trellis,  L.qsa_v_proj.suh,  L.qsa_v_proj.svh,  nullptr, d_qsa_v_raw_,  qsa_hkv_ * qsa_d_,     L.qsa_v_proj.bits_x2},
                    {L.idx_qk_proj.trellis, L.idx_qk_proj.suh, L.idx_qk_proj.svh, nullptr, d_idx_qk_raw_, (idx_h_ + 1) * idx_d_, L.idx_qk_proj.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    h_in_sub, qsa_projs, 4, tc, H_, d_exl3_ws_, exl3_ws_bytes_, stream));

                __nv_bfloat16* K_out_cur = (is_tree_verify && drafter_enabled_) ? kv.K_tree_spec : d_qsa_K_;
                __nv_bfloat16* V_out_cur = (is_tree_verify && drafter_enabled_) ? kv.V_tree_spec : d_qsa_V_;

                const bool fuse_v_cast = fn_fuse_qsa_v_cast_enabled();
                OPTC_CK(fn_launch::qsa_qk_norm_rope(
                    d_qsa_qg_raw_, d_qsa_k_raw_, L.qsa_q_norm, L.qsa_k_norm, pos_sub,
                    d_qsa_Q_, d_qsa_gate_, K_out_cur, tc, qsa_hq_, qsa_hkv_, qsa_rope_theta_, rms_norm_eps_, stream,
                    fuse_v_cast ? d_qsa_v_raw_ : nullptr,
                    fuse_v_cast ? V_out_cur : nullptr));
                if (tl_loaded_ && L.has_tl_gate()) {
                    fn_launch::rank1_add_f16_to_bf16_inplace(
                        h_in_sub, d_qsa_gate_, L.tl_a_gate, L.tl_b_gate,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        tc, H_, qsa_hq_ * qsa_d_, H_, qsa_hq_ * qsa_d_, 0, stream);
                }

                if (!fuse_v_cast) {
                    const int v_elems = tc * qsa_hkv_ * qsa_d_;
                    fn_launch::f16_to_bf16(d_qsa_v_raw_, V_out_cur, v_elems, stream);
                }

                if (is_tree_verify && drafter_enabled_) {
                    if (cold_kv_enabled_ && cold_kv_v2_) {
                        int32_t* sblk_layer  = d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap;
                        int32_t* hslot_layer = fn_launch::cold_kv_v2_d_prev_hot_slots(cold_kv_v2_.get(), q);
                        fn_launch::indexer_q_norm_rope_lerp_quant(
                            d_idx_qk_raw_, L.idx_q_norm, pos_sub, d_idx_q_i8x4_, d_idx_q_sc_,
                            kv.idx_raw_tree,
                            d_idx_q_prev_ + static_cast<size_t>(q) * idx_h_ * idx_d_,
                            d_idx_q_prev_valid_ + q,
                            tc, qsa_rope_theta_, rms_norm_eps_, /*raw_ring_mask=*/0,
                            /*fold_scale=*/true, /*lerp_prev=*/false, /*save_prev=*/true, stream);
                        extract_tree_idx_raw_k(d_idx_qk_raw_, kv.idx_raw_tree, tc, stream);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        if (idx_cond_handles != nullptr && pending_idx_ifs != nullptr && q < idx_cond_handles->count) {
                            cudaStreamCaptureStatus cap_st{};
                            cudaGraph_t cap_graph = nullptr;
                            const cudaGraphNode_t* deps = nullptr;
                            const cudaGraphEdgeData* edge_data = nullptr;
                            size_t num_deps = 0;
                            OPTC_CK(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            cudaGraphNodeParams np{};
                            np.type               = cudaGraphNodeTypeConditional;
                            np.conditional.handle = idx_cond_handles->h[q];
                            np.conditional.type   = cudaGraphCondTypeIf;
                            np.conditional.size   = 1;
                            cudaGraphNode_t if_node = nullptr;
                            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &np));
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                                stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                            pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0], false, -1});
                        } else
#endif
                        {
                            fn_launch::deepselect_v2_score_resident_and_tail(
                                cold_kv_v2_.get(), q, d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc,
                                pos_sub, d_anchor_pos_, kv.tail_page_ids, tail_pages_,
                                d_idx_scores_, d_pf_row_lens_, tc, max_idx_blocks_, max_idx_blocks_, stream);
                            OPTC_CK(fn_launch::indexer_topk_or_identity(
                                d_idx_scores_, pos_sub, sblk_layer, tc, max_idx_blocks_,
                                fn_launch::kIdxTopKBlk, d_anchor_pos_, stream));
                            fn_launch::deepselect_v2_lookup_resident_slots_solo(
                                cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                                sblk_layer, pos_sub, d_anchor_pos_, d_pf_valid_k_, tail_pages_,
                                hslot_layer, tc, fn_launch::kIdxSlotCap, eff_stride, eff_step_ptr, stream);
                        }
                        if (eff_stride > 1) {
                            fn_launch::stride_patch_tail_blk(
                                pos_sub, d_anchor_pos_, sblk_layer, hslot_layer,
                                tc, fn_launch::kIdxSlotCap, fn_launch::kIdxTopKBlk, eff_stride, eff_step_ptr, stream);
                        }
                        if (has_prefetch_tap_[static_cast<size_t>(q)]) {
                            fn_launch::deepselect_v2_wait_io(cold_kv_v2_.get(), q, stream);
                        }
                        fn_launch::deepselect_v2_ensure_dense_history(
                            cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            pos_sub, d_anchor_pos_, d_pf_dense_ids_, d_pf_dense_valid_k_,
                            hslot_layer, tc, tail_pages_, idx_budget_, stream);
                        OPTC_CK(fn_launch::qsa_tree_decode_plan(
                            d_qsa_Q_, K_out_cur, V_out_cur,
                            reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                            kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_, d_page_table_,
                            d_anchor_pos_, d_tree_plan_, sblk_layer, fn_launch::kIdxSlotCap,
                            d_qsa_gate_, d_qsa_tree_ws_, d_qsa_Y_,
                            tc, qsa_hq_, qsa_hkv_, qsa_tree_splits_, stream, hslot_layer,
                            /*defect_cb_k=*/nullptr, qsa_rope_theta_));
                    } else {
                        OPTC_CK(fn_launch::indexer_q_norm_rope_quant(
                            d_idx_qk_raw_, L.idx_q_norm, pos_sub, d_idx_q_i8x4_, d_idx_q_sc_,
                            kv.idx_raw_tree, tc, qsa_rope_theta_, rms_norm_eps_, /*raw_ring_mask=*/0, true, stream));
                        extract_tree_idx_raw_k(d_idx_qk_raw_, kv.idx_raw_tree, tc, stream);

                        const bool use_stride_persist = (kv_retrieve_stride_ > 1 && d_prev_sparse_blks_ != nullptr);
                        int32_t* sblk_target = use_stride_persist
                            ? (d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap)
                            : d_idx_sparse_blks_;
                        const int32_t* sblk_ptr = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        if (idx_cond_handles != nullptr && pending_idx_ifs != nullptr && q < idx_cond_handles->count) {
                            cudaStreamCaptureStatus cap_st{};
                            cudaGraph_t cap_graph = nullptr;
                            const cudaGraphNode_t* deps = nullptr;
                            const cudaGraphEdgeData* edge_data = nullptr;
                            size_t num_deps = 0;
                            OPTC_CK(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            cudaGraphNodeParams np{};
                            np.type               = cudaGraphNodeTypeConditional;
                            np.conditional.handle = idx_cond_handles->h[q];
                            np.conditional.type   = cudaGraphCondTypeIf;
                            np.conditional.size   = 1;
                            cudaGraphNode_t if_node = nullptr;
                            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &np));
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                                stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                            pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0], false, -1});
                            if (eff_stride > 1) {
                                fn_launch::stride_patch_tail_blk(
                                    pos_sub, d_anchor_pos_, sblk_target, nullptr,
                                    tc, fn_launch::kIdxSlotCap, fn_launch::kIdxTopKBlk, eff_stride, eff_step_ptr, stream);
                            }
                            sblk_ptr = sblk_target;
                        } else
#endif
                        {
                            const int idx_gx = (std::min)((max_idx_blocks_ + 7) / 8, (tc >= 16) ? 64 : 256);
                            fn_launch::idx_score_dev_pos(
                                d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc, pos_sub, d_idx_scores_,
                                tc, max_idx_blocks_, idx_gx, d_anchor_pos_, stream);
                            OPTC_CK(fn_launch::indexer_topk_or_identity(
                                d_idx_scores_, pos_sub, sblk_target, tc, max_idx_blocks_,
                                fn_launch::kIdxTopKBlk, d_anchor_pos_, stream));
                            sblk_ptr = sblk_target;
                        }

                        if (kv_mode_ == KvMode::Nvfp4) {
                            OPTC_CK(fn_launch::qsa_nvfp4_tree_decode_plan(
                                d_qsa_Q_, K_out_cur, V_out_cur,
                                reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_, d_page_table_,
                                d_anchor_pos_, d_tree_plan_, sblk_ptr, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_tree_ws_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, qsa_tree_splits_, stream));
                        } else if (kv_mode_ == KvMode::K6v4) {
                            OPTC_CK(fn_launch::qsa_k6v4_tree_decode_plan(
                                d_qsa_Q_, K_out_cur, V_out_cur,
                                reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_, d_page_table_,
                                d_anchor_pos_, d_tree_plan_, sblk_ptr, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_tree_ws_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, qsa_tree_splits_, stream));
                        } else {
                            OPTC_CK(fn_launch::qsa_tree_decode_plan(
                                d_qsa_Q_, K_out_cur, V_out_cur,
                                reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_, d_page_table_,
                                d_anchor_pos_, d_tree_plan_, sblk_ptr, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_tree_ws_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, qsa_tree_splits_, stream,
                                /*blk_phys_slots=*/nullptr, kv.defect_cb_k, qsa_rope_theta_));
                        }
                    }
                } else if (use_cold_kv) {
                    // Track D3b (`A7-v2`): Cold-KV Rolling-Tail UVA Flush + Read-Only Hot-LRU + score_resident + StrideKV!
                    uint8_t* d_host_kv_uva = fn_launch::cold_kv_v2_d_host_kv_uva(cold_kv_v2_.get(), q);
                    float*   d_host_sc_uva = fn_launch::cold_kv_v2_d_host_sc_uva(cold_kv_v2_.get(), q);
                    int32_t* d_blk_to_slot = fn_launch::cold_kv_v2_d_blk_to_slot(cold_kv_v2_.get(), q);
                    int32_t* sblk_layer    = d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap;
                    int32_t* hslot_layer   = fn_launch::cold_kv_v2_d_prev_hot_slots(cold_kv_v2_.get(), q);

                    fn_launch::qsa_k4v4_tail_write_kv_uva(
                        K_out_cur, V_out_cur, tail_rw, d_host_kv_uva, d_host_sc_uva,
                        pos_sub, tc, qsa_hkv_, stream, d_blk_to_slot, kv.KV_pages_k4v4, kv.KV_pages_sc);

                    fn_launch::indexer_q_norm_rope_lerp_quant(
                        d_idx_qk_raw_, L.idx_q_norm, pos_sub, d_idx_q_i8x4_, d_idx_q_sc_,
                        kv.k_raw_cache,
                        d_idx_q_prev_ + static_cast<size_t>(q) * idx_h_ * idx_d_,
                        d_idx_q_prev_valid_ + q,
                        tc, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_,
                        /*fold_scale=*/true, /*lerp_prev=*/false, /*save_prev=*/true, stream);

                    fn_launch::idx_pool_dev_pos(
                        kv.k_raw_cache, L.idx_k_norm, kv.k_blk_i8x4, kv.k_blk_sc,
                        pos_sub, tc, max_idx_blocks_, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_, stream);

                    if (tc <= 64 && sub_kv_len == 0) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        if (idx_cond_handles != nullptr && pending_idx_ifs != nullptr && q < idx_cond_handles->count) {
                            cudaStreamCaptureStatus cap_st{};
                            cudaGraph_t cap_graph = nullptr;
                            const cudaGraphNode_t* deps = nullptr;
                            const cudaGraphEdgeData* edge_data = nullptr;
                            size_t num_deps = 0;
                            OPTC_CK(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            cudaGraphNodeParams np{};
                            np.type               = cudaGraphNodeTypeConditional;
                            np.conditional.handle = idx_cond_handles->h[q];
                            np.conditional.type   = cudaGraphCondTypeIf;
                            np.conditional.size   = 1;
                            cudaGraphNode_t if_node = nullptr;
                            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &np));
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                                stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                            pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0], false, -1});
                        } else
#endif
                        {
                            const bool need_sparse = (cur_pos_ + tc) > (idx_budget_ + 3);
                            if (need_sparse) {
                                fn_launch::deepselect_v2_score_resident_and_tail(
                                    cold_kv_v2_.get(), q, d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc,
                                    pos_sub, nullptr, kv.tail_page_ids, tail_pages_,
                                    d_idx_scores_, d_pf_row_lens_, tc, max_idx_blocks_, max_idx_blocks_, stream);
                                OPTC_CK(fn_launch::indexer_topk_or_identity(
                                    d_idx_scores_, pos_sub, sblk_layer, tc, max_idx_blocks_,
                                    fn_launch::kIdxTopKBlk, nullptr, stream));
                                fn_launch::deepselect_v2_lookup_resident_slots_solo(
                                    cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                                    sblk_layer, pos_sub, nullptr, d_pf_valid_k_, tail_pages_,
                                    hslot_layer, tc, fn_launch::kIdxSlotCap, eff_stride, eff_step_ptr, stream);
                            }
                        }
                        if (eff_stride > 1) {
                            fn_launch::stride_patch_tail_blk(
                                pos_sub, nullptr, sblk_layer, hslot_layer,
                                tc, fn_launch::kIdxSlotCap, fn_launch::kIdxTopKBlk, eff_stride, eff_step_ptr, stream);
                        }
                        if (has_prefetch_tap_[static_cast<size_t>(q)]) {
                            fn_launch::deepselect_v2_wait_io(cold_kv_v2_.get(), q, stream);
                        }
                        fn_launch::deepselect_v2_ensure_dense_history(
                            cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            pos_sub, nullptr, d_pf_dense_ids_, d_pf_dense_valid_k_,
                            hslot_layer, tc, tail_pages_, idx_budget_, stream);
                        fn_launch::qsa_k4v4_tail_decode(
                            d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                            tail_ro, d_page_table_, pos_sub,
                            sblk_layer, fn_launch::kIdxSlotCap,
                            d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                            tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream, hslot_layer);
                    } else if (sub_kv_len <= idx_budget_ + 3) {
                        fn_launch::deepselect_v2_ensure_dense_history(
                            cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            pos_sub, nullptr, d_pf_dense_ids_, d_pf_dense_valid_k_,
                            hslot_layer, tc, tail_pages_, idx_budget_, stream);
                        if (use_qsa_tc) {
                            fn_launch::qsa_k4v4_tail_prefill_tc(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_qsa_gate_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, stream, hslot_layer);
                        } else {
                            fn_launch::qsa_k4v4_tail_decode(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, nullptr, 0,
                                d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream, hslot_layer);
                        }
                    } else {
                        // Track D3b Direct Linear UVA Sparse TC Prefill:
                        // Rolling FP16 Tail already flushes every aged 512-tok page straight to linear `d_host_kv_uva`,
                        // so prefill reads directly through RTX 5090's 96 MB L2 cache with full Blackwell Tensor Cores
                        // at `batch_cap = score_cap` (1024 @ 64K, 256 @ 256K, 64 @ 1M) — ZERO CLOCK eviction thrash!
                        const int nb_tot = sub_kv_len >> 2;
                        const int score_cap = (std::max)(1, static_cast<int>(idx_score_buf_floats_ / static_cast<size_t>((std::max)(nb_tot, 1))));
                        const int batch_cap = (std::min)(tc, score_cap);
                        for (int t0 = 0; t0 < tc; t0 += batch_cap) {
                            const int tb = (std::min)(batch_cap, tc - t0);
                            OPTC_CK(fn_launch::indexer_score_blocks(
                                d_idx_q_i8x4_ + static_cast<size_t>(t0) * idx_h_ * 32,
                                d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                kv.k_blk_i8x4, kv.k_blk_sc, pos_sub + t0, d_idx_scores_,
                                tb, nb_tot, /*scale_already_folded=*/true, stream));
                            OPTC_CK(fn_launch::indexer_topk_or_identity(
                                d_idx_scores_, pos_sub + t0,
                                d_idx_sparse_blks_, tb, nb_tot, fn_launch::kIdxTopKBlk, nullptr, stream));
                            if (fn_launch::cold_kv_v2_tier3_enabled(cold_kv_v2_.get())) {
                                stage_cold_kv_tier3_device_blocks_locked(
                                    cold_kv_v2_.get(), q, d_idx_sparse_blks_,
                                    tb * fn_launch::kIdxSlotCap, stream);
                            }
                            fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                d_qsa_Q_    + static_cast<size_t>(t0) * qsa_hq_ * qsa_d_,
                                reinterpret_cast<const uint32_t*>(d_host_kv_uva), d_host_sc_uva,
                                tail_ro, /*page_table=*/nullptr, pos_sub + t0,
                                d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                d_qsa_gate_ + static_cast<size_t>(t0) * qsa_hq_ * qsa_d_,
                                d_qsa_Y_    + static_cast<size_t>(t0) * qsa_hq_ * qsa_d_,
                                tb, qsa_hq_, qsa_hkv_, stream, /*blk_phys_slots=*/nullptr);
                        }
                    }
                } else {
                    if (kv_mode_ == KvMode::Nvfp4) {
                        fn_launch::qsa_nvfp4_tail_write_kv(
                            K_out_cur, V_out_cur, tail_rw, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            d_page_table_, pos_sub, tc, qsa_hkv_, stream);
                    } else if (kv_mode_ == KvMode::K6v4) {
                        fn_launch::qsa_k6v4_tail_write_kv(
                            K_out_cur, V_out_cur, tail_rw, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            d_page_table_, pos_sub, tc, qsa_hkv_, stream);
                    } else {
                        fn_launch::qsa_k4v4_tail_write_kv(
                            K_out_cur, V_out_cur, tail_rw, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            d_page_table_, pos_sub, tc, qsa_hkv_, stream, kv.defect_cb_k, qsa_rope_theta_);
                    }

                    OPTC_CK(fn_launch::indexer_q_norm_rope_quant(
                        d_idx_qk_raw_, L.idx_q_norm, pos_sub, d_idx_q_i8x4_, d_idx_q_sc_,
                        kv.k_raw_cache, tc, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_, true, stream));

                    fn_launch::idx_pool_dev_pos(
                        kv.k_raw_cache, L.idx_k_norm, kv.k_blk_i8x4, kv.k_blk_sc,
                        pos_sub, tc, max_idx_blocks_, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_, stream);

                    if (tc <= 64 && sub_kv_len == 0) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        if (idx_cond_handles != nullptr && pending_idx_ifs != nullptr && q < idx_cond_handles->count) {
                            cudaStreamCaptureStatus cap_st{};
                            cudaGraph_t cap_graph = nullptr;
                            const cudaGraphNode_t* deps = nullptr;
                            const cudaGraphEdgeData* edge_data = nullptr;
                            size_t num_deps = 0;
                            OPTC_CK(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            cudaGraphNodeParams np{};
                            np.type               = cudaGraphNodeTypeConditional;
                            np.conditional.handle = idx_cond_handles->h[q];
                            np.conditional.type   = cudaGraphCondTypeIf;
                            np.conditional.size   = 1;
                            cudaGraphNode_t if_node = nullptr;
                            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &np));
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                                stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                            pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0], false, -1});

                            const bool use_stride_persist = (kv_retrieve_stride_ > 1 && d_prev_sparse_blks_ != nullptr);
                            int32_t* sblk_target = use_stride_persist
                                ? (d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap)
                                : d_idx_sparse_blks_;
                            if (use_stride_persist) {
                                if (eff_stride > 1) {
                                    fn_launch::stride_patch_tail_blk(
                                        pos_sub, nullptr, sblk_target, nullptr,
                                        tc, fn_launch::kIdxSlotCap, fn_launch::kIdxTopKBlk, eff_stride, eff_step_ptr, stream);
                                }
                            } else {
                                OPTC_CK(fn_launch::indexer_topk_or_identity(
                                    d_idx_scores_, pos_sub, d_idx_sparse_blks_, tc, max_idx_blocks_,
                                    fn_launch::kIdxTopKBlk, nullptr, stream));
                            }
                            if (kv_mode_ == KvMode::Nvfp4) {
                                OPTC_CK(fn_launch::qsa_nvfp4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub,
                                    sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream));
                            } else if (kv_mode_ == KvMode::K6v4) {
                                OPTC_CK(fn_launch::qsa_k6v4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub,
                                    sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream));
                            } else if (tc >= 16 && use_qsa_tc) {
                                fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub, sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream,
                                    nullptr, kv.defect_cb_k, qsa_rope_theta_);
                            } else {
                                fn_launch::qsa_k4v4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub,
                                    sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream,
                                    nullptr, kv.defect_cb_k, qsa_rope_theta_);
                            }
                        } else
#endif
                        {
                            // Wave F3: Always use device-guarded `idx_score_dev_pos` + `indexer_topk_or_identity`
                            // (100% CUDA-Graph safe & bit-exact with `IDX_GRAPH_IF=1` at ALL contexts 0..64K;
                            // NEVER bake host `cur_pos_` into captured graphs!).
                            const bool use_stride_persist = (kv_retrieve_stride_ > 1 && d_prev_sparse_blks_ != nullptr && tc <= fn_launch::kMaxSpecCap);
                            int32_t* sblk_target = use_stride_persist
                                ? (d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap)
                                : d_idx_sparse_blks_;
                            const int idx_gx   = (std::max)(1, (std::min)((max_idx_blocks_ + 7) / 8, (tc >= 16) ? 64 : 256));
                            const int idx_step = (std::max)(1, idx_score_batch_cap_);
                            for (int t0 = 0; t0 < tc; t0 += idx_step) {
                                const int nt = (std::min)(idx_step, tc - t0);
                                fn_launch::idx_score_dev_pos(
                                    d_idx_q_i8x4_ + static_cast<size_t>(t0) * idx_h_ * (idx_d_ / 4),
                                    d_idx_q_sc_ + static_cast<size_t>(t0) * idx_h_,
                                    kv.k_blk_i8x4, kv.k_blk_sc, pos_sub + t0, d_idx_scores_,
                                    nt, max_idx_blocks_, idx_gx, nullptr, stream);
                                OPTC_CK(fn_launch::indexer_topk_or_identity(
                                    d_idx_scores_, pos_sub + t0,
                                    sblk_target + static_cast<size_t>(t0) * fn_launch::kIdxSlotCap,
                                    nt, max_idx_blocks_, fn_launch::kIdxTopKBlk, nullptr, stream));
                            }
                            if (kv_mode_ == KvMode::Nvfp4) {
                                OPTC_CK(fn_launch::qsa_nvfp4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub,
                                    sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream));
                            } else if (kv_mode_ == KvMode::K6v4) {
                                OPTC_CK(fn_launch::qsa_k6v4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub,
                                    sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream));
                            } else if (tc >= 16 && use_qsa_tc) {
                                fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub, sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream,
                                    nullptr, kv.defect_cb_k, qsa_rope_theta_);
                            } else {
                                fn_launch::qsa_k4v4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_sub,
                                    sblk_target, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    tc, qsa_hq_, qsa_hkv_, qsa_splits_, stream,
                                    nullptr, kv.defect_cb_k, qsa_rope_theta_);
                            }
                        }
                    } else if (sub_kv_len <= idx_budget_ + 3) {
                        if (kv_mode_ == KvMode::Nvfp4) {
                            OPTC_CK(fn_launch::qsa_nvfp4_tail_sparse_prefill(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, /*sparse_blks=*/nullptr, 0,
                                d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream));
                        } else if (kv_mode_ == KvMode::K6v4) {
                            OPTC_CK(fn_launch::qsa_k6v4_tail_sparse_prefill(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, /*sparse_blks=*/nullptr, 0,
                                d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream));
                        } else if (use_qsa_tc) {
                            fn_launch::qsa_k4v4_tail_prefill_tc(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_qsa_gate_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, stream, nullptr, kv.defect_cb_k, qsa_rope_theta_);
                        } else {
                            fn_launch::qsa_k4v4_tail_prefill(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_qsa_gate_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, stream, kv.defect_cb_k, qsa_rope_theta_);
                        }
                    } else {
                        const int nb_tot = sub_kv_len >> 2;
                        const int batch_cap = (std::max)(1, static_cast<int>(idx_score_buf_floats_ / static_cast<size_t>((std::max)(nb_tot, 1))));
                        for (int t0 = 0; t0 < tc; t0 += batch_cap) {
                            const int tb = (std::min)(batch_cap, tc - t0);
                            OPTC_CK(fn_launch::indexer_score_blocks(
                                d_idx_q_i8x4_ + static_cast<size_t>(t0) * idx_h_ * 32,
                                d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                kv.k_blk_i8x4, kv.k_blk_sc, pos_sub + t0, d_idx_scores_,
                                tb, nb_tot, /*scale_already_folded=*/true, stream));
                            OPTC_CK(fn_launch::indexer_topk_or_identity(
                                d_idx_scores_, pos_sub + t0,
                                d_idx_sparse_blks_ + static_cast<size_t>(t0) * fn_launch::kIdxSlotCap,
                                tb, nb_tot, fn_launch::kIdxTopKBlk, nullptr, stream));
                        }
                        if (kv_mode_ == KvMode::Nvfp4) {
                            OPTC_CK(fn_launch::qsa_nvfp4_tail_sparse_prefill(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream));
                        } else if (kv_mode_ == KvMode::K6v4) {
                            OPTC_CK(fn_launch::qsa_k6v4_tail_sparse_prefill(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream));
                        } else if (use_qsa_tc) {
                            fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_Y_, tc, qsa_hq_, qsa_hkv_, stream,
                                nullptr, kv.defect_cb_k, qsa_rope_theta_);
                        } else {
                            fn_launch::qsa_k4v4_tail_sparse_prefill_generic(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_sub, d_idx_sparse_blks_, d_qsa_gate_, d_qsa_Y_,
                                tc, qsa_hq_, qsa_hkv_, 1.0f / std::sqrt(static_cast<float>(qsa_d_)), stream,
                                nullptr, kv.defect_cb_k, qsa_rope_theta_);
                        }
                    }
                }

                // QSA Output Projection (`BF16 [tc, Hq*256]` -> `FP16 [tc, H]`)
                OPTC_CK(fn_launch::exl3_gemm_bf16_f16(
                    d_qsa_Y_, L.qsa_o_proj.trellis, L.qsa_o_proj.suh, L.qsa_o_proj.svh,
                    sub_out_sub, tc, qsa_hq_ * qsa_d_, H_, L.qsa_o_proj.bits_x2,
                    d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_o()) {
                    fn_launch::rank1_add_bf16_to_f16_inplace(
                        d_qsa_Y_, sub_out_sub, L.tl_a_o, L.tl_b_o,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        tc, qsa_hq_ * qsa_d_, H_, qsa_hq_ * qsa_d_, H_, 0, stream);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    fn_launch::rank1_add_f16_inplace(
                        h_in_sub, sub_out_sub, L.tl_a_res, L.tl_b_res,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        tc, H_, H_, H_, H_, 0, stream);
                }
                } // end QSA sub-chunk loop
            }

            // B+C) Fused Attention/GDN HC Writeback + MoE Sublayer HC Read!
            if (use_fused_hc) {
                run_hc_write_and_read(d_sub_out_, nullptr, L.mlp_hc, d_h_in_, d_post_w_, T, nullptr, 0, 0, stream,
                                      nullptr, nullptr, ops_active_T_fwd);
            } else {
                run_hc_write(d_sub_out_, nullptr, T, nullptr, 0, 0, stream, nullptr, nullptr, ops_active_T_fwd);
                run_hc_read(L.mlp_hc, d_h_in_, d_post_w_, T, stream, ops_active_T_fwd);
            }

            // Track D3b (`A7-v2`): L-3 Pre-FFN Early Q Tap + Sync Prefetch Plan + Async `st_io_` Fork!
            // CRITICAL (`#12` Gotcha #1): Runs synchronously on `stream` right BEFORE L-3 MoE (while `d_phase_scratch_`
            // is 100% free!) into dedicated `d_pf_h_in_`, and forks ONLY `deepselect_v2_io_async` onto `st_io_`!
            if (use_cold_kv && T <= 64 && prefill_kv_len == 0 &&
                static_cast<size_t>(l) < tap_target_qsa_layer_.size() &&
                tap_target_qsa_layer_[static_cast<size_t>(l)] >= 0) {
                const int target_l = tap_target_qsa_layer_[static_cast<size_t>(l)];
                const int tq       = layers_[static_cast<size_t>(target_l)].qsa_idx;
                QsaKvLayerState& tkv = qsa_kv_[static_cast<size_t>(tq)];
                fn_launch::deepselect_v2_zero_xfer_counts(cold_kv_v2_.get(), stream);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                if (idx_cond_handles != nullptr && pending_idx_ifs != nullptr &&
                    (n_qsa_layers_ + tq) < idx_cond_handles->count) {
                    cudaStreamCaptureStatus cap_st{};
                    cudaGraph_t cap_graph = nullptr;
                    const cudaGraphNode_t* deps = nullptr;
                    const cudaGraphEdgeData* edge_data = nullptr;
                    size_t num_deps = 0;
                    OPTC_CK(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                    cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                    OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                    cudaGraphNodeParams np{};
                    np.type               = cudaGraphNodeTypeConditional;
                    np.conditional.handle = idx_cond_handles->h[n_qsa_layers_ + tq];
                    np.conditional.type   = cudaGraphCondTypeIf;
                    np.conditional.size   = 1;
                    cudaGraphNode_t if_node = nullptr;
                    OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &np));
                    OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                    OPTC_CK(cudaStreamUpdateCaptureDependencies(
                        stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                    pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0], true, target_l});
                } else
#endif
                {
                    if ((cur_pos_ + T) > (idx_budget_ + 3)) {
                        run_l3_prefetch_body_locked(target_l, T, is_tree_verify, eff_stride, eff_step_ptr, stream);
                        if (fn_launch::cold_kv_v2_tier3_enabled(cold_kv_v2_.get())) {
                            stage_cold_kv_tier3_device_blocks_locked(
                                cold_kv_v2_.get(), tq, d_idx_sparse_blks_,
                                T * fn_launch::kIdxSlotCap, stream);
                        }
                    }
                }
                fn_launch::deepselect_v2_record_reqs_ready(cold_kv_v2_.get(), tq, stream);
                fn_launch::deepselect_v2_io_async(cold_kv_v2_.get(), tq, tkv.KV_pages_k4v4, tkv.KV_pages_sc);
            }

            // PR #64 FN-3: Fuse `shared_expert_gate_scale` into HC writeback epilogue (-48 launches/r, TVD=0)!
            const bool fuse_shared_gate = fn_fuse_shared_gate_enabled() && use_fast_ops_;

            // Helper lambda for Shared Expert branch (runs either overlapped on `st_shared_` or inline on `stream`)
            auto run_shared_expert = [&](cudaStream_t sh_st, void* sh_ws, size_t sh_ws_b) {
                fn_launch::Exl3BatchedProjItemPod sh_projs[2] = {
                    {L.shared_gate_proj.trellis, L.shared_gate_proj.suh, L.shared_gate_proj.svh, nullptr, d_sh_gate_, shared_inter_, L.shared_gate_proj.bits_x2},
                    {L.shared_up_proj.trellis,   L.shared_up_proj.suh,   L.shared_up_proj.svh,   nullptr, d_sh_up_,   shared_inter_, L.shared_up_proj.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    d_h_in_, sh_projs, 2, T, H_, sh_ws, sh_ws_b, sh_st));

                const int sh_elems = T * shared_inter_;
                fn_launch::swiglu_half(d_sh_gate_, d_sh_up_, d_sh_act_, sh_elems, sh_st);

                OPTC_CK(fn_launch::exl3_gemm_f16_f16(
                    d_sh_act_, L.shared_down_proj.trellis, L.shared_down_proj.suh, L.shared_down_proj.svh,
                    d_shared_out_, T, shared_inter_, H_, L.shared_down_proj.bits_x2,
                    sh_ws, sh_ws_b, sh_st));

                if (!fuse_shared_gate) {
                    fn_launch::shared_expert_gate_scale(d_h_in_, L.shared_gate_w, d_shared_out_, T, H_, sh_st);
                }
            };

            if (overlap_shared) {
                OPTC_CK(cudaEventRecord(ev_mlp_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_shared_, ev_mlp_fork_, 0));
                run_shared_expert(st_shared_, d_exl3_ws_shared_, exl3_ws_shared_bytes_);
                OPTC_CK(cudaEventRecord(ev_shared_done_, st_shared_));
            }

            const int32_t* moe_active_T = (tree_dedc_active_fwd || tree_tau_can_prune_fwd)
                                              ? &d_tree_plan_->size : nullptr;
            fn_launch::SparsePrefillMoePod sparse_pp_pod{};
            if (sparse_pp_fwd_allowed) {
                const auto p = sparse_pp_cfg_.build_pod(
                    l, n_layers_, !L.is_qsa, top_k_,
                    sparse_chunk_pos_beg, T, active_prefill_prompt_len_,
                    d_sparse_beta_score_, d_sparse_beta_sum_, sparse_beta_valid_in_chunk);
                if (p.active(top_k_)) {
                    sparse_pp_pod = {
                        p.mode, p.k_low, p.tau, p.beta_tau,
                        p.bulk_beg, p.bulk_end, p.inv_bulk_len,
                        p.beta_score, p.beta_sum
                    };
                }
            }
            run_router_topk_csr(d_h_in_, L.moe_gate_w, T, stream, moe_active_T, sparse_pp_pod);

            if (tiered_moe_enabled_) {
                tiered_moe_->run_layer(
                    l, T, d_h_in_, d_moe_raw_exp_, d_moe_down_, stream, /*allow_zipf_swaps=*/(T <= 16));
                if (ops_active_T_fwd != nullptr) {
                    fn_launch::moe_csr_reduce_active(
                        d_moe_down_, d_moe_identity_slots_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, ops_active_T_fwd, stream);
                } else {
                    fn_launch::moe_csr_reduce(
                        d_moe_down_, d_moe_identity_slots_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, stream);
                }
            } else {
                const int max_slots = T * top_k_;
                const int max_active = (std::min)(E_, max_slots);
                fn_launch::Exl3MoeCsrDescPod csr{};
                csr.d_u_active  = d_moe_U_active_;
                csr.active_exp  = d_moe_active_exp_;
                csr.tok_offsets = d_moe_tok_offsets_;
                csr.tok_ids     = d_moe_tok_ids_;
                csr.max_active  = max_active;

                auto make_ew = [](const Exl3ExpertBankW& b) -> fn_launch::Exl3ExpertWeightsPod {
                    fn_launch::Exl3ExpertWeightsPod ew{};
                    ew.trellis_base              = b.trellis;
                    ew.suh_base                  = b.suh;
                    ew.svh_base                  = b.svh;
                    ew.trellis_expert_stride_u16 = b.trellis_expert_stride_u16;
                    return ew;
                };
                const fn_launch::Exl3ExpertWeightsPod ew_gate = make_ew(L.experts_gate);
                const fn_launch::Exl3ExpertWeightsPod ew_up   = make_ew(L.experts_up);
                const fn_launch::Exl3ExpertWeightsPod ew_down = make_ew(L.experts_down);

                fn_launch::Exl3MoeCsrDescPod csr_down = csr;
                csr_down.tok_ids = d_moe_identity_slots_;

                if (use_fused_moe && L.experts_gate.bits_x2 == L.experts_up.bits_x2) {
                    const bool use_amax_chain = (max_slots >= 2048) && (L.experts_gate.bits_x2 <= 10) && (L.experts_down.bits_x2 <= 10);
                    float* amax_ptr = use_amax_chain ? d_moe_w1_row_amax_ : nullptr;
                    OPTC_CK(fn_launch::exl3_moe_csr_gate_up_swiglu_f16(
                        d_h_in_, ew_gate, ew_up, csr, d_moe_act_, max_slots, H_, moe_inter_,
                        L.experts_gate.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream,
                        &ew_down, amax_ptr));
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_moe_act_, ew_down, csr_down, d_moe_down_, max_slots, moe_inter_, H_,
                        L.experts_down.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream,
                        /*x_is_pre_rotated=*/true, /*in_row_amax=*/amax_ptr));
                } else {
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_h_in_, ew_gate, csr, d_moe_gate_, max_slots, H_, moe_inter_,
                        L.experts_gate.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, false, nullptr));
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_h_in_, ew_up, csr, d_moe_up_, max_slots, H_, moe_inter_,
                        L.experts_up.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, false, nullptr));
                    const int moe_act_elems = max_slots * moe_inter_;
                    fn_launch::swiglu_half(d_moe_gate_, d_moe_up_, d_moe_act_, moe_act_elems, stream);
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_moe_act_, ew_down, csr_down, d_moe_down_, max_slots, moe_inter_, H_,
                        L.experts_down.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, false, nullptr));
                }

                if (ops_active_T_fwd != nullptr) {
                    fn_launch::moe_csr_reduce_active(
                        d_moe_down_, d_moe_slot_map_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, ops_active_T_fwd, stream);
                } else {
                    fn_launch::moe_csr_reduce(d_moe_down_, d_moe_slot_map_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, stream);
                }
            }

            // E) Join overlapped `st_shared_` (or run inline when overlap disabled)
            if (overlap_shared) {
                OPTC_CK(cudaStreamWaitEvent(stream, ev_shared_done_, 0));
            } else {
                run_shared_expert(stream, d_exl3_ws_, exl3_ws_bytes_);
            }

            // F) Fused MoE + Shared Expert HC Writeback (+ optional DFlash-2 Tap) + Next-Layer Attn HC Read / Final Collapse!
            const int tslot = (capture_taps && drafter_enabled_) ? tap_slot_for_layer_[static_cast<size_t>(l)] : -1;
            __nv_bfloat16* tap_ptr = (tslot >= 0) ? d_tap_buf_ : nullptr;
            const int tap_s = (tslot >= 0) ? tslot : 0;

            const bool is_slice_last = (l + 1 == eff_l_end);
            const bool is_model_last = (l + 1 == n_layers_);
            const bool next_is_ple   = (!is_slice_last) && (l + 1 == ple_layer_idx_) && ple_loaded_;
            const __half* sh_gx = fuse_shared_gate ? d_h_in_ : nullptr;
            const __half* sh_gw = fuse_shared_gate ? L.shared_gate_w : nullptr;
            if (use_fused_hc && !is_slice_last && !next_is_ple) {
                run_hc_write_and_read(d_sub_out_, d_shared_out_, layers_[static_cast<size_t>(l + 1)].attn_hc,
                                      d_h_in_, d_post_w_, T, tap_ptr, tap_s, n_taps, stream, sh_gx, sh_gw, ops_active_T_fwd);
                need_attn_hc_read = false;
            } else if (use_fused_hc && is_model_last && compute_logits && (compute_all_logits || T == 1)) {
                run_hc_write_and_read(d_sub_out_, d_shared_out_, final_hc_,
                                      d_h_in_, nullptr, T, tap_ptr, tap_s, n_taps, stream, sh_gx, sh_gw, ops_active_T_fwd);
                fused_final_collapse = true;
            } else {
                run_hc_write(d_sub_out_, d_shared_out_, T, tap_ptr, tap_s, n_taps, stream, sh_gx, sh_gw, ops_active_T_fwd);
                need_attn_hc_read = true;
            }
        }

        // G) Final Combine-Less HC Collapse straight into `lm_head` (4.0 bpw EXL3 -> FP32 logits)
        if (compute_logits) {
            const int T_lm = compute_all_logits ? T : 1;
            if (!fused_final_collapse) {
                const int row_off = compute_all_logits ? 0 : (T - 1);
                const __nv_bfloat16* x_lm = d_x_hc4_ + static_cast<size_t>(row_off) * 4 * H_;
                run_hc_final_collapse(x_lm, d_h_in_, T_lm, stream, compute_all_logits ? ops_active_T_fwd : nullptr);
            }
            OPTC_CK(fn_launch::exl3_gemm_decode_f16_f32(
                d_h_in_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                T_lm, H_, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
        }
    }

    static void extract_tree_idx_raw_k(const __half* qk_raw, float* raw_out, int T, cudaStream_t stream) {
        fn_launch::extract_tree_idx_raw_k(qk_raw, raw_out, T, stream);
    }

    // ========================================================================
    // Section 4c: Speculative Commit / Rollback (0-ULP GDN + PLE + QSA Tail!)
    // ========================================================================
    void launch_spec_commit_linear(
        const int32_t* d_n_commit,
        int host_n_commit,
        const int32_t* d_valid_len,
        int host_valid_len,
        cudaStream_t stream
    ) {
        if (n_gdn_layers_ > 0) {
            OPTC_CK(fn_launch::gdn_commit_tree_all_layers(
                d_gdn_S_all_, d_gdn_conv_all_, d_gdn_K_spec_, d_gdn_V_spec_, d_gdn_dec_spec_, d_gdn_beta_spec_,
                d_gdn_raw_spec_, /*win_path=*/nullptr, d_n_commit, host_n_commit,
                fn_launch::kMaxSpecCap, n_gdn_layers_, gdn_hk_, gdn_hv_, stream,
                fn_gdn_commit_fast_enabled() ? -1 : 0));
        }
        if (ple_loaded_) {
            fn_launch::ple_conv_commit(
                d_ple_conv_state_, d_ple_conv_snap_, d_ple_normed_spec_,
                nullptr, d_n_commit, host_n_commit, 4 * H_, stream);
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            auto& kv = qsa_kv_[static_cast<size_t>(q)];
            fn_launch::RollingTailViewPod tv{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};
            fn_launch::qsa_k4v4_tail_rollback(tv, host_valid_len, stream, d_valid_len);
        }
    }

    void launch_tree_target_commits_only(cudaStream_t stream, int gdn_commit_max_ctas = 0) {
        if (n_gdn_layers_ > 0) {
            OPTC_CK(fn_launch::gdn_commit_tree_all_layers(
                d_gdn_S_all_, d_gdn_conv_all_, d_gdn_K_spec_, d_gdn_V_spec_, d_gdn_dec_spec_, d_gdn_beta_spec_,
                d_gdn_raw_spec_, d_tree_win_path_, d_tree_n_commit_, -1,
                fn_launch::kMaxSpecCap, n_gdn_layers_, gdn_hk_, gdn_hv_, stream, gdn_commit_max_ctas));
        }
        if (ple_loaded_) {
            fn_launch::ple_conv_commit(
                d_ple_conv_state_, d_ple_conv_snap_, d_ple_normed_spec_,
                d_tree_win_path_, d_tree_n_commit_, -1, 4 * H_, stream);
        }
        if (n_qsa_layers_ > 0) {
            if (kv_mode_ == KvMode::Nvfp4) {
                OPTC_CK(fn_launch::qsa_nvfp4_compact_tree_all_layers(
                    d_qsa_tree_descs_, d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                    n_qsa_layers_, qsa_hkv_, tail_pages_, max_idx_blocks_, raw_ring_mask_,
                    qsa_rope_theta_, rms_norm_eps_, /*host_n_commit=*/0, /*host_pre_anchor=*/0, stream));
            } else if (kv_mode_ == KvMode::K6v4) {
                OPTC_CK(fn_launch::qsa_k6v4_compact_tree_all_layers(
                    d_qsa_tree_descs_, d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                    n_qsa_layers_, qsa_hkv_, tail_pages_, max_idx_blocks_, raw_ring_mask_,
                    qsa_rope_theta_, rms_norm_eps_, /*host_n_commit=*/0, /*host_pre_anchor=*/0, stream));
            } else {
                OPTC_CK(fn_launch::qsa_compact_tree_all_layers(
                    d_qsa_tree_descs_, d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                    n_qsa_layers_, qsa_hkv_, tail_pages_, max_idx_blocks_, raw_ring_mask_,
                    qsa_rope_theta_, rms_norm_eps_, /*host_n_commit=*/0, /*host_pre_anchor=*/0, stream));
            }
        }
    }

    void launch_spec_commit_tree(int /*B_verify*/, cudaStream_t stream) {
        launch_tree_target_commits_only(stream);
        fn_launch::dflash2_ingest_ctx_kv_tree(
            dflash_ingest_tree_desc_, d_tap_buf_, d_tree_win_path_, d_tree_n_commit_,
            d_tree_pre_anchor_pos_, d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
            dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, stream);
    }

    // ========================================================================
    // Section 4d: DFlash-2 Drafter (`flash_next_dflash2` + EXL3 K=4 Embeddings)
    // ========================================================================
    void run_dflash2_linear(
        const __nv_bfloat16* X,
        const DFlash2LinearW& W,
        __nv_bfloat16* Y,
        int T,
        cudaStream_t stream
    ) {
        if (W.is_nvfp4) {
            if (T <= fn_launch::kDFlash2MaxBlockSize) {
                fn_launch::dflash2_nvfp4_linear(
                    X, reinterpret_cast<const uint64_t*>(W.q4), W.s1, W.s2, Y, T, W.N, W.K, stream);
            } else {
                fn_launch::dflash2_nvfp4_dense_linear_bf16(
                    X, reinterpret_cast<const uint64_t*>(W.q4), W.s1, W.s2, Y, T, W.N, W.K, stream);
            }
        } else if (T <= fn_launch::kDFlash2MaxBlockSize) {
            fn_launch::dflash2_bf16_linear_b16(X, W.bf16_w, Y, T, W.N, W.K, stream);
        } else {
            fn_launch::dflash2_bf16_dense_linear(X, W.bf16_w, Y, T, W.N, W.K, stream);
        }
    }

    void run_dflash2_linear_kv_slice(
        const __nv_bfloat16* X,
        const DFlash2LinearW& qkv,
        __nv_bfloat16* Y_kv,
        int T,
        cudaStream_t stream
    ) {
        const int c_q  = dflash_cfg_.Hq * dflash_cfg_.D;
        const int c_kv = 2 * dflash_cfg_.Hkv * dflash_cfg_.D;
        if (qkv.is_nvfp4) {
            const uint8_t* q4_kv = qkv.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 1);
            const uint8_t* s1_kv = qkv.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 4);
            if (T <= fn_launch::kDFlash2MaxBlockSize) {
                fn_launch::dflash2_nvfp4_linear(
                    X, reinterpret_cast<const uint64_t*>(q4_kv), s1_kv, qkv.s2, Y_kv, T, c_kv, qkv.K, stream);
            } else {
                fn_launch::dflash2_nvfp4_dense_linear_bf16(
                    X, reinterpret_cast<const uint64_t*>(q4_kv), s1_kv, qkv.s2, Y_kv, T, c_kv, qkv.K, stream);
            }
        } else {
            const __nv_bfloat16* w_kv = qkv.bf16_w + static_cast<size_t>(c_q) * qkv.K;
            if (T <= fn_launch::kDFlash2MaxBlockSize) {
                fn_launch::dflash2_bf16_linear_b16(X, w_kv, Y_kv, T, c_kv, qkv.K, stream);
            } else {
                fn_launch::dflash2_bf16_dense_linear(X, w_kv, Y_kv, T, c_kv, qkv.K, stream);
            }
        }
    }

    void dflash2_ingest_ctx_kv(int T, const int32_t* pos_ids_dev, cudaStream_t stream) {
        if (!drafter_enabled_ || T <= 0) return;
        if (stream == st_main_) {
            fence_pending_dflash_restore_on_main_locked();
        }
        const int H_d    = dflash_cfg_.H;
        const int Hkv_d  = dflash_cfg_.Hkv;
        const int c_kv   = 2 * Hkv_d * dflash_cfg_.D;
        const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
        const int sub    = (std::max)(1, prefill_sub_cap_);

        for (int t0 = 0; t0 < T; t0 += sub) {
            const int tc = (std::min)(sub, T - t0);
            const __nv_bfloat16* tap_sub = d_tap_buf_ +
                static_cast<size_t>(t0) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_d);
            const int32_t* pos_sub = pos_ids_dev + t0;

            run_dflash2_linear(tap_sub, dflash_fc_, d_ctx_proj_, tc, stream);
            fn_launch::dflash2_rmsnorm_bf16_f32w(
                d_ctx_proj_, dflash_hidden_norm_, d_ctx_proj_, tc, H_d, dflash_cfg_.rms_norm_eps, stream);

            if (tc <= dflash_cfg_.block_size && dflash_cfg_.n_layers > 0 && dflash_cfg_.n_layers <= fn_launch::kDFlash2MaxLayers && dflash_ingest_tree_desc_.kv_is_nvfp4) {
                fn_launch::dflash2_nvfp4_batched_kv_slice(
                    d_ctx_proj_, dflash_ingest_tree_desc_.kv_nvfp4, d_ctx_kv_, tc, c_kv, H_d, stream);
                fn_launch::dflash2_ctx_kv_prep_ring_batched(
                    d_ctx_kv_, dflash_ingest_tree_desc_.rings, pos_sub,
                    tc, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps, stream);
            } else {
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                    run_dflash2_linear_kv_slice(d_ctx_proj_, DL.qkv, d_ctx_kv_, tc, stream);
                    fn_launch::dflash2_ctx_kv_prep_ring(
                        d_ctx_kv_, DL.k_norm_w, pos_sub,
                        dflash_k_rings_[static_cast<size_t>(l)], dflash_v_rings_[static_cast<size_t>(l)],
                        tc, Hkv_d, DL.window, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                        stream, DL.ring_cap, DL.apply_rope);
                }
            }
        }
    }

    void dflash2_run_draft_block(
        int B, float temperature, uint64_t seed,
        const float* d_temp_override, const uint64_t* d_seed_override,
        cudaStream_t stream,
        bool is_greedy = false,
        bool force_linear = false
    ) {
        const int H_d    = dflash_cfg_.H;
        const int I_d    = dflash_cfg_.I;
        const int Hq_d   = dflash_cfg_.Hq;
        const int Hkv_d  = dflash_cfg_.Hkv;
        const int G_d    = H_d / dflash_cfg_.conv_group_size;
        const int K_conv = dflash_cfg_.conv_kernel_size;
        const int S      = B - 1;

        fn_launch::dflash2_fill_block_toks(d_anchor_tok_, d_draft_in_tok_, B, dflash_cfg_.mask_token_id, stream);
        OPTC_CK(fn_launch::embed_exl3_k4_bf16(
            d_draft_in_tok_, embed_trellis_, embed_signs_, d_draft_h_, B, V_, H_, /*expand_hc4=*/false, stream));
        if (dflash_cfg_.n_layers > 0) {
            fn_launch::dflash2_rmsnorm_bf16_f32w(
                d_draft_h_, dflash_layers_[0].input_norm_w, d_draft_norm_, B, H_d, dflash_cfg_.rms_norm_eps, stream);
        }

        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];

            fn_launch::dflash2_bf16_linear_b16(
                d_draft_norm_, DL.attn_conv_proj, d_draft_delta_, B, 2 * K_conv * G_d, H_d, stream);
            fn_launch::dflash2_grouped_conv_apply(
                d_draft_norm_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/0, stream, K_conv);

            run_dflash2_linear(d_draft_conv_out_, DL.qkv, d_draft_qkv_, B, stream);
            fn_launch::dflash2_qkv_prep_block(
                d_draft_qkv_, DL.q_norm_w, DL.k_norm_w, d_anchor_pos_,
                d_draft_q_, d_draft_k_, d_draft_v_,
                B, Hq_d, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps, stream, DL.apply_rope);
            fn_launch::dflash2_noncausal_swa_attn(
                d_draft_q_, dflash_k_rings_[static_cast<size_t>(l)], dflash_v_rings_[static_cast<size_t>(l)],
                d_draft_k_, d_draft_v_, d_draft_attn_out_,
                d_anchor_pos_, B, Hq_d, Hkv_d, DL.window, stream, DL.ring_cap);
            run_dflash2_linear(d_draft_attn_out_, DL.o_proj, d_draft_sub_out_, B, stream);

            fn_launch::dflash2_conv_res_norm_bf16(
                d_draft_sub_out_, DL.attn_conv_base, d_draft_delta_, d_draft_h_,
                DL.post_attn_norm_w, d_draft_norm_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps,
                stream, /*norm_row_offset=*/0, K_conv);

            fn_launch::dflash2_bf16_linear_b16(
                d_draft_norm_, DL.mlp_conv_proj, d_draft_delta_, B, 2 * K_conv * G_d, H_d, stream);
            fn_launch::dflash2_grouped_conv_apply(
                d_draft_norm_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/0, stream, K_conv);

            if (DL.gate_up.is_nvfp4 && H_d >= 256 && ((H_d & 255) == 0)) {
                fn_launch::dflash2_nvfp4_gate_up_swiglu(
                    d_draft_conv_out_,
                    reinterpret_cast<const uint64_t*>(DL.gate_up.q4), DL.gate_up.s1, DL.gate_up.s2,
                    d_draft_act_, B, I_d, H_d, stream);
            } else {
                run_dflash2_linear(d_draft_conv_out_, DL.gate_up, d_draft_gu_, B, stream);
                fn_launch::dflash2_swiglu_packed_bf16(d_draft_gu_, d_draft_act_, B, I_d, stream);
            }
            run_dflash2_linear(d_draft_act_, DL.down_proj, d_draft_sub_out_, B, stream);

            const bool is_last = (l + 1 == dflash_cfg_.n_layers);
            const float* next_norm_w = is_last ? dflash_final_norm_ : dflash_layers_[static_cast<size_t>(l + 1)].input_norm_w;
            fn_launch::dflash2_conv_res_norm_bf16(
                d_draft_sub_out_, DL.mlp_conv_base, d_draft_delta_, d_draft_h_,
                next_norm_w, d_draft_norm_,
                B, H_d, dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps,
                stream, /*norm_row_offset=*/is_last ? 1 : 0, K_conv);
        }

        if (dflash_cfg_.n_layers == 0) {
            fn_launch::dflash2_rmsnorm_bf16_f32w(
                d_draft_h_ + H_d, dflash_final_norm_, d_draft_norm_, S, H_d, dflash_cfg_.rms_norm_eps, stream);
        }

        const bool use_dh = dflash_cfg_.has_draft_head && (dflash_draft_head_q4_ != nullptr);
        const int  V_eff  = use_dh ? dflash_cfg_.draft_head_vocab_size : V_;
        const int32_t* vocab_ids = use_dh ? dflash_draft_head_vocab_ids_ : nullptr;

        if (use_tree_dflash_ && !force_linear) {
            const int S_head = fn_launch::dflash2_tree_effective_steps(S, dflash_tree_verify_size_, dflash_tree_max_depth_);
            const auto dedc_params = build_dflash_tree_dedc_params(dflash_tree_verify_size_, is_greedy);
            fn_launch::dflash2_bf16_linear_b16(
                d_draft_norm_, dflash_sel_hidden_proj_, d_sel_z_, S_head, dflash_cfg_.selector_rank, H_d, stream);
            if (use_dh) {
                fn_launch::dflash2_nvfp4_draft_head_selector_tree(
                    d_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                    d_sel_blk_val_, d_sel_blk_idx_, d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_tree_plan_,
                    S_head, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_eff, H_d, dflash_tree_verify_size_,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    1.0f, stream, vocab_ids, V_, d_draft_out_tok_, d_tree_tau_, d_logits_, dedc_params);
            } else {
                OPTC_CK(fn_launch::exl3_gemm_decode_bf16_f32(
                    d_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                    S_head, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
                fn_launch::dflash2_candidate_selector_tree(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_, d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_tree_plan_,
                    S_head, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_eff, dflash_tree_verify_size_,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    stream, vocab_ids, V_, d_draft_out_tok_, d_tree_tau_, dedc_params);
            }
        } else {
            if (use_dh) {
                fn_launch::dflash2_nvfp4_draft_head_logits(
                    d_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                    d_logits_, S, V_eff, H_d, 1.0f, stream);
            } else {
                OPTC_CK(fn_launch::exl3_gemm_decode_bf16_f32(
                    d_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                    S, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
            }
            fn_launch::dflash2_bf16_linear_b16(
                d_draft_norm_, dflash_sel_hidden_proj_, d_sel_z_, S, dflash_cfg_.selector_rank, H_d, stream);
            if (d_temp_override != nullptr && d_seed_override != nullptr) {
                fn_launch::dflash2_candidate_selector_dev(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_, d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_temp_override, d_seed_override,
                    d_draft_out_tok_, S, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_eff, stream, vocab_ids, V_);
            } else {
                fn_launch::dflash2_candidate_selector(
                    d_logits_, d_sel_blk_val_, d_sel_blk_idx_, d_sel_cand_unary_, d_sel_cand_ids_,
                    d_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
                    d_anchor_tok_, d_anchor_pos_, d_draft_out_tok_,
                    S, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank,
                    V_eff, temperature, seed, stream, vocab_ids, V_);
            }
        }
    }

    // ========================================================================
    // Section 4e: CUDA Graphs (T=1, T=1 WHILE, T=B Spec, T=B SPEC_WHILE)
    // ========================================================================
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    fn_launch::IdxCondHandleArray create_idx_cond_handles(cudaGraph_t root_gr) {
        fn_launch::IdxCondHandleArray arr{};
        const int want_handles = cold_kv_enabled_ ? (2 * n_qsa_layers_) : n_qsa_layers_;
        // Wave F3: Auto-disable per-layer `cudaGraphCondTypeIf` when `!cold_kv_enabled_ && kv_retrieve_stride_ <= 1`
        // (-303 us/r @ 1K, -671 us/r @ 42K, 100% bit-exact via device-guarded early-exit!).
        const bool default_if = (cold_kv_enabled_ || kv_retrieve_stride_ > 1);
        if (fn_dsa_graph_if_enabled(default_if) && n_qsa_layers_ > 0 && want_handles <= fn_launch::kMaxIdxIfHandles) {
            arr.count = want_handles;
            for (int q = 0; q < arr.count; ++q) {
                OPTC_CK(cudaGraphConditionalHandleCreate(&arr.h[q], root_gr, 0u, cudaGraphCondAssignDefault));
            }
        }
        return arr;
    }

    void populate_pending_idx_ifs(
        const std::vector<PendingIdxIfCapture>& pending, int T, bool is_tree, bool allow_stride_skip = false
    ) {
        const int32_t* pos_ptr  = (is_tree && drafter_enabled_) ? d_tree_plan_->abs_pos : d_pos_ids_;
        const int32_t* pref_ptr = is_tree ? d_anchor_pos_ : nullptr;
        const int eff_stride = (allow_stride_skip && kv_retrieve_stride_ > 1) ? kv_retrieve_stride_ : 1;
        const int32_t* eff_step_ptr = (eff_stride > 1) ? d_stride_step_ : nullptr;

        for (const auto& item : pending) {
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, item.body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            if (item.is_l3_prefetch && cold_kv_enabled_ && cold_kv_v2_ && item.target_qsa_layer_idx >= 0) {
                run_l3_prefetch_body_locked(item.target_qsa_layer_idx, T, is_tree, eff_stride, eff_step_ptr, st_if_cap_);
            } else {
                const FlashNextLayerW& L = layers_[static_cast<size_t>(item.layer_idx)];
                const int q = L.qsa_idx;
                QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(q)];
                if (cold_kv_enabled_ && cold_kv_v2_) {
                    int32_t* sblk_layer  = d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap;
                    int32_t* hslot_layer = fn_launch::cold_kv_v2_d_prev_hot_slots(cold_kv_v2_.get(), q);
                    fn_launch::deepselect_v2_score_resident_and_tail(
                        cold_kv_v2_.get(), q, d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc,
                        pos_ptr, pref_ptr, kv.tail_page_ids, tail_pages_,
                        d_idx_scores_, d_pf_row_lens_, T, max_idx_blocks_, max_idx_blocks_, st_if_cap_);
                    OPTC_CK(fn_launch::indexer_topk_or_identity(
                        d_idx_scores_, pos_ptr, sblk_layer, T, max_idx_blocks_,
                        fn_launch::kIdxTopKBlk, pref_ptr, st_if_cap_));
                    fn_launch::deepselect_v2_lookup_resident_slots_solo(
                        cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                        sblk_layer, pos_ptr, pref_ptr, d_pf_valid_k_, tail_pages_,
                        hslot_layer, T, fn_launch::kIdxSlotCap, eff_stride, eff_step_ptr, st_if_cap_);
                } else {
                    const int idx_gx = (std::min)((max_idx_blocks_ + 7) / 8, (T >= 16) ? 64 : 256);
                    fn_launch::idx_score_dev_pos(
                        d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc, pos_ptr, d_idx_scores_,
                        T, max_idx_blocks_, idx_gx, pref_ptr, st_if_cap_);
                    if (is_tree || (kv_retrieve_stride_ > 1 && d_prev_sparse_blks_ != nullptr)) {
                        int32_t* sblk_dst = (kv_retrieve_stride_ > 1 && d_prev_sparse_blks_ != nullptr)
                            ? (d_prev_sparse_blks_ + static_cast<size_t>(q) * fn_launch::kMaxSpecCap * fn_launch::kIdxSlotCap)
                            : d_idx_sparse_blks_;
                        OPTC_CK(fn_launch::indexer_topk_or_identity(
                            d_idx_scores_, pos_ptr, sblk_dst, T, max_idx_blocks_,
                            fn_launch::kIdxTopKBlk, pref_ptr, st_if_cap_));
                    }
                }
            }
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_out));
        }
    }
#endif

    struct LocalGraphGuard {
        cudaGraph_t g = nullptr;
        ~LocalGraphGuard() {
            if (g) (void)cudaGraphDestroy(g);
        }
        LocalGraphGuard() = default;
        LocalGraphGuard(const LocalGraphGuard&) = delete;
        LocalGraphGuard& operator=(const LocalGraphGuard&) = delete;
    };

    void ensure_decode_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_;
        if (exec != nullptr) return;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + 1, 512));

        LocalGraphGuard gr_guard;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr_guard.g, 0));
        const auto idx_handles = create_idx_cond_handles(gr_guard.g);
        std::vector<PendingIdxIfCapture> pending_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr_guard.g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false,
                       (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                       /*wait_direct_ple=*/false, /*allow_stride_skip=*/true);
        if (drafter_enabled_) dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            /*T=*/1, V_, greedy, st_main_);
        if (kv_retrieve_stride_ > 1 && d_stride_step_ != nullptr) {
            fn_launch::deepselect_v2_advance_step(d_stride_step_, st_main_, 1);
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_idx_ifs(pending_ifs, /*T=*/1, /*is_tree=*/false, /*allow_stride_skip=*/true);
        OPTC_CK(cudaGraphInstantiate(&exec, gr_guard.g, nullptr, nullptr, 0));
#else
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_target(1, false, true, drafter_enabled_, st_main_);
        if (drafter_enabled_) dflash2_ingest_ctx_kv(1, d_pos_ids_, st_main_);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            1, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr_guard.g));
        OPTC_CK(cudaGraphInstantiate(&exec, gr_guard.g, nullptr, nullptr, 0));
#endif
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    void ensure_while_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_while_greedy_exec_ : g_while_sample_exec_;
        if (exec != nullptr) return;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + 1, 512));

        LocalGraphGuard gr_guard;
        OPTC_CK(cudaGraphCreate(&gr_guard.g, 0));
        cudaGraphConditionalHandle handle{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr_guard.g, 1, cudaGraphCondAssignDefault));
        const auto idx_handles = create_idx_cond_handles(gr_guard.g);
        std::vector<PendingIdxIfCapture> pending_ifs;

        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = handle;
        cond_params.conditional.type   = cudaGraphCondTypeWhile;
        cond_params.conditional.size   = 1;
        cudaGraphNode_t cond_node = nullptr;
        OPTC_CK(cudaGraphAddNode(&cond_node, gr_guard.g, nullptr, nullptr, 0, &cond_params));

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(
            cap_stream, cond_params.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        // PR #64 FN-2: Early PLE publish in `while_init` (step 0) and `while_epilogue` (step k+1) overlaps
        // NVMe fetch behind WHILE back-edge + embed + Layer 0!
        const bool use_early_t1_ple = ple_loaded_ && fn_ple_early_publish_enabled() && fn_ple_fast_t1_enabled();
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/false, cap_stream, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/true,
                       (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                       /*wait_direct_ple=*/false, /*allow_stride_skip=*/true,
                       /*layer_beg=*/0, /*layer_end=*/-1, /*bypass_cold_kv=*/false, /*skip_embed=*/false,
                       /*skip_ple_publish=*/use_early_t1_ple);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
            /*T=*/1, V_, greedy, cap_stream);
        fn_launch::while_epilogue(
            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_, d_ple_hist_,
            d_while_ctrl_, &d_while_io_->out_ring[0], &d_while_io_->host_cancel, handle, cap_stream,
            use_early_t1_ple ? d_ple_io_ : nullptr);
        if (kv_retrieve_stride_ > 1 && d_stride_step_ != nullptr) {
            fn_launch::deepselect_v2_advance_step(d_stride_step_, cap_stream, 1);
        }
        OPTC_CK(cudaStreamEndCapture(cap_stream, &cap_out));
        OPTC_CK(cudaStreamDestroy(cap_stream));
        populate_pending_idx_ifs(pending_ifs, /*T=*/1, /*is_tree=*/false, /*allow_stride_skip=*/true);
        OPTC_CK(cudaGraphInstantiate(&exec, gr_guard.g, nullptr, nullptr, 0));
    }

    void ensure_spec_graph_impl(bool greedy, bool is_while) {
        if (!drafter_enabled_) return;
        cudaGraphExec_t& exec = is_while
            ? (greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_)
            : (greedy ? g_spec_greedy_exec_       : g_spec_sample_exec_);
        if (exec != nullptr) return;

        LocalGraphGuard gr_guard;

        const int B_draft  = dflash_cfg_.block_size;
        const int B_verify = use_tree_dflash_ ? dflash_tree_verify_size_ : B_draft;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + B_verify + 2, 512));
        const bool use_phase_rot = is_while && use_tree_dflash_ && fn_phase_rotate_enabled();
        fn_launch::PleServiceMappedIO* split_root_io =
            (ple_loaded_ && ple_prefetcher_running_ && fn_ple_split_root_enabled()) ? d_ple_io_ : nullptr;

        OPTC_CK(cudaGraphCreate(&gr_guard.g, 0));
        cudaGraphConditionalHandle handle{};
        cudaGraphConditionalHandle if_draft_handle{};
        if (is_while) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr_guard.g, 1, cudaGraphCondAssignDefault));
        }
        if (use_phase_rot) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&if_draft_handle, gr_guard.g, 1, cudaGraphCondAssignDefault));
        }
        const auto idx_handles = create_idx_cond_handles(gr_guard.g);
        std::vector<PendingIdxIfCapture> pending_ifs;

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        const bool use_early_ple_order = fn_ple_early_publish_enabled();
        const bool use_early_tree_ple = use_phase_rot && ple_loaded_ && (B_verify >= 2 && B_verify <= 16) &&
            (fn_ple_fast_enabled() || use_early_ple_order);
        const bool use_early_nonrot_ple = (!use_phase_rot) && ple_loaded_ && use_early_ple_order &&
            (B_verify >= 2 && B_verify <= 16);
        const bool tree_dedc_active_g = use_tree_dflash_ &&
            build_dflash_tree_dedc_params(B_verify, greedy).active_for(B_verify);
        const bool tree_geom_short_g = use_tree_dflash_ &&
            tree_geom_can_short(B_draft - 1, B_verify, dflash_tree_max_depth_, dflash_tree_max_width_);
        const int32_t* ple_active_T_g = (fn_ple_dedc_trim_enabled() && (tree_dedc_active_g || tree_geom_short_g))
                                            ? &d_tree_plan_->size : nullptr;
        auto publish_tree_ple = [&](cudaStream_t pst) {
            if (ple_active_T_g != nullptr) {
                fn_launch::ple_req_publish_active(d_tree_plan_->token_ids, d_tree_plan_->parent_idx,
                                                  d_ple_hist_, d_ple_io_, B_verify, ple_active_T_g, pst);
            } else {
                fn_launch::ple_req_publish(d_tree_plan_->token_ids, d_tree_plan_->parent_idx,
                                           d_ple_hist_, d_ple_io_, B_verify, pst);
            }
        };
        cudaGraphNode_t pre_draft_node = nullptr;
        if (use_phase_rot) {
            // Wave F1 Lever 4: Phase-Rotated Tree SPEC_WHILE — Draft round-0 tree once BEFORE WHILE!
            LocalGraphGuard pre_draft_guard;
            OPTC_CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream, greedy);
            if (use_early_tree_ple) {
                publish_tree_ple(cap_stream);
            }
            OPTC_CK(cudaStreamEndCapture(cap_stream, &pre_draft_guard.g));
            OPTC_CK(cudaGraphAddChildGraphNode(&pre_draft_node, gr_guard.g, nullptr, 0, pre_draft_guard.g));
        }

        cudaGraph_t body_graph = gr_guard.g;
        if (is_while) {
            cudaGraphNodeParams cond_params{};
            cond_params.type = cudaGraphNodeTypeConditional;
            cond_params.conditional.handle = handle;
            cond_params.conditional.type   = cudaGraphCondTypeWhile;
            cond_params.conditional.size   = 1;
            cudaGraphNode_t cond_node = nullptr;
            OPTC_CK(cudaGraphAddNode(&cond_node, gr_guard.g,
                                     (pre_draft_node != nullptr) ? &pre_draft_node : nullptr,
                                     nullptr,
                                     (pre_draft_node != nullptr) ? 1 : 0,
                                     &cond_params));
            body_graph = cond_params.conditional.phGraph_out[0];
        }

        cudaGraph_t if_draft_body = nullptr;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(cap_stream, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));

        if (!use_phase_rot) {
            // 1) DFlash-2 Draft [anchor, mask x (B_draft-1)] -> d_tree_plan_ or d_draft_out_tok_
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream, greedy);
            if (use_early_nonrot_ple) {
                if (use_tree_dflash_) {
                    publish_tree_ple(cap_stream);
                } else {
                    fn_launch::ple_req_publish(d_draft_out_tok_, nullptr,
                                               d_ple_hist_, d_ple_io_, B_draft, cap_stream);
                }
            }
        }

        if (use_tree_dflash_) {
            // 2) Target T=B_verify Tree Verify (overlaps mapped Split-Children PLE fetch behind Layer 0!)
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true, /*wait_mapped_ple=*/true,
                           (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                           /*wait_direct_ple=*/false, /*allow_stride_skip=*/true,
                           /*layer_beg=*/0, /*layer_end=*/-1, /*bypass_cold_kv=*/false, /*skip_embed=*/false,
                           /*skip_ple_publish=*/(use_early_tree_ple || use_early_nonrot_ple),
                           /*is_greedy_graph=*/greedy);

            // 3) Sample per-node target logits keyed by `abs_pos`
            fn_launch::sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_verify, V_, greedy, cap_stream);

            // 4) Tree Verify + Clamp + Publish Epilogue (+ Split-Root PLE publish for next round!)
            fn_launch::tree_spec_while_epilogue(
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_anchor_tok_, d_anchor_pos_, d_ple_hist_, split_root_io,
                d_spec_ctrl_, d_spec_while_io_, handle, is_while, if_draft_handle, use_phase_rot, cap_stream);
            if (kv_retrieve_stride_ > 1 && d_stride_step_ != nullptr) {
                fn_launch::deepselect_v2_advance_step(d_stride_step_, cap_stream, 1);
            }

            // 5) Phase-Rotated 0-ULP Commit + Next-Round Draft:
            //    - PR #64 FN-2 (`OPTC_FN_EARLY_PLE_PUBLISH=1`): Run `if_draft` (Drafter 5L + immediate `ple_req_publish`)
            //      BEFORE uncontested full-width `launch_tree_target_commits_only` (`160` CTAs!), hiding the entire
            //      GDN commit + PLE conv commit + QSA compact + embed + Layer 0 behind the NVMe PLE fetch!
            //    - Legacy (`OPTC_FN_EARLY_PLE_PUBLISH=0`): Fork 64-CTA commit on `st_shared_` in parallel with `if_draft`.
            if (use_phase_rot) {
                fn_launch::dflash2_ingest_ctx_kv_tree(
                    dflash_ingest_tree_desc_, d_tap_buf_, d_tree_win_path_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
                    dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, cap_stream);

                if (use_early_ple_order) {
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

                    // Runs uncontested on `cap_stream` while host services PLE fetch!
                    // Wave F5-D3a (`OPTC_FN_GDN_COMMIT_FAST=1`): full-width streaming kernel (`max_ctas=-1`)!
                    launch_tree_target_commits_only(
                        cap_stream, fn_gdn_commit_fast_enabled() ? -1 : fn_gdn_commit_max_ctas());
                } else {
                    OPTC_CK(cudaEventRecord(ev_commit_fork_, cap_stream));
                    OPTC_CK(cudaStreamWaitEvent(st_shared_, ev_commit_fork_, 0));
                    launch_tree_target_commits_only(st_shared_, fn_gdn_commit_max_ctas());
                    OPTC_CK(cudaEventRecord(ev_commit_join_, st_shared_));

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
                }
            } else {
                launch_spec_commit_tree(B_verify, cap_stream);
            }
        } else {
            // 2) Copy draft tokens -> d_tok_in_ & set pos_ids = anchor_pos + i
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, cap_stream));
            fn_launch::set_verify_pos(d_anchor_pos_, d_pos_ids_, B_draft, cap_stream);

            // 3) Target T=B_draft Linear Verify (overlaps mapped Split-Children PLE fetch behind Layer 0!)
            forward_target(B_draft, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/true,
                           (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                           /*wait_direct_ple=*/false, /*allow_stride_skip=*/true,
                           /*layer_beg=*/0, /*layer_end=*/-1, /*bypass_cold_kv=*/false, /*skip_embed=*/false,
                           /*skip_ple_publish=*/use_early_nonrot_ple);

            // 4) Ingest all B_draft tap rows into zero-rollback DFlash-2 SWA rings (rcap = window + 16!)
            dflash2_ingest_ctx_kv(B_draft, d_pos_ids_, cap_stream);

            // 5) Sample target logits[0..B-1]
            fn_launch::sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_draft, V_, greedy, cap_stream);

            // 6) Linear Verify + Publish Epilogue (+ Split-Root PLE publish for next round!)
            fn_launch::linear_spec_while_epilogue(
                d_draft_out_tok_, d_out_tok_, d_anchor_tok_, d_anchor_pos_,
                d_ple_hist_, split_root_io, d_spec_ctrl_, d_spec_while_io_, handle, is_while, cap_stream);
            if (kv_retrieve_stride_ > 1 && d_stride_step_ != nullptr) {
                fn_launch::deepselect_v2_advance_step(d_stride_step_, cap_stream, 1);
            }

            // 7) 0-ULP Commit (GDN S+conv + PLE conv + QSA Rolling Tail rollback)!
            launch_spec_commit_linear(&d_spec_ctrl_->last_n_commit, -1, d_anchor_pos_, 0, cap_stream);
        }

        OPTC_CK(cudaStreamEndCapture(cap_stream, &cap_out));
        OPTC_CK(cudaStreamDestroy(cap_stream));

        if (if_draft_body != nullptr) {
            cudaGraph_t id_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, if_draft_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_if_cap_, greedy);
            if (use_early_tree_ple) {
                publish_tree_ple(st_if_cap_);
            }
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &id_out));
        }
        populate_pending_idx_ifs(pending_ifs, B_verify, use_tree_dflash_, /*allow_stride_skip=*/true);
        OPTC_CK(cudaGraphInstantiate(&exec, gr_guard.g, nullptr, nullptr, 0));
    }

    // Wave F2 + SS-2: Bucketed SAM / Hydra / Warm-Suffix CUDA Graphs (`T_bucket in {4, 8, 16, 24, 32, 48, 64}`)
    // with direct async PLE! Exact `T=4` bucket eliminates fake padding for Hydra K=3 (`n_verify = 4`) & short suffixes.
    static int sam_bucket_size(int b) noexcept {
        static constexpr int kSizes[kSamBuckets] = {4, 8, 16, 24, 32, 48, 64};
        return kSizes[b];
    }

    static int choose_sam_bucket(int T) noexcept {
        if (T <= 0)  return -1;
        if (T <= 4)  return 0;
        if (T <= 8)  return 1;
        if (T <= 16) return 2;
        if (T <= 24) return 3;
        if (T <= 32) return 4;
        if (T <= 48) return 5;
        if (T <= 64) return 6;
        return -1;
    }

    cudaGraphExec_t ensure_sam_graph(int bucket, bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_sam_greedy_exec_[bucket] : g_sam_sample_exec_[bucket];
        if (exec != nullptr) return exec;

        const int T = sam_bucket_size(bucket);
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + T, 512));
        const bool direct_ple = ple_loaded_ && ple_prefetcher_running_;

        LocalGraphGuard gr_guard;
        OPTC_CK(cudaGraphCreate(&gr_guard.g, 0));
        const auto idx_handles = create_idx_cond_handles(gr_guard.g);
        std::vector<PendingIdxIfCapture> pending_ifs;

        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr_guard.g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(T, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false,
                       /*wait_mapped_ple=*/false,
                       (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                       /*wait_direct_ple=*/direct_ple);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            T, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_idx_ifs(pending_ifs, T, /*is_tree=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr_guard.g, nullptr, nullptr, 0));
        return exec;
    }

    // Wave F1 Lever 6: Cached Short-Suffix Prefill CUDA Graph (`T <= 32`, eliminates WDDM gaps on Warm 16K!)
    cudaGraphExec_t ensure_short_pf_graph(int T, bool want_logits, bool greedy) {
        for (const auto& spg : short_pf_graphs_) {
            if (spg.T == T && spg.want_logits == want_logits && (!want_logits || spg.greedy == greedy)) {
                return spg.exec;
            }
        }
        // Keep cache bounded to 8 graphs (e.g. T=4 post-think + recent warm user-turn lengths)
        if (short_pf_graphs_.size() >= 8) {
            if (short_pf_graphs_.front().exec) cudaGraphExecDestroy(short_pf_graphs_.front().exec);
            short_pf_graphs_.erase(short_pf_graphs_.begin());
        }
        ShortPfGraph spg{};
        spg.T           = T;
        spg.want_logits = want_logits;
        spg.greedy      = greedy;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + T, 512));
        const bool direct_ple = want_logits && ple_loaded_ && ple_prefetcher_running_;

        LocalGraphGuard gr_guard;
        OPTC_CK(cudaGraphCreate(&gr_guard.g, 0));
        const auto idx_handles = create_idx_cond_handles(gr_guard.g);
        std::vector<PendingIdxIfCapture> pending_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr_guard.g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(T, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/want_logits, /*is_tree_verify=*/false,
                       /*wait_mapped_ple=*/false,
                       (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                       /*wait_direct_ple=*/direct_ple);
        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(T, d_pos_ids_, st_main_);
        }
        if (want_logits) {
            fn_launch::sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (T - 1),
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                1, V_, greedy, st_main_);
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_idx_ifs(pending_ifs, T, /*is_tree=*/false);
        OPTC_CK(cudaGraphInstantiate(&spg.exec, gr_guard.g, nullptr, nullptr, 0));
        short_pf_graphs_.push_back(spg);
        return spg.exec;
    }
#endif

    // ========================================================================
    // Section 4f: 1-Slot VRAM Mutable Checkpoint + Pinned Host LCP Snapshots
    // ========================================================================
    std::string disk_kv_fp_for_salt(uint64_t steering_salt) const {
        if (steering_salt == 0ULL) return disk_kv_model_fp_;
        return disk_kv_model_fp_ + "_" + thinkingless_salt_hex_tag(steering_salt);
    }

    bool vram_append_prefix_intact_locked(
        const std::vector<int32_t>& prefix_toks,
        uint64_t steering_salt = 0ULL
    ) const noexcept {
        const size_t n = prefix_toks.size();
        if (n == 0 || vram_append_tokens_.size() < n) return false;
        if (vram_append_steering_salt_ != steering_salt) return false;
        return std::equal(prefix_toks.begin(), prefix_toks.end(), vram_append_tokens_.begin());
    }

    // Save ONLY mutable state into 1-slot VRAM checkpoint (`~0.10 ms` D2D, ZERO host alloc/PCIe stall!)
    void save_vram_checkpoint_locked(
        const std::vector<int32_t>& prefix_toks,
        int32_t greedy_tok,
        bool has_greedy,
        bool save_logits,
        uint64_t steering_salt = 0ULL
    ) {
        if (!vram_ckpt_.allocated || prefix_toks.empty()) return;
        // Wait for any in-flight st_snap_ that might be reading vram_ckpt_ before overwriting it!
        sync_pending_snapshot_locked();
        fence_pending_dflash_restore_on_main_locked();

        const int plen = static_cast<int>(prefix_toks.size());
        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);
        const size_t tail_one_b = static_cast<size_t>((std::max)(tail_pages_, 1)) * qsa_hkv_ * 512ULL * qsa_d_ * sizeof(__half);
        const size_t tpid_one_b = static_cast<size_t>((std::max)(tail_pages_, 1)) * sizeof(int32_t);

        OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_gdn_S,    d_gdn_S_all_,      gdn_S_b,    cudaMemcpyDeviceToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_gdn_conv, d_gdn_conv_all_,   gdn_conv_b, cudaMemcpyDeviceToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_ple_conv, d_ple_conv_state_, ple_conv_b, cudaMemcpyDeviceToDevice, st_main_));
        if (save_logits) {
            OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_logits, d_logits_, static_cast<size_t>(V_) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st_main_));
        }

        const int rem = plen & 3;
        const int rem_start = plen & ~3;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_qsa_ktail[qs], kv.K_tail,        tail_one_b, cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_qsa_vtail[qs], kv.V_tail,        tail_one_b, cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_qsa_tpid[qs],  kv.tail_page_ids, tpid_one_b, cudaMemcpyDeviceToDevice, st_main_));
            if (rem > 0) {
                fn_launch::qsa_k_raw_tail_xfer(
                    kv.k_raw_cache, vram_ckpt_.d_qsa_raw_rem[qs], rem_start, rem, raw_ring_mask_, /*to_ring=*/false, st_main_);
            }
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (dflash_layers_[static_cast<size_t>(l)].is_full_attn) continue;
                const size_t rb = static_cast<size_t>(dflash_cfg_.Hkv) * dflash_layers_[static_cast<size_t>(l)].ring_cap * dflash_cfg_.D * sizeof(__nv_bfloat16);
                OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)], dflash_k_rings_[static_cast<size_t>(l)], rb, cudaMemcpyDeviceToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(vram_ckpt_.d_dflash_swa_v[static_cast<size_t>(l)], dflash_v_rings_[static_cast<size_t>(l)], rb, cudaMemcpyDeviceToDevice, st_main_));
            }
        }

        vram_ckpt_.tokens        = prefix_toks;
        vram_ckpt_.prefix_len    = plen;
        vram_ckpt_.steering_salt = steering_salt;
        vram_ckpt_.qsa_raw_rem   = rem;
        vram_ckpt_.ple_hist    = ple_hist_;
        vram_ckpt_.greedy_tok  = greedy_tok;
        vram_ckpt_.has_greedy  = has_greedy;
        vram_ckpt_.has_logits  = save_logits;
        vram_ckpt_.valid       = true;
    }

    // Wave F2: Single-launch CUDA Graph for invariant VRAM checkpoint D2D copies (~0.20 ms vs 1.45 ms 39-call WDDM wall!)
    cudaGraphExec_t ensure_vckpt_restore_graph() {
        if (g_vckpt_restore_exec_ != nullptr) return g_vckpt_restore_exec_;
        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);
        const size_t tail_one_b = static_cast<size_t>((std::max)(tail_pages_, 1)) * qsa_hkv_ * 512ULL * qsa_d_ * sizeof(__half);
        const size_t tpid_one_b = static_cast<size_t>((std::max)(tail_pages_, 1)) * sizeof(int32_t);

        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        OPTC_CK(cudaMemcpyAsync(d_gdn_S_all_,      vram_ckpt_.d_gdn_S,    gdn_S_b,    cudaMemcpyDeviceToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_gdn_conv_all_,   vram_ckpt_.d_gdn_conv, gdn_conv_b, cudaMemcpyDeviceToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_ple_conv_state_, vram_ckpt_.d_ple_conv, ple_conv_b, cudaMemcpyDeviceToDevice, st_main_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            OPTC_CK(cudaMemcpyAsync(kv.K_tail,        vram_ckpt_.d_qsa_ktail[qs], tail_one_b, cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(kv.V_tail,        vram_ckpt_.d_qsa_vtail[qs], tail_one_b, cudaMemcpyDeviceToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(kv.tail_page_ids, vram_ckpt_.d_qsa_tpid[qs],  tpid_one_b, cudaMemcpyDeviceToDevice, st_main_));
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (dflash_layers_[static_cast<size_t>(l)].is_full_attn) continue;
                const size_t rb = static_cast<size_t>(dflash_cfg_.Hkv) * dflash_layers_[static_cast<size_t>(l)].ring_cap * dflash_cfg_.D * sizeof(__nv_bfloat16);
                OPTC_CK(cudaMemcpyAsync(dflash_k_rings_[static_cast<size_t>(l)], vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)], rb, cudaMemcpyDeviceToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(dflash_v_rings_[static_cast<size_t>(l)], vram_ckpt_.d_dflash_swa_v[static_cast<size_t>(l)], rb, cudaMemcpyDeviceToDevice, st_main_));
            }
        }
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        LocalGraphGuard gr_guard;
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr_guard.g));
        OPTC_CK(cudaGraphInstantiate(&g_vckpt_restore_exec_, gr_guard.g, nullptr, nullptr, 0));
        return g_vckpt_restore_exec_;
    }

    // Restore ONLY mutable state from 1-slot VRAM checkpoint (`~0.20 ms` graphed D2D! Caller verified `vram_append_prefix_intact_locked`!)
    void restore_vram_checkpoint_locked(bool restore_logits) {
        fence_pending_dflash_restore_on_main_locked();
        const int plen = vram_ckpt_.prefix_len;
        ensure_vmm_kv_committed_for_len_locked(plen);
        cudaGraphExec_t restore_exec = ensure_vckpt_restore_graph();
        OPTC_CK(cudaGraphLaunch(restore_exec, st_main_));
        if (restore_logits && vram_ckpt_.has_logits) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, vram_ckpt_.d_logits, static_cast<size_t>(V_) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st_main_));
        }

        const int rem = vram_ckpt_.qsa_raw_rem;
        const int rem_start = plen & ~3;
        if (rem > 0) {
            for (int q = 0; q < n_qsa_layers_; ++q) {
                const auto& kv = qsa_kv_[static_cast<size_t>(q)];
                fn_launch::qsa_k_raw_tail_xfer(
                    kv.k_raw_cache, vram_ckpt_.d_qsa_raw_rem[static_cast<size_t>(q)], rem_start, rem, raw_ring_mask_, /*to_ring=*/true, st_main_);
            }
        }
        cur_pos_  = plen;
        ple_hist_ = vram_ckpt_.ple_hist;
        vram_append_tokens_.resize(static_cast<size_t>(plen));
        if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t), st_main_));
        }
        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
    }

    void sync_pending_restore_locked() {
        if (restore_in_flight_) {
            if (ev_restore_dflash_) {
                OPTC_CK(cudaEventSynchronize(ev_restore_dflash_));
            }
            restore_in_flight_      = false;
            restore_dflash_pending_ = false;
            const auto nid = restore_in_flight_node_;
            restore_in_flight_node_ = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
            if (nid != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) {
                (void)prefix_pool_.unpin(nid);
            }
        }
    }

    void fence_pending_dflash_restore_on_main_locked() {
        if (restore_dflash_pending_) {
            if (ev_restore_dflash_ && st_main_) {
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_restore_dflash_, 0));
            }
            restore_dflash_pending_ = false;
        }
    }

    void sync_pending_snapshot_locked() {
        if (snap_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_snap_all_));
            snap_in_flight_ = false;
            const auto nid = snap_in_flight_node_;
            snap_in_flight_node_ = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
            if (nid != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) {
                (void)prefix_pool_.unpin(nid);
                if (disk_kv_cache_) {
                    FnPrefixSnapshot* s = prefix_pool_.get_payload(nid);
                    if (s && !s->disk_persisted) {
                        if (write_snapshot_to_disk_locked(*s)) {
                            (void)prefix_pool_.set_disk_hash(
                                nid, thinkingless_disk_cache_key(s->steering_salt, DiskKvCache::hash_tokens_hex(s->tokens)));
                        }
                    }
                }
            }
        }
    }

    size_t compute_snapshot_layout(int plen, FnPrefixSnapshot* out) const {
        size_t off = 0;
        auto res = [&](size_t nb) -> size_t {
            const size_t c = off;
            off += fn_align256(nb);
            return c;
        };

        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);
        const size_t logits_b   = static_cast<size_t>(V_) * sizeof(float);

        const size_t oS = res(gdn_S_b);
        const size_t oC = res(gdn_conv_b);
        const size_t oP = res(ple_conv_b);
        const size_t oL = res(logits_b);
        if (out) {
            out->off_gdn_S = oS; out->off_gdn_conv = oC; out->off_ple_conv = oP; out->off_logits = oL;
        }

        const int used_pages = (plen + 511) / 512;
        const int used_blks  = plen >> 2;
        const int raw_rem    = plen & 3; // Wave F1 Lever 6: ONLY save `0..3` trailing rows (`<= 1.5 KiB/L` vs `2 MiB/L`!)
        const size_t k4v4_b  = static_cast<size_t>(used_pages) * qsa_hkv_ * 128ULL * qsa_blk_data_bytes();
        const size_t sc_b    = static_cast<size_t>(used_pages) * qsa_hkv_ * 128ULL * qsa_blk_sc_bytes();
        const size_t tail_b  = static_cast<size_t>((std::max)(tail_pages_, 1)) * qsa_hkv_ * 512ULL * qsa_d_ * sizeof(__half);
        const size_t tpid_b  = static_cast<size_t>((std::max)(tail_pages_, 1)) * sizeof(int32_t);
        const size_t bi8_b   = static_cast<size_t>(used_blks) * 32ULL * sizeof(int32_t);
        const size_t bsc_b   = static_cast<size_t>(used_blks) * sizeof(float);
        const size_t raw_b   = static_cast<size_t>(raw_rem) * 128ULL * sizeof(float);

        if (out) {
            out->qsa_k4v4_bytes = k4v4_b; out->qsa_sc_bytes = sc_b;
            out->qsa_tail_bytes = tail_b; out->qsa_tpid_bytes = tpid_b;
            out->qsa_blk_i8_b   = bi8_b;  out->qsa_blk_sc_b = bsc_b;
            out->qsa_raw_b      = raw_b;  out->qsa_raw_rem  = raw_rem;
            out->off_qsa_k4v4.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_sc.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_ktail.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_vtail.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_tpid.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_blki8.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_blksc.resize(static_cast<size_t>(n_qsa_layers_));
            out->off_qsa_raw.resize(static_cast<size_t>(n_qsa_layers_));
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const size_t a = res(k4v4_b), b = res(sc_b), c = res(tail_b), d = res(tail_b);
            const size_t e = res(tpid_b), f = res(bi8_b), g = res(bsc_b), h = res(raw_b);
            if (out) {
                const size_t qs = static_cast<size_t>(q);
                out->off_qsa_k4v4[qs] = a; out->off_qsa_sc[qs] = b;
                out->off_qsa_ktail[qs] = c; out->off_qsa_vtail[qs] = d;
                out->off_qsa_tpid[qs] = e; out->off_qsa_blki8[qs] = f;
                out->off_qsa_blksc[qs] = g; out->off_qsa_raw[qs] = h;
            }
        }
        if (drafter_enabled_) {
            const int nl = dflash_cfg_.n_layers;
            if (out) {
                out->off_dflash_k.resize(static_cast<size_t>(nl));
                out->off_dflash_v.resize(static_cast<size_t>(nl));
                out->dflash_saved_slots.resize(static_cast<size_t>(nl));
            }
            for (int l = 0; l < nl; ++l) {
                const int saved = (std::min)(plen, dflash_layers_[static_cast<size_t>(l)].ring_cap);
                const size_t rb = static_cast<size_t>(dflash_cfg_.Hkv) * saved * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t ok = res(rb), ov = res(rb);
                if (out) {
                    const size_t ls = static_cast<size_t>(l);
                    out->off_dflash_k[ls] = ok; out->off_dflash_v[ls] = ov; out->dflash_saved_slots[ls] = saved;
                }
            }
        }
        return off;
    }

    // Acquire a pinned host buffer from `snap_free_pool_` (ZERO cudaFreeHost/cudaHostAlloc stall!) or allocate once
    bool acquire_snap_pinned_buf_locked(size_t need_b, size_t max_ram, FnPinnedBuf& out) {
        // 1) Check free pool for any existing buffer >= need_b
        for (size_t i = 0; i < snap_free_pool_.size(); ++i) {
            if (snap_free_pool_[i].bytes >= need_b) {
                out = std::move(snap_free_pool_[i]);
                snap_free_pool_.erase(snap_free_pool_.begin() + static_cast<std::ptrdiff_t>(i));
                return true;
            }
        }
        // 2) Leaf-first LRU eviction from RadixPrefixPool until within RAM budget
        if (prefix_pool_.total_ram_bytes() + need_b > max_ram) {
            const size_t target_ram = (max_ram > need_b) ? (max_ram - need_b) : 0ULL;
            (void)prefix_pool_.evict_to_budget(target_ram, /*max_vram_bytes=*/0ULL, [&](auto& victim) {
                if (victim.payload && victim.payload->buf.ptr) {
                    snap_free_pool_.push_back(std::move(victim.payload->buf));
                }
            });
            for (size_t i = 0; i < snap_free_pool_.size(); ++i) {
                if (snap_free_pool_[i].bytes >= need_b) {
                    out = std::move(snap_free_pool_[i]);
                    snap_free_pool_.erase(snap_free_pool_.begin() + static_cast<std::ptrdiff_t>(i));
                    return true;
                }
            }
        }
        // 3) Free undersized pooled buffers before allocating a larger one so Host RSS stays bounded!
        snap_free_pool_.clear();
        const size_t alloc_b = (std::min)(max_ram, (std::max)(need_b, static_cast<size_t>(352ULL << 20)));
        return out.alloc(alloc_b);
    }

    void start_async_prefix_snapshot_locked(
        const std::vector<int32_t>& prompt_ids,
        int32_t first_tok,
        bool has_greedy,
        bool from_vram_ckpt = false,
        uint64_t steering_salt = 0ULL
    ) {
        const size_t max_ram = effective_prefix_ram_bytes();
        if (max_ram == 0 || prompt_ids.empty()) return;
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();

        const int plen = static_cast<int>(prompt_ids.size());
        FnPrefixSnapshot snap{};
        const size_t total_b = compute_snapshot_layout(plen, &snap);
        if (total_b == 0 || total_b > max_ram) return;

        {
            const auto m = prefix_pool_.match_longest(prompt_ids, steering_salt);
            if (m.matched_payload_tokens == prompt_ids.size() &&
                m.deepest_with_payload_node != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) {
                FnPrefixSnapshot* ex = prefix_pool_.get_payload(m.deepest_with_payload_node);
                if (ex && ex->has_drafter == drafter_enabled_ && ex->steering_salt == steering_salt) {
                    if (has_greedy && !ex->has_greedy_next_tok) {
                        ex->greedy_next_tok = first_tok;
                        ex->has_greedy_next_tok = true;
                        ex->disk_persisted = false;
                        if (disk_kv_cache_ && write_snapshot_to_disk_locked(*ex)) {
                            (void)prefix_pool_.set_disk_hash(
                                m.deepest_with_payload_node,
                                thinkingless_disk_cache_key(ex->steering_salt, DiskKvCache::hash_tokens_hex(ex->tokens)));
                        }
                    }
                    return;
                }
            }
        }

        if (!acquire_snap_pinned_buf_locked(total_b, max_ram, snap.buf)) return;

        ensure_vmm_kv_committed_for_len_locked(plen);
        const bool snap_has_logits = !from_vram_ckpt || vram_ckpt_.has_logits;

        snap.tokens              = prompt_ids;
        snap.prefix_len          = plen;
        snap.steering_salt       = steering_salt;
        snap.greedy_next_tok     = first_tok;
        snap.has_greedy_next_tok = has_greedy;
        snap.has_drafter         = drafter_enabled_;
        snap.has_logits          = snap_has_logits;
        snap.disk_persisted      = false;
        snap.ple_hist            = from_vram_ckpt ? vram_ckpt_.ple_hist : ple_hist_;
        snap.used_bytes          = total_b;
        snap.host_bytes          = snap.buf.bytes;

        const size_t hb = snap.host_bytes;
        const auto nid = prefix_pool_.insert(prompt_ids, std::move(snap), hb, /*vram_bytes=*/0ULL, /*kv_page_id=*/-1, "", steering_salt);
        if (nid == RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) return;
        FnPrefixSnapshot* dst_snap = prefix_pool_.get_payload(nid);
        if (!dst_snap || !dst_snap->buf.ptr) return;

        uint8_t* base = dst_snap->buf.raw();
        if (!snap_has_logits) {
            std::memset(base + dst_snap->off_logits, 0, static_cast<size_t>(V_) * sizeof(float));
        }
        OPTC_CK(cudaEventRecord(ev_snap_start_, st_main_));
        OPTC_CK(cudaStreamWaitEvent(st_snap_, ev_snap_start_, 0));

        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);
        const float*         src_S    = from_vram_ckpt ? vram_ckpt_.d_gdn_S    : d_gdn_S_all_;
        const __nv_bfloat16* src_conv = from_vram_ckpt ? vram_ckpt_.d_gdn_conv : d_gdn_conv_all_;
        const __half*        src_ple  = from_vram_ckpt ? vram_ckpt_.d_ple_conv : d_ple_conv_state_;
        const float*         src_log  = from_vram_ckpt ? vram_ckpt_.d_logits   : d_logits_;

        OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_gdn_S,    src_S,    gdn_S_b,    cudaMemcpyDeviceToHost, st_snap_));
        OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_gdn_conv, src_conv, gdn_conv_b, cudaMemcpyDeviceToHost, st_snap_));
        OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_ple_conv, src_ple,  ple_conv_b, cudaMemcpyDeviceToHost, st_snap_));
        if (snap_has_logits) {
            OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_logits, src_log, static_cast<size_t>(V_) * sizeof(float),
                                    cudaMemcpyDeviceToHost, st_snap_));
        }

        const int rem_start = plen & ~3;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            if (dst_snap->qsa_tail_bytes > 0) {
                const __half*  src_kt = from_vram_ckpt ? vram_ckpt_.d_qsa_ktail[qs] : kv.K_tail;
                const __half*  src_vt = from_vram_ckpt ? vram_ckpt_.d_qsa_vtail[qs] : kv.V_tail;
                const int32_t* src_tp = from_vram_ckpt ? vram_ckpt_.d_qsa_tpid[qs]  : kv.tail_page_ids;
                OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_ktail[qs], src_kt, dst_snap->qsa_tail_bytes, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_vtail[qs], src_vt, dst_snap->qsa_tail_bytes, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_tpid[qs],  src_tp, dst_snap->qsa_tpid_bytes, cudaMemcpyDeviceToHost, st_snap_));
            }
            if (dst_snap->qsa_raw_rem > 0) {
                if (from_vram_ckpt) {
                    OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_raw[qs], vram_ckpt_.d_qsa_raw_rem[qs],
                                            dst_snap->qsa_raw_b, cudaMemcpyDeviceToHost, st_snap_));
                } else {
                    fn_launch::qsa_k_raw_tail_xfer(
                        kv.k_raw_cache, d_qsa_raw_rem_tmp_, rem_start, dst_snap->qsa_raw_rem, raw_ring_mask_, /*to_ring=*/false, st_snap_);
                    OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_raw[qs], d_qsa_raw_rem_tmp_,
                                            dst_snap->qsa_raw_b, cudaMemcpyDeviceToHost, st_snap_));
                }
            }
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int saved = dst_snap->dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                const bool use_ckpt_swa = from_vram_ckpt && !DL.is_full_attn && (vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)] != nullptr);
                const __nv_bfloat16* src_k = use_ckpt_swa ? vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)] : dflash_k_rings_[static_cast<size_t>(l)];
                const __nv_bfloat16* src_v = use_ckpt_swa ? vram_ckpt_.d_dflash_swa_v[static_cast<size_t>(l)] : dflash_v_rings_[static_cast<size_t>(l)];
                const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t spitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                OPTC_CK(cudaMemcpy2DAsync(base + dst_snap->off_dflash_k[static_cast<size_t>(l)], width, src_k, spitch,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpy2DAsync(base + dst_snap->off_dflash_v[static_cast<size_t>(l)], width, src_v, spitch,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
            }
        }

        // Only stall `st_main_` on Phase 1 when reading LIVE mutable state (when `from_vram_ckpt`, `st_main_` is 100% free!)
        if (!from_vram_ckpt) {
            OPTC_CK(cudaEventRecord(ev_snap_p1_, st_snap_));
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_p1_, 0));
        }

        // Phase 2 (append-only K4V4/E8 pages + Indexer pooled blocks) runs 100% asynchronously alongside decode!
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            if (dst_snap->qsa_k4v4_bytes > 0) {
                if (cold_kv_enabled_ && cold_kv_v2_) {
                    // Cold-KV history lives in Host-RAM UVA `[max_blocks, Hkv, 1024 B]` (0 PCIe traffic!)
                    const uint8_t* h_kv = fn_launch::cold_kv_v2_host_kv_ptr(cold_kv_v2_.get(), q);
                    const float*   h_sc = fn_launch::cold_kv_v2_host_sc_ptr(cold_kv_v2_.get(), q);
                    if (h_kv) std::memcpy(base + dst_snap->off_qsa_k4v4[qs], h_kv, dst_snap->qsa_k4v4_bytes);
                    if (dst_snap->qsa_sc_bytes > 0 && h_sc) std::memcpy(base + dst_snap->off_qsa_sc[qs], h_sc, dst_snap->qsa_sc_bytes);
                } else {
                    OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_k4v4[qs], kv.KV_pages_k4v4, dst_snap->qsa_k4v4_bytes, cudaMemcpyDeviceToHost, st_snap_));
                    if (dst_snap->qsa_sc_bytes > 0 && kv.KV_pages_sc != nullptr) {
                        OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_sc[qs], kv.KV_pages_sc, dst_snap->qsa_sc_bytes, cudaMemcpyDeviceToHost, st_snap_));
                    }
                }
            }
            if (dst_snap->qsa_blk_i8_b > 0) {
                OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_blki8[qs], kv.k_blk_i8x4, dst_snap->qsa_blk_i8_b, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + dst_snap->off_qsa_blksc[qs], kv.k_blk_sc,   dst_snap->qsa_blk_sc_b, cudaMemcpyDeviceToHost, st_snap_));
            }
        }
        OPTC_CK(cudaEventRecord(ev_snap_all_, st_snap_));
        (void)prefix_pool_.pin(nid);
        snap_in_flight_node_ = nid;
        snap_in_flight_      = true;
    }

    // Wave 2B Lever #5: Versioned Binary Snapshot Serialization / Deserialization + Disk KV Helpers
    bool serialize_snapshot_payload_locked(const FnPrefixSnapshot& snap, std::vector<uint8_t>& out) const {
        out.clear();
        if (snap.prefix_len <= 0 || !snap.buf.ptr || snap.used_bytes == 0 || snap.used_bytes > snap.buf.bytes) {
            return false;
        }
        if (static_cast<int>(snap.tokens.size()) != snap.prefix_len) return false;
        if (snap.has_drafter && static_cast<int>(snap.dflash_saved_slots.size()) != dflash_cfg_.n_layers) {
            return false;
        }

        FnDiskSnapHeader hdr{};
        hdr.magic           = FnDiskSnapHeader::kMagic;
        hdr.version         = FnDiskSnapHeader::kVersion;
        hdr.n_layers        = n_layers_;
        hdr.n_gdn_layers    = n_gdn_layers_;
        hdr.n_qsa_layers    = n_qsa_layers_;
        hdr.H               = H_;
        hdr.V               = V_;
        hdr.gdn_hk          = gdn_hk_;
        hdr.gdn_hv          = gdn_hv_;
        hdr.gdn_d           = gdn_d_;
        hdr.qsa_hkv         = qsa_hkv_;
        hdr.qsa_d           = qsa_d_;
        hdr.tail_pages      = tail_pages_;
        hdr.prefix_len      = snap.prefix_len;
        hdr.greedy_next_tok = snap.greedy_next_tok;
        hdr.flags           = (snap.has_greedy_next_tok ? 1u : 0u) |
                              (snap.has_drafter ? 2u : 0u) |
                              (snap.has_logits ? 4u : 0u);
        hdr.ple_hist_prev1  = snap.ple_hist.prev1;
        hdr.ple_hist_prev2  = snap.ple_hist.prev2;
        hdr.dflash_n_layers = snap.has_drafter ? dflash_cfg_.n_layers : 0;
        hdr.dflash_hkv      = snap.has_drafter ? dflash_cfg_.Hkv : 0;
        hdr.dflash_d        = snap.has_drafter ? dflash_cfg_.D : 0;
        hdr.qsa_raw_rem     = snap.qsa_raw_rem;
        hdr.raw_buf_bytes   = static_cast<uint64_t>(snap.used_bytes);

        const size_t tok_bytes = static_cast<size_t>(snap.prefix_len) * sizeof(int32_t);
        const size_t df_bytes  = snap.has_drafter ? (static_cast<size_t>(hdr.dflash_n_layers) * sizeof(int32_t)) : 0ULL;
        const size_t total_sz  = sizeof(FnDiskSnapHeader) + tok_bytes + df_bytes + snap.used_bytes;

        out.resize(total_sz);
        size_t off = 0;
        std::memcpy(out.data() + off, &hdr, sizeof(FnDiskSnapHeader));
        off += sizeof(FnDiskSnapHeader);
        std::memcpy(out.data() + off, snap.tokens.data(), tok_bytes);
        off += tok_bytes;
        if (df_bytes > 0) {
            for (int l = 0; l < hdr.dflash_n_layers; ++l) {
                const int32_t sv = static_cast<int32_t>(snap.dflash_saved_slots[static_cast<size_t>(l)]);
                std::memcpy(out.data() + off, &sv, sizeof(int32_t));
                off += sizeof(int32_t);
            }
        }
        std::memcpy(out.data() + off, snap.buf.raw(), snap.used_bytes);
        return true;
    }

    bool deserialize_snapshot_payload_locked(
        const std::vector<uint8_t>& payload,
        FnPrefixSnapshot& out_snap,
        bool use_ram_pool,
        bool prefer_exact_alloc = false
    ) {
        out_snap = FnPrefixSnapshot{};
        if (payload.size() < sizeof(FnDiskSnapHeader)) return false;

        FnDiskSnapHeader hdr{};
        std::memcpy(&hdr, payload.data(), sizeof(FnDiskSnapHeader));

        if (hdr.magic != FnDiskSnapHeader::kMagic || hdr.version != FnDiskSnapHeader::kVersion) return false;
        if (hdr.n_layers != n_layers_ || hdr.n_gdn_layers != n_gdn_layers_ || hdr.n_qsa_layers != n_qsa_layers_) return false;
        if (hdr.H != H_ || hdr.V != V_) return false;
        if (hdr.gdn_hk != gdn_hk_ || hdr.gdn_hv != gdn_hv_ || hdr.gdn_d != gdn_d_) return false;
        if (hdr.qsa_hkv != qsa_hkv_ || hdr.qsa_d != qsa_d_ || hdr.tail_pages != tail_pages_) return false;
        if (hdr.prefix_len <= 0 || hdr.prefix_len > max_ctx_) return false;

        const bool has_greedy  = (hdr.flags & 1u) != 0u;
        const bool has_drafter = (hdr.flags & 2u) != 0u;
        const bool has_logits  = (hdr.flags & 4u) != 0u;
        if (has_drafter != drafter_enabled_) return false;
        if (has_drafter) {
            if (hdr.dflash_n_layers != dflash_cfg_.n_layers ||
                hdr.dflash_hkv != dflash_cfg_.Hkv ||
                hdr.dflash_d != dflash_cfg_.D) {
                return false;
            }
        } else if (hdr.dflash_n_layers != 0) {
            return false;
        }

        const size_t expect_raw_b = compute_snapshot_layout(hdr.prefix_len, &out_snap);
        if (expect_raw_b == 0 || hdr.qsa_raw_rem != out_snap.qsa_raw_rem) return false;
        if (hdr.raw_buf_bytes != static_cast<uint64_t>(expect_raw_b)) return false;

        const uint64_t tok_bytes = static_cast<uint64_t>(hdr.prefix_len) * sizeof(int32_t);
        const uint64_t df_bytes  = has_drafter ? (static_cast<uint64_t>(hdr.dflash_n_layers) * sizeof(int32_t)) : 0ULL;
        const uint64_t min_hdr   = static_cast<uint64_t>(sizeof(FnDiskSnapHeader));
        if (tok_bytes > payload.size() - min_hdr) return false;
        if (df_bytes  > payload.size() - min_hdr - tok_bytes) return false;
        const uint64_t expect_total = min_hdr + tok_bytes + df_bytes + hdr.raw_buf_bytes;
        if (static_cast<uint64_t>(payload.size()) != expect_total) return false;

        size_t off = sizeof(FnDiskSnapHeader);
        out_snap.tokens.resize(static_cast<size_t>(hdr.prefix_len));
        std::memcpy(out_snap.tokens.data(), payload.data() + off, static_cast<size_t>(tok_bytes));
        off += static_cast<size_t>(tok_bytes);
        for (int32_t tid : out_snap.tokens) {
            if (tid < 0 || tid >= V_) return false;
        }
        if (has_greedy && (hdr.greedy_next_tok < 0 || hdr.greedy_next_tok >= V_)) return false;

        if (has_drafter) {
            for (int l = 0; l < hdr.dflash_n_layers; ++l) {
                int32_t sv = 0;
                std::memcpy(&sv, payload.data() + off, sizeof(int32_t));
                off += sizeof(int32_t);
                if (sv != out_snap.dflash_saved_slots[static_cast<size_t>(l)]) return false;
            }
        }

        if (use_ram_pool) {
            const size_t max_ram = effective_prefix_ram_bytes();
            if (max_ram == 0 || expect_raw_b > max_ram) return false;
            if (prefer_exact_alloc) {
                bool got = false;
                for (size_t i = 0; i < snap_free_pool_.size(); ++i) {
                    if (snap_free_pool_[i].bytes >= expect_raw_b &&
                        snap_free_pool_[i].bytes <= (std::max)(expect_raw_b * 2ULL, 4ULL << 20)) {
                        out_snap.buf = std::move(snap_free_pool_[i]);
                        snap_free_pool_.erase(snap_free_pool_.begin() + static_cast<std::ptrdiff_t>(i));
                        got = true;
                        break;
                    }
                }
                if (!got && !out_snap.buf.alloc(expect_raw_b)) return false;
            } else {
                if (!acquire_snap_pinned_buf_locked(expect_raw_b, max_ram, out_snap.buf)) return false;
            }
        } else {
            if (!out_snap.buf.alloc(expect_raw_b)) return false;
        }

        std::memcpy(out_snap.buf.raw(), payload.data() + off, expect_raw_b);
        out_snap.prefix_len          = hdr.prefix_len;
        out_snap.greedy_next_tok     = hdr.greedy_next_tok;
        out_snap.has_greedy_next_tok = has_greedy;
        out_snap.has_drafter         = has_drafter;
        out_snap.has_logits          = has_logits;
        out_snap.disk_persisted      = true;
        out_snap.ple_hist.prev1      = hdr.ple_hist_prev1;
        out_snap.ple_hist.prev2      = hdr.ple_hist_prev2;
        out_snap.used_bytes          = expect_raw_b;
        out_snap.host_bytes          = out_snap.buf.bytes;
        return true;
    }

    bool validate_disk_snap_meta_buf_locked(
        const std::vector<uint8_t>& meta_buf,
        int expect_len,
        const FnPrefixSnapshot& layout,
        size_t expect_raw_b,
        FnDiskSnapHeader& out_hdr,
        std::vector<int32_t>& out_tokens
    ) const {
        const size_t tok_bytes = static_cast<size_t>(expect_len) * sizeof(int32_t);
        const size_t df_bytes  = drafter_enabled_ ? (static_cast<size_t>(dflash_cfg_.n_layers) * sizeof(int32_t)) : 0ULL;
        if (meta_buf.size() != sizeof(FnDiskSnapHeader) + tok_bytes + df_bytes) return false;

        std::memcpy(&out_hdr, meta_buf.data(), sizeof(FnDiskSnapHeader));
        if (out_hdr.magic != FnDiskSnapHeader::kMagic || out_hdr.version != FnDiskSnapHeader::kVersion) return false;
        if (out_hdr.n_layers != n_layers_ || out_hdr.n_gdn_layers != n_gdn_layers_ || out_hdr.n_qsa_layers != n_qsa_layers_) return false;
        if (out_hdr.H != H_ || out_hdr.V != V_) return false;
        if (out_hdr.gdn_hk != gdn_hk_ || out_hdr.gdn_hv != gdn_hv_ || out_hdr.gdn_d != gdn_d_) return false;
        if (out_hdr.qsa_hkv != qsa_hkv_ || out_hdr.qsa_d != qsa_d_ || out_hdr.tail_pages != tail_pages_) return false;
        if (out_hdr.prefix_len != expect_len || out_hdr.prefix_len <= 0 || out_hdr.prefix_len > max_ctx_) return false;

        const bool has_greedy  = (out_hdr.flags & 1u) != 0u;
        const bool has_drafter = (out_hdr.flags & 2u) != 0u;
        if (has_drafter != drafter_enabled_) return false;
        if (has_drafter) {
            if (out_hdr.dflash_n_layers != dflash_cfg_.n_layers ||
                out_hdr.dflash_hkv != dflash_cfg_.Hkv ||
                out_hdr.dflash_d != dflash_cfg_.D) {
                return false;
            }
        } else if (out_hdr.dflash_n_layers != 0) {
            return false;
        }
        if (out_hdr.qsa_raw_rem != layout.qsa_raw_rem) return false;
        if (out_hdr.raw_buf_bytes != static_cast<uint64_t>(expect_raw_b)) return false;

        size_t off = sizeof(FnDiskSnapHeader);
        out_tokens.resize(static_cast<size_t>(expect_len));
        std::memcpy(out_tokens.data(), meta_buf.data() + off, tok_bytes);
        off += tok_bytes;
        for (int32_t tid : out_tokens) {
            if (tid < 0 || tid >= V_) return false;
        }
        if (has_greedy && (out_hdr.greedy_next_tok < 0 || out_hdr.greedy_next_tok >= V_)) return false;
        if (has_drafter) {
            for (int l = 0; l < out_hdr.dflash_n_layers; ++l) {
                int32_t sv = 0;
                std::memcpy(&sv, meta_buf.data() + off, sizeof(int32_t));
                off += sizeof(int32_t);
                if (sv != layout.dflash_saved_slots[static_cast<size_t>(l)]) return false;
            }
        }
        return true;
    }

    // D3a-1: Stream-load a disk KV entry into a pinned host FnPrefixSnapshot via DiskKvDmaStagingRing
    // (supports both PHYLKV02 direct IOCP + Merkle and PHYLKV01 backward compatibility).
    bool load_snapshot_from_disk_via_dma_to_host_locked(
        const std::string& prefix_hash_hex,
        int expect_len,
        FnPrefixSnapshot& out_snap,
        bool use_ram_pool,
        bool prefer_exact_alloc = false
    ) {
        out_snap = FnPrefixSnapshot{};
        if (!disk_kv_cache_ || expect_len <= 0 || expect_len > max_ctx_) return false;

        const size_t expect_raw_b = compute_snapshot_layout(expect_len, &out_snap);
        if (expect_raw_b == 0) return false;

        const size_t tok_bytes = static_cast<size_t>(expect_len) * sizeof(int32_t);
        const size_t df_bytes  = drafter_enabled_ ? (static_cast<size_t>(dflash_cfg_.n_layers) * sizeof(int32_t)) : 0ULL;
        const size_t raw_base  = sizeof(FnDiskSnapHeader) + tok_bytes + df_bytes;

        if (use_ram_pool) {
            const size_t max_ram = effective_prefix_ram_bytes();
            if (max_ram == 0 || expect_raw_b > max_ram) return false;
            if (prefer_exact_alloc) {
                bool got = false;
                for (size_t i = 0; i < snap_free_pool_.size(); ++i) {
                    if (snap_free_pool_[i].bytes >= expect_raw_b &&
                        snap_free_pool_[i].bytes <= (std::max)(expect_raw_b * 2ULL, 4ULL << 20)) {
                        out_snap.buf = std::move(snap_free_pool_[i]);
                        snap_free_pool_.erase(snap_free_pool_.begin() + static_cast<std::ptrdiff_t>(i));
                        got = true;
                        break;
                    }
                }
                if (!got && !out_snap.buf.alloc(expect_raw_b)) return false;
            } else {
                if (!acquire_snap_pinned_buf_locked(expect_raw_b, max_ram, out_snap.buf)) return false;
            }
        } else {
            if (!out_snap.buf.alloc(expect_raw_b)) return false;
        }

        std::vector<uint8_t> meta_buf(raw_base);
        DiskKvDeviceSpan spans[2] = {
            {meta_buf.data(),    0ULL,     raw_base,     cudaMemcpyHostToHost},
            {out_snap.buf.raw(), raw_base, expect_raw_b, cudaMemcpyHostToHost},
        };
        DiskKvEntryMeta dmeta{};
        DiskKvDmaRestoreOptions dopts{};
        dopts.sync_stream = false;
        const DiskKvStatus st = disk_kv_dma_ring_.restore_spans_async(
            *disk_kv_cache_, disk_kv_model_fp_, prefix_hash_hex, disk_kv_mode_,
            spans, 2, st_main_, &dmeta, dopts);
        if (st != DiskKvStatus::kOk ||
            dmeta.token_count != static_cast<uint64_t>(expect_len) ||
            dmeta.payload_bytes != static_cast<uint64_t>(raw_base + expect_raw_b)) {
            if (use_ram_pool && out_snap.buf.ptr) snap_free_pool_.push_back(std::move(out_snap.buf));
            out_snap = FnPrefixSnapshot{};
            return false;
        }

        FnDiskSnapHeader hdr{};
        if (!validate_disk_snap_meta_buf_locked(meta_buf, expect_len, out_snap, expect_raw_b, hdr, out_snap.tokens)) {
            if (use_ram_pool && out_snap.buf.ptr) snap_free_pool_.push_back(std::move(out_snap.buf));
            out_snap = FnPrefixSnapshot{};
            return false;
        }

        out_snap.prefix_len          = hdr.prefix_len;
        out_snap.greedy_next_tok     = hdr.greedy_next_tok;
        out_snap.has_greedy_next_tok = (hdr.flags & 1u) != 0u;
        out_snap.has_drafter         = (hdr.flags & 2u) != 0u;
        out_snap.has_logits          = (hdr.flags & 4u) != 0u;
        out_snap.disk_persisted      = true;
        out_snap.ple_hist.prev1      = hdr.ple_hist_prev1;
        out_snap.ple_hist.prev2      = hdr.ple_hist_prev2;
        out_snap.used_bytes          = expect_raw_b;
        out_snap.host_bytes          = out_snap.buf.bytes;
        return true;
    }

    struct DiskDmaDirectHit {
        int     prefix_len      = 0;
        bool    has_logits      = false;
        bool    has_greedy      = false;
        int32_t greedy_next_tok = 0;
    };

    // D3a-1: Direct pipelined NVMe IOCP -> pinned staging ring -> GPU VRAM DMA restore!
    // Supports BOTH PHYLKV02 (direct unbuffered IOCP + parallel SHA-NI Merkle) and PHYLKV01 (v1).
    // Preserves 0 B idle staging ring on cache miss and resets live GPU state on any corrupt/error.
    bool try_restore_best_prefix_from_disk_dma_locked(
        const std::vector<int32_t>& prompt_ids,
        int min_exclusive_len,
        bool greedy,
        int32_t use_pen,
        DiskDmaDirectHit& out_hit,
        uint64_t steering_salt = 0ULL
    ) {
        out_hit = DiskDmaDirectHit{};
        if (!disk_kv_cache_ || prompt_ids.empty()) return false;
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (min_exclusive_len >= prompt_n) return false;
        const std::string disk_fp = disk_kv_fp_for_salt(steering_salt);

        auto attempt_direct_dma = [&](const std::string& cand_hash, int expect_len) -> bool {
            if (expect_len <= min_exclusive_len || expect_len > prompt_n) return false;
            {
                std::error_code ec;
                const auto p = disk_kv_cache_->entry_path(disk_fp, cand_hash);
                if (!std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) {
                    return false;
                }
            }

            FnPrefixSnapshot layout{};
            const size_t expect_raw_b = compute_snapshot_layout(expect_len, &layout);
            if (expect_raw_b == 0) return false;

            const size_t tok_bytes = static_cast<size_t>(expect_len) * sizeof(int32_t);
            const size_t df_bytes  = drafter_enabled_ ? (static_cast<size_t>(dflash_cfg_.n_layers) * sizeof(int32_t)) : 0ULL;
            const size_t raw_base  = sizeof(FnDiskSnapHeader) + tok_bytes + df_bytes;

            // Commit VMM QSA KV pages BEFORE streaming H2D DMA directly into device buffers!
            ensure_vmm_kv_committed_for_len_locked(expect_len);
            const bool exact_prompt = (expect_len == prompt_n);
            const bool skip_append_only = vram_append_prefix_intact_locked(
                std::vector<int32_t>(prompt_ids.begin(), prompt_ids.begin() + expect_len), steering_salt);

            std::vector<uint8_t> meta_buf(raw_base);
            std::vector<float>   raw_rem_host(
                static_cast<size_t>(n_qsa_layers_) * static_cast<size_t>(layout.qsa_raw_rem) * 128ULL);

            std::vector<DiskKvDeviceSpan> spans;
            spans.reserve(16 + static_cast<size_t>(n_qsa_layers_) * 8 +
                          (drafter_enabled_ ? static_cast<size_t>(dflash_cfg_.n_layers) * static_cast<size_t>(dflash_cfg_.Hkv) * 2 : 0));

            spans.push_back(DiskKvDeviceSpan{meta_buf.data(), 0ULL, raw_base, cudaMemcpyHostToHost});

            const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
            const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
            const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);

            spans.push_back(DiskKvDeviceSpan{d_gdn_S_all_,      raw_base + layout.off_gdn_S,    gdn_S_b,    cudaMemcpyHostToDevice});
            spans.push_back(DiskKvDeviceSpan{d_gdn_conv_all_,   raw_base + layout.off_gdn_conv, gdn_conv_b, cudaMemcpyHostToDevice});
            spans.push_back(DiskKvDeviceSpan{d_ple_conv_state_, raw_base + layout.off_ple_conv, ple_conv_b, cudaMemcpyHostToDevice});
            if (exact_prompt) {
                spans.push_back(DiskKvDeviceSpan{
                    d_logits_, raw_base + layout.off_logits, static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice});
            }

            for (int q = 0; q < n_qsa_layers_; ++q) {
                const auto& kv  = qsa_kv_[static_cast<size_t>(q)];
                const size_t qs = static_cast<size_t>(q);
                if (!skip_append_only && layout.qsa_k4v4_bytes > 0) {
                    if (cold_kv_enabled_ && cold_kv_v2_) {
                        uint8_t* h_kv = fn_launch::cold_kv_v2_host_kv_ptr(cold_kv_v2_.get(), q);
                        float*   h_sc = fn_launch::cold_kv_v2_host_sc_ptr(cold_kv_v2_.get(), q);
                        if (h_kv) spans.push_back(DiskKvDeviceSpan{h_kv, raw_base + layout.off_qsa_k4v4[qs], layout.qsa_k4v4_bytes, cudaMemcpyHostToHost});
                        if (layout.qsa_sc_bytes > 0 && h_sc) {
                            spans.push_back(DiskKvDeviceSpan{h_sc, raw_base + layout.off_qsa_sc[qs], layout.qsa_sc_bytes, cudaMemcpyHostToHost});
                        }
                    } else {
                        spans.push_back(DiskKvDeviceSpan{kv.KV_pages_k4v4, raw_base + layout.off_qsa_k4v4[qs], layout.qsa_k4v4_bytes, cudaMemcpyHostToDevice});
                        if (layout.qsa_sc_bytes > 0 && kv.KV_pages_sc != nullptr) {
                            spans.push_back(DiskKvDeviceSpan{kv.KV_pages_sc, raw_base + layout.off_qsa_sc[qs], layout.qsa_sc_bytes, cudaMemcpyHostToDevice});
                        }
                    }
                }
                if (layout.qsa_tail_bytes > 0) {
                    spans.push_back(DiskKvDeviceSpan{kv.K_tail,        raw_base + layout.off_qsa_ktail[qs], layout.qsa_tail_bytes, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.V_tail,        raw_base + layout.off_qsa_vtail[qs], layout.qsa_tail_bytes, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.tail_page_ids, raw_base + layout.off_qsa_tpid[qs],  layout.qsa_tpid_bytes, cudaMemcpyHostToDevice});
                }
                if (!skip_append_only && layout.qsa_blk_i8_b > 0) {
                    spans.push_back(DiskKvDeviceSpan{kv.k_blk_i8x4, raw_base + layout.off_qsa_blki8[qs], layout.qsa_blk_i8_b, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.k_blk_sc,   raw_base + layout.off_qsa_blksc[qs], layout.qsa_blk_sc_b, cudaMemcpyHostToDevice});
                }
                if (layout.qsa_raw_rem > 0) {
                    float* dst_rem = raw_rem_host.data() + qs * static_cast<size_t>(layout.qsa_raw_rem) * 128ULL;
                    spans.push_back(DiskKvDeviceSpan{dst_rem, raw_base + layout.off_qsa_raw[qs], layout.qsa_raw_b, cudaMemcpyHostToHost});
                }
            }

            if (drafter_enabled_) {
                for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                    const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                    if (skip_append_only && DL.is_full_attn) continue;
                    const int saved = layout.dflash_saved_slots[static_cast<size_t>(l)];
                    if (saved <= 0) continue;
                    const size_t row_b   = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    const size_t dpitch  = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D;
                    const size_t base_k  = raw_base + layout.off_dflash_k[static_cast<size_t>(l)];
                    const size_t base_v  = raw_base + layout.off_dflash_v[static_cast<size_t>(l)];
                    for (int h = 0; h < dflash_cfg_.Hkv; ++h) {
                        spans.push_back(DiskKvDeviceSpan{
                            dflash_k_rings_[static_cast<size_t>(l)] + static_cast<size_t>(h) * dpitch,
                            base_k + static_cast<size_t>(h) * row_b, row_b, cudaMemcpyHostToDevice});
                        spans.push_back(DiskKvDeviceSpan{
                            dflash_v_rings_[static_cast<size_t>(l)] + static_cast<size_t>(h) * dpitch,
                            base_v + static_cast<size_t>(h) * row_b, row_b, cudaMemcpyHostToDevice});
                    }
                }
            }

            DiskKvEntryMeta dmeta{};
            DiskKvDmaRestoreOptions dopts{};
            dopts.sync_stream = true;
            const DiskKvStatus st = disk_kv_dma_ring_.restore_spans_async(
                *disk_kv_cache_, disk_fp, cand_hash, disk_kv_mode_,
                spans, st_main_, &dmeta, dopts);

            auto abort_and_reset = [&]() -> bool {
                reset_live_state_locked();
                live_tokens_.clear();
                live_valid_ = false;
                live_has_logits_ = false;
                live_has_next_tok_ = false;
                vram_append_tokens_.clear();
                return false;
            };

            if (st != DiskKvStatus::kOk ||
                dmeta.token_count != static_cast<uint64_t>(expect_len) ||
                dmeta.payload_bytes != static_cast<uint64_t>(raw_base + expect_raw_b)) {
                return abort_and_reset();
            }

            FnDiskSnapHeader hdr{};
            std::vector<int32_t> restored_tokens;
            if (!validate_disk_snap_meta_buf_locked(meta_buf, expect_len, layout, expect_raw_b, hdr, restored_tokens)) {
                return abort_and_reset();
            }
            if (!std::equal(restored_tokens.begin(), restored_tokens.end(), prompt_ids.begin())) {
                return abort_and_reset();
            }
            const bool has_greedy = (hdr.flags & 1u) != 0u;
            const bool has_logits = (hdr.flags & 4u) != 0u;
            if (exact_prompt && !has_logits && !(greedy && use_pen == 0 && has_greedy)) {
                return abort_and_reset();
            }

            if (layout.qsa_raw_rem > 0) {
                const int rem_start = expect_len & ~3;
                for (int q = 0; q < n_qsa_layers_; ++q) {
                    const auto& kv  = qsa_kv_[static_cast<size_t>(q)];
                    const size_t qs = static_cast<size_t>(q);
                    const float* src_rem = raw_rem_host.data() + qs * static_cast<size_t>(layout.qsa_raw_rem) * 128ULL;
                    OPTC_CK(cudaMemcpyAsync(d_qsa_raw_rem_tmp_, src_rem, layout.qsa_raw_b, cudaMemcpyHostToDevice, st_main_));
                    fn_launch::qsa_k_raw_tail_xfer(
                        kv.k_raw_cache, d_qsa_raw_rem_tmp_, rem_start, layout.qsa_raw_rem, raw_ring_mask_, /*to_ring=*/true, st_main_);
                }
            }
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
            if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
                OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t), st_main_));
            }
            if (d_stride_step_ != nullptr) {
                OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
            }
            if (cold_kv_enabled_ && cold_kv_v2_ && !skip_append_only) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
                fn_launch::cold_kv_v2_reset(cold_kv_v2_.get());
            }
            OPTC_CK(cudaStreamSynchronize(st_main_));

            cur_pos_                   = expect_len;
            ple_hist_.prev1            = hdr.ple_hist_prev1;
            ple_hist_.prev2            = hdr.ple_hist_prev2;
            vram_append_tokens_        = std::move(restored_tokens);
            vram_append_steering_salt_ = steering_salt;
            ++disk_kv_hits_;

            out_hit.prefix_len      = expect_len;
            out_hit.has_logits      = has_logits;
            out_hit.has_greedy      = has_greedy;
            out_hit.greedy_next_tok = hdr.greedy_next_tok;
            return true;
        };

        // 1) O(1) exact prompt hit on NVMe (direct IOCP -> GPU DMA)
        {
            const std::string h = DiskKvCache::hash_tokens_hex(prompt_ids.data(), static_cast<size_t>(prompt_n));
            if (attempt_direct_dma(h, prompt_n)) return true;
        }

        // 2) O(1) `<think>` multi-turn split-point hit on NVMe
        if (prompt_n >= 256 && think_start_tok_ >= 0) {
            const int scan_lo = (std::max)(1, prompt_n - 8);
            for (int i = prompt_n - 1; i >= scan_lo; --i) {
                if (prompt_ids[static_cast<size_t>(i)] == think_start_tok_) {
                    if (i > min_exclusive_len) {
                        const std::string h = DiskKvCache::hash_tokens_hex(prompt_ids.data(), static_cast<size_t>(i));
                        if (attempt_direct_dma(h, i)) return true;
                    }
                    break;
                }
            }
        }

        // 3) Header-only scan for longest matching prefix on NVMe (only streams winning entry!)
        const auto entries = disk_kv_cache_->list_entries(disk_fp);
        int best_len = min_exclusive_len;
        std::string best_hash;
        for (const auto& meta : entries) {
            if (meta.kv_mode != disk_kv_mode_) continue;
            if (meta.token_count == 0 || meta.token_count > static_cast<uint64_t>(prompt_n)) continue;
            const int clen = static_cast<int>(meta.token_count);
            if (clen <= best_len) continue;
            if (clen == prompt_n && ((meta.flags & 4u) == 0u) && !(greedy && use_pen == 0 && (meta.flags & 1u) != 0u)) {
                continue;
            }
            const std::string ch = DiskKvCache::hash_tokens_hex(prompt_ids.data(), static_cast<size_t>(clen));
            if (ch == meta.prefix_hash_hex) {
                best_len  = clen;
                best_hash = ch;
            }
        }
        if (best_len > min_exclusive_len && !best_hash.empty()) {
            return attempt_direct_dma(best_hash, best_len);
        }
        return false;
    }

    bool write_snapshot_to_disk_locked(FnPrefixSnapshot& snap) {
        if (!disk_kv_cache_) return false;
        std::vector<uint8_t> payload;
        if (!serialize_snapshot_payload_locked(snap, payload)) return false;
        const std::string prefix_hash = DiskKvCache::hash_tokens_hex(snap.tokens);
        const std::string disk_fp     = disk_kv_fp_for_salt(snap.steering_salt);
        const uint32_t flags = (snap.has_greedy_next_tok ? 1u : 0u) |
                               (snap.has_drafter ? 2u : 0u) |
                               (snap.has_logits ? 4u : 0u);
        // D3a-1: Write PHYLKV02 (4 KiB-aligned payload + parallel Merkle SHA-NI leaf table)
        const DiskKvStatus st = disk_kv_cache_->put_parallel_hash(
            disk_fp, prefix_hash, disk_kv_mode_,
            static_cast<uint64_t>(snap.prefix_len),
            payload.data(), payload.size(), flags);
        if (st == DiskKvStatus::kOk) {
            snap.disk_persisted = true;
            ++disk_kv_writes_;
            return true;
        }
        return false;
    }

    const FnPrefixSnapshot* find_best_prefix_snapshot_locked(
        const std::vector<int32_t>& prompt_ids,
        bool greedy,
        int32_t use_pen,
        uint64_t steering_salt = 0ULL,
        RadixPrefixPool<FnPrefixSnapshot>::NodeId* out_nid = nullptr
    ) {
        if (out_nid) *out_nid = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (prompt_n <= 0 || prefix_pool_.node_count() == 0) return nullptr;
        const auto m = prefix_pool_.match_longest(prompt_ids, steering_salt);
        auto cur = m.deepest_with_payload_node;
        while (cur != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode &&
               cur != RadixPrefixPool<FnPrefixSnapshot>::kRootNode) {
            const FnPrefixSnapshot* s = prefix_pool_.get_payload(cur);
            if (s && s->has_drafter == drafter_enabled_ && s->steering_salt == steering_salt &&
                s->prefix_len > 0 && s->prefix_len <= prompt_n) {
                const bool exact_ok = (s->prefix_len < prompt_n) ||
                                      s->has_logits ||
                                      (greedy && use_pen == 0 && s->has_greedy_next_tok);
                if (exact_ok) {
                    if (out_nid) *out_nid = cur;
                    return s;
                }
            }
            const auto* node = prefix_pool_.get_node(cur);
            cur = node ? node->parent : RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
        }
        return nullptr;
    }

    // Async H2D checkpoint restore off synchronous `st_main_` onto dedicated async `st_snap_`
    // with split GPU event fences (`ev_restore_target_` -> target ready, `ev_restore_dflash_`
    // -> DFlash-2 rings overlapped with target suffix prefill / sampling, 0 CPU sync on warm hits).
    void restore_prefix_snapshot_locked(
        const FnPrefixSnapshot& snap,
        bool restore_logits,
        RadixPrefixPool<FnPrefixSnapshot>::NodeId snap_nid = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode
    ) {
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        // CRITICAL (Lever #4): Commit VMM QSA KV pages/scales/blocks BEFORE H2D restore!
        ensure_vmm_kv_committed_for_len_locked(snap.prefix_len);
        const bool skip_append_only = vram_append_prefix_intact_locked(snap.tokens, snap.steering_salt);
        const bool use_async_ckpt   = fn_async_ckpt_restore_enabled() && (st_snap_ != nullptr) &&
                                      (ev_restore_start_ != nullptr) &&
                                      (ev_restore_target_ != nullptr) && (ev_restore_dflash_ != nullptr);
        cudaStream_t xfer_st = use_async_ckpt ? st_snap_ : st_main_;
        // Exception safety: if any H2D enqueue throws before async restore is committed,
        // drain `st_snap_` so the host snapshot buffer cannot be freed while DMA is in flight.
        struct AsyncRestoreExceptionGuard {
            cudaStream_t st = nullptr;
            bool armed = false;
            ~AsyncRestoreExceptionGuard() {
                if (armed && st != nullptr) {
                    (void)cudaStreamSynchronize(st);
                }
            }
        } async_restore_guard{st_snap_, use_async_ckpt};
        if (use_async_ckpt) {
            OPTC_CK(cudaEventRecord(ev_restore_start_, st_main_));
            OPTC_CK(cudaStreamWaitEvent(st_snap_, ev_restore_start_, 0));
        }

        const uint8_t* base = snap.buf.raw();
        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);

        // Logits restore stays on `st_main_` when requested so `sample_existing_logits_locked` runs
        // IMMEDIATELY in parallel with bulk target/DFlash-2 H2D streaming on `st_snap_`!
        if (restore_logits) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, base + snap.off_logits, static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
        }

        OPTC_CK(cudaMemcpyAsync(d_gdn_S_all_,      base + snap.off_gdn_S,    gdn_S_b,    cudaMemcpyHostToDevice, xfer_st));
        OPTC_CK(cudaMemcpyAsync(d_gdn_conv_all_,   base + snap.off_gdn_conv, gdn_conv_b, cudaMemcpyHostToDevice, xfer_st));
        OPTC_CK(cudaMemcpyAsync(d_ple_conv_state_, base + snap.off_ple_conv, ple_conv_b, cudaMemcpyHostToDevice, xfer_st));

        const int rem_start = snap.prefix_len & ~3;
        if (!skip_append_only && snap.qsa_k4v4_bytes > 0 && cold_kv_enabled_ && cold_kv_v2_) {
            // Drain GPU compute + Cold-KV UVA DMA before CPU-side writes into pinned UVA slabs.
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                OPTC_CK(cudaStreamSynchronize(io_st));
            }
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            if (!skip_append_only && snap.qsa_k4v4_bytes > 0) {
                if (cold_kv_enabled_ && cold_kv_v2_) {
                    uint8_t* h_kv = fn_launch::cold_kv_v2_host_kv_ptr(cold_kv_v2_.get(), q);
                    float*   h_sc = fn_launch::cold_kv_v2_host_sc_ptr(cold_kv_v2_.get(), q);
                    if (h_kv) std::memcpy(h_kv, base + snap.off_qsa_k4v4[qs], snap.qsa_k4v4_bytes);
                    if (snap.qsa_sc_bytes > 0 && h_sc) std::memcpy(h_sc, base + snap.off_qsa_sc[qs], snap.qsa_sc_bytes);
                } else {
                    OPTC_CK(cudaMemcpyAsync(kv.KV_pages_k4v4, base + snap.off_qsa_k4v4[qs], snap.qsa_k4v4_bytes, cudaMemcpyHostToDevice, xfer_st));
                    if (snap.qsa_sc_bytes > 0 && kv.KV_pages_sc != nullptr) {
                        OPTC_CK(cudaMemcpyAsync(kv.KV_pages_sc, base + snap.off_qsa_sc[qs], snap.qsa_sc_bytes, cudaMemcpyHostToDevice, xfer_st));
                    }
                }
            }
            if (snap.qsa_tail_bytes > 0) {
                OPTC_CK(cudaMemcpyAsync(kv.K_tail,        base + snap.off_qsa_ktail[qs], snap.qsa_tail_bytes, cudaMemcpyHostToDevice, xfer_st));
                OPTC_CK(cudaMemcpyAsync(kv.V_tail,        base + snap.off_qsa_vtail[qs], snap.qsa_tail_bytes, cudaMemcpyHostToDevice, xfer_st));
                OPTC_CK(cudaMemcpyAsync(kv.tail_page_ids, base + snap.off_qsa_tpid[qs],  snap.qsa_tpid_bytes, cudaMemcpyHostToDevice, xfer_st));
            }
            if (!skip_append_only && snap.qsa_blk_i8_b > 0) {
                OPTC_CK(cudaMemcpyAsync(kv.k_blk_i8x4, base + snap.off_qsa_blki8[qs], snap.qsa_blk_i8_b, cudaMemcpyHostToDevice, xfer_st));
                OPTC_CK(cudaMemcpyAsync(kv.k_blk_sc,   base + snap.off_qsa_blksc[qs], snap.qsa_blk_sc_b, cudaMemcpyHostToDevice, xfer_st));
            }
            if (snap.qsa_raw_rem > 0) {
                OPTC_CK(cudaMemcpyAsync(d_qsa_raw_rem_tmp_, base + snap.off_qsa_raw[qs], snap.qsa_raw_b, cudaMemcpyHostToDevice, xfer_st));
                fn_launch::qsa_k_raw_tail_xfer(
                    kv.k_raw_cache, d_qsa_raw_rem_tmp_, rem_start, snap.qsa_raw_rem, raw_ring_mask_, /*to_ring=*/true, xfer_st);
            }
        }
        if (use_async_ckpt) {
            // Target state ready fence: `st_main_` can start target suffix prefill / decode as soon as
            // target H2D finishes while DFlash-2 rings keep streaming asynchronously on `st_snap_`!
            OPTC_CK(cudaEventRecord(ev_restore_target_, st_snap_));
        }

        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                if (skip_append_only && DL.is_full_attn) continue; // FULL ring already intact in live VRAM!
                const int saved = snap.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t dpitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                OPTC_CK(cudaMemcpy2DAsync(dflash_k_rings_[static_cast<size_t>(l)], dpitch, base + snap.off_dflash_k[static_cast<size_t>(l)], width,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, xfer_st));
                OPTC_CK(cudaMemcpy2DAsync(dflash_v_rings_[static_cast<size_t>(l)], dpitch, base + snap.off_dflash_v[static_cast<size_t>(l)], width,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, xfer_st));
            }
        }
        if (use_async_ckpt) {
            OPTC_CK(cudaEventRecord(ev_restore_dflash_, st_snap_));
            if (snap_nid != RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode) {
                (void)prefix_pool_.pin(snap_nid);
                restore_in_flight_node_ = snap_nid;
            }
            restore_in_flight_      = true;
            restore_dflash_pending_ = drafter_enabled_;
            async_restore_guard.armed = false;
        }

        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t), st_main_));
        }
        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (use_async_ckpt) {
            // GPU-side fence on `st_main_` (0 CPU stall!): target ops wait ONLY for `ev_restore_target_`!
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_restore_target_, 0));
        }
        if (cold_kv_enabled_ && cold_kv_v2_ && !skip_append_only) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                OPTC_CK(cudaStreamSynchronize(io_st));
            }
            fn_launch::cold_kv_v2_reset(cold_kv_v2_.get());
        }
        cur_pos_                   = snap.prefix_len;
        ple_hist_                  = snap.ple_hist;
        vram_append_tokens_        = snap.tokens;
        vram_append_steering_salt_ = snap.steering_salt;
    }

    // ========================================================================
    // Section 4g: Prefill, Single-Step T=1, and SessionSam K=63 Verify
    // ========================================================================
    int32_t sample_existing_logits_locked(
        int32_t pos,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr, 1, V_, greedy, st_main_);
        int32_t tok = 0;
        OPTC_CK(cudaMemcpyAsync(&tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        return tok;
    }

    // Row-Major Layer-Grouped Prefill (`layer_prefill`) plan calculator for Cold-KV:
    //   1) Pooled Hot-LRU mode (`prompt_pages <= total_hot_pages`):
    //      width = clamp(total_hot_pages / prompt_pages, 1, n_qsa_layers_), 0 B extra VRAM!
    //   2) Wave F4 Transient-VRAM mode (`prompt_pages > total_hot_pages`, e.g. 1M Cold-KV where
    //      prompt_pages = 2048 > total_hot_pages = 384):
    //      Temporarily allocates `width` active QSA layers' linear K4V4 pages (~528 MiB/layer @ 1M)
    //      within free VRAM (preserving `OPTC_LAYER_PREFILL_VRAM_HEADROOM_MB`), runs 100% GPU-resident
    //      K4V4 Tensor Core sparse prefill with 0 PCIe readbacks + async UVA flush on `st_io_`, and
    //      frees the transient pool immediately on exit (0 B persistent VRAM overhead!).
    int compute_layer_prefill_plan(int seq_len, bool& out_use_transient) const noexcept {
        out_use_transient = false;
        if (!cold_kv_enabled_ || !cold_kv_v2_ || qsa_KV_k4v4_pool_ == nullptr ||
            n_qsa_layers_ < 2 || eff_kv_pages_ <= 0 || seq_len <= 0) {
            return n_qsa_layers_;
        }
        if (n_layers_ != 4 * n_qsa_layers_) return n_qsa_layers_;
        if (ple_loaded_ && ple_layer_idx_ >= 4) return n_qsa_layers_;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            for (int j = 0; j < 3; ++j) {
                if (layers_[static_cast<size_t>(q * 4 + j)].is_qsa) return n_qsa_layers_;
            }
            const auto& QL = layers_[static_cast<size_t>(q * 4 + 3)];
            if (!QL.is_qsa || QL.qsa_idx != q) return n_qsa_layers_;
        }
        const int prompt_pages    = (seq_len + 511) / 512;
        const int prompt_blks     = (seq_len + 3) / 4;
        if (prompt_pages > num_kv_pages_) return n_qsa_layers_;
        // UVA capacity safety: if UVA slab cannot hold all prompt blocks, do not use layer_prefill
        // (prevents clamping flush range and resetting unflushed blocks regardless of Tier-3 mode)
        const int max_uva_blks = fn_launch::cold_kv_v2_max_blocks(cold_kv_v2_.get());
        if (max_uva_blks > 0 && prompt_blks > max_uva_blks) {
            return n_qsa_layers_;
        }

        const int total_hot_pages = n_qsa_layers_ * eff_kv_pages_;
        if (prompt_pages <= eff_kv_pages_) return n_qsa_layers_;
        if (prompt_pages <= total_hot_pages) {
            int w = total_hot_pages / (std::max)(1, prompt_pages);
            if (w < 1) w = 1;
            if (w > n_qsa_layers_) w = n_qsa_layers_;
            return w;
        }
        if (!fn_layer_prefill_transient_enabled()) return n_qsa_layers_;

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return n_qsa_layers_;
        }
        const size_t page_k4_bytes  = static_cast<size_t>(qsa_hkv_) * 128ULL * (static_cast<size_t>(qsa_d_) * 4ULL);
        const size_t page_sc_bytes  = static_cast<size_t>(qsa_hkv_) * 128ULL * 8ULL * sizeof(float);
        const size_t one_layer_b    = static_cast<size_t>(prompt_pages) * (page_k4_bytes + page_sc_bytes);
        const size_t headroom_b     = fn_layer_prefill_vram_headroom_bytes();
        if (one_layer_b == 0ULL || free_b <= headroom_b + one_layer_b) {
            return n_qsa_layers_;
        }
        const int max_w = static_cast<int>((free_b - headroom_b) / one_layer_b);
        int w = (std::max)(1, (std::min)(max_w, n_qsa_layers_ - 1));
        out_use_transient = true;
        return w;
    }

    int compute_layer_prefill_width(int seq_len) const noexcept {
        bool transient = false;
        return compute_layer_prefill_plan(seq_len, transient);
    }

    static size_t query_avail_host_ram_bytes() noexcept {
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            return static_cast<size_t>(ms.ullAvailPhys);
        }
#else
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                unsigned long long kb = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    std::fclose(f);
                    return static_cast<size_t>(kb) * 1024ULL;
                }
            }
            std::fclose(f);
        }
#endif
        return 0ULL;
    }

    bool should_use_layer_prefill(int seq_len) const noexcept {
        if (cur_pos_ != 0 || n_qsa_layers_ < 2) return false;
        const int w = compute_layer_prefill_width(seq_len);
        if (w >= n_qsa_layers_) return false;
        const size_t res_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(hc_count_) *
                                 static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
        const int env_max_gb = fn_env_int("OPTC_LAYER_PREFILL_MAX_HOST_GB", 0);
        if (env_max_gb > 0) {
            if (res_bytes > static_cast<size_t>(env_max_gb) * (1ULL << 30)) return false;
        } else {
            const size_t avail = query_avail_host_ram_bytes();
            if (avail > 0 && res_bytes > (avail / 10ULL) * 7ULL) return false;
        }
        return true;
    }

    // Track D3b (`A7-v2`): Row-Major Layer-Grouped Prefill (`layer_prefill`) for Flash-Next Cold-KV.
    //   Gives 100% of the contiguous GPU Hot-LRU pool (`total_hot_pages = n_qsa_layers_ * eff_kv_pages_`)
    //   to the active `width` QSA layers per pass, running native GPU-resident K4V4 Tensor Core prefill
    //   with 0 PCIe readbacks while flushing aged history K4V4 blocks async to Host-RAM UVA on `st_io_`
    //   and keeping per-layer FP16 rolling tails (`K_tail`/`V_tail`) intact!
    int32_t prefill_tokens_layer_grouped_locked(
        const int32_t* ids_ptr,
        int total,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen,
        bool compute_final_logits
    ) {
        (void)sp;
        (void)use_pen;
        ensure_vmm_kv_committed_for_len_locked(total);

        const int prompt_pages    = (total + 511) / 512;
        const int prompt_blks     = (total + 3) / 4;
        const int total_hot_pages = n_qsa_layers_ * eff_kv_pages_;
        bool use_transient        = false;
        int width                 = compute_layer_prefill_plan(total, use_transient);
        const size_t page_k4_bytes  = static_cast<size_t>(qsa_hkv_) * 128ULL * (static_cast<size_t>(qsa_d_) * 4ULL);
        const size_t page_sc_floats = static_cast<size_t>(qsa_hkv_) * 128ULL * 8ULL;

        // Wave F4: Optional transient GPU K4V4 pool when `prompt_pages > total_hot_pages` (e.g. 1M Cold-KV!).
        // Freed immediately on exit/throw via RAII -> 0 B persistent VRAM overhead, 0 Cold-KV PCIe readbacks!
        struct TransientPoolGuard {
            uint8_t* k4 = nullptr;
            float*   sc = nullptr;
            ~TransientPoolGuard() noexcept {
                if (k4) (void)cudaFree(k4);
                if (sc) (void)cudaFree(sc);
            }
        } transient_pool{};
        if (use_transient) {
            bool alloc_ok = false;
            while (width >= 1) {
                const size_t need_k4 = static_cast<size_t>(width) * static_cast<size_t>(prompt_pages) * page_k4_bytes;
                const size_t need_sc = static_cast<size_t>(width) * static_cast<size_t>(prompt_pages) * page_sc_floats * sizeof(float);
                if (cudaMalloc(&transient_pool.k4, need_k4) == cudaSuccess) {
                    if (need_sc == 0ULL || cudaMalloc(&transient_pool.sc, need_sc) == cudaSuccess) {
                        alloc_ok = true;
                        break;
                    }
                    (void)cudaGetLastError();
                    (void)cudaFree(transient_pool.k4);
                    transient_pool.k4 = nullptr;
                } else {
                    (void)cudaGetLastError();
                }
                if (width == 1) break;
                width = (std::max)(1, width / 2);
            }
            if (!alloc_ok) {
                // Graceful fallback to direct UVA sparse prefill if WDDM fragmented free VRAM
                return -2147483647;
            }
        }

        const int n_passes        = (n_qsa_layers_ + width - 1) / width;
        const int group_pages     = use_transient ? prompt_pages : (total_hot_pages / width);
        uint8_t*  active_k4_pool  = use_transient ? transient_pool.k4 : qsa_KV_k4v4_pool_;
        float*    active_sc_pool  = use_transient ? transient_pool.sc : qsa_KV_sc_pool_;

        // 1) Allocate 1 pinned host residual buffer `[total, hc_count_ * H_]` BF16 (fallback aligned host alloc + pinned chunk bounce)
        struct HostBufGuard {
            __nv_bfloat16* ptr    = nullptr;
            bool           pinned = false;
            ~HostBufGuard() noexcept {
                if (!ptr) return;
                if (pinned) (void)cudaFreeHost(ptr);
                else fn_aligned_host_free(ptr);
            }
        };
        const size_t res_row_elems = static_cast<size_t>(hc_count_) * static_cast<size_t>(H_);
        const size_t res_bytes     = static_cast<size_t>(total) * res_row_elems * sizeof(__nv_bfloat16);
        HostBufGuard res_guard{};
        HostBufGuard bounce_guard{};
        if (n_passes > 1) {
            if (cudaHostAlloc(&res_guard.ptr, res_bytes, cudaHostAllocDefault) == cudaSuccess) {
                res_guard.pinned = true;
            } else {
                (void)cudaGetLastError();
                res_guard.ptr = static_cast<__nv_bfloat16*>(fn_aligned_host_alloc(res_bytes, 4096));
                const size_t bounce_b = static_cast<size_t>(prefill_chunk_) * res_row_elems * sizeof(__nv_bfloat16);
                if (cudaHostAlloc(&bounce_guard.ptr, bounce_b, cudaHostAllocDefault) == cudaSuccess) {
                    bounce_guard.pinned = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        std::printf("[FLASH-NEXT] Row-Major layer_prefill ACTIVE: total=%d tok (%d pages), width=%d (%d passes), "
                    "pool=%s (%.1f MiB), res=%.2f GiB (%s)\n",
                    total, prompt_pages, width, n_passes,
                    use_transient ? "transient-VRAM" : "hot-LRU",
                    static_cast<double>(static_cast<size_t>(width) * static_cast<size_t>(group_pages) *
                                        (page_k4_bytes + page_sc_floats * sizeof(float))) / (1024.0 * 1024.0),
                    static_cast<double>(res_bytes) / (1024.0 * 1024.0 * 1024.0),
                    res_guard.pinned ? "pinned" : (bounce_guard.pinned ? "pageable+pinned-bounce" : "pageable"));

        // 2) Optional lossless DFlash-2 tap staging across passes (0 B when !drafter_enabled_)
        const int n_taps = drafter_enabled_ ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        int tap_win   = 0;
        int tap_start = total;
        HostBufGuard tap_guard{};
        if (drafter_enabled_ && n_taps > 0) {
            int max_win = 0;
            for (const auto& DL : dflash_layers_) {
                const int dl_cap = (DL.ring_cap > 0) ? DL.ring_cap : DL.window;
                max_win = (std::max)(max_win, (std::min)(total, dl_cap));
            }
            tap_win   = (std::min)(total, max_win);
            tap_start = total - tap_win;
            if (tap_win > 0) {
                const size_t tap_bytes = static_cast<size_t>(tap_win) * static_cast<size_t>(n_taps) *
                                         static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
                if (cudaHostAlloc(&tap_guard.ptr, tap_bytes, cudaHostAllocDefault) == cudaSuccess) {
                    tap_guard.pinned = true;
                } else {
                    (void)cudaGetLastError();
                    tap_guard.ptr = static_cast<__nv_bfloat16*>(fn_aligned_host_alloc(tap_bytes, 4096));
                }
            }
        }

        // 3) Save original per-layer KV pointers so EVERY exit/throw path restores cleanly!
        std::vector<uint8_t*> saved_k4(static_cast<size_t>(n_qsa_layers_));
        std::vector<float*>   saved_sc(static_cast<size_t>(n_qsa_layers_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            saved_k4[static_cast<size_t>(q)] = qsa_kv_[static_cast<size_t>(q)].KV_pages_k4v4;
            saved_sc[static_cast<size_t>(q)] = qsa_kv_[static_cast<size_t>(q)].KV_pages_sc;
        }
        struct KvPtrRestoreGuard {
            std::vector<QsaKvLayerState>* qsa_kv;
            std::vector<uint8_t*>         k4;
            std::vector<float*>           sc;
            ~KvPtrRestoreGuard() noexcept {
                for (size_t q = 0; q < k4.size(); ++q) {
                    (*qsa_kv)[q].KV_pages_k4v4 = k4[q];
                    (*qsa_kv)[q].KV_pages_sc   = sc[q];
                }
            }
        } kv_restore{&qsa_kv_, std::move(saved_k4), std::move(saved_sc)};

        cudaEvent_t ev_pass_flush = nullptr;
        OPTC_CK(cudaEventCreateWithFlags(&ev_pass_flush, cudaEventDisableTiming));
        struct EventGuard {
            cudaEvent_t ev;
            ~EventGuard() noexcept { if (ev) (void)cudaEventDestroy(ev); }
        } ev_guard{ev_pass_flush};

        std::vector<int32_t> pos_buf(static_cast<size_t>(prefill_chunk_));
        int32_t last_tok = 0;

        // Declared AFTER all resource guards/buffers so reverse-destruction order syncs BOTH streams first!
        cudaStream_t st_io = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get());
        ActivePrefillLenGuard sparse_len_guard(this, (active_prefill_prompt_len_ > 0) ? active_prefill_prompt_len_ : total);
        struct StreamSyncGuard {
            cudaStream_t main_st = nullptr;
            cudaStream_t io_st   = nullptr;
            ~StreamSyncGuard() noexcept {
                if (main_st) (void)cudaStreamSynchronize(main_st);
                if (io_st && io_st != main_st) (void)cudaStreamSynchronize(io_st);
            }
        } stream_sync_guard{st_main_, st_io};

        for (int p = 0; p < n_passes; ++p) {
            const int  q_beg         = p * width;
            const int  q_end         = (std::min)(n_qsa_layers_, q_beg + width);
            const int  l_beg         = q_beg * 4;
            const int  l_end         = q_end * 4;
            const bool is_first_pass = (p == 0);
            const bool is_last_pass  = (p == n_passes - 1);

            // Give 100% of active GPU pool (Hot-LRU or Transient-VRAM) to `[q_beg .. q_end - 1]` QSA layers!
            for (int qi = q_beg; qi < q_end; ++qi) {
                const size_t local_q = static_cast<size_t>(qi - q_beg);
                qsa_kv_[static_cast<size_t>(qi)].KV_pages_k4v4 =
                    active_k4_pool + local_q * static_cast<size_t>(group_pages) * page_k4_bytes;
                qsa_kv_[static_cast<size_t>(qi)].KV_pages_sc = (active_sc_pool != nullptr)
                    ? (active_sc_pool + local_q * static_cast<size_t>(group_pages) * page_sc_floats)
                    : nullptr;
            }

            std::vector<int> pass_tap_slots;
            if (drafter_enabled_ && tap_guard.ptr != nullptr) {
                for (int l = l_beg; l < l_end; ++l) {
                    const int ts = tap_slot_for_layer_[static_cast<size_t>(l)];
                    if (ts >= 0) pass_tap_slots.push_back(ts);
                }
            }

            int flushed_blk_end = 0;
            for (int off = 0; off < total; off += prefill_chunk_) {
                const int  len           = (std::min)(prefill_chunk_, total - off);
                const bool is_last_chunk = (off + len >= total);
                const bool want_logits   = is_last_pass && is_last_chunk && compute_final_logits;
                for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = off + i;

                OPTC_CK(cudaMemcpyAsync(
                    d_pos_ids_, pos_buf.data(), static_cast<size_t>(len) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st_main_));

                const size_t chunk_res_bytes = static_cast<size_t>(len) * res_row_elems * sizeof(__nv_bfloat16);
                if (is_first_pass) {
                    // Only Pass 0 runs Embed + Layer 1 Direct-NVMe ng3 PLE (`ple_layer_idx_ == 1`)!
                    prefetch_ple_host_tokens(ids_ptr + off, len, ple_hist_, st_main_);
                    for (int i = 0; i < len; ++i) advance_ple_hist(ple_hist_, ids_ptr[off + i]);
                    OPTC_CK(cudaMemcpyAsync(
                        d_tok_in_, ids_ptr + off, static_cast<size_t>(len) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st_main_));
                } else if (!res_guard.pinned && bounce_guard.pinned) {
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    std::memcpy(bounce_guard.ptr, res_guard.ptr + static_cast<size_t>(off) * res_row_elems, chunk_res_bytes);
                    OPTC_CK(cudaMemcpyAsync(d_x_hc4_, bounce_guard.ptr, chunk_res_bytes, cudaMemcpyHostToDevice, st_main_));
                } else {
                    OPTC_CK(cudaMemcpyAsync(
                        d_x_hc4_, res_guard.ptr + static_cast<size_t>(off) * res_row_elems,
                        chunk_res_bytes, cudaMemcpyHostToDevice, st_main_));
                }

                const bool chunk_capture_taps = !pass_tap_slots.empty() && (off + len > tap_start);
                forward_target(
                    len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                    /*capture_taps=*/chunk_capture_taps, st_main_, /*prefill_kv_len=*/off + len,
                    /*compute_logits=*/want_logits, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false,
                    /*idx_cond_handles=*/nullptr, /*pending_idx_ifs=*/nullptr,
                    /*wait_direct_ple=*/false, /*allow_stride_skip=*/false,
                    /*layer_beg=*/l_beg, /*layer_end=*/l_end,
                    /*bypass_cold_kv=*/true, /*skip_embed=*/!is_first_pass);

                if (!is_last_pass) {
                    if (!res_guard.pinned && bounce_guard.pinned) {
                        OPTC_CK(cudaMemcpyAsync(bounce_guard.ptr, d_x_hc4_, chunk_res_bytes, cudaMemcpyDeviceToHost, st_main_));
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        std::memcpy(res_guard.ptr + static_cast<size_t>(off) * res_row_elems, bounce_guard.ptr, chunk_res_bytes);
                    } else {
                        OPTC_CK(cudaMemcpyAsync(
                            res_guard.ptr + static_cast<size_t>(off) * res_row_elems, d_x_hc4_,
                            chunk_res_bytes, cudaMemcpyDeviceToHost, st_main_));
                    }
                }

                if (chunk_capture_taps) {
                    const int ov_beg = (std::max)(0, tap_start - off);
                    const int ov_cnt = len - ov_beg;
                    const size_t pitch_b = static_cast<size_t>(n_taps) * static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
                    const size_t row_b   = static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
                    for (int ts : pass_tap_slots) {
                        const __nv_bfloat16* src = d_tap_buf_ +
                            (static_cast<size_t>(ov_beg) * static_cast<size_t>(n_taps) + static_cast<size_t>(ts)) * static_cast<size_t>(H_);
                        __nv_bfloat16* dst = tap_guard.ptr +
                            (static_cast<size_t>(off + ov_beg - tap_start) * static_cast<size_t>(n_taps) + static_cast<size_t>(ts)) * static_cast<size_t>(H_);
                        OPTC_CK(cudaMemcpy2DAsync(
                            dst, pitch_b, src, pitch_b, row_b, static_cast<size_t>(ov_cnt),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                }

                // Flush newly-finalized history K4V4 blocks (strictly older than the rolling FP16 tail!)
                // asynchronously to Host-RAM UVA on `st_io` while per-layer `K_tail`/`V_tail` stay intact!
                const int cur_end_pos = off + len;
                int ready_blk_end = 0;
                if (tail_pages_ > 0) {
                    const int cur_last_lp    = (cur_end_pos - 1) >> 9;
                    const int cur_hist_pages = (std::max)(0, cur_last_lp - tail_pages_ + 1);
                    ready_blk_end = cur_hist_pages * 128;
                } else {
                    ready_blk_end = is_last_chunk ? prompt_blks : (cur_end_pos >> 2);
                }
                const int max_uva_blks = fn_launch::cold_kv_v2_max_blocks(cold_kv_v2_.get());
                if (max_uva_blks > 0 && ready_blk_end > max_uva_blks) {
                    ready_blk_end = max_uva_blks;
                }
                if (ready_blk_end > flushed_blk_end) {
                    cudaStream_t flush_st = (st_io != nullptr) ? st_io : st_main_;
                    if (flush_st != st_main_) {
                        OPTC_CK(cudaEventRecord(ev_pass_flush, st_main_));
                        OPTC_CK(cudaStreamWaitEvent(flush_st, ev_pass_flush, 0));
                    }
                    for (int qi = q_beg; qi < q_end; ++qi) {
                        const auto& kv = qsa_kv_[static_cast<size_t>(qi)];
                        fn_launch::cold_kv_v2_flush_linear_k4v4_to_uva(
                            kv.KV_pages_k4v4, kv.KV_pages_sc,
                            fn_launch::cold_kv_v2_d_host_kv_uva(cold_kv_v2_.get(), qi),
                            fn_launch::cold_kv_v2_d_host_sc_uva(cold_kv_v2_.get(), qi),
                            flushed_blk_end, ready_blk_end, qsa_hkv_, flush_st);
                    }
                    flushed_blk_end = ready_blk_end;
                }

                if (want_logits) {
                    if (hydra_enabled_) {
                        extract_hydra_h0_locked(len - 1, prefill_chunk_, st_main_);
                    }
                    fn_launch::sample_logits(
                        d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (len - 1),
                        d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr, 1, V_, greedy, st_main_);
                    OPTC_CK(cudaMemcpyAsync(&last_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                } else if (total > 65536 && (((off + len) & 16383) < prefill_chunk_)) {
                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    wddm_safe_wait_event(ev_done_);
                }
            }

            // Wait for all async Host-RAM UVA flushes of Pass `p` before recycling GPU pool for Pass `p + 1`!
            if (st_io != nullptr) {
                OPTC_CK(cudaStreamSynchronize(st_io));
            }
            OPTC_CK(cudaStreamSynchronize(st_main_));

            // Reset GPU Hot-LRU directory for `[q_beg .. q_end - 1]` (all history blocks cleanly committed in UVA, 0 dirty!)
            for (int qi = q_beg; qi < q_end; ++qi) {
                fn_launch::cold_kv_v2_reset_layer(cold_kv_v2_.get(), qi, st_main_);
            }
        }

        // Ingest collected DFlash-2 context taps cleanly into drafter KV rings (if drafter attached)
        if (drafter_enabled_ && tap_guard.ptr != nullptr && tap_win > 0) {
            const size_t row_elems = static_cast<size_t>(n_taps) * static_cast<size_t>(H_);
            for (int t_off = 0; t_off < tap_win; t_off += prefill_chunk_) {
                const int t_len = (std::min)(prefill_chunk_, tap_win - t_off);
                for (int i = 0; i < t_len; ++i) pos_buf[static_cast<size_t>(i)] = tap_start + t_off + i;
                OPTC_CK(cudaMemcpyAsync(
                    d_pos_ids_, pos_buf.data(), static_cast<size_t>(t_len) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(
                    d_tap_buf_, tap_guard.ptr + static_cast<size_t>(t_off) * row_elems,
                    static_cast<size_t>(t_len) * row_elems * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, st_main_));
                dflash2_ingest_ctx_kv(t_len, d_pos_ids_, st_main_);
            }
        }

        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(int32_t), st_main_));
        }
        OPTC_CK(cudaStreamSynchronize(st_main_));

        if (vram_append_tokens_.empty()) {
            vram_append_tokens_.assign(ids_ptr, ids_ptr + total);
        } else {
            vram_append_tokens_.clear();
        }
        cur_pos_ = total;
        last_layer_prefill_passes_    = n_passes;
        last_layer_prefill_width_     = width;
        last_layer_prefill_readbacks_ = 0ULL;
        return last_tok;
    }

    int32_t prefill_sequence_locked(
        const int32_t* ids_ptr,
        int total,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen,
        bool compute_final_logits = true
    ) {
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));

        // Track D3b (`A7-v2`) + Wave F4: Auto-route to Row-Major Layer-Grouped Prefill (`layer_prefill`)
        // when Cold-KV v2 is active at `cur_pos_ == 0` (either pooled Hot-LRU or transient-VRAM for 1M!).
        ActivePrefillLenGuard sparse_len_guard(this, cur_pos_ + total);
        if (should_use_layer_prefill(total)) {
            hydra_.invalidate_h0();
            const int32_t lg_tok = prefill_tokens_layer_grouped_locked(
                ids_ptr, total, sp, greedy, use_pen, compute_final_logits);
            if (lg_tok != -2147483647) {
                log_sparse_pp_stats_if_enabled();
                return lg_tok;
            }
        }
        if (cur_pos_ == 0) {
            last_layer_prefill_passes_    = 1;
            last_layer_prefill_width_     = n_qsa_layers_;
            last_layer_prefill_readbacks_ = 0ULL;
        }

        int32_t last_tok = 0;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave F2: Bucketed CUDA Graph replay for small-T suffixes (`1 < total <= 64`, Warm 16K + `<think>` tail!)
        // Reuses pre-warmed `ensure_sam_graph(bucket in {8,16,32,64})` (`is_spec_verify=true`: GDN/PLE read-only!)
        // followed by exact-`total` `launch_spec_commit_linear` + exact-`total` DFlash-2 ingest -> ZERO state corruption,
        // ZERO eager WDDM gaps (`-5.29 ms` on Warm 16K!), and ZERO first-hit `cudaGraphInstantiate` stall!
        if (!tiered_moe_enabled_ && total > 1 && total <= fn_launch::kMaxSpecCap && compute_final_logits &&
            fn_short_pf_graphs_enabled() && fn_sam_graphs_enabled()) {
            const int bucket = choose_sam_bucket(total);
            if (bucket >= 0) {
                const int T_b = sam_bucket_size(bucket);
                if (cur_pos_ + T_b <= max_ctx_) {
                    ensure_vmm_kv_committed_for_len_locked(cur_pos_ + T_b);
                    int32_t toks[fn_launch::kMaxSpecCap];
                    int32_t poss[fn_launch::kMaxSpecCap];
                    for (int i = 0; i < total; ++i) {
                        toks[i] = ids_ptr[i];
                        poss[i] = cur_pos_ + i;
                    }
                    for (int i = total; i < T_b; ++i) {
                        toks[i] = ids_ptr[total - 1];
                        poss[i] = cur_pos_ + i;
                    }

                    const bool direct_ple = submit_async_ple_direct_locked(toks, total, ple_hist_, st_main_, T_b);
                    if (!direct_ple) {
                        prefetch_ple_host_tokens(toks, total, ple_hist_, st_main_, T_b);
                    }
                    for (int i = 0; i < total; ++i) advance_ple_hist(ple_hist_, ids_ptr[i]);

                    OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                    h_mapped_io_->out_tok[total - 1] = -1;

                    cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
                    OPTC_CK(cudaGraphLaunch(exec, st_main_));

                    // Keep `d_logits_[0..V_-1]` holding the final real token's logits for VRAM/host snapshots!
                    OPTC_CK(cudaMemcpyAsync(
                        d_logits_,
                        d_logits_ + static_cast<size_t>(total - 1) * V_,
                        static_cast<size_t>(V_) * sizeof(float),
                        cudaMemcpyDeviceToDevice, st_main_));

                    if (drafter_enabled_) {
                        dflash2_ingest_ctx_kv(total, d_pos_ids_, st_main_);
                    }
                    if (hydra_enabled_) {
                        extract_hydra_h0_locked(total - 1, fn_launch::kMaxSpecCap, st_main_);
                    }
                    launch_spec_commit_linear(nullptr, total, nullptr, cur_pos_ + total, st_main_);

                    if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
                        vram_append_tokens_.insert(vram_append_tokens_.end(), ids_ptr, ids_ptr + total);
                    } else {
                        vram_append_tokens_.clear();
                    }
                    cur_pos_ += total;

                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    fn_wddm_safe_wait(ev_done_);
                    return h_mapped_io_->out_tok[total - 1];
                }
            }
        }

        // Exact-T cached graph fallback for `T == 1` or `!compute_final_logits` small chunks (`T <= 32`)
        const bool use_short_pf_gr = (!tiered_moe_enabled_ && total > 0 && total <= 32 && fn_short_pf_graphs_enabled()) &&
            (total <= 8 || (++short_pf_seen_counts_[static_cast<size_t>(total)] >= 2));
        if (use_short_pf_gr) {
            ensure_vmm_kv_committed_for_len_locked(cur_pos_ + total);
            int32_t pos_buf[32];
            for (int i = 0; i < total; ++i) pos_buf[i] = cur_pos_ + i;

            const bool direct_ple = compute_final_logits &&
                submit_async_ple_direct_locked(ids_ptr, total, ple_hist_, st_main_);
            if (!direct_ple) {
                prefetch_ple_host_tokens(ids_ptr, total, ple_hist_, st_main_);
            }
            for (int i = 0; i < total; ++i) advance_ple_hist(ple_hist_, ids_ptr[i]);

            OPTC_CK(cudaMemcpyAsync(d_tok_in_, ids_ptr, static_cast<size_t>(total) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf, static_cast<size_t>(total) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            if (compute_final_logits) h_mapped_io_->out_tok[0] = -1;

            if (drafter_enabled_) {
                fence_pending_dflash_restore_on_main_locked();
            }
            cudaGraphExec_t exec = ensure_short_pf_graph(total, compute_final_logits, greedy);
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
            if (hydra_enabled_) {
                if (compute_final_logits) {
                    extract_hydra_h0_locked(total - 1, fn_launch::kMaxSpecCap, st_main_);
                } else {
                    hydra_.invalidate_h0();
                }
            }

            if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
                vram_append_tokens_.insert(vram_append_tokens_.end(), ids_ptr, ids_ptr + total);
            } else {
                vram_append_tokens_.clear();
            }
            cur_pos_ += total;

            if (compute_final_logits) {
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                fn_wddm_safe_wait(ev_done_);
                last_tok = h_mapped_io_->out_tok[0];
            }
            return last_tok;
        }
#endif

        ensure_vmm_kv_committed_for_len_locked(cur_pos_ + total);
        std::vector<int32_t> pos_buf(static_cast<size_t>(prefill_chunk_));

        for (int off = 0; off < total; off += prefill_chunk_) {
            const int len = (std::min)(prefill_chunk_, total - off);
            const bool is_last = (off + len >= total);
            const bool want_logits = is_last && compute_final_logits;
            for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = cur_pos_ + i;

            prefetch_ple_host_tokens(ids_ptr + off, len, ple_hist_, st_main_);
            for (int i = 0; i < len; ++i) advance_ple_hist(ple_hist_, ids_ptr[off + i]);

            OPTC_CK(cudaMemcpyAsync(d_tok_in_, ids_ptr + off, static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(), static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

            forward_target(len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/cur_pos_ + len,
                           /*compute_logits=*/want_logits, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false);
            if (drafter_enabled_) {
                dflash2_ingest_ctx_kv(len, d_pos_ids_, st_main_);
            }
            if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
                vram_append_tokens_.insert(vram_append_tokens_.end(), ids_ptr + off, ids_ptr + off + len);
            } else {
                vram_append_tokens_.clear();
            }
            cur_pos_ += len;

            if (want_logits) {
                if (hydra_enabled_) {
                    extract_hydra_h0_locked(len - 1, prefill_chunk_, st_main_);
                }
                fn_launch::sample_logits(
                    d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (len - 1),
                    d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr, 1, V_, greedy, st_main_);
                OPTC_CK(cudaMemcpyAsync(&last_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
        }
        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        log_sparse_pp_stats_if_enabled();
        return last_tok;
    }

    int32_t prefill_with_multiturn_snap_locked(
        const std::vector<int32_t>& prompt_ids,
        int start_off,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen,
        bool& did_snap_out
    ) {
        did_snap_out = false;
        has_deferred_snap_ = false;
        const int prompt_n = static_cast<int>(prompt_ids.size());
        int snap_split = prompt_n;
        if (prompt_n >= 256 && think_start_tok_ >= 0) {
            const int scan_lo = (std::max)(start_off + 1, prompt_n - 8);
            for (int i = prompt_n - 1; i >= scan_lo; --i) {
                if (prompt_ids[static_cast<size_t>(i)] == think_start_tok_) {
                    snap_split = i;
                    break;
                }
            }
        }
        if (snap_split > start_off && snap_split < prompt_n && (snap_split - start_off) >= 64) {
            (void)prefill_sequence_locked(
                prompt_ids.data() + start_off, snap_split - start_off, sp, greedy, use_pen,
                /*compute_final_logits=*/false);
            std::vector<int32_t> pref_cut(prompt_ids.begin(), prompt_ids.begin() + snap_split);
            if (!vram_ckpt_.allocated) {
                maybe_reallocate_vram_checkpoint_for_solo_locked();
            }
            if (vram_ckpt_.allocated) {
                // Wave F1 Lever 6: Save ONLY 0.1 ms D2D VRAM checkpoint now; defer host D2H until AFTER t_pf1!
                save_vram_checkpoint_locked(pref_cut, /*greedy_tok=*/0, /*has_greedy=*/false, /*save_logits=*/false, live_steering_salt_);
                deferred_snap_tokens_ = std::move(pref_cut);
                has_deferred_snap_    = true;
            } else {
                start_async_prefix_snapshot_locked(pref_cut, /*first_tok=*/0, /*has_greedy=*/false, /*from_vram_ckpt=*/false, live_steering_salt_);
            }
            did_snap_out = true;
            return prefill_sequence_locked(
                prompt_ids.data() + snap_split, prompt_n - snap_split, sp, greedy, use_pen,
                /*compute_final_logits=*/true);
        }
        return prefill_sequence_locked(
            prompt_ids.data() + start_off, prompt_n - start_off, sp, greedy, use_pen,
            /*compute_final_logits=*/true);
    }

    int32_t prefill_sequence_locked(
        const std::vector<int32_t>& ids,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        return prefill_sequence_locked(ids.data(), static_cast<int>(ids.size()), sp, greedy, use_pen);
    }

    void ensure_gpu_logprobs_scratch_locked() {
        if (d_lp_out_ != nullptr) return;
        constexpr size_t kN = static_cast<size_t>(kGpuLogprobsMaxRows);
        try {
            OPTC_CK(cudaMalloc(&d_lp_out_, kN * sizeof(GpuTokenLogprobPod)));
            OPTC_CK(cudaHostAlloc(&h_lp_out_pinned_, kN * sizeof(GpuTokenLogprobPod), cudaHostAllocDefault));
            OPTC_CK(cudaMalloc(&d_lp_row_idx_, kN * sizeof(int32_t)));
            OPTC_CK(cudaHostAlloc(&h_lp_row_idx_pinned_, kN * sizeof(int32_t), cudaHostAllocDefault));
            OPTC_CK(cudaMalloc(&d_lp_chosen_, kN * sizeof(int32_t)));
            OPTC_CK(cudaHostAlloc(&h_lp_chosen_pinned_, kN * sizeof(int32_t), cudaHostAllocDefault));
            OPTC_CK(cudaMalloc(&d_lp_top_ks_, kN * sizeof(int32_t)));
            OPTC_CK(cudaHostAlloc(&h_lp_top_ks_pinned_, kN * sizeof(int32_t), cudaHostAllocDefault));
        } catch (...) {
            free_gpu_logprobs_scratch();
            throw;
        }
    }

    void ensure_gpu_logprobs_raw_stash_locked(int n_rows) {
        if (n_rows <= d_lp_raw_logits_rows_) return;
        const int cap = (std::min)(kGpuLogprobsMaxRows, (std::max)(n_rows, 1));
        if (d_lp_raw_logits_ != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
            cudaFree(d_lp_raw_logits_);
            d_lp_raw_logits_      = nullptr;
            d_lp_raw_logits_rows_ = 0;
        }
        OPTC_CK(cudaMalloc(&d_lp_raw_logits_, static_cast<size_t>(cap) * static_cast<size_t>(V_) * sizeof(float)));
        d_lp_raw_logits_rows_ = cap;
    }

    void free_gpu_logprobs_scratch() noexcept {
        if (d_lp_out_)            { cudaFree(d_lp_out_);                d_lp_out_ = nullptr; }
        if (h_lp_out_pinned_)     { cudaFreeHost(h_lp_out_pinned_);     h_lp_out_pinned_ = nullptr; }
        if (d_lp_row_idx_)        { cudaFree(d_lp_row_idx_);            d_lp_row_idx_ = nullptr; }
        if (h_lp_row_idx_pinned_) { cudaFreeHost(h_lp_row_idx_pinned_); h_lp_row_idx_pinned_ = nullptr; }
        if (d_lp_chosen_)         { cudaFree(d_lp_chosen_);             d_lp_chosen_ = nullptr; }
        if (h_lp_chosen_pinned_)  { cudaFreeHost(h_lp_chosen_pinned_);  h_lp_chosen_pinned_ = nullptr; }
        if (d_lp_top_ks_)         { cudaFree(d_lp_top_ks_);             d_lp_top_ks_ = nullptr; }
        if (h_lp_top_ks_pinned_)  { cudaFreeHost(h_lp_top_ks_pinned_);  h_lp_top_ks_pinned_ = nullptr; }
        if (d_lp_raw_logits_)     { cudaFree(d_lp_raw_logits_);         d_lp_raw_logits_ = nullptr; }
        d_lp_raw_logits_rows_ = 0;
    }

    void extract_solo_gpu_logprobs_locked(
        int n_rows,
        int top_k,
        const int32_t* d_row_indices,
        const int32_t* d_chosen_ids,
        const int32_t* h_chosen_ids = nullptr
    ) {
        if (n_rows <= 0 || d_logits_ == nullptr) return;
        const int n = (std::min)(n_rows, kGpuLogprobsMaxRows);
        const int k = (std::max)(0, (std::min)(top_k, kMaxTopLogprobs));
        ensure_gpu_logprobs_scratch_locked();
        const int32_t* chosen_dev = d_chosen_ids;
        if (h_chosen_ids != nullptr) {
            std::memcpy(h_lp_chosen_pinned_, h_chosen_ids, static_cast<size_t>(n) * sizeof(int32_t));
            OPTC_CK(cudaMemcpyAsync(
                d_lp_chosen_, h_lp_chosen_pinned_,
                static_cast<size_t>(n) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st_main_));
            chosen_dev = d_lp_chosen_;
        }
        fn_launch::gpu_top_logprobs(
            d_logits_, d_row_indices, chosen_dev, nullptr, d_lp_out_,
            n, V_, static_cast<size_t>(V_), k, st_main_);
        OPTC_CK(cudaMemcpyAsync(
            h_lp_out_pinned_, d_lp_out_,
            static_cast<size_t>(n) * sizeof(GpuTokenLogprobPod),
            cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
    }

    int32_t decode_step_t1_graphed_locked(
        int32_t in_tok,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen,
        int logprobs_top_k = -1,
        GpuTokenLogprobPod* out_logprob = nullptr
    ) {
        ensure_vmm_kv_committed_for_len_locked(cur_pos_ + 1);
        if (!tiered_moe_enabled_) {
            ensure_decode_graph(greedy);
        }
        const bool want_lp = (logprobs_top_k >= 0 && out_logprob != nullptr && d_logits_ != nullptr);
        if (want_lp) {
            ensure_gpu_logprobs_scratch_locked();
        }
        const int32_t pos = cur_pos_;
        prefetch_ple_host_tokens(&in_tok, 1, ple_hist_, st_main_);
        advance_ple_hist(ple_hist_, in_tok);

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        if (use_pen != 0) {
            fn_launch::record_tokens(d_tok_in_, d_token_counts_, 1, V_, st_main_);
        }

        volatile int32_t* out_slot = &h_mapped_io_->out_tok[0];
        *out_slot = -1;
        if (tiered_moe_enabled_) {
            forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false,
                           nullptr, nullptr, /*wait_direct_ple=*/false, /*allow_stride_skip=*/true);
            if (drafter_enabled_) dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);
            fn_launch::sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                /*T=*/1, V_, greedy, st_main_);
            if (kv_retrieve_stride_ > 1 && d_stride_step_ != nullptr) {
                fn_launch::deepselect_v2_advance_step(d_stride_step_, st_main_, 1);
            }
        } else {
            OPTC_CK(cudaGraphLaunch(greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_, st_main_));
        }
        if (hydra_enabled_) {
            extract_hydra_h0_locked(0, prefill_chunk_, st_main_);
        }
        if (want_lp) {
            const int eff_k = (std::max)(0, (std::min)(logprobs_top_k, kMaxTopLogprobs));
            fn_launch::gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                1, V_, static_cast<size_t>(V_), eff_k, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_, sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
        if (want_lp) {
            *out_logprob = h_lp_out_pinned_[0];
        }
        if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
            vram_append_tokens_.push_back(in_tok);
        } else {
            vram_append_tokens_.clear();
        }
        cur_pos_ += 1;
        return *out_slot;
    }

    // Eager T=1 constrained decode step used ONLY when `req.response_format.active() == true` (0% impact on normal solo!).
    int32_t decode_step_t1_masked_locked(
        int32_t in_tok,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen,
        JsonSchemaFsm& fsm,
        int logprobs_top_k = -1,
        GpuTokenLogprobPod* out_logprob = nullptr
    ) {
        ensure_vmm_kv_committed_for_len_locked(cur_pos_ + 1);
        const bool want_lp = (logprobs_top_k >= 0 && out_logprob != nullptr && d_logits_ != nullptr);
        if (want_lp) {
            ensure_gpu_logprobs_scratch_locked();
        }
        const int32_t pos = cur_pos_;
        prefetch_ple_host_tokens(&in_tok, 1, ple_hist_, st_main_);
        advance_ple_hist(ple_hist_, in_tok);

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        if (use_pen != 0) {
            fn_launch::record_tokens(d_tok_in_, d_token_counts_, 1, V_, st_main_);
        }

        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true);
        hydra_.invalidate_h0();
        if (drafter_enabled_) dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);

        if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(fsm, V_, st_main_)) {
            fn_launch::apply_token_bitmask(d_logits_, d_mask, V_, st_main_);
        }

        volatile int32_t* out_slot = &h_mapped_io_->out_tok[0];
        *out_slot = -1;
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            /*T=*/1, V_, greedy, st_main_);
        if (kv_retrieve_stride_ > 1 && d_stride_step_ != nullptr) {
            fn_launch::deepselect_v2_advance_step(d_stride_step_, st_main_, 1);
        }
        if (want_lp) {
            const int eff_k = (std::max)(0, (std::min)(logprobs_top_k, kMaxTopLogprobs));
            fn_launch::gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                1, V_, static_cast<size_t>(V_), eff_k, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_, sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
        if (want_lp) {
            *out_logprob = h_lp_out_pinned_[0];
        }
        if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
            vram_append_tokens_.push_back(in_tok);
        } else {
            vram_append_tokens_.clear();
        }
        cur_pos_ += 1;
        return *out_slot;
    }

    // SessionSam K<=63 Burst Verification (`TVD = 0` exact for greedy & lossless sampled!)
    // Wave F1 Lever 7: Bucketed CUDA Graphs (`T_bucket in {8, 16, 32, 64}`) + WY-TC GDN + decode_t32/t64 + async PLE!
    int sam_verify_burst_locked(
        int32_t anchor,
        const int32_t* draft_cands,
        int K,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t* out_emitted, // [K + 1]
        int& out_accepted,
        int logprobs_top_k = -1,
        GpuTokenLogprobPod* out_logprobs = nullptr // [K + 1] when logprobs_top_k >= 0
    ) {
        const int T = K + 1;
        int32_t toks[fn_launch::kMaxSpecCap];
        int32_t poss[fn_launch::kMaxSpecCap];
        toks[0] = anchor;
        for (int i = 0; i < K; ++i) toks[1 + i] = draft_cands[i];
        for (int i = 0; i < T; ++i) poss[i] = cur_pos_ + i;

        const int32_t zpen = 0;
        bool ran_graphed = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int bucket = (!tiered_moe_enabled_ && fn_sam_graphs_enabled()) ? choose_sam_bucket(T) : -1;
        if (bucket >= 0) {
            const int T_b = sam_bucket_size(bucket);
            if (cur_pos_ + T_b <= max_ctx_) {
                ensure_vmm_kv_committed_for_len_locked(cur_pos_ + T_b);
                for (int i = T; i < T_b; ++i) {
                    toks[i] = toks[T - 1];
                    poss[i] = cur_pos_ + i;
                }
                // PR #64 FN-2: Kick off direct async PLE BEFORE H2D parameter copies so NVMe fetch overlaps
                // `d_sp_`/`d_use_pen_`/`d_tok_in_`/`d_pos_ids_` H2D + embed + Layer 0!
                bool direct_ple = false;
                if (fn_ple_early_publish_enabled()) {
                    direct_ple = submit_async_ple_direct_locked(toks, T, ple_hist_, st_main_, T_b);
                }
                OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));
                if (!fn_ple_early_publish_enabled()) {
                    direct_ple = submit_async_ple_direct_locked(toks, T, ple_hist_, st_main_, T_b);
                }
                if (!direct_ple) {
                    prefetch_ple_host_tokens(toks, T, ple_hist_, st_main_, T_b);
                }
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
                OPTC_CK(cudaGraphLaunch(exec, st_main_));
                ran_graphed = true;
            }
        }
#endif
        if (!ran_graphed) {
            OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));
            ensure_vmm_kv_committed_for_len_locked(cur_pos_ + T);
            prefetch_ple_host_tokens(toks, T, ple_hist_, st_main_);
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            forward_target(T, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false);
            fn_launch::sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                T, V_, greedy, st_main_);
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);

        int accepted = 0;
        bool hit_eos_sam = false;
        for (int i = 0; i < K; ++i) {
            const int32_t pt = h_mapped_io_->out_tok[i];
            out_emitted[i] = pt;
            if (is_eos_token(pt)) {
                hit_eos_sam = true;
                break;
            }
            if (pt == draft_cands[i]) {
                accepted += 1;
            } else {
                break;
            }
        }
        const int n_commit = accepted + 1;
        if (!hit_eos_sam) {
            out_emitted[accepted] = h_mapped_io_->out_tok[accepted];
        }
        out_accepted = accepted;

        const bool want_lp = (logprobs_top_k >= 0 && out_logprobs != nullptr && d_logits_ != nullptr);
        if (want_lp) {
            ensure_gpu_logprobs_scratch_locked();
            const int eff_k = (std::max)(0, (std::min)(logprobs_top_k, kMaxTopLogprobs));
            fn_launch::gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                n_commit, V_, static_cast<size_t>(V_), eff_k, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_,
                static_cast<size_t>(n_commit) * sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
        }

        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(n_commit, d_pos_ids_, st_main_);
        }
        if (hydra_enabled_) {
            extract_hydra_h0_locked(accepted, fn_launch::kMaxSpecCap, st_main_);
        }
        launch_spec_commit_linear(nullptr, n_commit, nullptr, cur_pos_ + n_commit, st_main_);
        if (want_lp) {
            OPTC_CK(cudaEventRecord(ev_done_, st_main_));
            fn_wddm_safe_wait(ev_done_);
            std::memcpy(out_logprobs, h_lp_out_pinned_, static_cast<size_t>(n_commit) * sizeof(GpuTokenLogprobPod));
        } else if (hydra_enabled_ && fn_hydra_overlap_enabled()) {
            // OP-1/3: Flush WDDM command queue immediately so `extract_hc4_mean_row_bf16` + `ev_hydra_h0_`
            // + `launch_spec_commit_linear` start on GPU right away while host runs `emit_token` and overlaps Hydra!
            (void)cudaStreamQuery(st_main_);
        }
        if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
            vram_append_tokens_.insert(vram_append_tokens_.end(), toks, toks + n_commit);
        } else {
            vram_append_tokens_.clear();
        }
        for (int c = 0; c < n_commit; ++c) advance_ple_hist(ple_hist_, toks[c]);
        cur_pos_ += n_commit;
        return n_commit;
    }

    int draft_dflash2_linear_to_host_locked(
        int32_t anchor,
        int pos,
        int32_t* out_drafts,
        int max_k,
        std::vector<int32_t>& out_cand_ids,
        int& out_top_k
    ) {
        out_cand_ids.clear();
        out_top_k = 0;
        if (!drafter_enabled_ || dflash_cfg_.block_size < 2 || max_k <= 0) return 0;
        const int B_draft = dflash_cfg_.block_size;
        const int S = B_draft - 1;
        const int k_out = (std::min)(S, max_k);
        const int K_sel = (std::min)(dflash_cfg_.selector_top_k, 32);
        OPTC_CK(cudaMemcpyAsync(d_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_anchor_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        dflash2_run_draft_block(
            B_draft, 0.0f, 0ULL, nullptr, nullptr, st_main_, /*is_greedy=*/true, /*force_linear=*/true);
        std::vector<int32_t> tmp_toks(static_cast<size_t>(B_draft), 0);
        OPTC_CK(cudaMemcpyAsync(
            tmp_toks.data(), d_draft_out_tok_, static_cast<size_t>(B_draft) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, st_main_));
        if (d_sel_cand_ids_ != nullptr && K_sel > 0) {
            out_cand_ids.resize(static_cast<size_t>(S) * static_cast<size_t>(K_sel), 0);
            OPTC_CK(cudaMemcpyAsync(
                out_cand_ids.data(), d_sel_cand_ids_,
                out_cand_ids.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost, st_main_));
            out_top_k = K_sel;
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
        for (int i = 0; i < k_out; ++i) {
            int32_t dt = tmp_toks[static_cast<size_t>(1 + i)];
            if (dt < 0 || dt >= V_) dt = 0;
            out_drafts[i] = dt;
        }
        return k_out;
    }

    // Zero-Sync Parallel Grammar-Collapsed Speculative Verification (`TVD = 0` exact for greedy & sampled!)
    int sam_verify_burst_masked_locked(
        int32_t anchor,
        const int32_t* draft_cands,
        int K,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        const JsonSchemaFsm& solo_fsm,
        const std::vector<JsonFsmSnapshot>& row_states,
        int32_t* out_emitted, // [K + 1]
        int& out_accepted,
        int logprobs_top_k = -1,
        GpuTokenLogprobPod* out_logprobs = nullptr
    ) {
        const int T = K + 1;
        int32_t toks[fn_launch::kMaxSpecCap];
        int32_t poss[fn_launch::kMaxSpecCap];
        toks[0] = anchor;
        for (int i = 0; i < K; ++i) toks[1 + i] = draft_cands[i];
        for (int i = 0; i < T; ++i) poss[i] = cur_pos_ + i;

        const int32_t zpen = 0;
        bool ran_graphed = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int bucket = (!tiered_moe_enabled_ && fn_sam_graphs_enabled()) ? choose_sam_bucket(T) : -1;
        if (bucket >= 0) {
            const int T_b = sam_bucket_size(bucket);
            if (cur_pos_ + T_b <= max_ctx_) {
                ensure_vmm_kv_committed_for_len_locked(cur_pos_ + T_b);
                for (int i = T; i < T_b; ++i) {
                    toks[i] = toks[T - 1];
                    poss[i] = cur_pos_ + i;
                }
                bool direct_ple = false;
                if (fn_ple_early_publish_enabled()) {
                    direct_ple = submit_async_ple_direct_locked(toks, T, ple_hist_, st_main_, T_b);
                }
                OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));
                if (!fn_ple_early_publish_enabled()) {
                    direct_ple = submit_async_ple_direct_locked(toks, T, ple_hist_, st_main_, T_b);
                }
                if (!direct_ple) {
                    prefetch_ple_host_tokens(toks, T, ple_hist_, st_main_, T_b);
                }
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
                OPTC_CK(cudaGraphLaunch(exec, st_main_));
                ran_graphed = true;
            }
        }
#endif
        if (!ran_graphed) {
            OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));
            ensure_vmm_kv_committed_for_len_locked(cur_pos_ + T);
            prefetch_ple_host_tokens(toks, T, ple_hist_, st_main_);
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, poss, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            forward_target(T, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false);
        }
        // Flush WDDM so target forward starts immediately on GPU while CPU computes FSM masks!
        (void)cudaStreamQuery(st_main_);

        FsmGpuMaskBuffer::BatchUpload fsm_up{};
        try {
            fsm_up = fsm_mask_buf_.upload_spec_snapshots(
                solo_fsm, row_states, V_, st_main_, static_cast<size_t>(T));
        } catch (...) {
            (void)cudaStreamSynchronize(st_main_);
            throw;
        }
        if (fsm_up.n_active_rows > 0) {
            fn_launch::apply_token_bitmask_batch(
                d_logits_, fsm_up.d_masks, T, V_,
                static_cast<size_t>(V_), fsm_up.mask_row_stride, fsm_up.d_active, st_main_);
        }
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            T, V_, greedy, st_main_);
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);

        int accepted = 0;
        bool hit_eos_sam = false;
        for (int i = 0; i < K; ++i) {
            const int32_t pt = h_mapped_io_->out_tok[i];
            out_emitted[i] = pt;
            if (is_eos_token(pt)) {
                hit_eos_sam = true;
                break;
            }
            if (pt == draft_cands[i]) {
                accepted += 1;
            } else {
                break;
            }
        }
        const int n_commit = accepted + 1;
        if (!hit_eos_sam) {
            out_emitted[accepted] = h_mapped_io_->out_tok[accepted];
        }
        out_accepted = accepted;

        const bool want_lp = (logprobs_top_k >= 0 && out_logprobs != nullptr && d_logits_ != nullptr);
        if (want_lp) {
            ensure_gpu_logprobs_scratch_locked();
            const int eff_k = (std::max)(0, (std::min)(logprobs_top_k, kMaxTopLogprobs));
            fn_launch::gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                n_commit, V_, static_cast<size_t>(V_), eff_k, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_,
                static_cast<size_t>(n_commit) * sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
        }

        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(n_commit, d_pos_ids_, st_main_);
        }
        if (hydra_enabled_) {
            hydra_.invalidate_h0();
        }
        launch_spec_commit_linear(nullptr, n_commit, nullptr, cur_pos_ + n_commit, st_main_);
        if (want_lp) {
            OPTC_CK(cudaEventRecord(ev_done_, st_main_));
            fn_wddm_safe_wait(ev_done_);
            std::memcpy(out_logprobs, h_lp_out_pinned_, static_cast<size_t>(n_commit) * sizeof(GpuTokenLogprobPod));
        }
        if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
            vram_append_tokens_.insert(vram_append_tokens_.end(), toks, toks + n_commit);
        } else {
            vram_append_tokens_.clear();
        }
        for (int c = 0; c < n_commit; ++c) advance_ple_hist(ple_hist_, toks[c]);
        cur_pos_ += n_commit;
        return n_commit;
    }

public:
    // ========================================================================
    // Section 4h: Public `generate()` (Warm LCP + SAM K=63 + DFlash-2 + WHILE)
    // ========================================================================
    GenerateStats generate(const GenerateRequest& raw_req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu_);
        bayesian_spec_.begin_new_request();
        if (d_sticky_accum_ != nullptr && sticky_router_tel_per_req_) {
            OPTC_CK(cudaMemsetAsync(d_sticky_accum_, 0, sizeof(fn_launch::Exl3StickyRouterAccumPod), st_main_));
        }
        struct RouterTelScopeFlush {
            FlashNextRunner* self;
            ~RouterTelScopeFlush() { if (self) self->flush_router_telemetry_locked(); }
        } router_tel_guard{d_sticky_accum_ != nullptr ? this : nullptr};

        GenerateRequest req = raw_req;
        if (!req.has_temperature)        req.temperature        = cfg_.default_temperature;
        if (!req.has_top_p)              req.top_p              = cfg_.default_top_p;
        if (!req.has_top_k)              req.top_k              = cfg_.default_top_k;
        if (!req.has_presence_penalty)   req.presence_penalty   = cfg_.default_presence_penalty;
        if (!req.has_frequency_penalty)  req.frequency_penalty  = cfg_.default_frequency_penalty;
        if (!req.has_repetition_penalty) req.repetition_penalty = cfg_.default_repetition_penalty;

        GenerateStats st{};
        if (!tl_loaded_ && req.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(req.thinkingless_scale) != 0.0f) {
            throw std::invalid_argument(
                "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>");
        }
        const std::string eff_reasoning = !req.reasoning_effort.empty() ? req.reasoning_effort : cfg_.reasoning_effort;
        const std::string prompt = req.use_raw_prompt
            ? req.raw_prompt
            : chat_tmpl_->format_prompt_with_options(
                  req.messages, req.enable_thinking, req.tools_json, eff_reasoning, req.preserve_thinking);
        const float req_tl_scale = resolve_thinkingless_scale(
            tl_loaded_, tl_default_scale_, tl_gate_,
            req.has_thinkingless_scale, req.thinkingless_scale,
            req.enable_thinking, req.reasoning_effort, cfg_.reasoning_effort,
            ReasoningEffortLevel::Unknown, /*treat_default_thinking_as_high=*/true);
        const uint64_t req_steering_salt = thinkingless_prefix_salt(req_tl_scale, tl_fingerprint_);
        if (tl_loaded_) {
            solo_tl_scale_ = req_tl_scale;
            OPTC_CK(cudaMemcpyAsync(d_tl_solo_scale_, &solo_tl_scale_, sizeof(float), cudaMemcpyHostToDevice, st_main_));
        }
        std::vector<int32_t> prompt_ids = tok_->encode(prompt);
        if (prompt_ids.empty()) prompt_ids.push_back(normalize_tok_id(shape_.bos_token_id));
        for (int32_t& id : prompt_ids) id = normalize_tok_id(id);

        if (static_cast<int>(prompt_ids.size()) >= max_ctx_ - 2) {
            throw std::invalid_argument(
                "Prompt length (" + std::to_string(prompt_ids.size()) +
                ") exceeds max_context (" + std::to_string(max_ctx_) + ")");
        }

        const int prompt_n = static_cast<int>(prompt_ids.size());
        st.prompt_tokens = prompt_n;
        solo_promoted_pending_ = false;

        const float raw_temp = (req.temperature < 0.0f) ? 0.0f : req.temperature;
        const int clamped_topk = (raw_temp <= 0.0f)
            ? 1 : (std::max)(1, (std::min)(req.top_k, fn_launch::kMaxTopK));
        const bool greedy = (raw_temp <= 0.0f || clamped_topk <= 1);
        const float eff_min_p = (!greedy && req.has_min_p)
            ? (std::max)(0.0f, (std::min)(0.9999f, req.min_p)) : 0.0f;
        const float eff_pres = (!greedy) ? req.presence_penalty : 0.0f;
        const float eff_freq = (!greedy) ? req.frequency_penalty : 0.0f;
        const float eff_rep  = (!greedy && req.repetition_penalty > 0.0f && req.repetition_penalty != 1.0f)
            ? req.repetition_penalty : 1.0f;
        const int32_t use_pen = (!greedy && (eff_pres != 0.0f || eff_freq != 0.0f || eff_rep != 1.0f)) ? 1 : 0;

        fn_launch::SampleParamsDevice sp{};
        sp.top_k              = greedy ? 1 : clamped_topk;
        sp.temperature        = greedy ? 0.0f : raw_temp;
        sp.top_p              = (std::max)(0.01f, (std::min)(1.0f, req.top_p));
        sp.min_p              = eff_min_p;
        sp.seed               = (req.seed != 0) ? req.seed : 0x517CC1B727220A95ULL;
        sp.presence_penalty   = eff_pres;
        sp.frequency_penalty  = eff_freq;
        sp.repetition_penalty = eff_rep;

        std::unique_ptr<JsonSchemaFsm> solo_fsm;
        if (req.response_format.active()) {
            std::string fsm_err;
            solo_fsm = create_configured_fsm(
                req.response_format, *tok_, fsm_vcache_, "flash_next_exl3",
                req.enable_thinking, req.use_raw_prompt, &fsm_err, &eos_ids_);
            if (!solo_fsm) {
                throw std::invalid_argument(
                    fsm_err.empty() ? "Invalid response_format schema" : fsm_err);
            }
        }
        const bool has_fsm = (solo_fsm != nullptr);
        const bool bypass_greedy_reuse = req.logprobs || has_fsm;

        // 1) Live-VRAM + 1-Slot VRAM Mutable Checkpoint + Pinned Host Snapshot LCP Warm Prefix Reuse
        sync_pending_snapshot_locked();
        has_deferred_snap_ = false;
        auto t_pf0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        bool need_sync = false;
        bool should_snap = false;

        const int live_len = (live_valid_ && live_steering_salt_ == req_steering_salt &&
                              static_cast<int>(live_tokens_.size()) == cur_pos_)
            ? static_cast<int>(live_tokens_.size()) : 0;
        const bool live_is_pref = (live_len > 0 && live_len <= prompt_n &&
                                   std::equal(live_tokens_.begin(), live_tokens_.end(), prompt_ids.begin()));
        const bool live_exact_ok = live_is_pref && (live_len == prompt_n) &&
                                   ((!bypass_greedy_reuse && greedy && use_pen == 0 && live_has_next_tok_) || live_has_logits_);
        int eff_live_len = (live_is_pref && (live_len < prompt_n || live_exact_ok)) ? live_len : 0;

        // Check 1-Slot VRAM Mutable Checkpoint (`< 0.15 ms` D2D restore when live VRAM append-only pages are intact!)
        const bool vckpt_is_pref = vram_ckpt_.valid && vram_ckpt_.steering_salt == req_steering_salt &&
                                   vram_ckpt_.prefix_len > 0 && vram_ckpt_.prefix_len <= prompt_n &&
                                   std::equal(vram_ckpt_.tokens.begin(), vram_ckpt_.tokens.end(), prompt_ids.begin()) &&
                                   vram_append_prefix_intact_locked(vram_ckpt_.tokens, req_steering_salt);
        const bool vckpt_exact_ok = vckpt_is_pref && (vram_ckpt_.prefix_len == prompt_n) &&
                                    ((!bypass_greedy_reuse && greedy && use_pen == 0 && vram_ckpt_.has_greedy) || vram_ckpt_.has_logits);
        int eff_vckpt_len = (vckpt_is_pref && (vram_ckpt_.prefix_len < prompt_n || vckpt_exact_ok))
            ? vram_ckpt_.prefix_len : 0;

        RadixPrefixPool<FnPrefixSnapshot>::NodeId best_snap_nid = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
        const FnPrefixSnapshot* best_snap = find_best_prefix_snapshot_locked(
            prompt_ids, greedy && !bypass_greedy_reuse, use_pen, req_steering_salt, &best_snap_nid);
        int best_snap_len = best_snap ? best_snap->prefix_len : 0;

        // D3a-1: On RAM/VRAM prefix miss (or partial prefix), stream directly from NVMe -> GPU via IOCP/DMA ring!
        DiskDmaDirectHit disk_dma_hit{};
        bool did_disk_dma_restore = false;
        if (disk_kv_cache_) {
            const int best_in_mem = (std::max)({eff_live_len, eff_vckpt_len, best_snap_len});
            if (best_in_mem < prompt_n) {
                did_disk_dma_restore = try_restore_best_prefix_from_disk_dma_locked(
                    prompt_ids, best_in_mem, greedy && !bypass_greedy_reuse, use_pen, disk_dma_hit, req_steering_salt);
                if (!did_disk_dma_restore && !live_valid_) {
                    // Failed mid-stream DMA reset live state; RAM radix snapshots remain intact.
                    eff_live_len  = 0;
                    eff_vckpt_len = 0;
                }
            }
        }
        live_steering_salt_ = req_steering_salt;

        if (did_disk_dma_restore) {
            const bool exact_disk = (disk_dma_hit.prefix_len == prompt_n);
            const bool reuse_greedy = !bypass_greedy_reuse && exact_disk && greedy && use_pen == 0 && disk_dma_hit.has_greedy;
            st.cache_n = disk_dma_hit.prefix_len;
            if (exact_disk) {
                hydra_.invalidate_h0();
                live_tokens_ = prompt_ids; live_valid_ = true;
                if (reuse_greedy) {
                    next_tok = disk_dma_hit.greedy_next_tok;
                    live_next_tok_ = next_tok; live_has_next_tok_ = true; live_has_logits_ = false;
                    need_sync = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_ = true; live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                }
                should_snap = !has_fsm;
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, disk_dma_hit.prefix_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snap = !did_snap && !has_fsm;
            }
        } else if (eff_live_len > 0 && eff_live_len >= eff_vckpt_len && eff_live_len >= best_snap_len) {
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
            st.cache_n = eff_live_len;
            if (eff_live_len == prompt_n) {
                hydra_.invalidate_h0();
                if (!bypass_greedy_reuse && greedy && use_pen == 0 && live_has_next_tok_) {
                    next_tok = live_next_tok_;
                    need_sync = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    if (!has_fsm && greedy && use_pen == 0) { live_next_tok_ = next_tok; live_has_next_tok_ = true; }
                }
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, eff_live_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snap = !did_snap && !has_fsm;
            }
        } else if (eff_vckpt_len > 0 && eff_vckpt_len >= best_snap_len) {
            const bool exact_vckpt  = (eff_vckpt_len == prompt_n);
            const bool reuse_greedy = !bypass_greedy_reuse && exact_vckpt && greedy && use_pen == 0 && vram_ckpt_.has_greedy;
            restore_vram_checkpoint_locked(exact_vckpt && !reuse_greedy);
            st.cache_n = eff_vckpt_len;
            if (exact_vckpt) {
                hydra_.invalidate_h0();
                live_tokens_ = prompt_ids; live_valid_ = true;
                if (reuse_greedy) {
                    next_tok = vram_ckpt_.greedy_tok;
                    live_next_tok_ = next_tok; live_has_next_tok_ = true; live_has_logits_ = false;
                    need_sync = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_ = true; live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                }
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, eff_vckpt_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snap = !did_snap && !has_fsm;
            }
        } else if (best_snap != nullptr) {
            const bool exact_snap = (best_snap_len == prompt_n);
            const bool reuse_greedy = !bypass_greedy_reuse && exact_snap && greedy && use_pen == 0 && best_snap->has_greedy_next_tok;
            restore_prefix_snapshot_locked(*best_snap, exact_snap && !reuse_greedy, best_snap_nid);
            st.cache_n = best_snap_len;
            if (exact_snap) {
                hydra_.invalidate_h0();
                live_tokens_ = prompt_ids; live_valid_ = true;
                if (reuse_greedy) {
                    next_tok = best_snap->greedy_next_tok;
                    live_next_tok_ = next_tok; live_has_next_tok_ = true; live_has_logits_ = false;
                    // When async `st_snap_` restore is active, skip CPU `cudaStreamSynchronize`
                    // so TTFT (`t_pf1`) fires immediately while GPU copy engine finishes H2D before step 0.
                    need_sync = !fn_async_ckpt_restore_enabled();
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_ = true; live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                }
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, best_snap_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snap = !did_snap && !has_fsm;
            }
        } else {
            reset_live_state_locked();
            live_tokens_.clear(); live_valid_ = false; live_has_logits_ = false; live_has_next_tok_ = false;
            vram_append_tokens_.clear();
            vram_append_steering_salt_ = req_steering_salt;
            bool did_snap = false;
            next_tok = prefill_with_multiturn_snap_locked(prompt_ids, 0, sp, greedy, use_pen, did_snap);
            st.cache_n = 0;
            live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
            live_next_tok_ = next_tok; live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
            should_snap = !did_snap && !has_fsm;
        }
        if (need_sync) OPTC_CK(cudaStreamSynchronize(st_main_));

        // Lever #2: Prefill-tracked Zipf bulk promotion so decode immediately starts ~75-85% hot!
        if (tiered_moe_enabled_ && tiered_moe_ && (prompt_n - st.cache_n) > 1) {
            (void)tiered_moe_->promote_prefill_hot_experts(st_main_, /*max_swaps_per_layer=*/32);
        }

        if (has_fsm) {
            // Apply TVD=0 FSM mask onto raw prefill logits and re-sample token 0 (never cache masked logits!).
            if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, st_main_)) {
                fn_launch::apply_token_bitmask(d_logits_, d_mask, V_, st_main_);
                next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
            }
            live_has_logits_ = false;
            live_has_next_tok_ = false;
            should_snap = false;
        }

        auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        hooks_.emit_prefill(st.prompt_tokens, st.cache_n);

        // Auto-gated Persisting L2 Window (`OPTC_L2_PERSIST_WINDOW=1` default, `=0` disables):
        // activates only when `gdn_bytes <= MaxPersistingL2CacheSize` (auto-skips 108 MiB on 60 MiB GPUs).
        optc::l2::ScopedL2PersistWindow l2_persist_guard;
        if (optc::l2::persist_window_enabled() && d_gdn_S_all_ != nullptr) {
            const size_t gdn_bytes = static_cast<size_t>(solo_slab_info_.n_gdn_layers) *
                                     solo_slab_info_.gdn_s_layer_bytes;
            if (gdn_bytes > 0) {
                l2_persist_guard.activate(
                    st_main_,
                    optc::l2::make_hot_state_window(d_gdn_S_all_, gdn_bytes, cudaAccessPropertyStreaming));
            }
        }

        // GPU-side fence for any async DFlash-2 ring H2D before decode/snapshot touches rings
        fence_pending_dflash_restore_on_main_locked();

        // Wave F1 Lever 6: Launch deferred host snapshot AFTER t_pf1 (zero TTFT stall, 100% overlapped with decode!)
        if (has_deferred_snap_) {
            start_async_prefix_snapshot_locked(deferred_snap_tokens_, /*first_tok=*/0, /*has_greedy=*/false, /*from_vram_ckpt=*/true, req_steering_salt);
            has_deferred_snap_ = false;
        } else if (should_snap) {
            if (!vram_ckpt_.allocated) {
                maybe_reallocate_vram_checkpoint_for_solo_locked();
            }
            if (vram_ckpt_.allocated) {
                save_vram_checkpoint_locked(prompt_ids, next_tok, greedy && use_pen == 0, /*save_logits=*/true, req_steering_salt);
                start_async_prefix_snapshot_locked(prompt_ids, next_tok, greedy && use_pen == 0, /*from_vram_ckpt=*/true, req_steering_salt);
            } else {
                start_async_prefix_snapshot_locked(prompt_ids, next_tok, greedy && use_pen == 0, /*from_vram_ckpt=*/false, req_steering_salt);
            }
        }

        // Index prompt into SessionSam for K=63 code-edit bursts!
        if (sam_enabled_) {
            session_sam_.reset();
            session_sam_.reserve(prompt_ids.size() + 2048);
            for (int32_t id : prompt_ids) session_sam_.push_token(id);
        }

        // 2) Generation budget, stop filter, answer_room wrap-up
        int max_gen = (req.max_tokens > 0) ? req.max_tokens : 64;
        const int avail_ctx = (std::max)(1, max_ctx_ - cur_pos_ - 2);
        if (max_gen > avail_ctx) max_gen = avail_ctx;

        const bool use_think_wrap = req.enable_thinking && supports_think_ && !think_wrap_str_.empty();
        std::vector<int32_t> wrap_safe_ids;
        if (use_think_wrap) {
            wrap_safe_ids.reserve(think_wrap_raw_ids_.size());
            for (int32_t id : think_wrap_raw_ids_) wrap_safe_ids.push_back(normalize_tok_id(id));
        }
        const int reserve_toks = use_think_wrap ? compute_answer_room_reserve(max_gen) : 0;
        const int wrap_cost = use_think_wrap
            ? (std::min)(static_cast<int>(wrap_safe_ids.size()), (std::max)(1, max_gen / 4)) : 0;
        const int think_budget = (reserve_toks > 0 && max_gen > reserve_toks + wrap_cost + 1)
            ? (max_gen - reserve_toks - wrap_cost)
            : ((reserve_toks > 0 && max_gen >= 32) ? (std::max)(1, max_gen / 4) : max_gen);

        bool in_think = use_think_wrap;
        bool wrap_triggered = false;
        std::string think_tail_text;

        auto check_think_closed = [&](int32_t tid) {
            if (!in_think) return;
            if (think_end_tok_ >= 0) { if (tid == think_end_tok_) in_think = false; return; }
            const std::string piece = tok_->decode_token(tid);
            if (!piece.empty()) {
                think_tail_text += piece;
                if (!think_close_tag_.empty() && think_tail_text.find(think_close_tag_) != std::string::npos) {
                    in_think = false; think_tail_text.clear();
                } else if (think_tail_text.size() > 64) {
                    think_tail_text.erase(0, think_tail_text.size() - 32);
                }
            }
        };

        FnStopStringFilter stop_filter;
        stop_filter.init(req.stop);
        std::string utf8_carry;
        std::vector<int32_t> solo_emitted_ids;
        solo_emitted_ids.reserve(256);
        bool client_ok = true, hit_eos = false, hit_user_stop = false;
        bool promoted_out = false;
        int32_t promote_anchor_tok = -1;

        auto can_promote_now = [&](bool need_wrap_now, bool client_ok_now) -> bool {
            return !has_fsm &&
                   solo_promote_requested_.load(std::memory_order_acquire) &&
                   !need_wrap_now &&
                   client_ok_now && !hit_eos && !hit_user_stop &&
                   st.completion_tokens < max_gen &&
                   (cur_pos_ + 2 < max_ctx_) &&
                   can_solo_promote_fit(cur_pos_);
        };

        if (req.logprobs) {
            st.token_logprobs.reserve(static_cast<size_t>((std::min)(max_gen, 8192)));
        }

        auto emit_token = [&](int32_t tid, const GpuTokenLogprobPod* precomputed_pod = nullptr) -> bool {
            if (is_eos_token(tid)) { hit_eos = true; return false; }
            if (req.logprobs) {
                GpuTokenLogprobPod pod{};
                if (precomputed_pod != nullptr) {
                    pod = *precomputed_pod;
                } else if (d_logits_ != nullptr) {
                    extract_solo_gpu_logprobs_locked(
                        /*n_rows=*/1, req.top_logprobs,
                        /*d_row_indices=*/nullptr, /*d_chosen_ids=*/nullptr, /*h_chosen_ids=*/&tid);
                    pod = h_lp_out_pinned_[0];
                } else {
                    pod.chosen_id      = tid;
                    pod.chosen_logprob = -100.0f;
                    pod.top_k          = 0;
                }
                TokenLogprobStep lstep = gpu_logprob_pod_to_step(
                    pod, V_, [&](int32_t id) { return decode_single_token_raw(id); });
                if (req.on_token_logprob) req.on_token_logprob(lstep);
                st.token_logprobs.push_back(std::move(lstep));
            }
            st.completion_tokens += 1;
            solo_emitted_ids.push_back(tid);
            if (solo_fsm) (void)solo_fsm->advance_token(tid);
            hooks_.emit_tokens(1);
            check_think_closed(tid);
            if (sam_enabled_) session_sam_.push_token(tid);

            const std::string piece = tok_->decode_stream_piece(tid, utf8_carry);
            if (!piece.empty()) {
                std::string emit_str;
                if (stop_filter.feed(piece, emit_str)) {
                    if (!emit_str.empty() && !cb(emit_str)) client_ok = false;
                    hit_user_stop = true;
                    return false;
                }
                if (!emit_str.empty() && !cb(emit_str)) { client_ok = false; return false; }
            }
            return client_ok;
        };

        auto inject_think_wrap = [&](int32_t pending_anchor) -> int32_t {
            wrap_triggered = true; in_think = false;
            live_has_logits_ = false; live_has_next_tok_ = false;
            std::vector<int32_t> inject_seq;
            if (pending_anchor >= 0) inject_seq.push_back(pending_anchor);
            for (int32_t wtid : wrap_safe_ids) {
                inject_seq.push_back(wtid);
                solo_emitted_ids.push_back(wtid);
                if (solo_fsm) (void)solo_fsm->advance_token(wtid);
            }
            if (!cb(think_wrap_str_)) client_ok = false;
            const int counted_wrap = (std::min)(static_cast<int>(wrap_safe_ids.size()), (std::max)(1, wrap_cost));
            st.completion_tokens += counted_wrap;
            if (counted_wrap > 0) hooks_.emit_tokens(counted_wrap);
            int32_t tok_after = prefill_sequence_locked(inject_seq, sp, greedy, use_pen);
            if (live_valid_) live_tokens_.insert(live_tokens_.end(), inject_seq.begin(), inject_seq.end());
            if (solo_fsm) {
                if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, st_main_)) {
                    fn_launch::apply_token_bitmask(d_logits_, d_mask, V_, st_main_);
                    tok_after = sample_existing_logits_locked(cur_pos_ - 1, sp, greedy, use_pen);
                }
            }
            return tok_after;
        };

        auto t_dec0 = std::chrono::steady_clock::now();

        if (st.completion_tokens < max_gen) {
            if (!emit_token(next_tok)) {
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + wrap_cost + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(-1);
                    if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                }
            }
        }
        if (client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen) {
            live_has_logits_ = false; live_has_next_tok_ = false;
        }
        if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
            promoted_out = true;
            promote_anchor_tok = next_tok;
        }

        const bool can_use_dflash   = drafter_enabled_ && (use_pen == 0) && !has_fsm;
        const int  B_spec           = drafter_enabled_
            ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) : 1;
        const bool bayesian_active  = bayesian_spec_.config().bayesian_enabled;
        const bool sam_short_active = bayesian_spec_.config().sam_short_hit_enabled;
        const int  sam_min_m_bayes  = sam_short_active
            ? (std::min)(bayesian_spec_.config().sam_short_min_match_len, bayesian_spec_.config().sam_burst_min_match_len)
            : bayesian_spec_.config().sam_burst_min_match_len;
        const int  sam_min_k_check  = sam_short_active
            ? bayesian_spec_.config().sam_short_min_k
            : bayesian_spec_.config().sam_burst_min_k;
        (void)sam_min_k_check;
        const std::vector<int32_t>* hydra_copy_last_src = nullptr;
        size_t hydra_copy_last_len = SIZE_MAX;

        while (!promoted_out && client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen && cur_pos_ + 2 < max_ctx_) {
            const bool need_wrap_now = in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                (st.completion_tokens >= think_budget ||
                 detect_thinking_loop(solo_emitted_ids, cfg_.thinking_loop_tokens)) &&
                st.completion_tokens + wrap_cost + 1 < max_gen;
            if (need_wrap_now) {
                next_tok = inject_think_wrap(next_tok);
                if (!client_ok) break;
                if (st.completion_tokens < max_gen && !emit_token(next_tok)) break;
                continue;
            }
            if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                promoted_out = true;
                promote_anchor_tok = next_tok;
                break;
            }

            const int rem_total = max_gen - st.completion_tokens;
            const int rem_before_wrap = (in_think && !wrap_triggered && think_budget < max_gen)
                ? (std::max)(1, think_budget - st.completion_tokens) : rem_total;
            const int chunk_cap = (std::min)({rem_total, rem_before_wrap, max_ctx_ - cur_pos_ - 2});

            // Wave 2B Lever #3: Online Bayesian Speculation Controller (`OPTC_SPEC_BAYESIAN`, `OPTC_SAM_SHORT_HIT`)
            // Strictly causal pre-step action selection across PLAIN / DRAFTER / SAM_SHORT (K=4..15) / SAM_BURST (K=16..63).
            // When OPTC_SPEC_BAYESIAN=0, cleanly reverts to Wave F2 policy!
            int32_t sam_cands[64];
            SamMatchInfo sinfo{};
            int sam_k_run = 0;
            SpecActionKind chosen_action = SpecActionKind::PLAIN;
            const bool dflash_step_ready = can_use_dflash && (tiered_moe_enabled_ || fn_spec_while_enabled()) &&
                                           chunk_cap >= 2 && cur_pos_ + B_spec + 2 <= max_ctx_;

            if (!has_fsm && bayesian_active) {
                const bool can_use_sam = sam_enabled_ && (use_pen == 0) && (chunk_cap >= 2);
                const int k_cap = can_use_sam
                    ? (std::min)({sam_max_k_, chunk_cap - 1, max_ctx_ - cur_pos_ - 3, 63}) : 0;
                const int n_sam_avail = (k_cap >= 1)
                    ? session_sam_.propose_from_tail(sam_cands, k_cap, sam_min_m_bayes, &sinfo) : 0;

                SpecStepQuery sq{};
                sq.is_sampled             = !greedy;
                sq.drafter_available      = dflash_step_ready;
                sq.drafter_is_tree        = use_tree_dflash_;
                sq.sam_available          = can_use_sam && (n_sam_avail > 0);
                sq.sam_available_k        = n_sam_avail;
                sq.sam_match_len          = sinfo.match_len;
                sq.max_tokens_remaining   = (std::max)(0, (std::min)(chunk_cap - 1, max_ctx_ - cur_pos_ - 3));
                sq.pre_step_feature.valid = false; // GPU-graphed drafter; no host pre-draw logits before step

                const SpecDecision dec = bayesian_spec_.select_action(sq);
                chosen_action = dec.action;
                if ((dec.action == SpecActionKind::SAM_SHORT || dec.action == SpecActionKind::SAM_BURST) &&
                    dec.width_k >= 2 && dec.width_k <= n_sam_avail) {
                    sam_k_run = dec.width_k;
                }
            } else if (!has_fsm) {
                // Static policy (`OPTC_SPEC_BAYESIAN=0`): Wave F3-6 unlocks sampled SAM K=63 (TVD=0)!
                if (sam_enabled_ && (greedy || fn_sam_sampled_enabled()) && use_pen == 0 && chunk_cap >= 2) {
                    const int k_cap = (std::min)({sam_max_k_, chunk_cap - 1, max_ctx_ - cur_pos_ - 3, 63});
                    const int n_prop = (k_cap >= 1)
                        ? session_sam_.propose_from_tail(sam_cands, k_cap, sam_min_match_, &sinfo) : 0;
                    if (n_prop >= 2) {
                        sam_k_run     = n_prop;
                        chosen_action = (n_prop >= 16) ? SpecActionKind::SAM_BURST : SpecActionKind::SAM_SHORT;
                    }
                }
                if (sam_k_run == 0) {
                    chosen_action = dflash_step_ready ? SpecActionKind::DRAFTER : SpecActionKind::PLAIN;
                }
            }

            // Path 0: Zero-VRAM SessionSam K<=63 exact burst/short-hit verify (TVD=0 coupled RNG!)
            if (sam_k_run >= 2) {
                int32_t emitted[64];
                std::array<GpuTokenLogprobPod, fn_launch::kMaxSpecCap> sam_lp_pods{};
                int accepted = 0;
                const int32_t anchor = next_tok;
                const auto t_sam0 = std::chrono::steady_clock::now();
                const int n_commit = sam_verify_burst_locked(
                    anchor, sam_cands, sam_k_run, sp, greedy, emitted, accepted,
                    req.logprobs ? req.top_logprobs : -1,
                    req.logprobs ? sam_lp_pods.data() : nullptr);
                const double sam_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sam0).count();
                st.sam_rounds    += 1;
                st.spec_rounds   += 1;
                st.spec_drafted  += sam_k_run;
                st.spec_accepted += accepted;
                st.spec_emitted  += n_commit;
                if (bayesian_active) {
                    if (chosen_action == SpecActionKind::SAM_SHORT) ++bayesian_sam_short_rounds_;
                    else                                            ++bayesian_sam_burst_rounds_;
                    SpecStepOutcome out{};
                    out.action              = chosen_action;
                    out.width_k             = sam_k_run;
                    out.n_accepted          = accepted;
                    out.is_sampled          = !greedy;
                    out.sam_match_len       = sinfo.match_len;
                    out.observed_latency_ms = sam_ms;
                    bayesian_spec_.observe_outcome(out);
                }
                if (live_valid_) {
                    live_tokens_.push_back(anchor);
                    for (int k = 0; k < accepted; ++k) live_tokens_.push_back(sam_cands[k]);
                    if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                }
                for (int k = 0; k < n_commit; ++k) {
                    next_tok = emitted[k];
                    if (!emit_token(next_tok, req.logprobs ? &sam_lp_pods[static_cast<size_t>(k)] : nullptr) ||
                        st.completion_tokens >= max_gen) break;
                }
                continue;
            }

            // Path A0: Hydra-EAGLE Arch C (`hydra_eagle_archc_v1`) CUDA-Graphed Chain + Bucketed Linear Verify
            // OP-1/3: Overlap Hydra chain on dedicated `st_hydra_` (ordered strictly after `extract_hc4_mean_row_bf16`
            // via `ev_hydra_h0_`) concurrently with `launch_spec_commit_linear` on `st_main_`!
            // Exp #4: Feed recent context tokens into `hydra_.set_copy_context(...)` only when `OPTC_HYDRA_COPY_BIAS > 0`.
            if (hydra_enabled_ && hydra_.h0_valid() && greedy && !has_fsm && use_pen == 0 &&
                chunk_cap >= 2 && cur_pos_ + hydra_.block_size() + 2 <= max_ctx_) {
                const bool overlap_hydra = fn_hydra_overlap_enabled() && (st_hydra_ != nullptr);
                cudaStream_t hydra_st = overlap_hydra ? st_hydra_ : st_main_;
                bool hydra_st_queued = false;
                int32_t hydra_cands[hydra_launch::kMaxHydraHeads];
                int hydra_k = 0;
                try {
                    if (overlap_hydra && ev_hydra_h0_ != nullptr) {
                        OPTC_CK(cudaStreamWaitEvent(hydra_st, ev_hydra_h0_, 0));
                    }
                    if (hydra_.config().default_copy_bias > 0.0f) {
                        const int copy_win = fn_hydra_copy_window();
                        const std::vector<int32_t>& ctx_src =
                            (live_valid_ && !live_tokens_.empty())
                                ? live_tokens_
                                : (!solo_emitted_ids.empty() ? solo_emitted_ids : prompt_ids);
                        const size_t n_ctx = (std::min)(ctx_src.size(), static_cast<size_t>(copy_win));
                        if (&ctx_src != hydra_copy_last_src || ctx_src.size() != hydra_copy_last_len) {
                            if (n_ctx > 0) {
                                hydra_.set_copy_context(
                                    ctx_src.data() + (ctx_src.size() - n_ctx),
                                    static_cast<int>(n_ctx),
                                    hydra_st);
                                hydra_st_queued = true;
                            } else {
                                hydra_.clear_copy_context();
                            }
                            hydra_copy_last_src = &ctx_src;
                            hydra_copy_last_len = ctx_src.size();
                        }
                    }
                    auto decode_exl3_1tok = [&](const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st_cb) {
                        fn_launch::embed_exl3_k4_bf16(
                            d_tok, embed_trellis_, embed_signs_, d_row_out,
                            /*T=*/1, V_, H_, /*expand_hc4=*/false, st_cb);
                    };
                    hydra_.draft_chain_to_host(next_tok, hydra_cands, hydra_k, nullptr, decode_exl3_1tok, hydra_st);
                    if (overlap_hydra && hydra_st_queued && hydra_k == 0) {
                        // M-2: Ensure async `set_copy_context` on `st_hydra_` completes before `st_main_` continues
                        OPTC_CK(cudaStreamSynchronize(st_hydra_));
                    }
                } catch (...) {
                    if (overlap_hydra) (void)cudaStreamSynchronize(st_hydra_);
                    throw;
                }
                const int k_run = (std::min)({hydra_k, chunk_cap - 1, max_ctx_ - cur_pos_ - 3});
                if (k_run >= 1) {
                    int32_t emitted[16];
                    std::array<GpuTokenLogprobPod, 16> hydra_lp_pods{};
                    int accepted = 0;
                    const int32_t anchor = next_tok;
                    const int n_commit = sam_verify_burst_locked(
                        anchor, hydra_cands, k_run, sp, /*greedy=*/true, emitted, accepted,
                        req.logprobs ? req.top_logprobs : -1,
                        req.logprobs ? hydra_lp_pods.data() : nullptr);
                    st.spec_rounds   += 1;
                    st.spec_drafted  += k_run;
                    st.spec_accepted += accepted;
                    st.spec_emitted  += n_commit;
                    if (live_valid_) {
                        live_tokens_.push_back(anchor);
                        for (int k = 0; k < accepted; ++k) live_tokens_.push_back(hydra_cands[k]);
                        if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                    }
                    for (int k = 0; k < n_commit; ++k) {
                        next_tok = emitted[k];
                        if (!emit_token(next_tok, req.logprobs ? &hydra_lp_pods[static_cast<size_t>(k)] : nullptr) ||
                            st.completion_tokens >= max_gen) break;
                    }
                    continue;
                }
            }

            // Path A: DFlash-2 SPEC_WHILE multi-round CUDA Graph (Linear OR Tree-DFlash2!)
            // When `req.logprobs == true`, routes to single-round `g_spec_greedy_exec_` / `g_spec_sample_exec_`
            // (`is_while=false`, `use_phase_rot=false`) so `d_logits_[0..B_verify-1]` stays 100% intact!
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (dflash_step_ready && tiered_moe_enabled_ && (!bayesian_active || chosen_action == SpecActionKind::DRAFTER)) {
                // Eager DFlash-2 linear draft + eager verify for M5 Tiered-MoE (zero CUDA Graph capture, TVD=0!)
                const int k_cap = (std::min)({dflash_cfg_.block_size - 1, chunk_cap - 1, max_ctx_ - cur_pos_ - 3, 15});
                if (k_cap >= 1) {
                    int32_t d_raw[fn_launch::kMaxSpecCap];
                    std::vector<int32_t> cand_ids;
                    int cand_k = 0;
                    const int n_dr = draft_dflash2_linear_to_host_locked(
                        next_tok, cur_pos_, d_raw, k_cap, cand_ids, cand_k);
                    if (n_dr >= 1) {
                        int32_t emitted[64];
                        std::array<GpuTokenLogprobPod, fn_launch::kMaxSpecCap> df_lp_pods{};
                        int accepted = 0;
                        const int32_t anchor = next_tok;
                        const auto t_df0 = std::chrono::steady_clock::now();
                        const int n_commit = sam_verify_burst_locked(
                            anchor, d_raw, n_dr, sp, greedy, emitted, accepted,
                            req.logprobs ? req.top_logprobs : -1,
                            req.logprobs ? df_lp_pods.data() : nullptr);
                        const double df_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_df0).count();
                        st.spec_rounds   += 1;
                        st.spec_drafted  += n_dr;
                        st.spec_accepted += accepted;
                        st.spec_emitted  += n_commit;
                        if (bayesian_active) {
                            SpecStepOutcome out{};
                            out.action              = SpecActionKind::DRAFTER;
                            out.width_k             = n_dr;
                            out.n_accepted          = accepted;
                            out.is_sampled          = !greedy;
                            out.observed_latency_ms = df_ms;
                            bayesian_spec_.observe_outcome(out);
                        }
                        if (live_valid_) {
                            live_tokens_.push_back(anchor);
                            for (int k = 0; k < accepted; ++k) live_tokens_.push_back(d_raw[k]);
                            if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                        }
                        for (int k = 0; k < n_commit; ++k) {
                            next_tok = emitted[k];
                            if (!emit_token(next_tok, req.logprobs ? &df_lp_pods[k] : nullptr) ||
                                st.completion_tokens >= max_gen) break;
                        }
                        if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                            st.completion_tokens + wrap_cost + 1 < max_gen) {
                            hit_eos = false;
                            next_tok = inject_think_wrap(-1);
                            if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                        }
                        if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                            promoted_out = true;
                            promote_anchor_tok = next_tok;
                            break;
                        }
                        continue;
                    }
                }
            }
            if (dflash_step_ready && !tiered_moe_enabled_ && (!bayesian_active || chosen_action == SpecActionKind::DRAFTER)) {
                const bool use_spec_while = !req.logprobs;
                ensure_spec_graph_impl(greedy, /*is_while=*/use_spec_while);

                // Wave 2B Lever #3: Unlock multi-round SPEC_WHILE even when SAM is enabled (mid-chunk
                // Bayesian/SAM hijack signals `host_cancel = 1` cleanly without violating TVD=0!).
                // Once a request has entered an active SAM_BURST code-edit session (`obs_steps > 0`),
                // tighten to 1-round chunks so edit boundaries re-enter `SAM K=63` with zero overshoot.
                // Reverts to `sam_enabled_ ? 1 : ...` when `OPTC_SPEC_BAYESIAN=0`.
                const bool sam_burst_warm =
                    (sam_enabled_ && bayesian_spec_.source_obs_steps(SpecSource::SAM_BURST, !greedy) > 0);
                const int max_rounds = use_spec_while
                    ? (std::min)(
                        ((bayesian_active && !sam_burst_warm) || !sam_enabled_) ? fn_spec_while_chunk_rounds() : 1,
                        fn_launch::kSpecWhileMaxRnd)
                    : 1;
                const int max_launch_end_pos = (std::min)(
                    max_ctx_, cur_pos_ + (std::min)(chunk_cap, max_rounds * B_spec) + B_spec);
                ensure_vmm_kv_committed_for_len_locked(max_launch_end_pos);

                fn_launch::SpecWhileControlDevice ctrl{};
                ctrl.rounds_executed = 0;
                ctrl.max_rounds      = static_cast<uint32_t>(max_rounds);
                ctrl.emitted_tokens  = 0;
                ctrl.max_emit_tokens = chunk_cap;
                ctrl.max_ctx         = max_ctx_;
                ctrl.B               = B_spec;
                ctrl.vocab_size      = V_;
                ctrl.use_pen         = 0;
                ctrl.num_eos         = (std::min)(static_cast<int>(eos_ids_.size()), fn_launch::kMaxEos);
                for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];
                ctrl.next_anchor_tok = next_tok;
                ctrl.next_anchor_pos = cur_pos_;

                h_spec_while_io_->host_cancel     = 0;
                if (solo_promote_requested_.load(std::memory_order_seq_cst)) {
                    int32_t expected = kCancelNone;
                    std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_spec_while_io_->host_cancel))
                        .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                                 std::memory_order_acq_rel, std::memory_order_relaxed);
                }
                h_spec_while_io_->rounds_executed = 0;
                h_spec_while_io_->next_anchor_tok = next_tok;
                h_spec_while_io_->next_anchor_pos = cur_pos_;
                for (int r = 0; r < max_rounds; ++r) h_spec_while_io_->rounds[r].n_commit_ready = 0;

                h_ple_io_->req_seq      = ple_seq_counter_;
                h_ple_io_->root_req_seq = last_serviced_root_seq_;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                last_serviced_ple_seq_  = ple_seq_counter_;
                last_root_valid_        = false;
                fn_launch::PleServiceMappedIO* split_root_io =
                    (ple_loaded_ && ple_prefetcher_running_ && fn_ple_split_root_enabled()) ? d_ple_io_ : nullptr;

                fn_launch::spec_while_init(
                    d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                    d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_ple_hist_, split_root_io,
                    sp, ctrl, /*draft_temp=*/0.0f, sp.seed, effective_tree_tau(sp.temperature),
                    ple_hist_.prev1, ple_hist_.prev2, ple_seq_counter_, last_serviced_root_seq_, st_main_);

                auto t_round_prev = std::chrono::steady_clock::now();
                cudaGraphExec_t spec_exec = use_spec_while
                    ? (greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_)
                    : (greedy ? g_spec_greedy_exec_       : g_spec_sample_exec_);
                OPTC_CK(cudaGraphLaunch(spec_exec, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

                if (!use_spec_while) {
                    // Single-round logprobs path (`d_logits_[0..B_verify-1]` preserved intact after `ev_done_`!)
                    while (cudaEventQuery(ev_done_) == cudaErrorNotReady) {
                        poll_service_ple_request();
                        FN_CPU_PAUSE();
                    }
                    OPTC_CK(cudaEventSynchronize(ev_done_));
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_round_prev).count();
                    const auto& rec = h_spec_while_io_->rounds[0];
                    const int ready = rec.n_commit_ready;
                    if (ready > 0) {
                        st.spec_rounds   += 1;
                        st.spec_drafted  += (B_spec - 1);
                        st.spec_accepted += rec.accepted_draft;
                        st.spec_emitted  += ready;
                        if (bayesian_active) {
                            SpecStepOutcome out{};
                            out.action              = SpecActionKind::DRAFTER;
                            out.width_k             = (std::max)(1, B_spec - 1);
                            out.n_accepted          = rec.accepted_draft;
                            out.is_sampled          = !greedy;
                            out.observed_latency_ms = round_ms;
                            bayesian_spec_.observe_outcome(out);
                        }
                        if (use_tree_dflash_) {
                            // Tree-DFlash2: `d_tree_win_path_` maps output row k -> tree node u,
                            // while `rec.pred_tok[0..ready-1]` holds the compacted winning chosen tokens!
                            extract_solo_gpu_logprobs_locked(
                                ready, req.top_logprobs, d_tree_win_path_, nullptr, rec.pred_tok);
                        } else {
                            // Linear DFlash-2: contiguous rows [0..ready-1] with chosen IDs in `d_out_tok_`!
                            extract_solo_gpu_logprobs_locked(
                                ready, req.top_logprobs, nullptr, d_out_tok_, nullptr);
                        }
                        for (int k = 0; k < ready; ++k) {
                            const int32_t tk = rec.pred_tok[k];
                            next_tok = tk;
                            if (!emit_token(tk, &h_lp_out_pinned_[k]) || st.completion_tokens >= max_gen) break;
                        }
                    }
                } else {
                int r_idx = 0;
                int running_pos = cur_pos_;
                bool bayesian_hijack_cancel = false;
                while (r_idx < max_rounds) {
                    poll_service_ple_request();
                    const volatile int32_t ready = h_spec_while_io_->rounds[r_idx].n_commit_ready;
                    if (ready > 0) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        // Service any split-root PLE published by epilogue BEFORE tokenizer/HTTP work!
                        poll_service_ple_request();
                        const auto t_round_now = std::chrono::steady_clock::now();
                        const double round_ms = std::chrono::duration<double, std::milli>(t_round_now - t_round_prev).count();
                        t_round_prev = t_round_now;

                        const auto& rec = h_spec_while_io_->rounds[r_idx];
                        st.spec_rounds   += 1;
                        st.spec_drafted  += (B_spec - 1);
                        st.spec_accepted += rec.accepted_draft;
                        st.spec_emitted  += ready;
                        running_pos      += ready;

                        if (bayesian_active) {
                            SpecStepOutcome out{};
                            out.action              = SpecActionKind::DRAFTER;
                            out.width_k             = (std::max)(1, B_spec - 1);
                            out.n_accepted          = rec.accepted_draft;
                            out.is_sampled          = !greedy;
                            out.observed_latency_ms = round_ms;
                            bayesian_spec_.observe_outcome(out);
                        }

                        bool stop_now = false;
                        for (int k = 0; k < ready; ++k) {
                            const int32_t tk = rec.pred_tok[k];
                            next_tok = tk;
                            if (!emit_token(tk) || st.completion_tokens >= max_gen) { stop_now = true; break; }
                        }

                        // Mid-chunk Bayesian / SAM hijack check (strictly causal on already-committed tokens!).
                        // Signaling `host_cancel = 1` cleanly halts SPEC_WHILE at the next GPU epilogue boundary
                        // so SAM_BURST / SAM_SHORT (0 ms drafter-skip) or PLAIN can take over with TVD=0!
                        if (bayesian_active && !stop_now && !bayesian_hijack_cancel &&
                            (r_idx + 1) < max_rounds && client_ok && !hit_eos && !hit_user_stop) {
                            const int rem_after = max_gen - st.completion_tokens;
                            const int rem_wrap_after = (in_think && !wrap_triggered && think_budget < max_gen)
                                ? (std::max)(0, think_budget - st.completion_tokens) : rem_after;
                            const int rem_cap = (std::min)({rem_after, rem_wrap_after, max_ctx_ - running_pos - 3});
                            if (rem_cap >= 2) {
                                int n_mid_sam = 0;
                                SamMatchInfo mid_sinfo{};
                                if (sam_enabled_ && use_pen == 0) {
                                    int32_t tmp_cands[64];
                                    const int k_cap = (std::min)({sam_max_k_, rem_cap, 63});
                                    if (k_cap >= 1) {
                                        n_mid_sam = session_sam_.propose_from_tail(
                                            tmp_cands, k_cap, sam_min_m_bayes, &mid_sinfo);
                                    }
                                }
                                if (n_mid_sam >= sam_min_k_check ||
                                    bayesian_spec_.slot_posterior_mean(SpecSource::DRAFTER, 0, !greedy) < 0.20) {
                                    SpecStepQuery mid_q{};
                                    mid_q.is_sampled             = !greedy;
                                    mid_q.drafter_available      = true;
                                    mid_q.drafter_is_tree        = use_tree_dflash_;
                                    mid_q.sam_available          = sam_enabled_ && (use_pen == 0) && (n_mid_sam > 0);
                                    mid_q.sam_available_k        = n_mid_sam;
                                    mid_q.sam_match_len          = mid_sinfo.match_len;
                                    mid_q.max_tokens_remaining   = rem_cap;
                                    mid_q.pre_step_feature.valid = false;
                                    const bool want_sam = (n_mid_sam >= sam_min_k_check) &&
                                                          bayesian_spec_.would_prefer_sam_const(mid_q);
                                    const bool want_plain = !want_sam &&
                                        (bayesian_spec_.slot_posterior_mean(SpecSource::DRAFTER, 0, !greedy) < 0.20) &&
                                        (bayesian_spec_.peek_action_const(mid_q).action == SpecActionKind::PLAIN);
                                    if (want_sam || want_plain) {
                                        stop_now = true;
                                        bayesian_hijack_cancel = true;
                                        ++bayesian_spec_while_hijacks_;
                                    }
                                }
                            }
                        }

                        if (stop_now) {
                            std::atomic_thread_fence(std::memory_order_release);
                            int32_t expected = kCancelNone;
                            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_spec_while_io_->host_cancel))
                                .compare_exchange_strong(expected, kCancelClientAbort,
                                                         std::memory_order_acq_rel, std::memory_order_relaxed);
                            if (!client_ok || hit_eos || hit_user_stop || st.completion_tokens >= max_gen) {
                                r_idx += 1;
                                break;
                            }
                        } else if (solo_promote_requested_.load(std::memory_order_acquire)) {
                            int32_t expected = kCancelNone;
                            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_spec_while_io_->host_cancel))
                                .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                                         std::memory_order_acq_rel, std::memory_order_relaxed);
                        }
                        r_idx += 1;
                        continue;
                    }
                    if (solo_promote_requested_.load(std::memory_order_acquire)) {
                        int32_t expected = kCancelNone;
                        std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_spec_while_io_->host_cancel))
                            .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                                     std::memory_order_acq_rel, std::memory_order_relaxed);
                    }
                    if (cudaEventQuery(ev_done_) == cudaSuccess) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        while (r_idx < max_rounds && h_spec_while_io_->rounds[r_idx].n_commit_ready > 0) {
                            const auto& rec = h_spec_while_io_->rounds[r_idx];
                            const int ready2 = rec.n_commit_ready;
                            st.spec_rounds   += 1;
                            st.spec_drafted  += (B_spec - 1);
                            st.spec_accepted += rec.accepted_draft;
                            st.spec_emitted  += ready2;
                            if (bayesian_active) {
                                SpecStepOutcome out{};
                                out.action              = SpecActionKind::DRAFTER;
                                out.width_k             = (std::max)(1, B_spec - 1);
                                out.n_accepted          = rec.accepted_draft;
                                out.is_sampled          = !greedy;
                                out.observed_latency_ms = 0.0;
                                bayesian_spec_.observe_outcome(out);
                            }
                            for (int k = 0; k < ready2; ++k) {
                                const int32_t tk = rec.pred_tok[k];
                                next_tok = tk;
                                if (!client_ok || hit_eos || hit_user_stop || st.completion_tokens >= max_gen) break;
                                if (!emit_token(tk) || st.completion_tokens >= max_gen) break;
                            }
                            r_idx += 1;
                        }
                        break;
                    }
                    FN_CPU_PAUSE();
                }
                while (cudaEventQuery(ev_done_) == cudaErrorNotReady) {
                    poll_service_ple_request();
                    FN_CPU_PAUSE();
                }
                OPTC_CK(cudaEventSynchronize(ev_done_));
                }

                const uint32_t done_rounds = h_spec_while_io_->rounds_executed;
                for (uint32_t r = 0; r < done_rounds && r < static_cast<uint32_t>(max_rounds); ++r) {
                    const auto& rec = h_spec_while_io_->rounds[r];
                    const int nc = rec.n_commit_ready;
                    for (int k = 0; k < nc; ++k) {
                        advance_ple_hist(ple_hist_, rec.draft_tok[k]);
                        if (live_valid_) live_tokens_.push_back(rec.draft_tok[k]);
                        vram_append_tokens_.push_back(rec.draft_tok[k]);
                    }
                }
                cur_pos_ = h_spec_while_io_->next_anchor_pos;
                next_tok = h_spec_while_io_->next_anchor_tok;
                if (live_valid_ && static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                if (static_cast<int>(vram_append_tokens_.size()) != cur_pos_) vram_append_tokens_.clear();
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + wrap_cost + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(-1);
                    if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                }
                if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                    promoted_out = true;
                    promote_anchor_tok = next_tok;
                    break;
                }
                continue;
            }

            // Path B: Plain T=1 WHILE CUDA Graph (when drafter OFF!)
            if (!tiered_moe_enabled_ && !req.logprobs && !has_fsm && !drafter_enabled_ && fn_while_decode_enabled() && chunk_cap >= 2) {
                hydra_.invalidate_h0();
                ensure_while_graph(greedy);
                const int steps = (std::min)({
                    chunk_cap,
                    (bayesian_active || !sam_enabled_) ? fn_while_chunk_steps() : 8,
                    fn_launch::kWhileRingCap});
                ensure_vmm_kv_committed_for_len_locked((std::min)(max_ctx_, cur_pos_ + steps));

                fn_launch::WhileControlDevice ctrl{};
                ctrl.steps_executed = 0;
                ctrl.max_steps      = static_cast<uint32_t>(steps);
                ctrl.vocab_size     = V_;
                ctrl.use_pen        = use_pen;
                ctrl.num_eos        = (std::min)(static_cast<int>(eos_ids_.size()), fn_launch::kMaxEos);
                for (int e = 0; e < ctrl.num_eos; ++e) ctrl.eos_ids[e] = eos_ids_[static_cast<size_t>(e)];

                h_while_io_->host_cancel = 0;
                if (solo_promote_requested_.load(std::memory_order_seq_cst)) {
                    int32_t expected = kCancelNone;
                    std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_while_io_->host_cancel))
                        .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                                 std::memory_order_acq_rel, std::memory_order_relaxed);
                }
                for (int s = 0; s < steps; ++s) h_while_io_->out_ring[s] = -1;

                h_ple_io_->req_seq     = ple_seq_counter_;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                last_serviced_ple_seq_ = ple_seq_counter_;
                last_root_valid_       = false;

                const int32_t init_tok = next_tok;
                const int     start_pos = cur_pos_;
                const bool use_early_t1_ple = ple_loaded_ && fn_ple_early_publish_enabled() && fn_ple_fast_t1_enabled();
                fn_launch::while_init(
                    d_while_ctrl_, d_sp_, d_tok_in_, d_pos_ids_, d_token_counts_, d_ple_hist_,
                    sp, ctrl, init_tok, start_pos, ple_hist_.prev1, ple_hist_.prev2, ple_seq_counter_, st_main_,
                    use_early_t1_ple ? d_ple_io_ : nullptr);

                auto t_step_prev = std::chrono::steady_clock::now();
                OPTC_CK(cudaGraphLaunch(greedy ? g_while_greedy_exec_ : g_while_sample_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

                int s_idx = 0;
                bool while_sam_hijack = false;
                while (s_idx < steps) {
                    poll_service_ple_request();
                    const volatile int32_t tk = h_while_io_->out_ring[s_idx];
                    if (tk >= 0) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        poll_service_ple_request();
                        const auto t_step_now = std::chrono::steady_clock::now();
                        const double step_ms = std::chrono::duration<double, std::milli>(t_step_now - t_step_prev).count();
                        t_step_prev = t_step_now;

                        next_tok = tk;
                        st.t1_tail_rounds += 1;
                        if (bayesian_active) {
                            SpecStepOutcome out{};
                            out.action              = SpecActionKind::PLAIN;
                            out.width_k             = 0;
                            out.n_accepted          = 0;
                            out.is_sampled          = !greedy;
                            out.observed_latency_ms = step_ms;
                            bayesian_spec_.observe_outcome(out);
                        }
                        bool stop_w = (!emit_token(tk) || st.completion_tokens >= max_gen);
                        if (bayesian_active && !stop_w && !while_sam_hijack && sam_enabled_ && use_pen == 0 &&
                            (s_idx + 1) < steps && client_ok && !hit_eos && !hit_user_stop) {
                            const int rem_after = max_gen - st.completion_tokens;
                            const int rem_cap = (std::min)(rem_after, max_ctx_ - (start_pos + s_idx + 1) - 3);
                            if (rem_cap >= sam_min_k_check) {
                                int32_t tmp_cands[64];
                                SamMatchInfo mid_sinfo{};
                                const int k_cap = (std::min)({sam_max_k_, rem_cap, 63});
                                const int n_mid = (k_cap >= 1)
                                    ? session_sam_.propose_from_tail(tmp_cands, k_cap, sam_min_m_bayes, &mid_sinfo) : 0;
                                if (n_mid >= sam_min_k_check) {
                                    SpecStepQuery mid_q{};
                                    mid_q.is_sampled             = !greedy;
                                    mid_q.drafter_available      = false;
                                    mid_q.drafter_is_tree        = false;
                                    mid_q.sam_available          = true;
                                    mid_q.sam_available_k        = n_mid;
                                    mid_q.sam_match_len          = mid_sinfo.match_len;
                                    mid_q.max_tokens_remaining   = rem_cap;
                                    if (bayesian_spec_.would_prefer_sam_const(mid_q)) {
                                        stop_w = true;
                                        while_sam_hijack = true;
                                        ++bayesian_spec_while_hijacks_;
                                    }
                                }
                            }
                        }
                        if (stop_w) {
                            std::atomic_thread_fence(std::memory_order_release);
                            int32_t expected = kCancelNone;
                            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_while_io_->host_cancel))
                                .compare_exchange_strong(expected, kCancelClientAbort,
                                                         std::memory_order_acq_rel, std::memory_order_relaxed);
                            if (!client_ok || hit_eos || hit_user_stop || st.completion_tokens >= max_gen) {
                                s_idx += 1;
                                break;
                            }
                        } else if (solo_promote_requested_.load(std::memory_order_acquire)) {
                            int32_t expected = kCancelNone;
                            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_while_io_->host_cancel))
                                .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                                         std::memory_order_acq_rel, std::memory_order_relaxed);
                        }
                        s_idx += 1;
                        continue;
                    }
                    if (solo_promote_requested_.load(std::memory_order_acquire)) {
                        int32_t expected = kCancelNone;
                        std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_while_io_->host_cancel))
                            .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                                     std::memory_order_acq_rel, std::memory_order_relaxed);
                    }
                    if (cudaEventQuery(ev_done_) == cudaSuccess) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        while (s_idx < steps && h_while_io_->out_ring[s_idx] >= 0) {
                            const int32_t tk2 = h_while_io_->out_ring[s_idx];
                            next_tok = tk2;
                            st.t1_tail_rounds += 1;
                            if (!client_ok || hit_eos || hit_user_stop || st.completion_tokens >= max_gen) break;
                            if (!emit_token(tk2) || st.completion_tokens >= max_gen) break;
                            s_idx += 1;
                        }
                        break;
                    }
                    FN_CPU_PAUSE();
                }
                while (cudaEventQuery(ev_done_) == cudaErrorNotReady) {
                    poll_service_ple_request();
                    FN_CPU_PAUSE();
                }
                OPTC_CK(cudaEventSynchronize(ev_done_));

                int actual_steps = 0;
                while (actual_steps < steps && h_while_io_->out_ring[actual_steps] >= 0) actual_steps += 1;
                cur_pos_ = start_pos + actual_steps;
                if (actual_steps > 0) {
                    advance_ple_hist(ple_hist_, init_tok);
                    if (live_valid_) live_tokens_.push_back(init_tok);
                    vram_append_tokens_.push_back(init_tok);
                    for (int s = 0; s + 1 < actual_steps; ++s) {
                        const int32_t fed = h_while_io_->out_ring[s];
                        advance_ple_hist(ple_hist_, fed);
                        if (live_valid_) live_tokens_.push_back(fed);
                        vram_append_tokens_.push_back(fed);
                    }
                    if (live_valid_ && static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                    if (static_cast<int>(vram_append_tokens_.size()) != cur_pos_) vram_append_tokens_.clear();
                }
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + wrap_cost + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(-1);
                    if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                }
                if (can_promote_now(/*need_wrap_now=*/false, client_ok)) {
                    promoted_out = true;
                    promote_anchor_tok = next_tok;
                    break;
                }
                continue;
            }
#endif

            // Path G: Zero-Sync Parallel Grammar-Collapsed Speculative Verification (`TVD = 0` exact!)
            if (has_fsm && use_pen == 0 && !(cold_kv_enabled_ && cold_kv_v2_) &&
                !solo_fsm->is_dead() && !solo_fsm->is_finished() &&
                chunk_cap >= 2 && cur_pos_ + 4 <= max_ctx_) {
                const int max_k_cap = (std::min)({
                    static_cast<int>(fn_launch::kMaxSpecCap) - 1,
                    31,
                    chunk_cap - 1,
                    max_ctx_ - cur_pos_ - 3
                });
                if (max_k_cap >= 1) {
                    GrammarSpecPlan gplan;
                    bool used_pure_bridge = false;
                    if (!solo_fsm->in_thinking_prefix()) {
                        GrammarSpecPlan bplan = solo_fsm->build_spec_plan(
                            nullptr, 0, max_k_cap, nullptr,
                            /*allow_bridge_stitch=*/true,
                            /*allow_schema_key_order=*/!drafter_enabled_);
                        const int nb = static_cast<int>(bplan.draft_tokens.size());
                        if ((!drafter_enabled_ && nb >= 1) || nb >= 4 || (nb >= 1 && bplan.reaches_eos)) {
                            gplan = std::move(bplan);
                            used_pure_bridge = true;
                        }
                    }
                    if (!used_pure_bridge && drafter_enabled_) {
                        int32_t d_raw[fn_launch::kMaxSpecCap];
                        std::vector<int32_t> cand_ids;
                        int cand_k = 0;
                        const int n_dr = draft_dflash2_linear_to_host_locked(
                            next_tok, cur_pos_, d_raw, max_k_cap, cand_ids, cand_k);
                        std::vector<GrammarSpecCandidateList> c_lists;
                        if (n_dr > 0 && cand_k > 0 &&
                            cand_ids.size() >= static_cast<size_t>(n_dr) * static_cast<size_t>(cand_k)) {
                            c_lists.resize(static_cast<size_t>(n_dr));
                            for (int i = 0; i < n_dr; ++i) {
                                c_lists[static_cast<size_t>(i)] = GrammarSpecCandidateList{
                                    cand_ids.data() + static_cast<size_t>(i) * static_cast<size_t>(cand_k),
                                    nullptr, cand_k
                                };
                            }
                        }
                        gplan = solo_fsm->build_spec_plan(
                            (n_dr > 0) ? d_raw : nullptr, n_dr, max_k_cap,
                            c_lists.empty() ? nullptr : c_lists.data(),
                            /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
                    }

                    const int K_run = static_cast<int>(gplan.draft_tokens.size());
                    if (K_run >= 1) {
                        int32_t g_emitted[fn_launch::kMaxSpecCap];
                        GpuTokenLogprobPod g_lps[fn_launch::kMaxSpecCap];
                        int g_acc = 0;
                        const int n_commit = sam_verify_burst_masked_locked(
                            next_tok, gplan.draft_tokens.data(), K_run, sp, greedy,
                            *solo_fsm, gplan.row_states, g_emitted, g_acc,
                            req.logprobs ? req.top_logprobs : -1,
                            req.logprobs ? g_lps : nullptr);
                        st.spec_rounds   += 1;
                        st.spec_drafted  += K_run;
                        st.spec_accepted += g_acc;
                        st.spec_emitted  += n_commit;
                        if (live_valid_) {
                            live_tokens_.push_back(next_tok);
                            for (int k = 0; k < g_acc; ++k) {
                                live_tokens_.push_back(gplan.draft_tokens[static_cast<size_t>(k)]);
                            }
                            if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
                        }
                        for (int k = 0; k < n_commit; ++k) {
                            next_tok = g_emitted[k];
                            if (!emit_token(next_tok, req.logprobs ? &g_lps[k] : nullptr)) break;
                            if (st.completion_tokens >= max_gen) break;
                        }
                        if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                            st.completion_tokens + wrap_cost + 1 < max_gen) {
                            hit_eos = false;
                            next_tok = inject_think_wrap(-1);
                            if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                        }
                        continue;
                    }
                }
            }

            // Path C: Single-step T=1 CUDA Graph fallback (or eager FSM-masked step when response_format is active!)
            const int32_t fed = next_tok;
            const auto t_c0 = std::chrono::steady_clock::now();
            GpuTokenLogprobPod t1_lp_pod{};
            next_tok = has_fsm
                ? decode_step_t1_masked_locked(
                      fed, sp, greedy, use_pen, *solo_fsm,
                      req.logprobs ? req.top_logprobs : -1,
                      req.logprobs ? &t1_lp_pod : nullptr)
                : decode_step_t1_graphed_locked(
                      fed, sp, greedy, use_pen,
                      req.logprobs ? req.top_logprobs : -1,
                      req.logprobs ? &t1_lp_pod : nullptr);
            const double t1_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_c0).count();
            if (bayesian_active) {
                SpecStepOutcome out{};
                out.action              = SpecActionKind::PLAIN;
                out.width_k             = 0;
                out.n_accepted          = 0;
                out.is_sampled          = !greedy;
                out.observed_latency_ms = t1_ms;
                bayesian_spec_.observe_outcome(out);
            }
            if (live_valid_) {
                live_tokens_.push_back(fed);
                if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
            }
            st.t1_tail_rounds += 1;
            if (!emit_token(next_tok, req.logprobs ? &t1_lp_pod : nullptr)) {
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + wrap_cost + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(-1);
                    if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                }
            }
        }

        if (!promoted_out && client_ok) {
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

        if (promoted_out) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
            sync_pending_snapshot_locked();

            pending_solo_handoff_                   = SoloPromoteHandoff{};
            pending_solo_handoff_.slot_id           = 0;
            pending_solo_handoff_.committed_pos     = cur_pos_;
            pending_solo_handoff_.prompt_tokens     = st.prompt_tokens;
            pending_solo_handoff_.cache_n           = st.cache_n;
            pending_solo_handoff_.emitted_tokens    = st.completion_tokens;
            pending_solo_handoff_.next_anchor_tok   = promote_anchor_tok;
            if (live_valid_ && static_cast<int>(live_tokens_.size()) == cur_pos_) {
                pending_solo_handoff_.live_tokens = live_tokens_;
            } else {
                pending_solo_handoff_.live_tokens = prompt_ids;
                if (cur_pos_ > prompt_n && solo_emitted_ids.size() > 1) {
                    const size_t need_extra  = static_cast<size_t>(cur_pos_ - prompt_n);
                    const size_t avail_extra = (std::min)(need_extra, solo_emitted_ids.size() - 1ULL);
                    pending_solo_handoff_.live_tokens.insert(
                        pending_solo_handoff_.live_tokens.end(),
                        solo_emitted_ids.begin(),
                        solo_emitted_ids.begin() + static_cast<std::ptrdiff_t>(avail_extra));
                }
            }
            pending_solo_handoff_.solo_prefill_ms   = st.prefill_ms;
            pending_solo_handoff_.solo_decode_ms    = st.decode_ms;
            pending_solo_handoff_.utf8_carry        = std::move(utf8_carry);
            pending_solo_handoff_.pending_stop_text = std::move(stop_filter.buf);
            pending_solo_ple_history_               = ple_hist_;

            fn_batch::FlashNextBatchSampleParamsDevice bsp{};
            bsp.temperature        = sp.temperature;
            bsp.top_k              = sp.top_k;
            bsp.top_p              = sp.top_p;
            bsp.min_p              = sp.min_p;
            bsp.presence_penalty   = sp.presence_penalty;
            bsp.frequency_penalty  = sp.frequency_penalty;
            bsp.repetition_penalty = sp.repetition_penalty;
            bsp.pos                = cur_pos_;
            bsp.seed               = sp.seed;

            pending_solo_sp_        = bsp;
            pending_solo_use_pen_   = (use_pen != 0);
            pending_solo_pen_counts_.clear();
            if (pending_solo_use_pen_) {
                for (int32_t tk : solo_emitted_ids) {
                    if (tk >= 0 && tk < V_) {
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
                const size_t keep = (std::min)(solo_emitted_ids.size(), static_cast<size_t>(1024ULL));
                pending_solo_think_.think_gen_ids.assign(
                    solo_emitted_ids.end() - static_cast<std::ptrdiff_t>(keep),
                    solo_emitted_ids.end());
            }

            solo_promoted_pending_ = true;
            st.finish_reason       = "promoted";
            return st;
        }

        clear_solo_promote_cancel();

        // Wave 2B Lever #5: Complete any in-flight async host snapshot & write through durably to NVMe!
        if (disk_kv_cache_ && snap_in_flight_) {
            sync_pending_snapshot_locked();
        }

        st.finish_reason = (hit_eos || hit_user_stop) ? "stop"
                         : (st.completion_tokens >= max_gen ? "length" : "stop");
        return st;
    }

    // ========================================================================
    // Section 4i: Check 11 — 10x CUDA Graph Determinism (`diff_bits == 0`) & Lossless Spec Parity
    // ========================================================================
    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_pending_snapshot_locked();
        if (steps < 1) steps = 4;
        if (replays < 2) replays = 10;

        fn_launch::SampleParamsDevice sp{};
        sp.top_k = 1;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.seed = 0x12345678ULL;

        std::vector<int32_t> prompt_ids = {
            normalize_tok_id(shape_.bos_token_id),
            normalize_tok_id(32),
            normalize_tok_id(65),
            normalize_tok_id(66)
        };

        // 1) 10x Plain T=1 CUDA Graph replay -> diff_bits == 0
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
                    err_out = "FlashNext Plain T=1 token mismatch on replay " + std::to_string(rep);
                    return false;
                }
                for (int i = 0; i < V_; ++i) {
                    if (cur_bits[static_cast<size_t>(i)] != ref_bits[static_cast<size_t>(i)]) {
                        err_out = "FlashNext Plain T=1 logit diff_bits!=0 at idx=" + std::to_string(i);
                        return false;
                    }
                }
            }
        }

        // 2) Lossless DFlash-2 parity (Plain T=1 == DFlash-2 Spec!) when drafter attached
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (drafter_enabled_ && !tiered_moe_enabled_) {
            const int B = use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size;
            ensure_spec_graph_impl(/*greedy=*/true, /*is_while=*/false);

            const int kParitySteps = (std::min)(steps + 1, 16);
            std::vector<int32_t> spec_seq;
            reset_live_state_locked();
            int32_t tok_s = prefill_sequence_locked(prompt_ids, sp, /*greedy=*/true, /*use_pen=*/0);
            spec_seq.push_back(tok_s);

            while (static_cast<int>(spec_seq.size()) < kParitySteps) {
                const int rem = kParitySteps - static_cast<int>(spec_seq.size());
                fn_launch::SpecWhileControlDevice ctrl{};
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

                h_ple_io_->req_seq      = ple_seq_counter_;
                h_ple_io_->root_req_seq = last_serviced_root_seq_;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                last_serviced_ple_seq_  = ple_seq_counter_;
                last_root_valid_        = false;
                fn_launch::PleServiceMappedIO* split_root_io =
                    (ple_loaded_ && ple_prefetcher_running_ && fn_ple_split_root_enabled()) ? d_ple_io_ : nullptr;

                ensure_vmm_kv_committed_for_len_locked((std::min)(max_ctx_, cur_pos_ + B + 2));
                fn_launch::spec_while_init(
                    d_spec_ctrl_, d_sp_, d_anchor_tok_, d_anchor_pos_,
                    d_use_pen_, d_draft_temp_, d_draft_seed_, d_tree_tau_, d_ple_hist_, split_root_io,
                    sp, ctrl, 0.0f, sp.seed, effective_tree_tau(0.0f),
                    ple_hist_.prev1, ple_hist_.prev2, ple_seq_counter_, last_serviced_root_seq_, st_main_);
                OPTC_CK(cudaGraphLaunch(g_spec_greedy_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                while (cudaEventQuery(ev_done_) == cudaErrorNotReady) {
                    poll_service_ple_request();
                    FN_CPU_PAUSE();
                }
                OPTC_CK(cudaEventSynchronize(ev_done_));

                const auto& rec = h_spec_while_io_->rounds[0];
                const int nc = (std::max)(1, (std::min)(static_cast<int>(rec.n_commit_ready), B));
                for (int k = 0; k < nc; ++k) advance_ple_hist(ple_hist_, rec.draft_tok[k]);
                cur_pos_ = h_spec_while_io_->next_anchor_pos;
                for (int k = 0; k < nc && static_cast<int>(spec_seq.size()) < kParitySteps; ++k) {
                    tok_s = rec.pred_tok[k];
                    spec_seq.push_back(tok_s);
                }
            }

            for (int i = 0; i < kParitySteps; ++i) {
                if (spec_seq[static_cast<size_t>(i)] != ref_seq[static_cast<size_t>(i)]) {
                    err_out = "FlashNext DFlash-2 parity mismatch at step " + std::to_string(i) +
                              " (plain=" + std::to_string(ref_seq[static_cast<size_t>(i)]) +
                              " spec=" + std::to_string(spec_seq[static_cast<size_t>(i)]) + ")";
                    return false;
                }
            }
        }
#endif

        // 3) Lossless SessionSam parity check (Plain T=1 == SAM K=63 burst!)
        if (sam_enabled_) {
            const int kSamCheck = (std::min)(steps + 1, 8);
            reset_live_state_locked();
            int32_t anchor = prefill_sequence_locked(prompt_ids, sp, /*greedy=*/true, /*use_pen=*/0);
            if (anchor != ref_seq[0]) {
                err_out = "FlashNext SAM prefill mismatch";
                return false;
            }
            if (kSamCheck >= 3) {
                int32_t cands[8];
                for (int i = 0; i < kSamCheck - 2; ++i) cands[i] = ref_seq[static_cast<size_t>(1 + i)];
                int32_t emitted[16];
                int acc = 0;
                const int nc = sam_verify_burst_locked(anchor, cands, kSamCheck - 2, sp, true, emitted, acc);
                if (nc != kSamCheck - 1 || acc != kSamCheck - 2) {
                    err_out = "FlashNext SAM lossless accept check failed (acc=" + std::to_string(acc) + ")";
                    return false;
                }
                for (int i = 0; i < nc; ++i) {
                    if (emitted[i] != ref_seq[static_cast<size_t>(1 + i)]) {
                        err_out = "FlashNext SAM token mismatch at idx=" + std::to_string(i);
                        return false;
                    }
                }
            }
        }

        reset_live_state_locked();
        live_tokens_.clear();
        live_valid_ = false;
        OPTC_CK(cudaStreamSynchronize(st_main_));
        std::printf("  [PASS 11/11] Flash-Next %dx CUDA Graph Determinism (diff_bits=0) + Lossless Spec/SAM Parity!\n", replays);
        return true;
    }

    // =========================================================================
    // Section 4j: Phase 4b Continuous Batching (`c=2..64`) — All 11 `IModelRunner` Overrides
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
        if (!tok_ || !chat_tmpl_) {
            err_out = "FlashNextRunner tokenizer or chat template not initialized";
            return false;
        }
        try {
            const std::string eff_reasoning = !req.reasoning_effort.empty() ? req.reasoning_effort : cfg_.reasoning_effort;
            const std::string prompt = req.use_raw_prompt
                ? req.raw_prompt
                : chat_tmpl_->format_prompt_with_options(
                      req.messages, req.enable_thinking, req.tools_json, eff_reasoning, req.preserve_thinking);
            std::vector<int32_t> ids = tok_->encode(prompt);
            if (ids.empty()) ids.push_back(normalize_tok_id(shape_.bos_token_id));
            for (int32_t& id : ids) id = normalize_tok_id(id);
            out_tokens = std::move(ids);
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
        if (!tok_ || token_id < 0 || token_id >= V_) {
            out_piece.clear();
            return false;
        }
        out_piece = tok_->decode_stream_piece(token_id, utf8_carry);
        return true;
    }

    std::string decode_single_token_raw(int32_t token_id) const override {
        if (!tok_ || token_id < 0 || token_id >= V_) {
            return {};
        }
        return tok_->decode_token(token_id);
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        return is_eos_token(token_id);
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        out_cache_n = 0;
        if (!batch_ready_) {
            err_out = "FlashNextRunner continuous batching resources not initialized";
            return false;
        }
        if (init.slot_id < 0 || init.slot_id >= batch_max_slots_configured_) {
            err_out = "batch_admit_slot: slot_id out of configured range";
            return false;
        }
        const int32_t prompt_n = static_cast<int32_t>(init.prompt_tokens.size());
        if (prompt_n <= 0) {
            err_out = "batch_admit_slot: prompt_tokens must be non-empty";
            return false;
        }
        if (prompt_n >= max_ctx_) {
            err_out = "batch_admit_slot: prompt length (" + std::to_string(prompt_n) +
                      ") exceeds max_context (" + std::to_string(max_ctx_) + ")";
            return false;
        }

        init_batch_engine_scratch();
        if (solo_promoted_pending_) {
            err_out = "batch_admit_slot: solo promotion handoff is pending";
            return false;
        }
        if (!tl_loaded_ && init.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(init.thinkingless_scale) != 0.0f) {
            err_out = "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>";
            return false;
        }
        const float slot_tl_scale = resolve_thinkingless_scale(
            tl_loaded_, tl_default_scale_, tl_gate_,
            init.has_thinkingless_scale, init.thinkingless_scale,
            init.enable_thinking, init.reasoning_effort, cfg_.reasoning_effort,
            ReasoningEffortLevel::Unknown, /*treat_default_thinking_as_high=*/true);
        const uint64_t slot_steering_salt = thinkingless_prefix_salt(slot_tl_scale, tl_fingerprint_);

        const int sid = init.slot_id;
        if (batch_slots_[static_cast<size_t>(sid)].active) {
            release_batch_slot_locked(sid);
        }

        // Reclaim solo VMM KV pages before batch growth so solo + batch never stay doubly committed!
        // Note: solo `vram_ckpt_` is kept untouched here and only released lazily if active batch
        // speculation actually needs VRAM headroom for `draft_kv_slab_` / `batch_spec_arena_`.
        if (sid == 0 || vmm_kv_committed_bytes() > 0ULL) {
            sync_pending_snapshot_locked();
            sync_pending_restore_locked();
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            invalidate_solo_live_state_locked();
            trim_vmm_kv_to_zero_locked();
        }

        // Acquire per-slot contiguous GDN+PLE+idx_k_raw recurrent slab (`Slot[0]` aliases solo slab with 0 VMM!)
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
                        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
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
        // Requires BOTH QSA KV pages in `qsa_kv_pool_` AND matching GDN+PLE+idx_k_raw boundary slab + `PleNgramHistory`!
        int32_t                   cow_blocks_hit  = 0;
        uint64_t                  last_hit_hash   = 0ULL;
        const FnBatchCowGdnEntry* matched_gdn_ent = nullptr;
        const int32_t max_cow_blocks = (prompt_n > 1) ? ((prompt_n - 1) / kKvPageTokens) : 0;
        std::vector<uint64_t> block_hashes;
        if (n_qsa_layers_ > 0 && max_cow_blocks > 0 && qsa_kv_pool_.is_valid()) {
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
            std::vector<const FnBatchCowGdnEntry*> gdn_entries(static_cast<size_t>(max_cow_blocks), nullptr);
            for (int32_t b = 1; b <= max_cow_blocks; ++b) {
                const auto* gdn_ent = lookup_cow_gdn_entry_locked(
                    block_hashes[static_cast<size_t>(b - 1)], b * kKvPageTokens);
                if (gdn_ent != nullptr && gdn_ent->slab_buf.ptr != nullptr &&
                    gdn_ent->slab_buf.bytes == batch_slot_slab_bytes_) {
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
                    const FnBatchCowGdnEntry* best_ent = nullptr;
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
                            (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                        }
                    } else {
                        qsa_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                    }
                }
            }
        }

        // Reserve QSA KV lease for remaining uncached prompt pages BEFORE issuing any slab H2D/memset!
        uint64_t lease_id    = 0ULL;
        int32_t  lease_pages = 0;
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            const int32_t prompt_pages = (prompt_n + kKvPageTokens - 1) / kKvPageTokens;
            lease_pages = (std::max)(int32_t{0}, static_cast<int32_t>(prompt_pages - cow_blocks_hit));
            if (!qsa_kv_pool_.try_reserve_lease(sid, lease_pages, lease_id)) {
                if (cow_blocks_hit > 0) {
                    qsa_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                    (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                }
                if (state_slab_.is_valid()) {
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                }
                err_out = "batch_admit_slot: failed to reserve QSA KV lease: " + qsa_kv_pool_.last_error();
                return false;
            }
            if (cow_blocks_hit > 0) {
                (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
            }
        }

        // Restore CoW GDN+PLE+idx_k_raw slab OR zero fresh slot slab cleanly on st_main_!
        const int32_t ple_eos = batch_ple_eos_id();
        if (slot_ptr != nullptr && batch_slot_slab_bytes_ > 0ULL) {
            if (cow_blocks_hit > 0 && matched_gdn_ent != nullptr) {
                const cudaError_t ce = cudaMemcpyAsync(
                    slot_ptr, matched_gdn_ent->slab_buf.ptr, batch_slot_slab_bytes_,
                    cudaMemcpyHostToDevice, st_main_);
                if (ce != cudaSuccess) {
                    if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
                    if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                    }
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                    err_out = std::string("batch_admit_slot: pinned GDN/PLE H2D restore failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                slot_ple_histories_[static_cast<size_t>(sid)] = matched_gdn_ent->ple_history;
                note_cow_gdn_hit_locked(last_hit_hash);
            } else {
                const cudaError_t ce = cudaMemsetAsync(slot_ptr, 0, batch_slot_slab_bytes_, st_main_);
                if (ce != cudaSuccess) {
                    if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                    }
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                    err_out = std::string("batch_admit_slot: slab cudaMemsetAsync failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                slot_ple_histories_[static_cast<size_t>(sid)] = fn_launch::PleNgramHistoryPod{ple_eos, ple_eos};
            }
        } else {
            slot_ple_histories_[static_cast<size_t>(sid)] = fn_launch::PleNgramHistoryPod{ple_eos, ple_eos};
        }

        // Resolve per-slot sampling parameters identically to solo `generate()`
        const float raw_temp    = init.has_temperature        ? init.temperature        : cfg_.default_temperature;
        const float eff_temp    = (raw_temp < 0.0f) ? 0.0f : raw_temp;
        const float eff_top_p   = init.has_top_p              ? init.top_p              : cfg_.default_top_p;
        const int   eff_top_k   = init.has_top_k              ? init.top_k              : cfg_.default_top_k;
        const float eff_min_p   = init.has_min_p
            ? (std::max)(0.0f, (std::min)(0.9999f, init.min_p)) : 0.0f;
        const uint64_t eff_seed = (init.has_seed && init.seed != 0) ? init.seed : 0x517CC1B727220A95ULL;
        const float eff_pres    = init.has_presence_penalty   ? init.presence_penalty   : cfg_.default_presence_penalty;
        const float eff_freq    = init.has_frequency_penalty  ? init.frequency_penalty  : cfg_.default_frequency_penalty;
        const float eff_rep_raw = init.has_repetition_penalty ? init.repetition_penalty : cfg_.default_repetition_penalty;
        const float eff_rep     = (eff_rep_raw > 0.0f && eff_rep_raw != 1.0f) ? eff_rep_raw : 1.0f;

        fn_batch::FlashNextBatchSampleParamsDevice sp{};
        const int clamped_topk = (eff_temp <= 0.0f)
            ? 1 : (std::max)(1, (std::min)(eff_top_k, fn_batch::kFnBatchSamplerMaxTopK));
        const bool is_greedy = (eff_temp <= 0.0f || clamped_topk <= 1);
        sp.temperature        = is_greedy ? 0.0f : eff_temp;
        sp.top_k              = is_greedy ? 1 : clamped_topk;
        sp.top_p              = (std::max)(0.01f, (std::min)(1.0f, eff_top_p));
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
        sl.sample_params      = sp;
        sl.use_pen            = (!is_greedy) &&
                                (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || sp.repetition_penalty != 1.0f);
        sl.prompt_tokens      = init.prompt_tokens;
        if (init.response_format.active()) {
            std::string fsm_err;
            sl.fsm = create_configured_fsm(
                init.response_format, *tok_, fsm_vcache_, "flash_next_exl3",
                init.enable_thinking, init.use_raw_prompt, &fsm_err, &eos_ids_);
            if (!sl.fsm) {
                sl.reset();
                if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                    qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                    (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                }
                state_slab_.release_slot(sid);
                state_slab_ptrs_dirty_ = true;
                err_out = fsm_err.empty() ? "batch_admit_slot: invalid response_format schema" : fsm_err;
                return false;
            }
        }

        // Initialize per-slot `<think>` answer-room reserve & loop-detection state (matches solo `generate()`)
        int slot_max_gen = (init.max_tokens > 0) ? init.max_tokens : 64;
        const int slot_avail_ctx = (std::max)(1, max_ctx_ - prompt_n - 2);
        if (slot_max_gen > slot_avail_ctx) slot_max_gen = slot_avail_ctx;
        const bool slot_think_wrap = init.enable_thinking && supports_think_ &&
                                     !think_wrap_str_.empty() && !think_wrap_raw_ids_.empty();
        const int slot_reserve = slot_think_wrap ? compute_answer_room_reserve(slot_max_gen) : 0;
        const int wrap_cost    = slot_think_wrap
            ? (std::min)(static_cast<int>(think_wrap_raw_ids_.size()), (std::max)(1, slot_max_gen / 4)) : 0;
        sl.use_think_wrap      = slot_think_wrap;
        sl.in_think            = slot_think_wrap;
        sl.wrap_triggered      = false;
        sl.max_gen             = slot_max_gen;
        sl.gen_n               = 0;
        sl.think_budget        = (slot_reserve > 0 && slot_max_gen > slot_reserve + wrap_cost + 1)
            ? (slot_max_gen - slot_reserve - wrap_cost)
            : ((slot_reserve > 0 && slot_max_gen >= 32) ? (std::max)(1, slot_max_gen / 4) : slot_max_gen);

        if (d_batch_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            for (int q = 0; q < n_qsa_layers_; ++q) {
                (void)cudaMemsetAsync(
                    d_batch_idx_q_prev_valid_ + static_cast<size_t>(q) * fn_batch::kFnBatchMaxSlots + init.slot_id,
                    0, sizeof(int32_t), st_main_);
            }
        }
        if (d_batch_stride_step_ != nullptr) {
            (void)cudaMemsetAsync(d_batch_stride_step_, 0, sizeof(int32_t), st_main_);
        }
        out_cache_n = cow_blocks_hit * kKvPageTokens;
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!batch_ready_ || slot_id < 0 || slot_id >= batch_max_slots_configured_) {
            return;
        }
        release_batch_slot_locked(slot_id);
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto t_step0 = std::chrono::steady_clock::now();
        BatchStepResult res{};
        if (!batch_ready_) {
            res.ok = false;
            return res;
        }

        const int n_ops = static_cast<int>(plan.seq_ops.size());
        if (n_ops == 0 || plan.total_rows <= 0) {
            res.ok = true;
            populate_batch_pool_stats(res);
            return res;
        }

        // Independent decode_rows & varlen_rows validation (`separate_decode_prefill_budget = true`)
        const int64_t max_row_cap = static_cast<int64_t>(
            (std::min)(fn_batch::kFnBatchMaxTokBudget, max_batch_cap_));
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
        if (n_ops > fn_batch::kFnBatchMaxSlots ||
            decode_rows > max_row_cap ||
            varlen_rows > max_row_cap) {
            res.ok = false;
            populate_batch_pool_stats(res);
            return res;
        }

        // Step 1: Validate ops and allocate/CoW-guard QSA KV pages.
        std::array<bool, fn_batch::kFnBatchMaxSlots>        op_failed{};
        std::array<std::string, fn_batch::kFnBatchMaxSlots> op_err{};
        std::array<bool, fn_batch::kFnBatchMaxSlots>        slot_bt_dirty{};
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
            if (op.n_tokens <= 0 || op.start_pos < 0 ||
                (static_cast<int64_t>(op.start_pos) + static_cast<int64_t>(op.n_tokens)) > static_cast<int64_t>(max_ctx_) ||
                op.token_offset < 0 ||
                (static_cast<int64_t>(op.token_offset) + static_cast<int64_t>(op.n_tokens)) > static_cast<int64_t>(plan.flat_token_ids.size())) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch step op position or token slice out of bounds";
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                const int32_t end_pos      = op.start_pos + op.n_tokens;
                const int32_t pages_needed = (end_pos + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed - sl.num_qsa_pages;
                    if (!ensure_kv_commit_headroom_locked(delta)) {
                        op_failed[static_cast<size_t>(i)] = true;
                        op_err[static_cast<size_t>(i)]    = "QSA KV page commit exceeds unified VRAM budget ceiling";
                        continue;
                    }
                    if (sl.lease_id != 0ULL) {
                        const int32_t need_mat = sl.lease_materialized + delta;
                        if (need_mat > sl.lease_reserved) {
                            const int32_t ext = need_mat - sl.lease_reserved;
                            if (!qsa_kv_pool_.try_extend_lease(sl.lease_id, ext)) {
                                op_failed[static_cast<size_t>(i)] = true;
                                op_err[static_cast<size_t>(i)]    = "QSA KV pool lease extension failed: " + qsa_kv_pool_.last_error();
                                continue;
                            }
                            sl.lease_reserved += ext;
                        }
                    }
                    std::vector<int32_t> new_pages;
                    if (!qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        op_failed[static_cast<size_t>(i)] = true;
                        op_err[static_cast<size_t>(i)]    = "QSA KV page allocation failed: " + qsa_kv_pool_.last_error();
                        continue;
                    }
                    sl.num_qsa_pages += delta;
                    if (sl.lease_id != 0ULL) {
                        sl.lease_materialized += delta;
                    }
                    slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                const int32_t first_lp = op.start_pos / kKvPageTokens;
                const int32_t last_lp  = (op.start_pos + op.n_tokens - 1) / kKvPageTokens;
                const int32_t cow_lim  = (std::min)(last_lp, sl.registered_blocks - 1);
                if (first_lp <= cow_lim) {
                    const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                    bool cow_ok = true;
                    for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                        const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                            ? bt_before[static_cast<size_t>(lp)] : -1;
                        if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                            !ensure_kv_commit_headroom_locked(1)) {
                            op_failed[static_cast<size_t>(i)] = true;
                            op_err[static_cast<size_t>(i)]    = "QSA KV CoW writable page commit exceeds unified VRAM budget ceiling";
                            cow_ok = false;
                            break;
                        }
                        const int32_t wp = qsa_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id);
                        if (wp < 0) {
                            op_failed[static_cast<size_t>(i)] = true;
                            op_err[static_cast<size_t>(i)]    = "QSA KV CoW writable guard failed: " + qsa_kv_pool_.last_error();
                            cow_ok = false;
                            break;
                        }
                        if (wp != old_pid) {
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
                if (op.slot_id < batch_max_slots_configured_ &&
                    batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                }
                res.slot_outputs.push_back(std::move(out));
            }
            populate_batch_pool_stats(res);
            res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            return res;
        }

        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                if (slot_bt_dirty[static_cast<size_t>(sid)]) {
                    OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_) ? cudaSuccess : cudaErrorUnknown);
                }
            }
        }
        if (state_slab_ptrs_dirty_ && state_slab_.is_valid()) {
            OPTC_CK(state_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            state_slab_ptrs_dirty_ = false;
        }

        const fn_batch::FlashNextBatchQsaKvDesc kv_desc =
            (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid())
                ? fn_batch::to_fn_batch_qsa_kv_desc(qsa_kv_pool_.device_view())
                : fn_batch::FlashNextBatchQsaKvDesc{};

        // Step 2: Partition valid ops into pure 1-token decode ops vs varlen prefill ops.
        std::array<int32_t, fn_batch::kFnBatchMaxSlots> decode_op_indices{};
        std::array<int32_t, fn_batch::kFnBatchMaxSlots> varlen_op_indices{};
        int n_decode_ops = 0;
        int n_varlen_ops = 0;
        bool any_decode_logprobs = false;
        bool any_decode_rf = false;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            if (!op.is_prefill && op.n_tokens == 1 && op.emit_logits) {
                decode_op_indices[static_cast<size_t>(n_decode_ops++)] = i;
                if (op.logprobs) any_decode_logprobs = true;
                if (batch_slots_[static_cast<size_t>(op.slot_id)].fsm != nullptr) any_decode_rf = true;
            } else {
                varlen_op_indices[static_cast<size_t>(n_varlen_ops++)] = i;
            }
        }

        // Zero-sync parallel batched grammar-collapsed speculation (`c = 1..8`, `100% TVD = 0`).
        // Out-of-line helper preserves 0.0% overhead on unconstrained batches.
        if (any_decode_rf &&
            !any_decode_logprobs &&
            optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) &&
            plan.spec_draft_k > 0 &&
            n_varlen_ops == 0 &&
            n_decode_ops >= 1 &&
            n_decode_ops <= fn_batch::kFnBatchSpecMaxSlots &&
            count_active_batch_slots_locked() <= fn_batch::kFnBatchSpecMaxSlots) {
            if (submit_batch_grammar_spec_step_locked(
                    plan, decode_op_indices, n_decode_ops, op_failed, op_err, kv_desc, res, t_step0)) {
                return res;
            }
        }

        // PR #39 Batched DFlash-2 Speculation fast-path (`1 <= n_decode_ops <= 8`, pure decode, `spec_draft_k > 0`):
        // Leaves cold `c = 1` solo fast path and `c > 8` (`spec_draft_k == 0` or `active_slots > 8`) bucketed CUDA-graph decode 100% untouched!
        // Bypassed whenever any decode op requests `logprobs == true` or active `response_format`.
        if (!any_decode_logprobs &&
            !any_decode_rf &&
            plan.spec_draft_k > 0 &&
            optc_batch_spec_is_active_for_caps(batch_caps_) &&
            n_varlen_ops == 0 &&
            n_decode_ops >= 1 &&
            n_decode_ops <= fn_batch::kFnBatchSpecMaxSlots &&
            count_active_batch_slots_locked() <= fn_batch::kFnBatchSpecMaxSlots) {
            if (submit_batch_spec_step_locked(
                    plan, decode_op_indices, n_decode_ops, op_failed, op_err, kv_desc, res, t_step0)) {
                return res;
            }
        }

        std::array<int32_t, fn_batch::kFnBatchMaxSlots>            op_sampled_tok{};
        std::array<bool, fn_batch::kFnBatchMaxSlots>               op_has_sampled_tok{};
        std::array<GpuTokenLogprobPod, fn_batch::kFnBatchMaxSlots> op_logprob{};
        std::array<bool, fn_batch::kFnBatchMaxSlots>               op_has_logprob{};

        // Sub-step 2A: Pure batched decode ops (2-segment CUDA-Graphed buckets {1,2,4,8,16,24,32,40,48,56,64} + overlapped PLE!)
        if (n_decode_ops > 0) {
            const int bucket_b = select_batch_graph_bucket(n_decode_ops);
            const int B = (bucket_b <= static_cast<int>(max_row_cap)) ? bucket_b : n_decode_ops;

            fn_batch::FlashNextBatchStepMetaDevice meta{};
            std::memset(&meta, 0, sizeof(meta));
            for (int r = 0; r < fn_batch::kFnBatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
            for (int s = 0; s < fn_batch::kFnBatchMaxSlots; ++s) {
                meta.seq_slot_id[s]  = -1;
                meta.emit_slot_id[s] = -1;
            }
            meta.n_rows = B;
            meta.n_seqs = 0;
            meta.n_emit = B;

            std::array<int32_t, fn_batch::kFnBatchMaxSlots> flat_toks{};
            std::array<fn_batch::FlashNextBatchSampleParamsDevice, fn_batch::kFnBatchMaxSlots> sp_rows{};
            std::array<int32_t, fn_batch::kFnBatchMaxSlots> dec_top_ks{};
            dec_top_ks.fill(-1);
            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t tk = normalize_tok_id(plan.flat_token_ids[static_cast<size_t>(op.token_offset)]);
                flat_toks[static_cast<size_t>(r)] = tk;
                meta.row_to_slot[r]  = op.slot_id;
                meta.row_pos[r]      = op.start_pos;
                meta.emit_row_idx[r] = r;
                meta.emit_slot_id[r] = op.slot_id;
                meta.emit_pos[r]     = op.start_pos;
                sp_rows[static_cast<size_t>(r)]     = sl.sample_params;
                sp_rows[static_cast<size_t>(r)].pos = op.start_pos;
                if (op.logprobs) {
                    dec_top_ks[static_cast<size_t>(r)] =
                        (std::max)(0, (std::min)(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                }
            }
            for (int r = n_decode_ops; r < B; ++r) {
                flat_toks[static_cast<size_t>(r)] = 0;
                sp_rows[static_cast<size_t>(r)]   = fn_batch::FlashNextBatchSampleParamsDevice{};
            }

            std::vector<fn_batch::FlashNextSparsePenaltyEntry> pen_entries;
            std::array<int32_t, fn_batch::kFnBatchMaxSlots + 1> pen_row_offsets{};
            std::array<int32_t, fn_batch::kFnBatchMaxSlots> pen_use_pen{};
            pack_sparse_penalties_to_host(meta.emit_slot_id, B, pen_entries, pen_row_offsets, pen_use_pen);

            std::array<int32_t, fn_batch::kFnBatchMaxSlots>            dec_out{};
            std::array<GpuTokenLogprobPod, fn_batch::kFnBatchMaxSlots> dec_lp_out{};
            FsmGpuMaskBuffer::BatchUpload dec_fsm_up{};
            if (any_decode_rf) {
                std::vector<JsonSchemaFsm*> row_fsms(static_cast<size_t>(B), nullptr);
                for (int r = 0; r < n_decode_ops; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    row_fsms[static_cast<size_t>(r)] = batch_slots_[static_cast<size_t>(op.slot_id)].fsm.get();
                }
                dec_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V_, st_main_);
            }
            run_batched_decode_step_locked(
                B, flat_toks.data(), meta, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(),
                kv_desc, slab_desc_, dec_out.data(),
                any_decode_logprobs ? dec_top_ks.data() : nullptr,
                any_decode_logprobs ? dec_lp_out.data() : nullptr,
                (dec_fsm_up.n_active_rows > 0) ? &dec_fsm_up : nullptr);

            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                op_sampled_tok[static_cast<size_t>(op_i)]     = dec_out[static_cast<size_t>(r)];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (any_decode_logprobs && dec_top_ks[static_cast<size_t>(r)] >= 0) {
                    op_logprob[static_cast<size_t>(op_i)]     = dec_lp_out[static_cast<size_t>(r)];
                    op_has_logprob[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Sub-step 2B: Varlen prefill ops (`n_rows <= max_row_cap`, overlapped coalesced NVMe PLE!)
        if (n_varlen_ops > 0) {
            fn_batch::FlashNextBatchStepMetaDevice meta{};
            std::memset(&meta, 0, sizeof(meta));
            for (int r = 0; r < fn_batch::kFnBatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
            for (int s = 0; s < fn_batch::kFnBatchMaxSlots; ++s) {
                meta.seq_slot_id[s]  = -1;
                meta.emit_slot_id[s] = -1;
            }

            std::vector<int32_t> flat_toks;
            flat_toks.reserve(static_cast<size_t>((std::max)(int64_t{1}, varlen_rows)));
            std::array<fn_batch::FlashNextBatchSampleParamsDevice, fn_batch::kFnBatchMaxSlots> sp_rows{};
            std::array<int32_t, fn_batch::kFnBatchMaxSlots> varlen_emit_op_i{};
            std::array<int32_t, fn_batch::kFnBatchMaxSlots> varlen_top_ks{};
            varlen_top_ks.fill(-1);
            bool any_varlen_logprobs = false;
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
                    const int32_t tk = normalize_tok_id(plan.flat_token_ids[static_cast<size_t>(op.token_offset + k)]);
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
                    if (op.logprobs) {
                        any_varlen_logprobs = true;
                        varlen_top_ks[static_cast<size_t>(emit_cursor)] =
                            (std::max)(0, (std::min)(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                    }
                    ++emit_cursor;
                }
                ++seq_cursor;
            }
            meta.seq_row_start[seq_cursor] = row_cursor;
            meta.n_rows = row_cursor;
            meta.n_seqs = seq_cursor;
            meta.n_emit = emit_cursor;

            std::vector<fn_batch::FlashNextSparsePenaltyEntry> pen_entries;
            std::array<int32_t, fn_batch::kFnBatchMaxSlots + 1> pen_row_offsets{};
            std::array<int32_t, fn_batch::kFnBatchMaxSlots> pen_use_pen{};
            if (emit_cursor > 0) {
                pack_sparse_penalties_to_host(meta.emit_slot_id, emit_cursor, pen_entries, pen_row_offsets, pen_use_pen);
            }

            std::array<int32_t, fn_batch::kFnBatchMaxSlots>            varlen_out{};
            std::array<GpuTokenLogprobPod, fn_batch::kFnBatchMaxSlots> varlen_lp_out{};
            const bool want_varlen_lp = (emit_cursor > 0 && any_varlen_logprobs);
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
                    varlen_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V_, st_main_);
                }
            }
            run_batched_varlen_step_locked(
                row_cursor, seq_cursor, emit_cursor, max_pos_in_step,
                flat_toks.data(), meta, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(),
                kv_desc, slab_desc_, varlen_out.data(),
                want_varlen_lp ? varlen_top_ks.data() : nullptr,
                want_varlen_lp ? varlen_lp_out.data() : nullptr,
                (varlen_fsm_up.n_active_rows > 0) ? &varlen_fsm_up : nullptr);

            for (int e = 0; e < emit_cursor; ++e) {
                const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                op_sampled_tok[static_cast<size_t>(op_i)]     = varlen_out[static_cast<size_t>(e)];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (want_varlen_lp && varlen_top_ks[static_cast<size_t>(e)] >= 0) {
                    op_logprob[static_cast<size_t>(op_i)]     = varlen_lp_out[static_cast<size_t>(e)];
                    op_has_logprob[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Step 3: Update per-slot state, register completed 512-token CoW prefix blocks + GDN/PLE snapshots,
        // apply per-slot `<think>` answer-room wrap, and emit raw tokens.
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
                if (op.slot_id < batch_max_slots_configured_ &&
                    batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                }
                res.slot_outputs.push_back(std::move(out));
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t new_pos = op.start_pos + op.n_tokens;
            sl.cur_pos            = new_pos;
            out.new_pos           = new_pos;
            out.pages_allocated   = sl.num_qsa_pages;
            // Non-spec path did not ingest taps into `draft_kv_slab_`: require 1-step warm-in if re-entering `c <= 8` spec.
            sl.draft_kv_valid     = false;
            sl.draft_kv_len       = 0;

            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid() && !sl.prompt_tokens.empty()) {
                    const int32_t max_reg_blocks = (sl.prompt_n > 1) ? ((sl.prompt_n - 1) / kKvPageTokens) : 0;
                    const int32_t done_blocks    = (std::min)(max_reg_blocks, new_pos / kKvPageTokens);
                    if (done_blocks > sl.hashed_blocks) {
                        const auto bt = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                        uint64_t h    = sl.last_block_hash;
                        int32_t  new_hashed_blocks = sl.hashed_blocks;
                        uint64_t new_last_hash     = sl.last_block_hash;
                        for (int32_t b = sl.hashed_blocks; b < done_blocks; ++b) {
                            const int32_t* blk_toks =
                                sl.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                            h = hash_kv_prefix_block(h, blk_toks, kKvPageTokens);
                            const int32_t blk_end = (b + 1) * kKvPageTokens;
                            if (static_cast<size_t>(b) < bt.size() && bt[static_cast<size_t>(b)] >= 0) {
                                // Capture GDN+PLE snapshots every 512 tok up to 4096, then every 2048 tok
                                // so a long unique suffix never self-evicts a shorter shared system prompt.
                                const bool want_gdn = (blk_end <= 4096) || ((blk_end % 2048) == 0);
                                if (want_gdn && new_pos == blk_end &&
                                    lookup_cow_gdn_entry_locked(h, blk_end) == nullptr) {
                                    (void)capture_cow_gdn_entry_locked(
                                        op.slot_id, h, blk_end,
                                        slot_ple_histories_[static_cast<size_t>(op.slot_id)]);
                                }
                                if (qsa_kv_pool_.register_prefix_block(
                                        bt[static_cast<size_t>(b)], h, blk_toks, kKvPageTokens)) {
                                    sl.registered_blocks = (std::max)(sl.registered_blocks, b + 1);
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
                auto arm_slot_think_wrap = [&]() {
                    sl.pending_wrap_ids.resize(think_wrap_raw_ids_.size());
                    for (size_t wi = 0; wi < think_wrap_raw_ids_.size(); ++wi) {
                        sl.pending_wrap_ids[wi] = normalize_tok_id(think_wrap_raw_ids_[wi]);
                    }
                    sl.pending_wrap_pos = 0;
                    sl.wrap_triggered   = true;
                    sl.in_think         = false;
                    sl.think_tail_text.clear();
                    sl.think_gen_ids.clear();
                };
                auto update_slot_think_closed = [&](int32_t tid_chk) {
                    if (!sl.in_think) return;
                    if (think_end_tok_ >= 0) {
                        if (tid_chk == think_end_tok_) {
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

                auto make_wrap_logprob_pod = [&](size_t op_idx, int32_t wtok) -> GpuTokenLogprobPod {
                    if (op_has_logprob[op_idx]) {
                        GpuTokenLogprobPod pod = op_logprob[op_idx];
                        if (pod.chosen_id == wtok) return pod;
                        pod.chosen_id      = wtok;
                        pod.chosen_logprob = -100.0f;
                        const int tk = (std::min)(pod.top_k, kMaxTopLogprobs);
                        for (int k = 0; k < tk; ++k) {
                            if (pod.top_ids[k] == wtok) {
                                pod.chosen_logprob = pod.top_logprobs[k];
                                break;
                            }
                        }
                        return pod;
                    }
                    GpuTokenLogprobPod pod{};
                    pod.chosen_id      = wtok;
                    pod.chosen_logprob = -100.0f;
                    pod.top_k          = 0;
                    return pod;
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
                    if (op.logprobs) {
                        out.emitted_logprobs.push_back(make_wrap_logprob_pod(static_cast<size_t>(i), wtok));
                    }
                    sl.gen_n             += 1;
                    res.decode_tokens_emitted += 1;
                    if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                    if (sl.use_pen) {
                        sl.pen_counts[wtok] += 1;
                    }
                } else {
                    const int32_t tok = op_sampled_tok[static_cast<size_t>(i)];
                    const bool is_eos = (tok < 0 || tok >= V_ || is_eos_token(tok));
                    const int wrap_sz = static_cast<int>(think_wrap_raw_ids_.size());
                    const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                          (wrap_sz > 0) &&
                                          (sl.gen_n + wrap_sz < sl.max_gen) &&
                                          (new_pos + wrap_sz + 2 < max_ctx_);
                    if (is_eos && can_wrap) {
                        arm_slot_think_wrap();
                        const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                        if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                            sl.pending_wrap_ids.clear();
                            sl.pending_wrap_pos = 0;
                        }
                        out.n_emitted         = 1;
                        out.emitted_tokens[0] = wtok;
                        out.hit_eos           = false;
                        if (op.logprobs) {
                            out.emitted_logprobs.push_back(make_wrap_logprob_pod(static_cast<size_t>(i), wtok));
                        }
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
                        if (op.logprobs) {
                            if (op_has_logprob[static_cast<size_t>(i)]) {
                                out.emitted_logprobs.push_back(op_logprob[static_cast<size_t>(i)]);
                            } else {
                                GpuTokenLogprobPod pod{};
                                pod.chosen_id      = tok;
                                pod.chosen_logprob = -100.0f;
                                pod.top_k          = 0;
                                out.emitted_logprobs.push_back(pod);
                            }
                        }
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
                                        sl.think_gen_ids.begin() + static_cast<std::ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                }
                                const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                            (wrap_sz > 0) &&
                                                            (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                            (new_pos + wrap_sz + 2 < max_ctx_);
                                if (can_wrap_after &&
                                    (sl.gen_n >= sl.think_budget ||
                                     detect_thinking_loop(sl.think_gen_ids, cfg_.thinking_loop_tokens))) {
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
        // PLE Deadlock Guard: ONLY CAS 0 -> kCancelPromoteToBatch (2) on `host_cancel`;
        // NEVER touch `h_ple_io_->req_seq` or `ack_seq` so `poll_service_ple_request()` drains cleanly!
        if (h_while_io_ != nullptr) {
            int32_t expected = kCancelNone;
            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_while_io_->host_cancel))
                .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
        if (h_spec_while_io_ != nullptr) {
            int32_t expected = kCancelNone;
            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_spec_while_io_->host_cancel))
                .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
    }

    bool try_promote_solo(SoloPromoteHandoff& out_handoff) override {
        std::lock_guard<std::mutex> lk(mu_);
        clear_solo_promote_cancel();
        if (!batch_ready_ || !solo_promoted_pending_) {
            return false;
        }

        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));

        const int32_t committed_pos = pending_solo_handoff_.committed_pos;
        const int32_t n_pages = (n_qsa_layers_ > 0 && committed_pos > 0)
            ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens)
            : 0;

        if (!can_solo_promote_fit(committed_pos)) {
            solo_promoted_pending_ = false;
            return false;
        }
        if (n_qsa_layers_ > 0 && n_pages > ((max_ctx_ + kKvPageTokens - 1) / kKvPageTokens)) {
            solo_promoted_pending_ = false;
            return false;
        }

        init_batch_engine_scratch();

        // Acquire Slot[0] in `state_slab_` (zero-copy aliased in FP32 mode; converted Solo FP32 -> Slot[0] FP16 in FP16 mode!)
        void* slot0_ptr = nullptr;
        if (state_slab_.is_valid()) {
            if (!state_slab_.acquire_slot(0, slot0_ptr, /*zero_on_acquire=*/false)) {
                solo_promoted_pending_ = false;
                return false;
            }
            state_slab_ptrs_dirty_ = true;
        }

        uint64_t lease_id = 0ULL;
        if (n_qsa_layers_ > 0 && n_pages > 0) {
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
            OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(0, st_main_) ? cudaSuccess : cudaErrorUnknown);
        }
        if (state_slab_ptrs_dirty_ && state_slab_.is_valid()) {
            OPTC_CK(state_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            state_slab_ptrs_dirty_ = false;
        }

        // Under OPTC_FLASH_NEXT_BATCH_STATE_FP16=1, Slot[0] is non-aliased FP16 S: convert solo FP32 S -> Slot[0] FP16 S
        // and copy the contiguous [gdn_conv, ple_conv, idx_k_raw] tail cleanly on st_main_!
        if (batch_state_fp16_ && state_slab_.is_valid() && slot0_ptr != nullptr &&
            solo_slab_info_.base_ptr != nullptr) {
            auto* dst_u8 = static_cast<uint8_t*>(slot0_ptr);
            if (n_gdn_layers_ > 0) {
                fn_batch::launch_fn_batch_convert_solo_gdn_s_to_fp16(
                    solo_slab_info_.base_ptr + solo_slab_info_.off_gdn_S,
                    solo_slab_info_.gdn_s_layer_bytes,
                    dst_u8 + slab_desc_.off_gdn_S,
                    slab_desc_.gdn_s_layer_bytes,
                    gdn_hv_, n_gdn_layers_, st_main_);
            }
            if (solo_slab_info_.total_bytes > solo_slab_info_.off_gdn_conv) {
                const size_t tail_bytes = solo_slab_info_.total_bytes - solo_slab_info_.off_gdn_conv;
                OPTC_CK(cudaMemcpyAsync(
                    dst_u8 + slab_desc_.off_gdn_conv,
                    solo_slab_info_.base_ptr + solo_slab_info_.off_gdn_conv,
                    tail_bytes, cudaMemcpyDeviceToDevice, st_main_));
            }
        }

        // Migrate solo QSA K4V4 pages + Indexer K + partial `k_raw_cache` remainder -> Slot[0].
        // Note: Any live rolling FP16 `K_tail`/`V_tail` pages are quantized inline via WHT-256 + INT4 K4V4
        // into paged K4V4 storage (matching batched K4V4; not lossless relative to FP16 tail pages).
        if (n_qsa_layers_ > 0 && committed_pos > 0 && qsa_kv_pool_.is_valid()) {
            const auto kv_desc = fn_batch::to_fn_batch_qsa_kv_desc(qsa_kv_pool_.device_view());
            migrate_solo_qsa_kv_to_slot0_locked(kv_desc, slab_desc_, committed_pos);
        } else if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        invalidate_solo_live_state_locked();
        trim_vmm_kv_to_zero_locked();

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
        sl.last_block_hash    = live_steering_salt_;
        sl.tl_scale           = solo_tl_scale_;
        sl.steering_salt      = live_steering_salt_;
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
        pending_solo_think_.reset();
        slot_ple_histories_[0] = pending_solo_ple_history_;

        out_handoff            = std::move(pending_solo_handoff_);
        solo_promoted_pending_ = false;
        return true;
    }

    bool try_demote_to_solo(int32_t surviving_slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!batch_ready_ || surviving_slot < 0 || surviving_slot >= batch_max_slots_configured_) {
            return false;
        }
        if (!batch_slots_[static_cast<size_t>(surviving_slot)].active) {
            return false;
        }
        // Keep `surviving_slot` live for subsequent `submit_batch_step()` while trimming unused VMM tails.
        if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
        if (qsa_kv_pool_.is_valid()) {
            (void)qsa_kv_pool_.trim_unused_vmm_tail();
        }
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        if (draft_kv_slab_.is_valid()) {
            (void)draft_kv_slab_.trim_unused_tail();
        }
        return true;
    }

    size_t batch_committed_slab_bytes() const noexcept override {
        // Exclude optional/evictable `draft_kv_slab_` and `batch_spec_arena_bytes_` from
        // scheduler-visible committed slab bytes so drafter memory never causes admission refusal
        // or truncation; GPU OOM headroom still accounts for them in `batch_vmm_committed_bytes()`.
        return state_slab_.is_valid() ? state_slab_.committed_bytes() : 0ULL;
    }

    size_t batch_pinned_kv_bytes() const noexcept override {
        return (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid())
            ? qsa_kv_pool_.pinned_active_vmm_bytes()
            : 0ULL;
    }

    bool extract_embed_rows_bf16(
        const std::vector<int32_t>& token_ids,
        int& hidden_size_out,
        std::vector<uint16_t>& out_bf16,
        std::string& err_out) override
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V_) {
                err_out = "FlashNextRunner: token_id out of vocab range in embed-rows";
                return false;
            }
        }
        hidden_size_out = H_;
        out_bf16.resize(token_ids.size() * static_cast<size_t>(H_));
        const int n_total = static_cast<int>(token_ids.size());
        const int chunk_cap = (std::max)(1, prefill_chunk_);
        for (int off = 0; off < n_total; off += chunk_cap) {
            const int len = (std::min)(chunk_cap, n_total - off);
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, token_ids.data() + off,
                                    static_cast<size_t>(len) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(fn_launch::embed_exl3_k4_bf16(
                d_tok_in_, embed_trellis_, embed_signs_, d_x_hc4_, len, V_, H_, /*expand_hc4=*/false, st_main_));
            OPTC_CK(cudaMemcpyAsync(
                out_bf16.data() + static_cast<size_t>(off) * static_cast<size_t>(H_),
                d_x_hc4_,
                static_cast<size_t>(len) * static_cast<size_t>(H_) * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        return true;
    }

    TapExtractResult extract_hidden_taps_bf16(
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& anchor_positions,
        const std::vector<int>& tap_layers_override,
        const std::string& tap_mode_override) override
    {
        TapExtractResult res;
        std::lock_guard<std::mutex> lk(mu_);
        const bool use_custom_layers = !tap_layers_override.empty() &&
            (!drafter_enabled_ || tap_layers_override != dflash_cfg_.target_layer_ids);
        if (!use_custom_layers && (!drafter_enabled_ || d_tap_buf_ == nullptr || dflash_cfg_.target_layer_ids.empty())) {
            res.error = "FlashNextRunner: d_tap_buf_ requires --drafter + --enable-tap-extract (or explicit tap_layers)";
            return res;
        }
        // When tap_mode_override == "hc_mean_lm_in_f16", `anchor_hidden_bf16` carries raw IEEE-754 FP16
        // bits copied directly from `d_h_in_` after `run_hc_final_collapse` (bit-exact pre-`lm_head` input).
        const bool want_lm_in_f16 = (tap_mode_override == "hc_mean_lm_in_f16");
        if (!tap_mode_override.empty() && tap_mode_override != "hc_mean" && !want_lm_in_f16) {
            res.error = "FlashNextRunner: only tap_mode='hc_mean' or 'hc_mean_lm_in_f16' is supported";
            return res;
        }
        const std::vector<int> eff_layers = use_custom_layers ? tap_layers_override : dflash_cfg_.target_layer_ids;
        if (eff_layers.empty() || static_cast<int>(eff_layers.size()) > n_layers_) {
            res.error = "FlashNextRunner: invalid tap_layers size";
            return res;
        }
        std::vector<uint8_t> seen_layers(static_cast<size_t>(n_layers_), 0u);
        for (int lid : eff_layers) {
            if (lid < 0 || lid >= n_layers_) {
                res.error = "FlashNextRunner: tap layer id out of [0, n_layers-1]";
                return res;
            }
            if (seen_layers[static_cast<size_t>(lid)]) {
                res.error = "FlashNextRunner: duplicate layer id in tap_layers_override";
                return res;
            }
            seen_layers[static_cast<size_t>(lid)] = 1u;
        }
        const int T = static_cast<int>(token_ids.size());
        const int n_taps = static_cast<int>(eff_layers.size());
        if (T <= 0 || T > max_ctx_) {
            res.error = "FlashNextRunner: token_ids length out of [1, max_ctx]";
            return res;
        }
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V_) { res.error = "FlashNextRunner: token_id out of vocab range"; return res; }
        }
        for (int32_t ap : anchor_positions) {
            if (ap < 0 || ap >= T) { res.error = "FlashNextRunner: anchor_position out of [0, T-1]"; return res; }
        }

        const int n_anchors = static_cast<int>(anchor_positions.size());
        const size_t taps_elems = static_cast<size_t>(n_anchors) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_);
        const size_t hid_elems  = static_cast<size_t>(n_anchors) * static_cast<size_t>(H_);
        if ((taps_elems + hid_elems) * sizeof(uint16_t) > 512ULL * 1024ULL * 1024ULL) {
            res.error = "FlashNextRunner: tap extraction payload exceeds 512 MiB cap";
            return res;
        }
        res.n_anchors = n_anchors;
        res.n_taps = n_taps;
        res.hidden_size = H_;
        res.anchor_taps_bf16.resize(taps_elems);
        res.anchor_hidden_bf16.resize(hid_elems);

        const int eff_chunk = use_custom_layers
            ? (std::max)(1, (std::min)(prefill_chunk_, 256))
            : (std::max)(1, prefill_chunk_);

        struct FnTapGuard {
            FlashNextRunner* self = nullptr;
            bool             dirty = false;
            bool             swapped = false;
            bool             saved_drafter_enabled = false;
            __nv_bfloat16*   saved_d_tap_buf = nullptr;
            __nv_bfloat16*   tmp_d_tap_buf = nullptr;
            std::vector<int> saved_target_layers;
            std::vector<int> saved_tap_slot;
            ~FnTapGuard() noexcept {
                if (!self) return;
                (void)cudaStreamSynchronize(self->st_main_);
                if (swapped) {
                    self->drafter_enabled_ = saved_drafter_enabled;
                    self->d_tap_buf_ = saved_d_tap_buf;
                    self->dflash_cfg_.target_layer_ids = std::move(saved_target_layers);
                    self->tap_slot_for_layer_ = std::move(saved_tap_slot);
                }
                if (tmp_d_tap_buf) (void)cudaFree(tmp_d_tap_buf);
                if (dirty) {
                    self->invalidate_solo_live_state_locked();
                    try {
                        self->reset_live_state_locked();
                    } catch (...) {
                        // Best-effort cleanup during stack unwinding; never std::terminate()
                    }
                }
            }
        } guard;
        guard.self = this;

        if (use_custom_layers) {
            const size_t tmp_bytes = static_cast<size_t>(eff_chunk) * static_cast<size_t>(n_taps)
                                     * static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
            if (cudaMalloc(&guard.tmp_d_tap_buf, tmp_bytes) != cudaSuccess) {
                res.error = "FlashNextRunner: cudaMalloc failed for temporary custom tap buffer";
                return res;
            }
            guard.saved_drafter_enabled = drafter_enabled_;
            guard.saved_d_tap_buf = d_tap_buf_;
            guard.saved_target_layers = dflash_cfg_.target_layer_ids;
            guard.saved_tap_slot = tap_slot_for_layer_;
            guard.swapped = true;

            drafter_enabled_ = true;
            d_tap_buf_ = guard.tmp_d_tap_buf;
            dflash_cfg_.target_layer_ids = eff_layers;
            tap_slot_for_layer_.assign(static_cast<size_t>(n_layers_), -1);
            for (int s = 0; s < n_taps; ++s) {
                tap_slot_for_layer_[static_cast<size_t>(eff_layers[static_cast<size_t>(s)])] = s;
            }
        }

        guard.dirty = true;
        invalidate_solo_live_state_locked();
        reset_live_state_locked();
        ensure_vmm_kv_committed_for_len_locked(T);
        std::vector<int32_t> pos_buf(static_cast<size_t>(eff_chunk));

        auto bf16_to_f32 = [](uint16_t u) noexcept -> float {
            uint32_t bits = static_cast<uint32_t>(u) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            return f;
        };
        auto f32_to_bf16 = [](float f) noexcept -> uint16_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(float));
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
            const uint32_t lsb = (bits >> 16) & 1u;
            return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
        };

        for (int off = 0; off < T; off += eff_chunk) {
            const int len = (std::min)(eff_chunk, T - off);
            for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = cur_pos_ + i;

            prefetch_ple_host_tokens(token_ids.data() + off, len, ple_hist_, st_main_);
            for (int i = 0; i < len; ++i) advance_ple_hist(ple_hist_, token_ids[static_cast<size_t>(off + i)]);

            OPTC_CK(cudaMemcpyAsync(d_tok_in_, token_ids.data() + off,
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            forward_target(len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/cur_pos_ + len,
                           /*compute_logits=*/false, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false);
            cur_pos_ += len;

            std::vector<int> chunk_anchors;
            for (int ai = 0; ai < n_anchors; ++ai) {
                const int ap = anchor_positions[static_cast<size_t>(ai)];
                if (ap >= off && ap < off + len) chunk_anchors.push_back(ai);
            }
            if (!chunk_anchors.empty()) {
                if (want_lm_in_f16) {
                    run_hc_final_collapse(d_x_hc4_, d_h_in_, len, st_main_);
                    for (size_t ci = 0; ci < chunk_anchors.size(); ++ci) {
                        const int ai = chunk_anchors[ci];
                        const int r = anchor_positions[static_cast<size_t>(ai)] - off;
                        OPTC_CK(cudaMemcpyAsync(
                            res.anchor_taps_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_),
                            d_tap_buf_ + static_cast<size_t>(r) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_),
                            static_cast<size_t>(n_taps) * static_cast<size_t>(H_) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, st_main_));
                        OPTC_CK(cudaMemcpyAsync(
                            res.anchor_hidden_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(H_),
                            d_h_in_ + static_cast<size_t>(r) * static_cast<size_t>(H_),
                            static_cast<size_t>(H_) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                } else {
                    std::vector<uint16_t> hc4_chunk(chunk_anchors.size() * 4ULL * static_cast<size_t>(H_));
                    for (size_t ci = 0; ci < chunk_anchors.size(); ++ci) {
                        const int ai = chunk_anchors[ci];
                        const int r = anchor_positions[static_cast<size_t>(ai)] - off;
                        OPTC_CK(cudaMemcpyAsync(
                            res.anchor_taps_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_),
                            d_tap_buf_ + static_cast<size_t>(r) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_),
                            static_cast<size_t>(n_taps) * static_cast<size_t>(H_) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, st_main_));
                        OPTC_CK(cudaMemcpyAsync(
                            hc4_chunk.data() + ci * 4ULL * static_cast<size_t>(H_),
                            d_x_hc4_ + static_cast<size_t>(r) * 4ULL * static_cast<size_t>(H_),
                            4ULL * static_cast<size_t>(H_) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    for (size_t ci = 0; ci < chunk_anchors.size(); ++ci) {
                        const int ai = chunk_anchors[ci];
                        const uint16_t* hc4_row_ptr = hc4_chunk.data() + ci * 4ULL * static_cast<size_t>(H_);
                        uint16_t* dst_h = res.anchor_hidden_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(H_);
                        for (int h = 0; h < H_; ++h) {
                            const float m = 0.25f * (
                                bf16_to_f32(hc4_row_ptr[static_cast<size_t>(h)]) +
                                bf16_to_f32(hc4_row_ptr[static_cast<size_t>(H_) + static_cast<size_t>(h)]) +
                                bf16_to_f32(hc4_row_ptr[2ULL * static_cast<size_t>(H_) + static_cast<size_t>(h)]) +
                                bf16_to_f32(hc4_row_ptr[3ULL * static_cast<size_t>(H_) + static_cast<size_t>(h)])
                            );
                            dst_h[h] = f32_to_bf16(m);
                        }
                    }
                }
            }
        }
        return res;
    }

private:
    // =========================================================================
    // Section 4k: Phase 4b Continuous Batching Helpers, 2-Segment Decode Graphs & CoW Cache
    // =========================================================================
    int32_t batch_ple_eos_id() const noexcept {
        if (ple_loaded_ && ple_store_) {
            return fn_launch::ple_store_eos(ple_store_.get());
        }
        return !eos_ids_.empty() ? eos_ids_.front() : 0;
    }

    void invalidate_solo_live_state_locked() noexcept {
        live_valid_        = false;
        live_has_logits_   = false;
        live_has_next_tok_ = false;
        vram_ckpt_.valid   = false;
        vram_append_tokens_.clear();
    }

    int count_active_batch_slots_locked() const noexcept {
        int cur_active = 0;
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) ++cur_active;
        }
        return cur_active;
    }

    bool any_batch_slot_active_locked() const noexcept {
        return count_active_batch_slots_locked() > 0;
    }

    void clear_solo_promote_cancel() noexcept {
        solo_promote_requested_.store(false, std::memory_order_release);
        if (h_while_io_ != nullptr) {
            int32_t expected = kCancelPromoteToBatch;
            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_while_io_->host_cancel))
                .compare_exchange_strong(expected, kCancelNone,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
        if (h_spec_while_io_ != nullptr) {
            int32_t expected = kCancelPromoteToBatch;
            std::atomic_ref<int32_t>(*const_cast<int32_t*>(&h_spec_while_io_->host_cancel))
                .compare_exchange_strong(expected, kCancelNone,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
    }

    size_t batch_vmm_committed_bytes() const noexcept {
        size_t tot = 0ULL;
        if (qsa_kv_pool_.is_valid())   tot += qsa_kv_pool_.stats().committed_bytes;
        if (state_slab_.is_valid())    tot += state_slab_.stats().committed_bytes;
        if (draft_kv_slab_.is_valid()) tot += draft_kv_slab_.stats().committed_bytes;
        tot += batch_spec_arena_bytes_;
        return tot;
    }

    void release_vram_checkpoint_for_batch_locked() {
        if (!vram_ckpt_.arena && !vram_ckpt_.allocated) return;
        sync_pending_snapshot_locked();
        sync_pending_restore_locked();
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (g_vckpt_restore_exec_) {
            cudaGraphExecDestroy(g_vckpt_restore_exec_);
            g_vckpt_restore_exec_ = nullptr;
        }
        const size_t freed = vram_ckpt_.arena ? vram_ckpt_.arena->capacity_bytes() : 0ULL;
        vram_ckpt_.valid      = false;
        vram_ckpt_.allocated  = false;
        vram_ckpt_.has_logits = false;
        vram_ckpt_.has_greedy = false;
        vram_ckpt_.prefix_len = 0;
        vram_ckpt_.tokens.clear();
        vram_ckpt_.d_gdn_S    = nullptr;
        vram_ckpt_.d_gdn_conv = nullptr;
        vram_ckpt_.d_ple_conv = nullptr;
        vram_ckpt_.d_logits   = nullptr;
        vram_ckpt_.d_qsa_ktail.clear();
        vram_ckpt_.d_qsa_vtail.clear();
        vram_ckpt_.d_qsa_tpid.clear();
        vram_ckpt_.d_qsa_raw_rem.clear();
        vram_ckpt_.d_dflash_swa_k.clear();
        vram_ckpt_.d_dflash_swa_v.clear();
        vram_ckpt_.arena.reset();
        vram_ckpt_released_for_batch_ = true;
        static_vram_base_bytes_ -= (std::min)(static_vram_base_bytes_, freed);
        batch_caps_.vram_weights_and_scratch = static_vram_base_bytes_;
        if (batch_caps_.dynamic_vram_budget_bytes > 0ULL && freed > 0ULL) {
            const size_t static_used = static_vram_base_bytes_ + (64ULL << 20);
            const size_t new_avail   = (batch_vram_budget_bytes_ > static_used)
                ? (batch_vram_budget_bytes_ - static_used) : 0ULL;
            batch_caps_.dynamic_vram_budget_bytes = (std::max)(batch_caps_.dynamic_vram_budget_bytes, new_avail);
        }
    }

    void maybe_reallocate_vram_checkpoint_for_solo_locked() {
        if (vram_ckpt_.allocated || !vram_ckpt_released_for_batch_ || !fn_vram_ckpt_enabled()) return;
        if (any_batch_slot_active_locked()) return;
        allocate_vram_checkpoint();
        if (vram_ckpt_.allocated && vram_ckpt_.arena) {
            vram_ckpt_released_for_batch_ = false;
            const size_t added = vram_ckpt_.arena->capacity_bytes();
            static_vram_base_bytes_ += added;
            batch_caps_.vram_weights_and_scratch = static_vram_base_bytes_;
            if (batch_caps_.dynamic_vram_budget_bytes > 0ULL && added > 0ULL) {
                const size_t static_used = static_vram_base_bytes_ + (64ULL << 20);
                const size_t new_avail   = (batch_vram_budget_bytes_ > static_used)
                    ? (batch_vram_budget_bytes_ - static_used) : 0ULL;
                batch_caps_.dynamic_vram_budget_bytes = (std::min)(batch_caps_.dynamic_vram_budget_bytes, new_avail);
            }
        }
    }

    void free_batch_spec_arena_locked() noexcept {
        destroy_batch_draft_graphs();
        destroy_batch_spec_verify_graphs();
        batch_spec_arena_.reset();
        batch_spec_arena_bytes_  = 0ULL;
        d_bspec_tap_buf_         = nullptr;
        d_bspec_tap_compact_     = nullptr;
        d_bspec_ctx_proj_        = nullptr;
        d_bspec_ctx_kv_          = nullptr;
        d_bspec_idx_k_raw_spec_  = nullptr;
        d_bspec_in_tok_          = nullptr;
        d_bspec_abs_pos_         = nullptr;
        d_bspec_out_tok_         = nullptr;
        d_bspec_draft_h_         = nullptr;
        d_bspec_draft_norm_      = nullptr;
        d_bspec_draft_delta_     = nullptr;
        d_bspec_draft_conv_out_  = nullptr;
        d_bspec_draft_qkv_       = nullptr;
        d_bspec_draft_q_         = nullptr;
        d_bspec_draft_k_         = nullptr;
        d_bspec_draft_v_         = nullptr;
        d_bspec_draft_attn_out_  = nullptr;
        d_bspec_draft_sub_out_   = nullptr;
        d_bspec_draft_gu_        = nullptr;
        d_bspec_draft_act_       = nullptr;
        d_bspec_sel_z_           = nullptr;
        d_bspec_sel_blk_val_     = nullptr;
        d_bspec_sel_blk_idx_     = nullptr;
        d_bspec_sel_cand_unary_  = nullptr;
        d_bspec_sel_cand_ids_    = nullptr;
        d_bspec_meta_            = nullptr;
        if (h_bspec_meta_pinned_) {
            cudaFreeHost(h_bspec_meta_pinned_);
            h_bspec_meta_pinned_ = nullptr;
        }
        if (h_bspec_draft_toks_pinned_) {
            cudaFreeHost(h_bspec_draft_toks_pinned_);
            h_bspec_draft_toks_pinned_ = nullptr;
        }
    }

    void evict_all_draft_kv_slots_locked() noexcept {
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            auto& sl = batch_slots_[static_cast<size_t>(s)];
            if (sl.draft_kv_allocated && draft_kv_slab_.is_valid()) {
                draft_kv_slab_.release_slot(s);
            }
            sl.draft_kv_allocated = false;
            sl.draft_kv_valid     = false;
            sl.draft_kv_pos_base  = 0;
            sl.draft_kv_len       = 0;
        }
        draft_kv_slab_ptrs_dirty_ = true;
        if (draft_kv_slab_.is_valid()) {
            const auto st = draft_kv_slab_.stats();
            if (st.using_vmm) {
                (void)draft_kv_slab_.trim_unused_tail();
            } else {
                destroy_batch_draft_graphs();
                draft_kv_slab_.reset();
            }
        }
        free_batch_spec_arena_locked();
    }

    bool ensure_batch_spec_resources_locked(bool need_full_drafter = true) {
        const bool has_valid_drafter =
            drafter_enabled_ && dflash_cfg_.n_layers > 0 &&
            dflash_cfg_.n_layers <= fn_batch::kFnBatchDFlash2MaxLayers;
        if (need_full_drafter && !has_valid_drafter) {
            return false;
        }
        static_assert(fn_launch::kMaxSpecCap >= fn_batch::kFnBatchSpecMaxTokens,
                      "d_logits_ / GDN / PLE spec buffers must fit T_verify <= 32");

        // Always populate constant QSA idx commit descriptor (needed for read-only verify + selective commit)
        {
            qsa_idx_commit_desc_              = fn_batch::FlashNextBatchIdxCommitDesc{};
            qsa_idx_commit_desc_.n_qsa_layers = (std::min)(n_qsa_layers_, fn_batch::kFnBatchMaxQsaLayers);
            for (int l = 0; l < n_layers_; ++l) {
                const FlashNextLayerW& L = layers_[static_cast<size_t>(l)];
                if (L.is_qsa && L.qsa_idx >= 0 && L.qsa_idx < fn_batch::kFnBatchMaxQsaLayers) {
                    qsa_idx_commit_desc_.k_norm_w[L.qsa_idx] = L.idx_k_norm;
                }
            }
        }

        if (!need_full_drafter) {
            // Minimal verify-only arena (< 0.5 MiB: only `d_bspec_idx_k_raw_spec_` + `d_bspec_meta_`; zero `draft_kv_slab_`)
            if (!batch_spec_arena_) {
                constexpr size_t T_MAX = static_cast<size_t>(fn_batch::kFnBatchSpecMaxTokens);
                const size_t n_qsa_eff = static_cast<size_t>((std::max)(1, n_qsa_layers_));
                size_t need = fn_align256(n_qsa_eff * T_MAX * static_cast<size_t>(idx_d_) * sizeof(float))
                            + fn_align256(sizeof(fn_batch::FlashNextBatchSpecMetaDevice))
                            + 4096ULL;
                if (!check_unified_vram_headroom_locked(need)) {
                    if (vram_ckpt_.allocated || vram_ckpt_.arena) {
                        release_vram_checkpoint_for_batch_locked();
                    }
                    if (!check_unified_vram_headroom_locked(need)) {
                        return false;
                    }
                }
                try {
                    batch_spec_arena_       = std::make_unique<StaticVramArena>(need);
                    d_bspec_idx_k_raw_spec_ = batch_spec_arena_->alloc_typed<float>(n_qsa_eff * T_MAX * static_cast<size_t>(idx_d_));
                    d_bspec_meta_           = batch_spec_arena_->alloc_typed<fn_batch::FlashNextBatchSpecMetaDevice>(1);
                    OPTC_CK(cudaHostAlloc(&h_bspec_meta_pinned_, sizeof(fn_batch::FlashNextBatchSpecMetaDevice), cudaHostAllocDefault));
                    std::memset(h_bspec_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
                    OPTC_CK(cudaHostAlloc(&h_bspec_draft_toks_pinned_, T_MAX * sizeof(int32_t), cudaHostAllocDefault));
                    std::memset(h_bspec_draft_toks_pinned_, 0, T_MAX * sizeof(int32_t));
                    batch_spec_arena_bytes_ = batch_spec_arena_->capacity_bytes();
                } catch (...) {
                    free_batch_spec_arena_locked();
                    return false;
                }
            }
            return (batch_spec_arena_ != nullptr && d_bspec_meta_ != nullptr && h_bspec_meta_pinned_ != nullptr);
        }

        // Clean upgrade if a previous pure-bridge step allocated the verify-only minimal arena.
        if (batch_spec_arena_ && d_bspec_tap_buf_ == nullptr) {
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            free_batch_spec_arena_locked();
        }

        const int n_draft_l = dflash_cfg_.n_layers;
        const int H_d       = dflash_cfg_.H;
        const int I_d       = dflash_cfg_.I;
        const int Hq_d      = dflash_cfg_.Hq;
        const int Hkv_d     = dflash_cfg_.Hkv;
        const int D_d       = dflash_cfg_.D;
        const int G_d       = H_d / (std::max)(1, dflash_cfg_.conv_group_size);
        const int K_conv    = (dflash_cfg_.conv_kernel_size == 4) ? 4 : 2;
        const int n_taps    = (std::max)(1, static_cast<int>(dflash_cfg_.target_layer_ids.size()));

        batch_draft_win_  = (std::min)(1024, (std::max)(16, dflash_cfg_.swa_window));
        batch_draft_rcap_ = batch_draft_win_ + 16;

        // 1. Uniform lazy 8-slot VMM `draft_kv_slab_` (`slot0_aliased = false`, 0 B committed until acquire!)
        if (!draft_kv_slab_.is_valid()) {
            const size_t slot_bytes =
                static_cast<size_t>(n_draft_l) * 2ULL * static_cast<size_t>(Hkv_d) *
                static_cast<size_t>(batch_draft_rcap_) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16);
            const size_t slot_stride = paged_kv_align_up(slot_bytes, kPagedKvAlignBytes);
            const int    max_slabs   = (std::min)(fn_batch::kFnBatchSpecMaxSlots, batch_max_slots_configured_);
            const size_t chunk       = VmmLazyKvArena::kDefaultChunkBytes;
            const bool   force_fb    = !vmm_kv_enabled_;
            const size_t raw_budget  = static_cast<size_t>(max_slabs) * slot_stride;
            const size_t vmm_budget  = force_fb
                ? raw_budget
                : (std::max)(chunk, paged_kv_align_up_any(raw_budget, chunk));
            if (force_fb && !check_unified_vram_headroom_locked(vmm_budget)) {
                if (vram_ckpt_.allocated || vram_ckpt_.arena) {
                    release_vram_checkpoint_for_batch_locked();
                }
                if (!check_unified_vram_headroom_locked(vmm_budget)) {
                    return false;
                }
            }

            SlotStateSlabConfig dcfg{};
            dcfg.max_slots                  = batch_max_slots_configured_;
            dcfg.slot_bytes                 = slot_bytes;
            dcfg.solo_slot0_alias           = nullptr; // Uniform non-aliased 8-slot slab
            dcfg.vram_budget_bytes          = vmm_budget;
            dcfg.vmm_chunk_bytes            = chunk;
            dcfg.device                     = 0;
            dcfg.force_cuda_malloc_fallback = force_fb;
            if (!draft_kv_slab_.init(dcfg)) {
                return false;
            }
            draft_kv_slab_ptrs_dirty_ = true;
        }

        // 2. Build constant POD descriptors (`batch_ingest_desc_` & `qsa_idx_commit_desc_`)
        {
            batch_ingest_desc_                  = fn_batch::FlashNextDFlash2IngestDesc{};
            batch_ingest_desc_.n_layers         = n_draft_l;
            batch_ingest_desc_.Hkv              = Hkv_d;
            batch_ingest_desc_.uniform_ring_cap = batch_draft_rcap_;
            batch_ingest_desc_.rope_theta       = dflash_cfg_.rope_theta;
            batch_ingest_desc_.eps              = dflash_cfg_.rms_norm_eps;
            for (int l = 0; l < n_draft_l; ++l) {
                batch_ingest_desc_.k_norm_w[l]   = dflash_layers_[static_cast<size_t>(l)].k_norm_w;
                batch_ingest_desc_.ring_caps[l]  = batch_draft_rcap_;
                batch_ingest_desc_.apply_rope[l] = dflash_layers_[static_cast<size_t>(l)].apply_rope ? 1u : 0u;
            }
        }

        // 3. Lazy `LazyFnBatchSpecArena` (`~6.21 MiB` on 125B, `0 B` idle / `c=1` / `c>8`)
        if (!batch_spec_arena_) {
            constexpr size_t T_MAX = static_cast<size_t>(fn_batch::kFnBatchSpecMaxTokens); // 32
            constexpr size_t N_BLK = static_cast<size_t>(fn_batch::kFnBatchDFlash2TopKBlocks); // 64
            constexpr size_t K_SEL_MAX = 32ULL;
            const size_t n_qsa_eff = static_cast<size_t>((std::max)(1, n_qsa_layers_));

            size_t need = 0ULL;
            auto add = [&](size_t nb) { need += fn_align256(nb); };
            add(T_MAX * static_cast<size_t>(n_taps) * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16)); // d_bspec_tap_buf_
            add(T_MAX * static_cast<size_t>(n_taps) * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16)); // d_bspec_tap_compact_
            add(T_MAX * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16));                                // d_bspec_ctx_proj_
            add(static_cast<size_t>(n_draft_l) * T_MAX * 2ULL * static_cast<size_t>(Hkv_d) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16)); // d_bspec_ctx_kv_
            add(n_qsa_eff * T_MAX * static_cast<size_t>(idx_d_) * sizeof(float));                        // d_bspec_idx_k_raw_spec_
            add(T_MAX * sizeof(int32_t));                                                                 // d_bspec_in_tok_
            add(T_MAX * sizeof(int32_t));                                                                 // d_bspec_abs_pos_
            add(T_MAX * sizeof(int32_t));                                                                 // d_bspec_out_tok_
            add(T_MAX * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16));                                // d_bspec_draft_h_
            add(T_MAX * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16));                                // d_bspec_draft_norm_
            add(T_MAX * 2ULL * static_cast<size_t>(K_conv) * static_cast<size_t>(G_d) * sizeof(__nv_bfloat16)); // d_bspec_draft_delta_
            add(T_MAX * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16));                                // d_bspec_draft_conv_out_
            add(T_MAX * static_cast<size_t>(Hq_d + 2 * Hkv_d) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16)); // d_bspec_draft_qkv_
            add(T_MAX * static_cast<size_t>(Hq_d) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16));    // d_bspec_draft_q_
            add(T_MAX * static_cast<size_t>(Hkv_d) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16));   // d_bspec_draft_k_
            add(T_MAX * static_cast<size_t>(Hkv_d) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16));   // d_bspec_draft_v_
            add(T_MAX * static_cast<size_t>(Hq_d) * static_cast<size_t>(D_d) * sizeof(__nv_bfloat16));    // d_bspec_draft_attn_out_
            add(T_MAX * static_cast<size_t>(H_d) * sizeof(__nv_bfloat16));                                // d_bspec_draft_sub_out_
            add(T_MAX * 2ULL * static_cast<size_t>(I_d) * sizeof(__nv_bfloat16));                         // d_bspec_draft_gu_
            add(T_MAX * static_cast<size_t>(I_d) * sizeof(__nv_bfloat16));                                // d_bspec_draft_act_
            add(T_MAX * static_cast<size_t>(dflash_cfg_.selector_rank) * sizeof(__nv_bfloat16));          // d_bspec_sel_z_
            add(T_MAX * N_BLK * K_SEL_MAX * sizeof(float));                                               // d_bspec_sel_blk_val_
            add(T_MAX * N_BLK * K_SEL_MAX * sizeof(int32_t));                                             // d_bspec_sel_blk_idx_
            add(T_MAX * K_SEL_MAX * sizeof(float));                                                       // d_bspec_sel_cand_unary_
            add(T_MAX * K_SEL_MAX * sizeof(int32_t));                                                     // d_bspec_sel_cand_ids_
            add(sizeof(fn_batch::FlashNextBatchSpecMetaDevice));                                          // d_bspec_meta_
            need += 4096ULL;

            if (!check_unified_vram_headroom_locked(need)) {
                if (vram_ckpt_.allocated || vram_ckpt_.arena) {
                    release_vram_checkpoint_for_batch_locked();
                }
                if (!check_unified_vram_headroom_locked(need)) {
                    return false;
                }
            }
            try {
                batch_spec_arena_ = std::make_unique<StaticVramArena>(need);
                auto& S = *batch_spec_arena_;
                d_bspec_tap_buf_        = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(n_taps) * static_cast<size_t>(H_d));
                d_bspec_tap_compact_    = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(n_taps) * static_cast<size_t>(H_d));
                d_bspec_ctx_proj_       = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(H_d));
                d_bspec_ctx_kv_         = S.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_draft_l) * T_MAX * 2ULL * static_cast<size_t>(Hkv_d) * static_cast<size_t>(D_d));
                d_bspec_idx_k_raw_spec_ = S.alloc_typed<float>(n_qsa_eff * T_MAX * static_cast<size_t>(idx_d_));
                d_bspec_in_tok_         = S.alloc_typed<int32_t>(T_MAX);
                d_bspec_abs_pos_        = S.alloc_typed<int32_t>(T_MAX);
                d_bspec_out_tok_        = S.alloc_typed<int32_t>(T_MAX);
                d_bspec_draft_h_        = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(H_d));
                d_bspec_draft_norm_     = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(H_d));
                d_bspec_draft_delta_    = S.alloc_typed<__nv_bfloat16>(T_MAX * 2ULL * static_cast<size_t>(K_conv) * static_cast<size_t>(G_d));
                d_bspec_draft_conv_out_ = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(H_d));
                d_bspec_draft_qkv_      = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(Hq_d + 2 * Hkv_d) * static_cast<size_t>(D_d));
                d_bspec_draft_q_        = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(Hq_d) * static_cast<size_t>(D_d));
                d_bspec_draft_k_        = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(Hkv_d) * static_cast<size_t>(D_d));
                d_bspec_draft_v_        = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(Hkv_d) * static_cast<size_t>(D_d));
                d_bspec_draft_attn_out_ = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(Hq_d) * static_cast<size_t>(D_d));
                d_bspec_draft_sub_out_  = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(H_d));
                d_bspec_draft_gu_       = S.alloc_typed<__nv_bfloat16>(T_MAX * 2ULL * static_cast<size_t>(I_d));
                d_bspec_draft_act_      = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(I_d));
                d_bspec_sel_z_          = S.alloc_typed<__nv_bfloat16>(T_MAX * static_cast<size_t>(dflash_cfg_.selector_rank));
                d_bspec_sel_blk_val_    = S.alloc_typed<float>(T_MAX * N_BLK * K_SEL_MAX);
                d_bspec_sel_blk_idx_    = S.alloc_typed<int32_t>(T_MAX * N_BLK * K_SEL_MAX);
                d_bspec_sel_cand_unary_ = S.alloc_typed<float>(T_MAX * K_SEL_MAX);
                d_bspec_sel_cand_ids_   = S.alloc_typed<int32_t>(T_MAX * K_SEL_MAX);
                d_bspec_meta_           = S.alloc_typed<fn_batch::FlashNextBatchSpecMetaDevice>(1);
                OPTC_CK(cudaHostAlloc(&h_bspec_meta_pinned_, sizeof(fn_batch::FlashNextBatchSpecMetaDevice), cudaHostAllocDefault));
                std::memset(h_bspec_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
                OPTC_CK(cudaHostAlloc(&h_bspec_draft_toks_pinned_, T_MAX * sizeof(int32_t), cudaHostAllocDefault));
                std::memset(h_bspec_draft_toks_pinned_, 0, T_MAX * sizeof(int32_t));
                batch_spec_arena_bytes_ = batch_spec_arena_->capacity_bytes();
            } catch (...) {
                free_batch_spec_arena_locked();
                return false;
            }
        }
        return true;
    }

    size_t unified_vram_committed_bytes() const noexcept {
        return static_vram_base_bytes_ + vmm_kv_committed_bytes() + batch_vmm_committed_bytes();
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
            out_new_commit = (std::max)(0, (occupied + delta_pages) - st_p.committed_pages);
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

        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (batch_cold_kv_v2_) {
            if (cudaStream_t io_st = fn_launch::cold_kv_v2_io_stream(batch_cold_kv_v2_.get())) {
                (void)cudaStreamSynchronize(io_st);
            }
        }
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        if (draft_kv_slab_.is_valid()) {
            (void)draft_kv_slab_.trim_unused_tail();
        }
        qsa_kv_pool_.evict_all_prefix_cache();
        (void)qsa_kv_pool_.trim_unused_vmm_tail();
        recycle_all_cow_gdn_cache_locked();

        est_extra = compute_est_extra(new_commit_pages);
        if (new_commit_pages <= 0) return true;
        if (check_unified_vram_headroom_locked(est_extra)) return true;

        // If `c > 8` (batch spec auto-disabled) and KV pool needs VRAM, reclaim all draft slabs & spec arena cleanly,
        // ONLY when `allow_evict_draft == true` (NEVER mid-spec-step while draft/meta buffers are live!).
        if (allow_evict_draft && (draft_kv_slab_.is_valid() || batch_spec_arena_bytes_ > 0ULL)) {
            if (count_active_batch_slots_locked() > fn_batch::kFnBatchSpecMaxSlots) {
                evict_all_draft_kv_slots_locked();
                est_extra = compute_est_extra(new_commit_pages);
                if (new_commit_pages <= 0) return true;
            }
        }
        return check_unified_vram_headroom_locked(est_extra);
    }

    void populate_batch_pool_stats(BatchStepResult& res) const {
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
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
        if (n_qsa_layers_ <= 0) {
            return (est_extra_tot == 0ULL) || check_unified_vram_headroom_locked(est_extra_tot);
        }
        if (!qsa_kv_pool_.is_valid()) return false;
        const int32_t n_pages = (committed_pos > 0) ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens) : 0;
        const auto st_p = qsa_kv_pool_.stats();
        const int avail_phys  = st_p.free_pages + st_p.cached_evictable_pages;
        const int avail_lease = st_p.total_pages - st_p.leased_pages;
        if (n_pages > avail_phys || n_pages > avail_lease) return false;
        const int new_commit_pages = (std::max)(0, (st_p.active_pages + n_pages) - st_p.committed_pages);
        if (st_p.using_vmm && new_commit_pages > 0) {
            est_extra_tot += paged_kv_align_up_any(
                static_cast<size_t>(new_commit_pages) * st_p.page_stride_bytes,
                VmmLazyKvArena::kDefaultChunkBytes);
        }
        if (est_extra_tot > 0ULL && !check_unified_vram_headroom_locked(est_extra_tot)) return false;
        return true;
    }

    const FnBatchCowGdnEntry* lookup_cow_gdn_entry_locked(uint64_t block_hash, int32_t seq_len) {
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
                kv.second.slab_buf.bytes == batch_slot_slab_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(kv.second.slab_buf));
            }
        }
        batch_cow_gdn_cache_.clear();
        batch_cow_gdn_bytes_ = 0;
    }

    bool capture_cow_gdn_entry_locked(
        int32_t slot_id, uint64_t block_hash, int32_t seq_len, const fn_launch::PleNgramHistoryPod& ple_hist
    ) {
        if (batch_slot_slab_bytes_ == 0ULL || max_cow_gdn_bytes_ == 0ULL) return false;
        if (batch_slot_slab_bytes_ > max_cow_gdn_bytes_) return false;
        void* src_ptr = state_slab_.slot_ptr(slot_id);
        if (src_ptr == nullptr) return false;

        if (auto existing = batch_cow_gdn_cache_.find(block_hash); existing != batch_cow_gdn_cache_.end()) {
            if (existing->second.seq_len == seq_len &&
                existing->second.slab_buf.ptr != nullptr &&
                existing->second.slab_buf.bytes == batch_slot_slab_bytes_) {
                existing->second.lru_tick = ++batch_cow_gdn_tick_;
                return true;
            }
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            batch_cow_gdn_bytes_ -= (std::min)(batch_cow_gdn_bytes_, existing->second.slab_buf.bytes);
            if (existing->second.slab_buf.ptr != nullptr &&
                existing->second.slab_buf.bytes == batch_slot_slab_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(existing->second.slab_buf));
            }
            batch_cow_gdn_cache_.erase(existing);
        }

        // Synchronize st_main_ BEFORE recycling any evicted pinned host buffer (zero in-flight H2D UAF!).
        if (!batch_cow_gdn_cache_.empty() &&
            (batch_cow_gdn_bytes_ + batch_slot_slab_bytes_) > max_cow_gdn_bytes_) {
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            while (!batch_cow_gdn_cache_.empty() &&
                   (batch_cow_gdn_bytes_ + batch_slot_slab_bytes_) > max_cow_gdn_bytes_) {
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
                batch_cow_gdn_bytes_ -= (std::min)(batch_cow_gdn_bytes_, lru_it->second.slab_buf.bytes);
                if (lru_it->second.slab_buf.ptr != nullptr &&
                    lru_it->second.slab_buf.bytes == batch_slot_slab_bytes_) {
                    batch_cow_pinned_pool_.push_back(std::move(lru_it->second.slab_buf));
                }
                batch_cow_gdn_cache_.erase(lru_it);
            }
        }

        FnBatchCowGdnEntry ent;
        ent.block_hash  = block_hash;
        ent.seq_len     = seq_len;
        ent.lru_tick    = ++batch_cow_gdn_tick_;
        ent.ple_history = ple_hist;
        while (!batch_cow_pinned_pool_.empty()) {
            FnPinnedBuf cand = std::move(batch_cow_pinned_pool_.back());
            batch_cow_pinned_pool_.pop_back();
            if (cand.ptr != nullptr && cand.bytes == batch_slot_slab_bytes_) {
                ent.slab_buf = std::move(cand);
                break;
            }
        }
        if (ent.slab_buf.ptr == nullptr) {
            if (!ent.slab_buf.alloc(batch_slot_slab_bytes_)) {
                return false;
            }
        }
        const cudaError_t ce = cudaMemcpyAsync(
            ent.slab_buf.ptr, src_ptr, batch_slot_slab_bytes_, cudaMemcpyDeviceToHost, st_main_);
        if (ce != cudaSuccess) {
            batch_cow_pinned_pool_.push_back(std::move(ent.slab_buf));
            (void)cudaGetLastError();
            return false;
        }
        OPTC_CK(cudaStreamSynchronize(st_main_));
        batch_cow_gdn_bytes_ += ent.slab_buf.bytes;
        batch_cow_gdn_cache_[block_hash] = std::move(ent);
        return true;
    }

    void release_batch_slot_locked(int32_t slot_id) {
        auto& sl = batch_slots_[static_cast<size_t>(slot_id)];
        if (!sl.active) return;
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            qsa_kv_pool_.release_slot_pages(slot_id, sl.lease_id, /*keep_cow_prefix=*/true);
            (void)qsa_kv_pool_.sync_slot_block_table_to_device(slot_id, st_main_);
        }
        if (state_slab_.is_valid()) {
            state_slab_.release_slot(slot_id);
            state_slab_ptrs_dirty_ = true;
        }
        if (sl.draft_kv_allocated && draft_kv_slab_.is_valid()) {
            draft_kv_slab_.release_slot(slot_id);
            draft_kv_slab_ptrs_dirty_ = true;
        }
        sl.reset();
        last_batch_stride_B_ = -1;
        if (d_batch_stride_step_ != nullptr && st_main_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_batch_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (slot_id == 0) {
            invalidate_solo_live_state_locked();
        }
        // Idle VRAM trim when last batch slot releases (0 B idle VMM invariant!)
        // + eager tail reclaim when trailing dynamic slabs or KV pages become unused!
        if (!any_batch_slot_active_locked()) {
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            if (state_slab_.is_valid()) {
                (void)state_slab_.trim_unused_tail();
            }
            if (draft_kv_slab_.is_valid()) {
                const auto dst = draft_kv_slab_.stats();
                if (dst.using_vmm) {
                    (void)draft_kv_slab_.trim_unused_tail();
                } else {
                    destroy_batch_draft_graphs();
                    draft_kv_slab_.reset();
                }
            }
            free_batch_spec_arena_locked();
            if (qsa_kv_pool_.is_valid()) {
                (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
        } else {
            const bool trim_slab  = state_slab_.is_valid() && state_slab_.has_trimmable_tail();
            const bool trim_draft = draft_kv_slab_.is_valid() && draft_kv_slab_.has_trimmable_tail();
            const bool trim_kv    = qsa_kv_pool_.is_valid() && qsa_kv_pool_.has_trimmable_vmm_tail();
            if (trim_slab || trim_draft || trim_kv) {
                if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
                if (trim_slab)  (void)state_slab_.trim_unused_tail();
                if (trim_draft) (void)draft_kv_slab_.trim_unused_tail();
                if (trim_kv)    (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
        }
    }

    void pack_sparse_penalties_to_host(
        const int32_t* emit_slot_ids,
        int n_emit,
        std::vector<fn_batch::FlashNextSparsePenaltyEntry>& out_entries,
        std::array<int32_t, fn_batch::kFnBatchMaxSlots + 1>& out_offsets,
        std::array<int32_t, fn_batch::kFnBatchMaxSlots>& out_use_pen
    ) const {
        out_entries.clear();
        out_offsets.fill(0);
        out_use_pen.fill(0);
        for (int e = 0; e < n_emit; ++e) {
            out_offsets[static_cast<size_t>(e)] = static_cast<int32_t>(out_entries.size());
            const int32_t sid = emit_slot_ids[e];
            if (sid < 0 || sid >= batch_max_slots_configured_) continue;
            const auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (!sl.active || !sl.use_pen || sl.pen_counts.empty()) continue;
            size_t added = 0;
            for (const auto& kv : sl.pen_counts) {
                if (kv.second <= 0) continue;
                fn_batch::FlashNextSparsePenaltyEntry ent{};
                ent.token_id = kv.first;
                ent.count    = kv.second;
                out_entries.push_back(ent);
                ++added;
            }
            out_use_pen[static_cast<size_t>(e)] = (added > 0) ? 1 : 0;
        }
        out_offsets[static_cast<size_t>(n_emit)] = static_cast<int32_t>(out_entries.size());
    }

    void destroy_batch_draft_graphs() noexcept {
        for (auto& kv : g_batch_draft_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        g_batch_draft_.clear();
        batch_draft_graph_slab_ptrs_ = nullptr;
        batch_draft_graph_rcap_      = 0;
        batch_draft_graph_win_       = 0;
    }

    void destroy_batch_spec_verify_graphs() noexcept {
        for (auto& kv : g_batch_spec_pre_ple_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        g_batch_spec_pre_ple_.clear();
        for (auto& kv : g_batch_spec_post_ple_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        g_batch_spec_post_ple_.clear();
        batch_spec_graph_tap_buf_ = nullptr;
        batch_spec_graph_idx_raw_ = nullptr;
    }

    void destroy_batch_graphs() noexcept {
        for (int b = 0; b < fn_batch::kFnBatchNumBuckets; ++b) {
            if (g_batch_dec_pre_ple_[b] != nullptr) {
                cudaGraphExecDestroy(g_batch_dec_pre_ple_[b]);
                g_batch_dec_pre_ple_[b] = nullptr;
            }
            if (g_batch_dec_post_ple_[b] != nullptr) {
                cudaGraphExecDestroy(g_batch_dec_post_ple_[b]);
                g_batch_dec_post_ple_[b] = nullptr;
            }
        }
        destroy_batch_spec_verify_graphs();
        batch_graph_kv_pool_base_ = nullptr;
        batch_graph_block_tables_ = nullptr;
        batch_graph_max_slots_    = 0;
        batch_graph_bt_stride_    = 0;
        batch_graph_slab_ptrs_    = nullptr;
        batch_graph_cold_kv_v2_   = nullptr;
    }

    void free_batch_engine_scratch() noexcept {
        destroy_batch_graphs();
        if (d_batch_meta_)                    { cudaFree(d_batch_meta_);                    d_batch_meta_ = nullptr; }
        if (h_batch_meta_pinned_)             { cudaFreeHost(h_batch_meta_pinned_);         h_batch_meta_pinned_ = nullptr; }
        if (d_batch_sp_)                      { cudaFree(d_batch_sp_);                      d_batch_sp_ = nullptr; }
        if (h_batch_sp_pinned_)               { cudaFreeHost(h_batch_sp_pinned_);           h_batch_sp_pinned_ = nullptr; }
        if (h_batch_tok_in_pinned_)           { cudaFreeHost(h_batch_tok_in_pinned_);       h_batch_tok_in_pinned_ = nullptr; }
        if (h_batch_out_tok_mapped_)          { cudaFreeHost(h_batch_out_tok_mapped_);      h_batch_out_tok_mapped_ = nullptr; d_batch_out_tok_mapped_ = nullptr; }
        if (d_batch_pen_entries_)             { cudaFree(d_batch_pen_entries_);             d_batch_pen_entries_ = nullptr; }
        if (h_batch_pen_entries_pinned_)      { cudaFreeHost(h_batch_pen_entries_pinned_);  h_batch_pen_entries_pinned_ = nullptr; }
        if (d_batch_pen_overflow_)            { cudaFree(d_batch_pen_overflow_);            d_batch_pen_overflow_ = nullptr; d_batch_pen_overflow_cap_ = 0; }
        if (d_batch_pen_row_offsets_)         { cudaFree(d_batch_pen_row_offsets_);         d_batch_pen_row_offsets_ = nullptr; }
        if (h_batch_pen_row_offsets_pinned_)  { cudaFreeHost(h_batch_pen_row_offsets_pinned_); h_batch_pen_row_offsets_pinned_ = nullptr; }
        if (d_batch_pen_use_pen_)             { cudaFree(d_batch_pen_use_pen_);             d_batch_pen_use_pen_ = nullptr; }
        if (h_batch_pen_use_pen_pinned_)      { cudaFreeHost(h_batch_pen_use_pen_pinned_);  h_batch_pen_use_pen_pinned_ = nullptr; }
        if (d_batch_solo_qsa_srcs_)           { cudaFree(d_batch_solo_qsa_srcs_);           d_batch_solo_qsa_srcs_ = nullptr; d_batch_solo_qsa_srcs_cap_ = 0; }
        if (d_batch_idx_q_prev_)              { cudaFree(d_batch_idx_q_prev_);              d_batch_idx_q_prev_ = nullptr; }
        if (d_batch_idx_q_prev_valid_)        { cudaFree(d_batch_idx_q_prev_valid_);        d_batch_idx_q_prev_valid_ = nullptr; }
        if (d_batch_prev_sparse_blks_)        { cudaFree(d_batch_prev_sparse_blks_);        d_batch_prev_sparse_blks_ = nullptr; }
        if (d_batch_pf_global_blks_)          { cudaFree(d_batch_pf_global_blks_);          d_batch_pf_global_blks_ = nullptr; }
        if (d_batch_pf_valid_k_)              { cudaFree(d_batch_pf_valid_k_);              d_batch_pf_valid_k_ = nullptr; }
        if (d_batch_stride_step_)             { cudaFree(d_batch_stride_step_);             d_batch_stride_step_ = nullptr; }
        if (d_batch_solo_uva_kv_ptrs_)        { cudaFree(d_batch_solo_uva_kv_ptrs_);        d_batch_solo_uva_kv_ptrs_ = nullptr; }
        if (d_batch_solo_uva_sc_ptrs_)        { cudaFree(d_batch_solo_uva_sc_ptrs_);        d_batch_solo_uva_sc_ptrs_ = nullptr; }
        if (d_batch_uva_kv_ptrs_)             { cudaFree(d_batch_uva_kv_ptrs_);             d_batch_uva_kv_ptrs_ = nullptr; }
        if (d_batch_uva_sc_ptrs_)             { cudaFree(d_batch_uva_sc_ptrs_);             d_batch_uva_sc_ptrs_ = nullptr; }
        h_batch_ple_row_ids_.clear();
        batch_scratch_initialized_ = false;
        batch_pen_device_zeroed_   = true;
    }

    // Slimmed lazy batch-only scratch (`< 600 KiB` total new device VRAM; all large buffers alias solo scratch!)
    void init_batch_engine_scratch() {
        if (batch_scratch_initialized_) return;
        constexpr size_t kMaxS   = static_cast<size_t>(fn_batch::kFnBatchMaxSlots);
        constexpr size_t kMaxTok = static_cast<size_t>(fn_batch::kFnBatchMaxTokBudget);
        constexpr size_t kPenCap = static_cast<size_t>(fn_batch::kFnBatchGraphPenEntriesCap);

        OPTC_CK(cudaMalloc(&d_batch_meta_, sizeof(fn_batch::FlashNextBatchStepMetaDevice)));
        OPTC_CK(cudaMemset(d_batch_meta_, 0, sizeof(fn_batch::FlashNextBatchStepMetaDevice)));
        OPTC_CK(cudaHostAlloc(&h_batch_meta_pinned_, sizeof(fn_batch::FlashNextBatchStepMetaDevice), cudaHostAllocDefault));
        std::memset(h_batch_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchStepMetaDevice));

        OPTC_CK(cudaMalloc(&d_batch_sp_, kMaxS * sizeof(fn_batch::FlashNextBatchSampleParamsDevice)));
        OPTC_CK(cudaMemset(d_batch_sp_, 0, kMaxS * sizeof(fn_batch::FlashNextBatchSampleParamsDevice)));
        OPTC_CK(cudaHostAlloc(&h_batch_sp_pinned_, kMaxS * sizeof(fn_batch::FlashNextBatchSampleParamsDevice), cudaHostAllocDefault));
        std::memset(h_batch_sp_pinned_, 0, kMaxS * sizeof(fn_batch::FlashNextBatchSampleParamsDevice));

        OPTC_CK(cudaHostAlloc(&h_batch_tok_in_pinned_, kMaxTok * sizeof(int32_t), cudaHostAllocDefault));
        std::memset(h_batch_tok_in_pinned_, 0, kMaxTok * sizeof(int32_t));

        if (cudaHostAlloc(&h_batch_out_tok_mapped_, kMaxS * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_batch_out_tok_mapped_, 0xFF, kMaxS * sizeof(int32_t));
            if (cudaHostGetDevicePointer(&d_batch_out_tok_mapped_, h_batch_out_tok_mapped_, 0) != cudaSuccess) {
                cudaFreeHost(h_batch_out_tok_mapped_);
                h_batch_out_tok_mapped_ = nullptr;
                d_batch_out_tok_mapped_ = nullptr;
            }
        }

        OPTC_CK(cudaMalloc(&d_batch_pen_entries_, kPenCap * sizeof(fn_batch::FlashNextSparsePenaltyEntry)));
        OPTC_CK(cudaHostAlloc(&h_batch_pen_entries_pinned_, kPenCap * sizeof(fn_batch::FlashNextSparsePenaltyEntry), cudaHostAllocDefault));
        OPTC_CK(cudaMalloc(&d_batch_pen_row_offsets_, (kMaxS + 1) * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(&h_batch_pen_row_offsets_pinned_, (kMaxS + 1) * sizeof(int32_t), cudaHostAllocDefault));
        OPTC_CK(cudaMalloc(&d_batch_pen_use_pen_, kMaxS * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(&h_batch_pen_use_pen_pinned_, kMaxS * sizeof(int32_t), cudaHostAllocDefault));
        OPTC_CK(cudaMemset(d_batch_pen_row_offsets_, 0, (kMaxS + 1) * sizeof(int32_t)));
        OPTC_CK(cudaMemset(d_batch_pen_use_pen_, 0, kMaxS * sizeof(int32_t)));
        std::memset(h_batch_pen_row_offsets_pinned_, 0, (kMaxS + 1) * sizeof(int32_t));
        std::memset(h_batch_pen_use_pen_pinned_, 0, kMaxS * sizeof(int32_t));

        h_batch_ple_row_ids_.reserve(kMaxTok * 16ULL);
        if ((cold_kv_enabled_ || kv_retrieve_stride_ > 1) && n_qsa_layers_ > 0) {
            const size_t q_prev_elems = static_cast<size_t>(n_qsa_layers_) * kMaxS * static_cast<size_t>(idx_h_) * static_cast<size_t>(idx_d_);
            const size_t q_val_elems  = static_cast<size_t>(n_qsa_layers_) * kMaxS;
            const size_t prev_s_elems = static_cast<size_t>(n_qsa_layers_) * kMaxS * static_cast<size_t>(fn_batch::kFnBatchIdxSlotCapMax);
            const size_t gblk_elems   = kMaxS * static_cast<size_t>(fn_batch::kFnBatchIdxSlotCapMax);
            OPTC_CK(cudaMalloc(&d_batch_idx_q_prev_,       q_prev_elems * sizeof(__half)));
            OPTC_CK(cudaMalloc(&d_batch_idx_q_prev_valid_, q_val_elems * sizeof(int32_t)));
            OPTC_CK(cudaMalloc(&d_batch_prev_sparse_blks_, prev_s_elems * sizeof(int32_t)));
            OPTC_CK(cudaMalloc(&d_batch_pf_global_blks_,   gblk_elems * sizeof(int32_t)));
            OPTC_CK(cudaMalloc(&d_batch_pf_valid_k_,       kMaxS * sizeof(int32_t)));
            OPTC_CK(cudaMalloc(&d_batch_stride_step_,      sizeof(int32_t)));
            OPTC_CK(cudaMemset(d_batch_idx_q_prev_,       0,    q_prev_elems * sizeof(__half)));
            OPTC_CK(cudaMemset(d_batch_idx_q_prev_valid_, 0,    q_val_elems * sizeof(int32_t)));
            OPTC_CK(cudaMemset(d_batch_prev_sparse_blks_, 0xFF, prev_s_elems * sizeof(int32_t)));
            OPTC_CK(cudaMemset(d_batch_stride_step_,      0,    sizeof(int32_t)));
        }
        batch_pen_device_zeroed_   = true;
        batch_scratch_initialized_ = true;
    }

    void ensure_batch_cold_kv_v2_locked() {
        if (!cold_kv_enabled_ || n_qsa_layers_ <= 0 || batch_cold_kv_v2_) return;
        const int pool_pages = qsa_kv_pool_.is_valid() ? qsa_kv_pool_.stats().total_pages : ((max_ctx_ + 511) / 512);
        const int total_blks = (std::max)(max_idx_blocks_, pool_pages * 128);
        batch_cold_kv_v2_.reset(fn_launch::cold_kv_v2_create());
        const fn_launch::ColdKvTier3ConfigPod t3_cfg = build_cold_kv_tier3_config();
        fn_launch::cold_kv_v2_init_k4v4(
            batch_cold_kv_v2_.get(), n_qsa_layers_, qsa_hkv_, total_blks,
            cold_kv_hot_blocks_, fn_batch::kFnBatchMaxSlots, fn_batch::kFnBatchIdxSlotCapMax,
            /*io_depth=*/256, kv_retrieve_stride_, t3_cfg.enabled ? &t3_cfg : nullptr);
    }

    int batch_qsa_max_splits(int n_rows, int Hq) const noexcept {
        if (d_batch_qsa_split_ws_ == nullptr || batch_qsa_split_ws_bytes_ == 0ULL || n_rows <= 0 || Hq <= 0) {
            return 0;
        }
        for (int s = 16; s >= 2; --s) {
            if (fn_batch::fn_batch_qsa_split_scratch_bytes(n_rows, Hq, s) <= batch_qsa_split_ws_bytes_) {
                return s;
            }
        }
        return 0;
    }

    bool upload_batch_sparse_penalties_locked(
        int n_emit,
        const fn_batch::FlashNextSparsePenaltyEntry* pen_entries,
        size_t n_pen_entries,
        const int32_t* pen_row_offsets,
        const int32_t* pen_use_pen,
        fn_batch::FlashNextBatchSparsePenalties& out_pen
    ) {
        out_pen.row_offsets = d_batch_pen_row_offsets_;
        out_pen.use_pen     = d_batch_pen_use_pen_;
        out_pen.entries     = d_batch_pen_entries_;
        if (n_emit <= 0 || pen_use_pen == nullptr || pen_row_offsets == nullptr || n_pen_entries == 0) {
            if (!batch_pen_device_zeroed_) {
                OPTC_CK(cudaMemsetAsync(d_batch_pen_row_offsets_, 0,
                                        static_cast<size_t>(fn_batch::kFnBatchMaxSlots + 1) * sizeof(int32_t), st_main_));
                OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0,
                                        static_cast<size_t>(fn_batch::kFnBatchMaxSlots) * sizeof(int32_t), st_main_));
                batch_pen_device_zeroed_ = true;
            }
            return false;
        }

        batch_pen_device_zeroed_ = false;
        std::memcpy(h_batch_pen_row_offsets_pinned_, pen_row_offsets, static_cast<size_t>(n_emit + 1) * sizeof(int32_t));
        std::memcpy(h_batch_pen_use_pen_pinned_,     pen_use_pen,     static_cast<size_t>(n_emit) * sizeof(int32_t));
        OPTC_CK(cudaMemcpyAsync(d_batch_pen_row_offsets_, h_batch_pen_row_offsets_pinned_,
                                static_cast<size_t>(n_emit + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_pen_use_pen_, h_batch_pen_use_pen_pinned_,
                                static_cast<size_t>(n_emit) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        if (n_pen_entries <= static_cast<size_t>(fn_batch::kFnBatchGraphPenEntriesCap)) {
            std::memcpy(h_batch_pen_entries_pinned_, pen_entries, n_pen_entries * sizeof(fn_batch::FlashNextSparsePenaltyEntry));
            OPTC_CK(cudaMemcpyAsync(d_batch_pen_entries_, h_batch_pen_entries_pinned_,
                                    n_pen_entries * sizeof(fn_batch::FlashNextSparsePenaltyEntry), cudaMemcpyHostToDevice, st_main_));
            out_pen.entries = d_batch_pen_entries_;
            return false;
        }

        if (n_pen_entries > d_batch_pen_overflow_cap_) {
            if (d_batch_pen_overflow_ != nullptr) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
                cudaFree(d_batch_pen_overflow_);
                d_batch_pen_overflow_     = nullptr;
                d_batch_pen_overflow_cap_ = 0;
            }
            const size_t new_cap = (std::max)(n_pen_entries, static_cast<size_t>(fn_batch::kFnBatchGraphPenEntriesCap) * 2ULL);
            OPTC_CK(cudaMalloc(&d_batch_pen_overflow_, new_cap * sizeof(fn_batch::FlashNextSparsePenaltyEntry)));
            d_batch_pen_overflow_cap_ = new_cap;
        }
        OPTC_CK(cudaMemcpyAsync(d_batch_pen_overflow_, pen_entries,
                                n_pen_entries * sizeof(fn_batch::FlashNextSparsePenaltyEntry), cudaMemcpyHostToDevice, st_main_));
        out_pen.entries = d_batch_pen_overflow_;
        return true; // overflow -> bypass CUDA graph!
    }

    // Core batched forward range (supports 2-segment split at `ple_layer_idx_` so NVMe PLE overlaps Layer 0!)
    void enqueue_batched_layers_range(
        int l_begin,
        int l_end,
        bool run_embed,
        bool run_head,
        int T,
        bool is_decode,
        int n_seqs,
        int n_emit,
        int max_pos_in_step,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        const fn_batch::FlashNextBatchStateSlabDesc& slab,
        const fn_batch::FlashNextBatchSparsePenalties& penalties,
        cudaStream_t stream,
        bool spec_read_only = false,
        bool capture_taps = false,
        __nv_bfloat16* d_tap_dst = nullptr,
        float* d_idx_k_raw_spec_all = nullptr,
        const int32_t* h_lp_pen_stash_rows = nullptr,
        int n_lp_pen_stash_rows = 0,
        const FsmGpuMaskBuffer::BatchUpload* fsm_mask = nullptr
    ) {
        if (run_embed) {
            OPTC_CK(fn_launch::embed_exl3_k4_bf16(
                d_tok_in_, embed_trellis_, embed_signs_, d_x_hc4_, T, V_, H_, /*expand_hc4=*/true, stream));
        }

        const bool  use_fused_hc   = fn_fused_hc_enabled() && use_fast_ops_;
        const bool  use_fused_moe  = fn_fused_moe_enabled();
        const int   regime_bit     = (T == 1) ? 1 : ((T <= 16) ? 2 : ((T <= 64) ? 4 : 8));
        const bool  overlap_shared = (fn_shared_overlap_mask() & regime_bit) != 0;
        const float gdn_q_scale    = use_fast_ops_ ? fn_launch::kGdnQScale : 1.0f;
        const int   n_taps_eff     = (capture_taps && drafter_enabled_ && d_tap_dst != nullptr)
            ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;

        const int B_budget       = (std::max)(1, (std::min)(idx_budget_ / 4, fn_batch::kFnBatchIdxBudgetBlocksMax));
        const int eff_idx_budget = B_budget * 4;
        const int sblk_stride    = B_budget + 1;
        const int max_qsa_splits = batch_qsa_max_splits(T, qsa_hq_);
        void*     qsa_split_ws   = (max_qsa_splits >= 2) ? d_batch_qsa_split_ws_ : nullptr;
        size_t    qsa_split_ws_b = (max_qsa_splits >= 2) ? batch_qsa_split_ws_bytes_ : 0ULL;

        bool need_attn_hc_read    = true;
        bool fused_final_collapse = false;

        for (int l = l_begin; l < l_end; ++l) {
            const FlashNextLayerW& L = layers_[static_cast<size_t>(l)];

            // Layer-1 Batched PLE Injection (pre-conv token-independent prefix + per-slot dilated conv1d!)
            if (ple_loaded_ && l == ple_layer_idx_) {
                float*  d_ple_gated  = nullptr;
                __half* d_ple_normed = nullptr;
                OPTC_CK(fn_launch::ple_ng3_pre_conv(
                    d_ple_raw_u16_, ple_w_.head_bias, ple_w_.key_proj, ple_w_.value_proj,
                    ple_w_.norm_key, ple_w_.norm_query, ple_w_.norm_conv,
                    d_x_hc4_, d_ple_ws_, &d_ple_gated, &d_ple_normed, T, H_, rms_norm_eps_, stream));
                if (is_decode) {
                    fn_batch::launch_fn_batch_ple_dilated_conv_decode(
                        d_ple_gated, d_ple_normed, slab, ple_w_.conv_w, d_x_hc4_,
                        d_batch_meta_->row_to_slot, T, 4 * H_, stream);
                } else {
                    fn_batch::launch_fn_batch_ple_dilated_conv_varlen(
                        d_ple_gated, d_ple_normed, slab, ple_w_.conv_w, d_x_hc4_,
                        d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start,
                        n_seqs, 4 * H_, stream, spec_read_only,
                        spec_read_only ? d_ple_normed_spec_ : nullptr);
                }
            }

            if (need_attn_hc_read) {
                run_hc_read(L.attn_hc, d_h_in_, d_post_w_, T, stream);
                need_attn_hc_read = false;
            }

            if (!L.is_qsa) {
                // Batched GDN Layer (time-major [3, C_qkv] BF16 conv state, sigmoid gate, no WHT-64!)
                const int g = L.gdn_idx;
                fn_launch::Exl3BatchedProjItemPod qkvz_items[2] = {
                    {L.gdn_in_qkv.trellis, L.gdn_in_qkv.suh, L.gdn_in_qkv.svh, nullptr, d_gdn_qkv_raw_, gdn_c_qkv_, L.gdn_in_qkv.bits_x2},
                    {L.gdn_in_z.trellis,   L.gdn_in_z.suh,   L.gdn_in_z.svh,   nullptr, d_gdn_z_,       gdn_c_z_,   L.gdn_in_z.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    d_h_in_, qkvz_items, 2, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_gate()) {
                    fn_launch::rank1_add_f16_inplace(
                        d_h_in_, d_gdn_z_, L.tl_a_gate, L.tl_b_gate,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        T, H_, gdn_c_z_, H_, gdn_c_z_, 0, stream);
                }
                OPTC_CK(fn_launch::gdn_ab_proj(
                    d_h_in_, L.gdn_in_a, d_gdn_a_raw_, gdn_hv_, L.gdn_in_b, d_gdn_b_raw_, gdn_hv_, T, H_, stream));

                if (is_decode) {
                    fn_launch::gdn_ab_gate(
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias, d_gdn_decay_, d_gdn_beta_, T, gdn_hv_, stream);
                    fn_batch::launch_fn_batch_gdn_conv_silu_l2norm_decode(
                        d_gdn_qkv_raw_, slab, g, L.gdn_conv_w, d_gdn_Q_, d_gdn_K_, d_gdn_V_,
                        d_batch_meta_->row_to_slot, T, gdn_hk_, gdn_hv_, gdn_q_scale, rms_norm_eps_, stream);
                    fn_batch::launch_fn_batch_gdn_decode_step(
                        slab, g, d_gdn_Q_, d_gdn_K_, d_gdn_V_, d_gdn_z_, d_gdn_decay_, d_gdn_beta_,
                        L.gdn_norm_w, d_gdn_Y_out_, d_batch_meta_->row_to_slot,
                        T, gdn_hk_, gdn_hv_, rms_norm_eps_, stream);
                } else {
                    const size_t spec_cap  = static_cast<size_t>(fn_launch::kMaxSpecCap);
                    __nv_bfloat16* k_dst   = spec_read_only
                        ? (d_gdn_K_spec_    + static_cast<size_t>(g) * spec_cap * gdn_hk_ * gdn_d_) : d_gdn_K_;
                    __nv_bfloat16* v_dst   = spec_read_only
                        ? (d_gdn_V_spec_    + static_cast<size_t>(g) * spec_cap * gdn_hv_ * gdn_d_) : d_gdn_V_;
                    float*         dec_dst = spec_read_only
                        ? (d_gdn_dec_spec_  + static_cast<size_t>(g) * spec_cap * gdn_hv_) : d_gdn_decay_;
                    float*         bet_dst = spec_read_only
                        ? (d_gdn_beta_spec_ + static_cast<size_t>(g) * spec_cap * gdn_hv_) : d_gdn_beta_;
                    __nv_bfloat16* raw_dst = spec_read_only
                        ? (d_gdn_raw_spec_  + static_cast<size_t>(g) * spec_cap * gdn_c_qkv_) : nullptr;

                    fn_launch::gdn_ab_gate(
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias, dec_dst, bet_dst, T, gdn_hv_, stream);
                    fn_batch::launch_fn_batch_gdn_conv_silu_l2norm_varlen(
                        d_gdn_qkv_raw_, slab, g, L.gdn_conv_w, d_gdn_Q_, k_dst, v_dst,
                        d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start,
                        n_seqs, gdn_hk_, gdn_hv_, gdn_q_scale, rms_norm_eps_, stream,
                        spec_read_only, raw_dst);
                    fn_batch::launch_fn_batch_gdn_varlen_prefill(
                        slab, g, d_gdn_Q_, k_dst, v_dst, d_gdn_z_, dec_dst, bet_dst,
                        L.gdn_norm_w, d_gdn_Y_out_, d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start,
                        n_seqs, gdn_hk_, gdn_hv_, rms_norm_eps_, stream, spec_read_only);
                }

                OPTC_CK(fn_launch::exl3_gemm_f16_f16(
                    d_gdn_Y_out_, L.gdn_out_proj.trellis, L.gdn_out_proj.suh, L.gdn_out_proj.svh,
                    d_sub_out_, T, gdn_c_z_, H_, L.gdn_out_proj.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_o()) {
                    fn_launch::rank1_add_f16_inplace(
                        d_gdn_Y_out_, d_sub_out_, L.tl_a_o, L.tl_b_o,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        T, gdn_c_z_, H_, gdn_c_z_, H_, 0, stream);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    fn_launch::rank1_add_f16_inplace(
                        d_h_in_, d_sub_out_, L.tl_a_res, L.tl_b_res,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        T, H_, H_, H_, H_, 0, stream);
                }
            } else {
                // Batched QSA K4V4 Paged Layer + 4-Token Mean Indexer + Varlen Causal Fixup!
                const int q = L.qsa_idx;
                fn_launch::Exl3BatchedProjItemPod qsa_projs[4] = {
                    {L.qsa_q_proj.trellis,  L.qsa_q_proj.suh,  L.qsa_q_proj.svh,  nullptr, d_qsa_qg_raw_, qsa_hq_ * 2 * qsa_d_,  L.qsa_q_proj.bits_x2},
                    {L.qsa_k_proj.trellis,  L.qsa_k_proj.suh,  L.qsa_k_proj.svh,  nullptr, d_qsa_k_raw_,  qsa_hkv_ * qsa_d_,     L.qsa_k_proj.bits_x2},
                    {L.qsa_v_proj.trellis,  L.qsa_v_proj.suh,  L.qsa_v_proj.svh,  nullptr, d_qsa_v_raw_,  qsa_hkv_ * qsa_d_,     L.qsa_v_proj.bits_x2},
                    {L.idx_qk_proj.trellis, L.idx_qk_proj.suh, L.idx_qk_proj.svh, nullptr, d_idx_qk_raw_, (idx_h_ + 1) * idx_d_, L.idx_qk_proj.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    d_h_in_, qsa_projs, 4, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_gate()) {
                    fn_launch::rank1_add_f16_interleaved_gate_inplace(
                        d_h_in_, d_qsa_qg_raw_, L.tl_a_gate, L.tl_b_gate,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        T, H_, qsa_hq_, qsa_d_, H_, qsa_hq_ * 2 * qsa_d_, stream);
                }

                if (cold_kv_enabled_ && batch_cold_kv_v2_) {
                    QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(q)];
                    fn_batch::FlashNextBatchColdKvDesc cold_desc{};
                    cold_desc.d_hot_kv      = kv.KV_pages_k4v4;
                    cold_desc.d_hot_sc      = kv.KV_pages_sc;
                    cold_desc.d_host_kv_uva = fn_launch::cold_kv_v2_d_host_kv_uva(batch_cold_kv_v2_.get(), q);
                    cold_desc.d_host_sc_uva = fn_launch::cold_kv_v2_d_host_sc_uva(batch_cold_kv_v2_.get(), q);
                    cold_desc.d_blk_to_slot = fn_launch::cold_kv_v2_d_blk_to_slot(batch_cold_kv_v2_.get(), q);
                    cold_desc.hot_cap       = fn_launch::cold_kv_v2_hot_cap(batch_cold_kv_v2_.get());
                    cold_desc.max_blocks    = fn_launch::cold_kv_v2_max_blocks(batch_cold_kv_v2_.get());
                    cold_desc.Hkv           = qsa_hkv_;

                    // Join async L-3/L-1 UVA IO BEFORE scattering new tokens into d_host_kv_uva / KV_pages_k4v4 (eliminates RAW/WAW race on partial 4-tok blocks!)
                    if (is_decode) {
                        const int batch_tap_l = (l == 3 && ple_loaded_ && ple_layer_idx_ == 1) ? 1 : (l - 3);
                        if (batch_tap_l >= l_begin && l < l_end) {
                            fn_launch::deepselect_v2_wait_io(batch_cold_kv_v2_.get(), q, stream);
                        }
                    }

                    fn_batch::launch_fn_batch_qsa_norm_rope_scatter_k4v4_cold(
                        d_qsa_qg_raw_, d_qsa_k_raw_, d_qsa_v_raw_, d_qsa_Q_, nullptr,
                        L.qsa_q_norm, L.qsa_k_norm, kv_desc, cold_desc,
                        d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        T, qsa_hq_, qsa_hkv_, qsa_rope_theta_, rms_norm_eps_, stream);

                    fn_batch::launch_fn_batch_qsa_idx_q_norm_rope_lerp(
                        d_idx_qk_raw_, L.idx_q_norm, d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        d_idx_q_i8x4_, d_idx_q_sc_,
                        d_batch_idx_q_prev_       + static_cast<size_t>(q) * fn_batch::kFnBatchMaxSlots * idx_h_ * idx_d_,
                        d_batch_idx_q_prev_valid_ + static_cast<size_t>(q) * fn_batch::kFnBatchMaxSlots,
                        T, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_,
                        /*lerp_prev=*/false, /*save_prev=*/true, stream);

                    if (is_decode) {
                        fn_batch::launch_fn_batch_qsa_idx_k_pack_decode(
                            d_idx_qk_raw_, L.idx_k_norm, slab, kv_desc, q,
                            d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            T, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream);
                    } else {
                        float* idx_k_raw_spec_layer = (spec_read_only && d_idx_k_raw_spec_all != nullptr)
                            ? (d_idx_k_raw_spec_all + static_cast<size_t>(q) * fn_batch::kFnBatchSpecMaxTokens * idx_d_)
                            : nullptr;
                        fn_batch::launch_fn_batch_qsa_idx_k_pack_varlen(
                            d_idx_qk_raw_, L.idx_k_norm, slab, kv_desc, q,
                            d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_batch_meta_->row_pos,
                            n_seqs, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream,
                            /*save_trailing_raw=*/false, idx_k_raw_spec_layer);
                    }

                    const int scores_stride = (!is_decode && max_pos_in_step >= 0)
                        ? (std::min)(max_idx_blocks_, (std::max)(16, (((max_pos_in_step + 4) / 4) + 15) & ~15))
                        : max_idx_blocks_;
                    const size_t scores_cap_h = idx_score_buf_floats_ * 2ULL;
                    const int tile_rows = (std::max)(1, (std::min)(
                        fn_batch::kFnBatchIdxScoreTileRows,
                        static_cast<int>(scores_cap_h / static_cast<size_t>((std::max)(1, scores_stride)))));
                    const size_t qi8_stride = static_cast<size_t>(idx_h_) * static_cast<size_t>(idx_d_ >> 2);
                    __half* d_scores_h = reinterpret_cast<__half*>(d_idx_scores_);

                    if (is_decode) {
                        int32_t* prev_sblks = d_batch_prev_sparse_blks_ + static_cast<size_t>(q) * fn_batch::kFnBatchMaxSlots * fn_batch::kFnBatchIdxSlotCapMax;
                        int32_t* prev_hslots = fn_launch::cold_kv_v2_d_prev_hot_slots(batch_cold_kv_v2_.get(), q);
                        const int eff_stride = (kv_retrieve_stride_ > 1) ? kv_retrieve_stride_ : 1;
                        const int32_t* eff_step = (eff_stride > 1) ? d_batch_stride_step_ : nullptr;
                        for (int t0 = 0; t0 < T; t0 += tile_rows) {
                            const int tc = (std::min)(tile_rows, T - t0);
                            fn_batch::launch_fn_batch_qsa_idx_score_resident_paged(
                                d_idx_q_i8x4_ + static_cast<size_t>(t0) * qi8_stride,
                                d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                kv_desc, cold_desc.d_blk_to_slot, q,
                                d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                                d_scores_h, tc, scores_stride, cold_desc.max_blocks,
                                eff_idx_budget, idx_h_, idx_d_, eff_stride, eff_step, stream);
                            fn_batch::launch_fn_batch_qsa_idx_topk(
                                d_scores_h,
                                d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                                d_idx_sparse_blks_ + static_cast<size_t>(t0) * sblk_stride,
                                tc, scores_stride, B_budget, eff_idx_budget, stream);
                        }
                        fn_batch::launch_fn_batch_stride_patch_tail_blk(
                            kv_desc, cold_desc.d_blk_to_slot,
                            d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            d_idx_sparse_blks_, prev_sblks, prev_hslots,
                            T, B_budget, cold_desc.max_blocks, eff_stride, eff_step, stream);
                        fn_batch::launch_fn_batch_qsa_idx_map_to_global_blks(
                            prev_sblks, kv_desc, d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            d_batch_pf_global_blks_, d_batch_pf_valid_k_,
                            T, sblk_stride, B_budget, cold_desc.max_blocks, stream);
                        fn_launch::deepselect_v2_lookup_resident_slots_batch(
                            batch_cold_kv_v2_.get(), q, kv.KV_pages_k4v4, kv.KV_pages_sc,
                            d_batch_pf_global_blks_, d_batch_pf_valid_k_,
                            prev_hslots, T, sblk_stride, eff_stride, eff_step, stream);
                        fn_batch::launch_fn_batch_qsa_k4v4_decode_cold(
                            d_qsa_Q_, nullptr, d_qsa_qg_raw_, kv_desc, cold_desc,
                            d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            prev_sblks, prev_hslots, B_budget,
                            qsa_split_ws, qsa_split_ws_b, max_qsa_splits,
                            d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                    } else {
                        for (int t0 = 0; t0 < T; t0 += tile_rows) {
                            const int tc = (std::min)(tile_rows, T - t0);
                            fn_batch::launch_fn_batch_qsa_idx_score_paged(
                                d_idx_q_i8x4_ + static_cast<size_t>(t0) * qi8_stride,
                                d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                kv_desc, q,
                                d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                                d_scores_h, tc, scores_stride,
                                eff_idx_budget, idx_h_, idx_d_, stream);
                            if (max_pos_in_step >= eff_idx_budget) {
                                fn_batch::launch_fn_batch_qsa_idx_fix_self_block_score(
                                    d_idx_qk_raw_, L.idx_k_norm, slab, q,
                                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                                    d_idx_q_i8x4_ + static_cast<size_t>(t0) * qi8_stride,
                                    d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                    d_scores_h, t0, tc, scores_stride,
                                    eff_idx_budget, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream);
                            }
                            fn_batch::launch_fn_batch_qsa_idx_topk(
                                d_scores_h,
                                d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                                d_idx_sparse_blks_ + static_cast<size_t>(t0) * sblk_stride,
                                tc, scores_stride, B_budget, eff_idx_budget, stream);
                        }
                        if (!spec_read_only) {
                            fn_batch::launch_fn_batch_qsa_idx_k_save_tail_varlen(
                                d_idx_qk_raw_, slab, q,
                                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_batch_meta_->row_pos,
                                n_seqs, idx_h_, idx_d_, stream);
                        }
                        fn_batch::launch_fn_batch_qsa_k4v4_decode_cold(
                            d_qsa_Q_, nullptr, d_qsa_qg_raw_, kv_desc, cold_desc,
                            d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            d_idx_sparse_blks_, nullptr, B_budget,
                            qsa_split_ws, qsa_split_ws_b, max_qsa_splits,
                            d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                    }
                } else {
                // Pass `gate_out = nullptr` — QSA reduce reads interleaved FP16 `d_qsa_qg_raw_` directly!
                fn_batch::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
                    d_qsa_qg_raw_, d_qsa_k_raw_, d_qsa_v_raw_, d_qsa_Q_, nullptr,
                    L.qsa_q_norm, L.qsa_k_norm, kv_desc, q,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    T, qsa_hq_, qsa_hkv_, qsa_rope_theta_, rms_norm_eps_, stream);

                fn_batch::launch_fn_batch_qsa_idx_q_norm_rope(
                    d_idx_qk_raw_, L.idx_q_norm, d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    d_idx_q_i8x4_, d_idx_q_sc_, T, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream);

                if (is_decode) {
                    fn_batch::launch_fn_batch_qsa_idx_k_pack_decode(
                        d_idx_qk_raw_, L.idx_k_norm, slab, kv_desc, q,
                        d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        T, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream);
                } else {
                    float* idx_k_raw_spec_layer = (spec_read_only && d_idx_k_raw_spec_all != nullptr)
                        ? (d_idx_k_raw_spec_all + static_cast<size_t>(q) * fn_batch::kFnBatchSpecMaxTokens * idx_d_)
                        : nullptr;
                    // Preserve pre-step `slab.idx_k_raw` until after causal self-block score fixup (or post-verify commit)!
                    fn_batch::launch_fn_batch_qsa_idx_k_pack_varlen(
                        d_idx_qk_raw_, L.idx_k_norm, slab, kv_desc, q,
                        d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_batch_meta_->row_pos,
                        n_seqs, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream,
                        /*save_trailing_raw=*/false, idx_k_raw_spec_layer);
                }

                // Bounded tiled FP16 indexer scoring (aliases `d_idx_scores_` as `__half*`) + varlen causal fixup + Top-K
                const int scores_stride = (!is_decode && max_pos_in_step >= 0)
                    ? (std::min)(max_idx_blocks_, (std::max)(16, (((max_pos_in_step + 4) / 4) + 15) & ~15))
                    : max_idx_blocks_;
                const size_t scores_cap_h = idx_score_buf_floats_ * 2ULL;
                const int tile_rows = (std::max)(1, (std::min)(
                    fn_batch::kFnBatchIdxScoreTileRows,
                    static_cast<int>(scores_cap_h / static_cast<size_t>((std::max)(1, scores_stride)))));
                const size_t qi8_stride = static_cast<size_t>(idx_h_) * static_cast<size_t>(idx_d_ >> 2);
                __half* d_scores_h = reinterpret_cast<__half*>(d_idx_scores_);

                for (int t0 = 0; t0 < T; t0 += tile_rows) {
                    const int tc = (std::min)(tile_rows, T - t0);
                    fn_batch::launch_fn_batch_qsa_idx_score_paged(
                        d_idx_q_i8x4_ + static_cast<size_t>(t0) * qi8_stride,
                        d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                        kv_desc, q,
                        d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                        d_scores_h, tc, scores_stride,
                        eff_idx_budget, idx_h_, idx_d_, stream);
                    if (!is_decode && max_pos_in_step >= eff_idx_budget) {
                        fn_batch::launch_fn_batch_qsa_idx_fix_self_block_score(
                            d_idx_qk_raw_, L.idx_k_norm, slab, q,
                            d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            d_idx_q_i8x4_ + static_cast<size_t>(t0) * qi8_stride,
                            d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                            d_scores_h, t0, tc, scores_stride,
                            eff_idx_budget, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_, stream);
                    }
                    fn_batch::launch_fn_batch_qsa_idx_topk(
                        d_scores_h,
                        d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                        d_idx_sparse_blks_ + static_cast<size_t>(t0) * sblk_stride,
                        tc, scores_stride, B_budget, eff_idx_budget, stream);
                }
                if (!is_decode && !spec_read_only) {
                    fn_batch::launch_fn_batch_qsa_idx_k_save_tail_varlen(
                        d_idx_qk_raw_, slab, q,
                        d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_batch_meta_->row_pos,
                        n_seqs, idx_h_, idx_d_, stream);
                }

                if (is_decode) {
                    const int32_t* sblk_dec = d_idx_sparse_blks_;
                    if (kv_retrieve_stride_ > 1 && d_batch_prev_sparse_blks_ != nullptr) {
                        int32_t* prev_sblks = d_batch_prev_sparse_blks_ + static_cast<size_t>(q) * fn_batch::kFnBatchMaxSlots * fn_batch::kFnBatchIdxSlotCapMax;
                        fn_batch::launch_fn_batch_stride_patch_tail_blk(
                            kv_desc, nullptr, d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                            d_idx_sparse_blks_, prev_sblks, nullptr,
                            T, B_budget, max_idx_blocks_, kv_retrieve_stride_, d_batch_stride_step_, stream);
                        sblk_dec = prev_sblks;
                    }
                    fn_batch::launch_fn_batch_qsa_k4v4_decode(
                        d_qsa_Q_, nullptr, d_qsa_qg_raw_, kv_desc, q,
                        d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        sblk_dec, B_budget,
                        qsa_split_ws, qsa_split_ws_b, max_qsa_splits,
                        d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                } else {
                    fn_batch::launch_fn_batch_qsa_k4v4_varlen_prefill(
                        d_qsa_Q_, nullptr, d_qsa_qg_raw_, kv_desc, q,
                        d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        d_idx_sparse_blks_, B_budget,
                        qsa_split_ws, qsa_split_ws_b, max_qsa_splits,
                        d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                }
                }

                OPTC_CK(fn_launch::exl3_gemm_bf16_f16(
                    d_qsa_Y_, L.qsa_o_proj.trellis, L.qsa_o_proj.suh, L.qsa_o_proj.svh,
                    d_sub_out_, T, qsa_hq_ * qsa_d_, H_, L.qsa_o_proj.bits_x2,
                    d_exl3_ws_, exl3_ws_bytes_, stream));
                if (tl_loaded_ && L.has_tl_o()) {
                    fn_launch::rank1_add_bf16_to_f16_inplace(
                        d_qsa_Y_, d_sub_out_, L.tl_a_o, L.tl_b_o,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        T, qsa_hq_ * qsa_d_, H_, qsa_hq_ * qsa_d_, H_, 0, stream);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    fn_launch::rank1_add_f16_inplace(
                        d_h_in_, d_sub_out_, L.tl_a_res, L.tl_b_res,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        T, H_, H_, H_, H_, 0, stream);
                }
            }

            // Attention/GDN HC Writeback + MoE HC Read (100% reused!)
            if (use_fused_hc) {
                run_hc_write_and_read(d_sub_out_, nullptr, L.mlp_hc, d_h_in_, d_post_w_, T, nullptr, 0, 0, stream);
            } else {
                run_hc_write(d_sub_out_, nullptr, T, nullptr, 0, 0, stream);
                run_hc_read(L.mlp_hc, d_h_in_, d_post_w_, T, stream);
            }

            // Track D3b (`A7-v2`): Batched L-3 Pre-FFN Early Q Tap + Sync Prefetch Plan + Async `st_io_` Fork!
            // Strictly contained within `[l_begin, l_end)` so Segment 1 (`pre_ple`) NEVER leaves an unjoined stream!
            if (cold_kv_enabled_ && batch_cold_kv_v2_ && is_decode && T <= fn_batch::kFnBatchMaxSlots) {
                int target_l = -1;
                if (ple_loaded_ && ple_layer_idx_ == 1) {
                    if (l == 1 && 3 < l_end && layers_[3].is_qsa) target_l = 3;
                    else if (l >= 4 && l + 3 < l_end && layers_[static_cast<size_t>(l + 3)].is_qsa) target_l = l + 3;
                } else if (l + 3 < l_end && layers_[static_cast<size_t>(l + 3)].is_qsa) {
                    target_l = l + 3;
                }
                if (target_l >= 0) {
                    const FlashNextLayerW& TL = layers_[static_cast<size_t>(target_l)];
                    const int tq = TL.qsa_idx;
                    QsaKvLayerState& tkv = qsa_kv_[static_cast<size_t>(tq)];
                    const int eff_stride = (kv_retrieve_stride_ > 1) ? kv_retrieve_stride_ : 1;
                    const int32_t* eff_step = (eff_stride > 1) ? d_batch_stride_step_ : nullptr;
                    const int scores_stride = max_idx_blocks_;
                    const size_t scores_cap_h = idx_score_buf_floats_ * 2ULL;
                    const int tile_rows = (std::max)(1, (std::min)(
                        fn_batch::kFnBatchIdxScoreTileRows,
                        static_cast<int>(scores_cap_h / static_cast<size_t>((std::max)(1, scores_stride)))));
                    const size_t qi8_stride = static_cast<size_t>(idx_h_) * static_cast<size_t>(idx_d_ >> 2);
                    __half* d_scores_h = reinterpret_cast<__half*>(d_idx_scores_);

                    run_hc_read(TL.attn_hc, d_pf_h_in_, /*post_out=*/nullptr, T, stream);
                    OPTC_CK(fn_launch::exl3_gemm_f16_f16(
                        d_pf_h_in_, TL.idx_qk_proj.trellis, TL.idx_qk_proj.suh, TL.idx_qk_proj.svh,
                        d_idx_qk_raw_, T, H_, (idx_h_ + 1) * idx_d_, TL.idx_qk_proj.bits_x2,
                        d_exl3_ws_, exl3_ws_bytes_, stream));
                    fn_batch::launch_fn_batch_qsa_idx_q_norm_rope_lerp(
                        d_idx_qk_raw_, TL.idx_q_norm, d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        d_idx_q_i8x4_, d_idx_q_sc_,
                        d_batch_idx_q_prev_       + static_cast<size_t>(tq) * fn_batch::kFnBatchMaxSlots * idx_h_ * idx_d_,
                        d_batch_idx_q_prev_valid_ + static_cast<size_t>(tq) * fn_batch::kFnBatchMaxSlots,
                        T, idx_h_, idx_d_, qsa_rope_theta_, rms_norm_eps_,
                        /*lerp_prev=*/true, /*save_prev=*/false, stream);
                    for (int t0 = 0; t0 < T; t0 += tile_rows) {
                        const int tc = (std::min)(tile_rows, T - t0);
                        fn_batch::launch_fn_batch_qsa_idx_score_paged(
                            d_idx_q_i8x4_ + static_cast<size_t>(t0) * qi8_stride,
                            d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                            kv_desc, tq,
                            d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                            d_scores_h, tc, scores_stride, eff_idx_budget, idx_h_, idx_d_, stream);
                        fn_batch::launch_fn_batch_qsa_idx_add_residency_paged(
                            d_scores_h, kv_desc,
                            fn_launch::cold_kv_v2_d_blk_to_slot(batch_cold_kv_v2_.get(), tq),
                            fn_launch::cold_kv_v2_d_price(batch_cold_kv_v2_.get()), tq,
                            d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                            tc, scores_stride, fn_launch::cold_kv_v2_max_blocks(batch_cold_kv_v2_.get()),
                            eff_idx_budget, /*base_scale=*/0.05f, stream);
                        fn_batch::launch_fn_batch_qsa_idx_topk(
                            d_scores_h,
                            d_batch_meta_->row_to_slot + t0, d_batch_meta_->row_pos + t0,
                            d_idx_sparse_blks_ + static_cast<size_t>(t0) * sblk_stride,
                            tc, scores_stride, B_budget, eff_idx_budget, stream);
                    }
                    fn_batch::launch_fn_batch_qsa_idx_map_to_global_blks(
                        d_idx_sparse_blks_, kv_desc, d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        d_batch_pf_global_blks_, d_batch_pf_valid_k_,
                        T, sblk_stride, B_budget, fn_launch::cold_kv_v2_max_blocks(batch_cold_kv_v2_.get()), stream);
                    if (fn_launch::cold_kv_v2_tier3_enabled(batch_cold_kv_v2_.get())) {
                        stage_cold_kv_tier3_device_blocks_locked(
                            batch_cold_kv_v2_.get(), tq, d_batch_pf_global_blks_, T * sblk_stride, stream);
                    }
                    fn_launch::deepselect_v2_prefetch_plan_batch(
                        batch_cold_kv_v2_.get(), tq, tkv.KV_pages_k4v4, tkv.KV_pages_sc,
                        d_batch_pf_global_blks_, d_batch_pf_valid_k_, nullptr,
                        T, sblk_stride, eff_stride, eff_step, /*record_reqs_ready_ev=*/true, stream);
                    fn_launch::deepselect_v2_io_async(batch_cold_kv_v2_.get(), tq, tkv.KV_pages_k4v4, tkv.KV_pages_sc);
                }
            }

            // Dual-Stream Shared Expert || Routed MoE (100% reused!)
            const bool fuse_shared_gate = fn_fuse_shared_gate_enabled() && use_fast_ops_;
            auto run_shared_expert = [&](cudaStream_t sh_st, void* sh_ws, size_t sh_ws_b) {
                fn_launch::Exl3BatchedProjItemPod sh_projs[2] = {
                    {L.shared_gate_proj.trellis, L.shared_gate_proj.suh, L.shared_gate_proj.svh, nullptr, d_sh_gate_, shared_inter_, L.shared_gate_proj.bits_x2},
                    {L.shared_up_proj.trellis,   L.shared_up_proj.suh,   L.shared_up_proj.svh,   nullptr, d_sh_up_,   shared_inter_, L.shared_up_proj.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    d_h_in_, sh_projs, 2, T, H_, sh_ws, sh_ws_b, sh_st));
                fn_launch::swiglu_half(d_sh_gate_, d_sh_up_, d_sh_act_, T * shared_inter_, sh_st);
                OPTC_CK(fn_launch::exl3_gemm_f16_f16(
                    d_sh_act_, L.shared_down_proj.trellis, L.shared_down_proj.suh, L.shared_down_proj.svh,
                    d_shared_out_, T, shared_inter_, H_, L.shared_down_proj.bits_x2,
                    sh_ws, sh_ws_b, sh_st));
                if (!fuse_shared_gate) {
                    fn_launch::shared_expert_gate_scale(d_h_in_, L.shared_gate_w, d_shared_out_, T, H_, sh_st);
                }
            };

            if (overlap_shared) {
                OPTC_CK(cudaEventRecord(ev_mlp_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_shared_, ev_mlp_fork_, 0));
                run_shared_expert(st_shared_, d_exl3_ws_shared_, exl3_ws_shared_bytes_);
                OPTC_CK(cudaEventRecord(ev_shared_done_, st_shared_));
            }

            run_router_topk_csr(d_h_in_, L.moe_gate_w, T, stream, nullptr);

            if (tiered_moe_enabled_) {
                tiered_moe_->run_layer(
                    l, T, d_h_in_, d_moe_raw_exp_, d_moe_down_, stream, /*allow_zipf_swaps=*/(T <= 16));
                fn_launch::moe_csr_reduce(
                    d_moe_down_, d_moe_identity_slots_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, stream);
            } else {
                const int max_slots_moe  = T * top_k_;
                const int max_active_moe = (std::min)(E_, max_slots_moe);
                fn_launch::Exl3MoeCsrDescPod csr{};
                csr.d_u_active  = d_moe_U_active_;
                csr.active_exp  = d_moe_active_exp_;
                csr.tok_offsets = d_moe_tok_offsets_;
                csr.tok_ids     = d_moe_tok_ids_;
                csr.max_active  = max_active_moe;

                auto make_ew = [](const Exl3ExpertBankW& b) -> fn_launch::Exl3ExpertWeightsPod {
                    fn_launch::Exl3ExpertWeightsPod ew{};
                    ew.trellis_base              = b.trellis;
                    ew.suh_base                  = b.suh;
                    ew.svh_base                  = b.svh;
                    ew.trellis_expert_stride_u16 = b.trellis_expert_stride_u16;
                    return ew;
                };
                const fn_launch::Exl3ExpertWeightsPod ew_gate = make_ew(L.experts_gate);
                const fn_launch::Exl3ExpertWeightsPod ew_up   = make_ew(L.experts_up);
                const fn_launch::Exl3ExpertWeightsPod ew_down = make_ew(L.experts_down);

                fn_launch::Exl3MoeCsrDescPod csr_down = csr;
                csr_down.tok_ids = d_moe_identity_slots_;

                if (use_fused_moe && L.experts_gate.bits_x2 == L.experts_up.bits_x2) {
                    const bool use_amax_chain = (max_slots_moe >= 2048) && (L.experts_gate.bits_x2 <= 10) && (L.experts_down.bits_x2 <= 10);
                    float* amax_ptr = use_amax_chain ? d_moe_w1_row_amax_ : nullptr;
                    OPTC_CK(fn_launch::exl3_moe_csr_gate_up_swiglu_f16(
                        d_h_in_, ew_gate, ew_up, csr, d_moe_act_, max_slots_moe, H_, moe_inter_,
                        L.experts_gate.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream,
                        &ew_down, amax_ptr));
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_moe_act_, ew_down, csr_down, d_moe_down_, max_slots_moe, moe_inter_, H_,
                        L.experts_down.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream,
                        /*x_is_pre_rotated=*/true, /*in_row_amax=*/amax_ptr));
                } else {
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_h_in_, ew_gate, csr, d_moe_gate_, max_slots_moe, H_, moe_inter_,
                        L.experts_gate.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, false, nullptr));
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_h_in_, ew_up, csr, d_moe_up_, max_slots_moe, H_, moe_inter_,
                        L.experts_up.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, false, nullptr));
                    fn_launch::swiglu_half(d_moe_gate_, d_moe_up_, d_moe_act_, max_slots_moe * moe_inter_, stream);
                    OPTC_CK(fn_launch::exl3_moe_csr_gemm_f16(
                        d_moe_act_, ew_down, csr_down, d_moe_down_, max_slots_moe, moe_inter_, H_,
                        L.experts_down.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, false, nullptr));
                }

                fn_launch::moe_csr_reduce(d_moe_down_, d_moe_slot_map_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, stream);
            }

            if (overlap_shared) {
                OPTC_CK(cudaStreamWaitEvent(stream, ev_shared_done_, 0));
            } else {
                run_shared_expert(stream, d_exl3_ws_, exl3_ws_bytes_);
            }

            const int tslot = (n_taps_eff > 0) ? tap_slot_for_layer_[static_cast<size_t>(l)] : -1;
            __nv_bfloat16* tap_ptr = (tslot >= 0) ? d_tap_dst : nullptr;
            const int tap_s = (tslot >= 0) ? tslot : 0;

            const bool is_last_in_range = (l + 1 == l_end);
            const bool is_last_layer    = (l + 1 == n_layers_);
            const bool next_is_ple      = (!is_last_layer) && (l + 1 == ple_layer_idx_) && ple_loaded_;
            const __half* sh_gx = fuse_shared_gate ? d_h_in_ : nullptr;
            const __half* sh_gw = fuse_shared_gate ? L.shared_gate_w : nullptr;
            if (use_fused_hc && !is_last_in_range && !next_is_ple) {
                run_hc_write_and_read(d_sub_out_, d_shared_out_, layers_[static_cast<size_t>(l + 1)].attn_hc,
                                      d_h_in_, d_post_w_, T, tap_ptr, tap_s, n_taps_eff, stream, sh_gx, sh_gw);
                need_attn_hc_read = false;
            } else if (use_fused_hc && is_last_layer && run_head && is_decode && n_emit == T) {
                run_hc_write_and_read(d_sub_out_, d_shared_out_, final_hc_,
                                      d_h_in_, nullptr, T, tap_ptr, tap_s, n_taps_eff, stream, sh_gx, sh_gw);
                fused_final_collapse = true;
            } else {
                run_hc_write(d_sub_out_, d_shared_out_, T, tap_ptr, tap_s, n_taps_eff, stream, sh_gx, sh_gw);
                need_attn_hc_read = true;
            }
        }

        if (!run_head || n_emit <= 0) return;

        if (!fused_final_collapse) {
            const __nv_bfloat16* x_lm = d_x_hc4_;
            if (!is_decode) {
                fn_batch::launch_fn_batch_gather_emit_hc4(
                    d_x_hc4_, d_batch_meta_->emit_row_idx, d_batch_meta_->emit_slot_id,
                    d_batch_x_emit_hc4_, n_emit, H_, stream);
                x_lm = d_batch_x_emit_hc4_;
            }
            run_hc_final_collapse(x_lm, d_h_in_, n_emit, stream);
        }

        OPTC_CK(fn_launch::exl3_gemm_decode_f16_f32(
            d_h_in_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
            n_emit, H_, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));

        if (n_lp_pen_stash_rows > 0 && h_lp_pen_stash_rows != nullptr && d_lp_raw_logits_ != nullptr) {
            const size_t row_bytes = static_cast<size_t>(V_) * sizeof(float);
            for (int k = 0; k < n_lp_pen_stash_rows; ++k) {
                const int e = h_lp_pen_stash_rows[k];
                float* dst_row = d_lp_raw_logits_ + static_cast<size_t>(k) * static_cast<size_t>(V_);
                OPTC_CK(cudaMemcpyAsync(
                    dst_row,
                    d_logits_ + static_cast<size_t>(e) * static_cast<size_t>(V_),
                    row_bytes, cudaMemcpyDeviceToDevice, stream));
                if (fsm_mask != nullptr && fsm_mask->n_active_rows > 0) {
                    fn_launch::apply_token_bitmask_batch(
                        dst_row,
                        fsm_mask->d_masks + static_cast<size_t>(e) * fsm_mask->mask_row_stride,
                        1, V_, static_cast<size_t>(V_), fsm_mask->mask_row_stride,
                        fsm_mask->d_active + e, stream);
                }
            }
        }

        const int32_t* d_emit_slots = is_decode ? d_batch_meta_->row_to_slot : d_batch_meta_->emit_slot_id;
        const int32_t* d_emit_pos   = is_decode ? d_batch_meta_->row_pos     : d_batch_meta_->emit_pos;
        fn_batch::launch_fn_batch_apply_sparse_penalties(
            d_logits_, d_batch_sp_, d_emit_slots, penalties, n_emit, V_, stream);
        if (fsm_mask != nullptr && fsm_mask->n_active_rows > 0) {
            fn_launch::apply_token_bitmask_batch(
                d_logits_, fsm_mask->d_masks, n_emit, V_,
                static_cast<size_t>(V_), fsm_mask->mask_row_stride, fsm_mask->d_active, stream);
        }
        fn_batch::launch_fn_batch_sample(
            d_logits_, d_batch_samp_blk_val_, d_batch_samp_blk_idx_,
            d_batch_sp_, d_emit_pos, d_emit_slots,
            d_out_tok_, d_batch_out_tok_mapped_,
            n_emit, V_, stream);

        if (n_lp_pen_stash_rows > 0 && h_lp_pen_stash_rows != nullptr && d_lp_raw_logits_ != nullptr) {
            const size_t row_bytes = static_cast<size_t>(V_) * sizeof(float);
            for (int k = 0; k < n_lp_pen_stash_rows; ++k) {
                const int e = h_lp_pen_stash_rows[k];
                OPTC_CK(cudaMemcpyAsync(
                    d_logits_ + static_cast<size_t>(e) * static_cast<size_t>(V_),
                    d_lp_raw_logits_ + static_cast<size_t>(k) * static_cast<size_t>(V_),
                    row_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (is_decode && kv_retrieve_stride_ > 1 && d_batch_stride_step_ != nullptr) {
            fn_launch::deepselect_v2_advance_step(d_batch_stride_step_, stream, 1);
        }
    }

    // 2-Segment Bucketed Decode CUDA Graph Capture:
    //   Segment 1 (`g_batch_dec_pre_ple_[b]`): Embed + Layer 0 (0 .. ple_layer_idx_ - 1)
    //   Segment 2 (`g_batch_dec_post_ple_[b]`): Layers 1..47 + Final HC + LM Head + Penalties + Sampler
    // Allows 100% of coalesced multi-slot DirectNvmePleStore::fetch_rows_async_h2d() to overlap behind Layer 0!
    void ensure_batch_decode_graph_locked(
        int bucket_idx,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        const fn_batch::FlashNextBatchStateSlabDesc& slab
    ) {
        if (bucket_idx < 0 || bucket_idx >= fn_batch::kFnBatchNumBuckets) return;
        init_batch_engine_scratch();
        ensure_batch_cold_kv_v2_locked();
        if (batch_graph_kv_pool_base_ != kv_desc.pool_base ||
            batch_graph_block_tables_ != kv_desc.d_block_tables ||
            batch_graph_max_slots_    != kv_desc.max_slots ||
            batch_graph_bt_stride_    != kv_desc.bt_stride ||
            batch_graph_slab_ptrs_    != slab.d_slot_ptrs ||
            batch_graph_cold_kv_v2_   != batch_cold_kv_v2_.get()) {
            destroy_batch_graphs();
            batch_graph_kv_pool_base_ = kv_desc.pool_base;
            batch_graph_block_tables_ = kv_desc.d_block_tables;
            batch_graph_max_slots_    = kv_desc.max_slots;
            batch_graph_bt_stride_    = kv_desc.bt_stride;
            batch_graph_slab_ptrs_    = slab.d_slot_ptrs;
            batch_graph_cold_kv_v2_   = batch_cold_kv_v2_.get();
        }
        if (g_batch_dec_post_ple_[bucket_idx] != nullptr) return;

        const int B       = fn_batch::kFnBatchBuckets[bucket_idx];
        const int split_l = (ple_loaded_ && ple_layer_idx_ > 0 && ple_layer_idx_ < n_layers_)
            ? ple_layer_idx_ : 0;

        sync_pending_snapshot_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));

        // Capture safely with ALL dummy rows (`slot = -1`): zero slot state mutation, zero VMM page dereference!
        std::memset(h_batch_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchStepMetaDevice));
        for (int r = 0; r < fn_batch::kFnBatchMaxTokBudget; ++r) h_batch_meta_pinned_->row_to_slot[r] = -1;
        for (int s = 0; s < fn_batch::kFnBatchMaxSlots; ++s) {
            h_batch_meta_pinned_->seq_slot_id[s]  = -1;
            h_batch_meta_pinned_->emit_slot_id[s] = -1;
        }
        h_batch_meta_pinned_->n_rows = B;
        h_batch_meta_pinned_->n_seqs = 0;
        h_batch_meta_pinned_->n_emit = B;
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(fn_batch::FlashNextBatchStepMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemsetAsync(d_tok_in_, 0, static_cast<size_t>(B) * sizeof(int32_t), st_main_));
        if (ple_loaded_) {
            OPTC_CK(cudaMemsetAsync(d_ple_raw_u16_, 0, static_cast<size_t>(B) * 16ULL * 31ULL * sizeof(uint16_t), st_main_));
        }
        OPTC_CK(cudaMemsetAsync(d_batch_sp_, 0, static_cast<size_t>(B) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_row_offsets_, 0, static_cast<size_t>(B + 1) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0, static_cast<size_t>(B) * sizeof(int32_t), st_main_));
        batch_pen_device_zeroed_ = true;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        fn_batch::FlashNextBatchSparsePenalties fixed_pen{};
        fixed_pen.entries     = d_batch_pen_entries_;
        fixed_pen.row_offsets = d_batch_pen_row_offsets_;
        fixed_pen.use_pen     = d_batch_pen_use_pen_;

        if (split_l > 0) {
            cudaGraph_t gr_pre = nullptr;
            cudaGraphExec_t ex_pre = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            enqueue_batched_layers_range(
                0, split_l, /*run_embed=*/true, /*run_head=*/false,
                B, /*is_decode=*/true, /*n_seqs=*/0, /*n_emit=*/B, /*max_pos=*/-1,
                kv_desc, slab, fixed_pen, st_main_);
            OPTC_CK(cudaStreamEndCapture(st_main_, &gr_pre));
            OPTC_CK(cudaGraphInstantiate(&ex_pre, gr_pre, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(gr_pre));
            g_batch_dec_pre_ple_[bucket_idx] = ex_pre;
        }

        cudaGraph_t gr_post = nullptr;
        cudaGraphExec_t ex_post = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        enqueue_batched_layers_range(
            split_l, n_layers_, /*run_embed=*/(split_l == 0), /*run_head=*/true,
            B, /*is_decode=*/true, /*n_seqs=*/0, /*n_emit=*/B, /*max_pos=*/-1,
            kv_desc, slab, fixed_pen, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr_post));
        OPTC_CK(cudaGraphInstantiate(&ex_post, gr_post, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(gr_post));
        g_batch_dec_post_ple_[bucket_idx] = ex_post;
        OPTC_CK(cudaStreamSynchronize(st_main_));
    }

    // Track D3b Follow-Up A1: Phase-1 Batched DFlash-2 Draft body (captured or eager).
    void enqueue_batch_draft_body_locked(
        int T_draft,
        int n_spec_seqs,
        int max_b_draft,
        cudaStream_t stream
    ) {
        const int n_draft_l = dflash_cfg_.n_layers;
        const int H_d       = dflash_cfg_.H;
        const int I_d       = dflash_cfg_.I;
        const int Hq_d      = dflash_cfg_.Hq;
        const int Hkv_d     = dflash_cfg_.Hkv;
        const int D_d       = dflash_cfg_.D;
        const int G_d       = H_d / (std::max)(1, dflash_cfg_.conv_group_size);
        const int K_conv    = (dflash_cfg_.conv_kernel_size == 4) ? 4 : 2;
        const int K_sel     = (std::min)(32, (std::max)(1, dflash_cfg_.selector_top_k));
        const int T_scored  = T_draft - n_spec_seqs;

        fn_batch::launch_fn_dflash2_batch_pack_draft_inputs(
            d_bspec_meta_->draft_anchor_tok,
            d_bspec_meta_->draft_start_pos,
            d_bspec_meta_->draft_row_start,
            d_bspec_in_tok_, d_bspec_abs_pos_,
            n_spec_seqs, T_draft, dflash_cfg_.mask_token_id, stream);

        // EXL3 K=4 Embedding + Layer-0 RMSNorm (`W_embed == nullptr` norms pre-embedded `d_bspec_draft_h_`)
        OPTC_CK(fn_launch::embed_exl3_k4_bf16(
            d_bspec_in_tok_, embed_trellis_, embed_signs_, d_bspec_draft_h_,
            T_draft, V_, H_d, /*expand_hc4=*/false, stream));
        fn_batch::launch_fn_dflash2_batch_embed_norm0(
            nullptr, dflash_layers_[0].input_norm_w, nullptr,
            d_bspec_draft_h_, d_bspec_draft_norm_,
            T_draft, H_d, V_, dflash_cfg_.rms_norm_eps, stream);

        const size_t layer_kv_elems =
            2ULL * static_cast<size_t>(Hkv_d) * static_cast<size_t>(batch_draft_rcap_) * static_cast<size_t>(D_d);

        for (int l = 0; l < n_draft_l; ++l) {
            const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];

            fn_launch::dflash2_bf16_linear_b16(
                d_bspec_draft_norm_, DL.attn_conv_proj, d_bspec_draft_delta_,
                T_draft, 2 * K_conv * G_d, H_d, stream);
            fn_batch::launch_fn_dflash2_batch_dyn_conv_varlen(
                d_bspec_draft_norm_, DL.attn_conv_base, d_bspec_draft_delta_, d_bspec_draft_conv_out_,
                d_bspec_meta_->draft_row_start, n_spec_seqs, T_draft, H_d,
                dflash_cfg_.conv_group_size, /*side=*/0, K_conv, stream);

            run_dflash2_linear(d_bspec_draft_conv_out_, DL.qkv, d_bspec_draft_qkv_, T_draft, stream);
            fn_batch::launch_fn_dflash2_batch_qkv_prep_block(
                d_bspec_draft_qkv_, DL.q_norm_w, DL.k_norm_w, d_bspec_abs_pos_,
                d_bspec_draft_q_, d_bspec_draft_k_, d_bspec_draft_v_,
                T_draft, Hq_d, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                DL.apply_rope, stream);

            fn_batch::launch_fn_dflash2_batch_swa_attn_varlen(
                d_bspec_draft_q_, draft_kv_slab_.d_slot_ptrs(),
                d_bspec_draft_k_, d_bspec_draft_v_, d_bspec_draft_attn_out_,
                d_bspec_meta_->draft_slot_id, d_bspec_meta_->draft_row_start, d_bspec_meta_->draft_start_pos,
                n_spec_seqs, T_draft, max_b_draft, Hq_d, Hkv_d,
                batch_draft_win_, batch_draft_rcap_,
                static_cast<size_t>(l) * layer_kv_elems, DL.apply_rope, stream,
                d_bspec_meta_->draft_kv_pos_base);

            run_dflash2_linear(d_bspec_draft_attn_out_, DL.o_proj, d_bspec_draft_sub_out_, T_draft, stream);
            fn_batch::launch_fn_dflash2_batch_conv_res_norm_bf16(
                d_bspec_draft_sub_out_, DL.attn_conv_base, d_bspec_draft_delta_, d_bspec_draft_h_,
                DL.post_attn_norm_w, d_bspec_draft_norm_, d_bspec_meta_->draft_row_start,
                n_spec_seqs, T_draft, H_d, dflash_cfg_.conv_group_size, /*side=*/1,
                dflash_cfg_.rms_norm_eps, K_conv, /*compact_skip_anchors=*/false, stream);

            fn_launch::dflash2_bf16_linear_b16(
                d_bspec_draft_norm_, DL.mlp_conv_proj, d_bspec_draft_delta_,
                T_draft, 2 * K_conv * G_d, H_d, stream);
            fn_batch::launch_fn_dflash2_batch_dyn_conv_varlen(
                d_bspec_draft_norm_, DL.mlp_conv_base, d_bspec_draft_delta_, d_bspec_draft_conv_out_,
                d_bspec_meta_->draft_row_start, n_spec_seqs, T_draft, H_d,
                dflash_cfg_.conv_group_size, /*side=*/0, K_conv, stream);

            if (DL.gate_up.is_nvfp4 && H_d >= 256 && ((H_d & 255) == 0)) {
                fn_launch::dflash2_nvfp4_gate_up_swiglu(
                    d_bspec_draft_conv_out_,
                    reinterpret_cast<const uint64_t*>(DL.gate_up.q4), DL.gate_up.s1, DL.gate_up.s2,
                    d_bspec_draft_act_, T_draft, I_d, H_d, stream);
            } else {
                run_dflash2_linear(d_bspec_draft_conv_out_, DL.gate_up, d_bspec_draft_gu_, T_draft, stream);
                fn_launch::dflash2_swiglu_packed_bf16(d_bspec_draft_gu_, d_bspec_draft_act_, T_draft, I_d, stream);
            }
            run_dflash2_linear(d_bspec_draft_act_, DL.down_proj, d_bspec_draft_sub_out_, T_draft, stream);

            const bool is_last = (l + 1 == n_draft_l);
            const float* next_norm_w = is_last
                ? dflash_final_norm_
                : dflash_layers_[static_cast<size_t>(l + 1)].input_norm_w;
            fn_batch::launch_fn_dflash2_batch_conv_res_norm_bf16(
                d_bspec_draft_sub_out_, DL.mlp_conv_base, d_bspec_draft_delta_, d_bspec_draft_h_,
                next_norm_w, d_bspec_draft_norm_, d_bspec_meta_->draft_row_start,
                n_spec_seqs, T_draft, H_d, dflash_cfg_.conv_group_size, /*side=*/1,
                dflash_cfg_.rms_norm_eps, K_conv, /*compact_skip_anchors=*/is_last, stream);
        }

        const bool use_dh        = dflash_cfg_.has_draft_head && (dflash_draft_head_q4_ != nullptr);
        const int  V_eff         = use_dh ? dflash_cfg_.draft_head_vocab_size : V_;
        const int32_t* vocab_ids = use_dh ? dflash_draft_head_vocab_ids_ : nullptr;
        if (use_dh) {
            fn_launch::dflash2_nvfp4_draft_head_logits(
                d_bspec_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                d_logits_, T_scored, V_eff, H_d, 1.0f, stream);
        } else {
            OPTC_CK(fn_launch::exl3_gemm_decode_bf16_f32(
                d_bspec_draft_norm_, lm_head_.trellis, lm_head_.suh, lm_head_.svh, d_logits_,
                T_scored, H_d, V_, lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
        }
        fn_launch::dflash2_bf16_linear_b16(
            d_bspec_draft_norm_, dflash_sel_hidden_proj_, d_bspec_sel_z_,
            T_scored, dflash_cfg_.selector_rank, H_d, stream);

        fn_batch::launch_fn_dflash2_batch_selector_topk(
            d_logits_, d_bspec_sel_blk_val_, d_bspec_sel_blk_idx_,
            d_bspec_sel_cand_unary_, d_bspec_sel_cand_ids_,
            T_scored, K_sel, V_eff, stream, vocab_ids,
            dflash_sel_succ_cb_, dflash_cfg_.selector_rank);

        fn_batch::launch_fn_dflash2_batch_selector_walk(
            d_bspec_meta_->draft_anchor_tok, d_bspec_meta_->draft_row_start,
            d_bspec_sel_cand_ids_, d_bspec_sel_cand_unary_,
            d_bspec_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
            d_bspec_out_tok_, n_spec_seqs, K_sel, dflash_cfg_.selector_rank, V_,
            /*scored_is_compacted=*/true, stream);
    }

    // Track D3b Follow-Up A1 (`OPTC_FLASH_NEXT_BATCH_DRAFT_GRAPH`): Dummy-capture Phase-1 Draft Graph!
    // MUST be called BEFORE uploading real `d_bspec_meta_` so dummy `slot=-1` capture never clobbers inputs!
    cudaGraphExec_t ensure_batch_draft_graph_locked(
        int T_draft,
        int n_spec_seqs,
        int max_b_draft
    ) {
        if (T_draft <= 0 || T_draft > fn_batch::kFnBatchSpecMaxTokens ||
            n_spec_seqs <= 0 || n_spec_seqs > fn_batch::kFnBatchSpecMaxSlots ||
            max_b_draft <= 0 || max_b_draft > 15 || T_draft <= n_spec_seqs) {
            return nullptr;
        }
        if (!batch_spec_arena_ || !h_bspec_meta_pinned_ || !d_bspec_meta_ || !draft_kv_slab_.is_valid()) {
            return nullptr;
        }
        void* const* slab_ptrs = draft_kv_slab_.d_slot_ptrs();
        if (batch_draft_graph_slab_ptrs_ != slab_ptrs ||
            batch_draft_graph_rcap_      != batch_draft_rcap_ ||
            batch_draft_graph_win_       != batch_draft_win_) {
            destroy_batch_draft_graphs();
            batch_draft_graph_slab_ptrs_ = slab_ptrs;
            batch_draft_graph_rcap_      = batch_draft_rcap_;
            batch_draft_graph_win_       = batch_draft_win_;
        }
        const uint32_t gkey = (static_cast<uint32_t>(T_draft) << 12)
                            | (static_cast<uint32_t>(n_spec_seqs) << 4)
                            | static_cast<uint32_t>(max_b_draft);
        auto it = g_batch_draft_.find(gkey);
        if (it != g_batch_draft_.end()) return it->second;
        if (g_batch_draft_.size() >= 64) return nullptr;

        sync_pending_snapshot_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));

        std::memset(h_bspec_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
        for (int s = 0; s < fn_batch::kFnBatchSpecMaxSlots; ++s) {
            h_bspec_meta_pinned_->draft_slot_id[s] = -1;
        }
        {
            const int base = T_draft / n_spec_seqs;
            const int rem  = T_draft % n_spec_seqs;
            int cur = 0;
            for (int s = 0; s < n_spec_seqs; ++s) {
                h_bspec_meta_pinned_->draft_row_start[s] = cur;
                cur += base + (s < rem ? 1 : 0);
            }
            h_bspec_meta_pinned_->draft_row_start[n_spec_seqs] = cur;
        }
        OPTC_CK(cudaMemcpyAsync(d_bspec_meta_, h_bspec_meta_pinned_,
                                sizeof(fn_batch::FlashNextBatchSpecMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemsetAsync(d_bspec_in_tok_, 0, static_cast<size_t>(T_draft) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_bspec_abs_pos_, 0, static_cast<size_t>(T_draft) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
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
        } cap_guard{st_main_, false};

        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        cap_guard.active = true;
        enqueue_batch_draft_body_locked(T_draft, n_spec_seqs, max_b_draft, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        cap_guard.active = false;
        OPTC_CK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(gr));
        g_batch_draft_[gkey] = ex;
        OPTC_CK(cudaStreamSynchronize(st_main_));
        return ex;
    }

    // Track D3b Follow-Up A1 (`OPTC_FLASH_NEXT_BATCH_SPEC_GRAPH`): 2-Segment Read-Only Verify Graph Capture!
    // Matches `ensure_batch_decode_graph_locked()` around `ple_layer_idx_` so NVMe PLE H2D on `st_ple_`
    // stays 100% overlapped with Layer 0! Dummy-captures with `slot = -1` BEFORE real input H2D!
    void ensure_batch_spec_verify_graph_locked(
        int T_verify,
        int n_decode_ops,
        bool sparse_mode,
        bool cold_kv_active,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        const fn_batch::FlashNextBatchStateSlabDesc& slab,
        cudaGraphExec_t& out_pre,
        cudaGraphExec_t& out_post
    ) {
        out_pre  = nullptr;
        out_post = nullptr;
        if (T_verify <= 0 || T_verify > fn_batch::kFnBatchSpecMaxTokens ||
            n_decode_ops <= 0 || n_decode_ops > fn_batch::kFnBatchSpecMaxSlots) {
            return;
        }
        init_batch_engine_scratch();
        ensure_batch_cold_kv_v2_locked();
        if (batch_graph_kv_pool_base_ != kv_desc.pool_base ||
            batch_graph_block_tables_ != kv_desc.d_block_tables ||
            batch_graph_max_slots_    != kv_desc.max_slots ||
            batch_graph_bt_stride_    != kv_desc.bt_stride ||
            batch_graph_slab_ptrs_    != slab.d_slot_ptrs ||
            batch_graph_cold_kv_v2_   != batch_cold_kv_v2_.get()) {
            destroy_batch_graphs();
            batch_graph_kv_pool_base_ = kv_desc.pool_base;
            batch_graph_block_tables_ = kv_desc.d_block_tables;
            batch_graph_max_slots_    = kv_desc.max_slots;
            batch_graph_bt_stride_    = kv_desc.bt_stride;
            batch_graph_slab_ptrs_    = slab.d_slot_ptrs;
            batch_graph_cold_kv_v2_   = batch_cold_kv_v2_.get();
        }
        if (batch_spec_graph_tap_buf_ != d_bspec_tap_buf_ ||
            batch_spec_graph_idx_raw_ != d_bspec_idx_k_raw_spec_) {
            destroy_batch_spec_verify_graphs();
            batch_spec_graph_tap_buf_ = d_bspec_tap_buf_;
            batch_spec_graph_idx_raw_ = d_bspec_idx_k_raw_spec_;
        }

        const uint32_t gkey = (static_cast<uint32_t>(T_verify) << 12)
                            | (static_cast<uint32_t>(n_decode_ops) << 4)
                            | (sparse_mode ? 2u : 0u)
                            | (cold_kv_active ? 1u : 0u);
        auto it_post = g_batch_spec_post_ple_.find(gkey);
        if (it_post != g_batch_spec_post_ple_.end()) {
            out_post = it_post->second;
            auto it_pre = g_batch_spec_pre_ple_.find(gkey);
            if (it_pre != g_batch_spec_pre_ple_.end()) out_pre = it_pre->second;
            return;
        }
        if (g_batch_spec_post_ple_.size() >= 64) return;

        const int split_l = (ple_loaded_ && ple_layer_idx_ > 0 && ple_layer_idx_ < n_layers_)
            ? ple_layer_idx_ : 0;
        const int B_budget       = (std::max)(1, (std::min)(idx_budget_ / 4, fn_batch::kFnBatchIdxBudgetBlocksMax));
        const int eff_idx_budget = B_budget * 4;
        const int graph_max_pos  = sparse_mode ? (std::max)(max_ctx_, eff_idx_budget) : 0;

        sync_pending_snapshot_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));

        // Capture safely with ALL dummy rows (`slot = -1`): zero slot state mutation, zero VMM deref!
        std::memset(h_batch_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchStepMetaDevice));
        for (int r = 0; r < fn_batch::kFnBatchMaxTokBudget; ++r) h_batch_meta_pinned_->row_to_slot[r] = -1;
        for (int s = 0; s < fn_batch::kFnBatchMaxSlots; ++s) {
            h_batch_meta_pinned_->seq_slot_id[s]  = -1;
            h_batch_meta_pinned_->emit_slot_id[s] = -1;
        }
        h_batch_meta_pinned_->n_rows = T_verify;
        h_batch_meta_pinned_->n_seqs = n_decode_ops;
        h_batch_meta_pinned_->n_emit = T_verify;
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(fn_batch::FlashNextBatchStepMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemsetAsync(d_tok_in_, 0, static_cast<size_t>(T_verify) * sizeof(int32_t), st_main_));
        if (ple_loaded_) {
            OPTC_CK(cudaMemsetAsync(d_ple_raw_u16_, 0, static_cast<size_t>(T_verify) * 16ULL * 31ULL * sizeof(uint16_t), st_main_));
        }
        OPTC_CK(cudaMemsetAsync(d_batch_sp_, 0, static_cast<size_t>(T_verify) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice), st_main_));
        // Zero FULL penalty arrays before setting `batch_pen_device_zeroed_ = true` (prevents stale tails!)
        OPTC_CK(cudaMemsetAsync(d_batch_pen_row_offsets_, 0, static_cast<size_t>(fn_batch::kFnBatchMaxSlots + 1) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0, static_cast<size_t>(fn_batch::kFnBatchMaxSlots) * sizeof(int32_t), st_main_));
        batch_pen_device_zeroed_ = true;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        fn_batch::FlashNextBatchSparsePenalties fixed_pen{};
        fixed_pen.entries     = d_batch_pen_entries_;
        fixed_pen.row_offsets = d_batch_pen_row_offsets_;
        fixed_pen.use_pen     = d_batch_pen_use_pen_;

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
        } cap_guard{st_main_, false};

        cudaGraphExec_t ex_pre  = nullptr;
        cudaGraphExec_t ex_post = nullptr;
        if (split_l > 0) {
            cudaGraph_t gr_pre = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            cap_guard.active = true;
            enqueue_batched_layers_range(
                0, split_l, /*run_embed=*/true, /*run_head=*/false,
                T_verify, /*is_decode=*/false, n_decode_ops, T_verify, graph_max_pos,
                kv_desc, slab, fixed_pen, st_main_,
                /*spec_read_only=*/true, /*capture_taps=*/true, d_bspec_tap_buf_, d_bspec_idx_k_raw_spec_);
            OPTC_CK(cudaStreamEndCapture(st_main_, &gr_pre));
            cap_guard.active = false;
            OPTC_CK(cudaGraphInstantiate(&ex_pre, gr_pre, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(gr_pre));
        }

        cudaGraph_t gr_post = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        cap_guard.active = true;
        enqueue_batched_layers_range(
            split_l, n_layers_, /*run_embed=*/(split_l == 0), /*run_head=*/true,
            T_verify, /*is_decode=*/false, n_decode_ops, T_verify, graph_max_pos,
            kv_desc, slab, fixed_pen, st_main_,
            /*spec_read_only=*/true, /*capture_taps=*/true, d_bspec_tap_buf_, d_bspec_idx_k_raw_spec_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr_post));
        cap_guard.active = false;
        OPTC_CK(cudaGraphInstantiate(&ex_post, gr_post, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(gr_post));

        if (ex_pre != nullptr) g_batch_spec_pre_ple_[gkey] = ex_pre;
        g_batch_spec_post_ple_[gkey] = ex_post;
        out_pre  = ex_pre;
        out_post = ex_post;
        OPTC_CK(cudaStreamSynchronize(st_main_));
    }

    void run_batched_decode_step_locked(
        int B,
        const int32_t* flat_toks,
        const fn_batch::FlashNextBatchStepMetaDevice& meta,
        const fn_batch::FlashNextBatchSampleParamsDevice* sp_rows,
        const fn_batch::FlashNextSparsePenaltyEntry* pen_entries,
        size_t n_pen_entries,
        const int32_t* pen_row_offsets,
        const int32_t* pen_use_pen,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        const fn_batch::FlashNextBatchStateSlabDesc& slab,
        int32_t* out_tokens,
        const int32_t* lp_top_ks = nullptr,
        GpuTokenLogprobPod* out_logprobs = nullptr,
        const FsmGpuMaskBuffer::BatchUpload* fsm_mask = nullptr
    ) {
        if (B <= 0 || B > fn_batch::kFnBatchMaxSlots) {
            throw std::invalid_argument("FlashNextRunner::run_batched_decode_step: invalid B=" + std::to_string(B));
        }
        init_batch_engine_scratch();
        ensure_batch_cold_kv_v2_locked();
        sync_pending_snapshot_locked();
        invalidate_solo_live_state_locked();

        const bool want_lp = (lp_top_ks != nullptr && out_logprobs != nullptr && d_logits_ != nullptr);
        std::array<int32_t, fn_batch::kFnBatchMaxSlots> lp_pen_rows{};
        int n_lp_pen_rows = 0;
        if (want_lp) {
            ensure_gpu_logprobs_scratch_locked();
            for (int r = 0; r < B; ++r) {
                if (lp_top_ks[r] >= 0 && pen_use_pen != nullptr && pen_use_pen[r] != 0 &&
                    sp_rows[r].temperature > 0.0f && sp_rows[r].top_k > 1) {
                    lp_pen_rows[static_cast<size_t>(n_lp_pen_rows++)] = r;
                }
            }
            if (n_lp_pen_rows > 0) {
                ensure_gpu_logprobs_raw_stash_locked(n_lp_pen_rows);
            }
        }

        int bucket_idx = -1;
        for (int bi = 0; bi < fn_batch::kFnBatchNumBuckets; ++bi) {
            if (fn_batch::kFnBatchBuckets[bi] == B) { bucket_idx = bi; break; }
        }
        const bool pen_will_overflow = (n_pen_entries > static_cast<size_t>(fn_batch::kFnBatchGraphPenEntriesCap));
        const bool has_fsm_mask = (fsm_mask != nullptr && fsm_mask->n_active_rows > 0);
        const bool use_graph = !tiered_moe_enabled_ && (bucket_idx >= 0) && !pen_will_overflow && (n_lp_pen_rows == 0) && !has_fsm_mask && !fn_batch_no_graph();
        if (use_graph) {
            // Capture BEFORE uploading real step inputs so dummy capture never clobbers real metadata/tokens!
            ensure_batch_decode_graph_locked(bucket_idx, kv_desc, slab);
        }

        // Assemble flat coalesced PLE `row_ids[B * 16]` on host (signed Euclidean mod; dummy rows copy row 0!)
        if (ple_loaded_) {
            h_batch_ple_row_ids_.resize(static_cast<size_t>(B) * 16ULL);
            int first_real = -1;
            for (int r = 0; r < B; ++r) {
                const int32_t sid = meta.row_to_slot[r];
                if (sid >= 0 && sid < batch_max_slots_configured_) {
                    if (first_real < 0) first_real = r;
                    fn_launch::ple_store_compute_euclid_row_ids(
                        ple_store_.get(), &flat_toks[r], 1,
                        slot_ple_histories_[static_cast<size_t>(sid)],
                        &h_batch_ple_row_ids_[static_cast<size_t>(r) * 16ULL]);
                    advance_ple_hist(slot_ple_histories_[static_cast<size_t>(sid)], flat_toks[r]);
                }
            }
            for (int r = 0; r < B; ++r) {
                if (meta.row_to_slot[r] < 0) {
                    if (first_real >= 0) {
                        std::memcpy(&h_batch_ple_row_ids_[static_cast<size_t>(r) * 16ULL],
                                    &h_batch_ple_row_ids_[static_cast<size_t>(first_real) * 16ULL],
                                    16ULL * sizeof(uint64_t));
                    } else {
                        std::memset(&h_batch_ple_row_ids_[static_cast<size_t>(r) * 16ULL], 0, 16ULL * sizeof(uint64_t));
                    }
                }
            }
        }

        // Reset StrideKV step counter whenever active batch size, slot membership, or token progression changes
        // (prevents cross-request KV aliasing on row-indexed `d_batch_prev_sparse_blks_` / `d_prev_hot_slots`!).
        if (d_batch_stride_step_ != nullptr && kv_retrieve_stride_ > 1) {
            bool need_reset = (last_batch_stride_B_ != B);
            for (int r = 0; !need_reset && r < B; ++r) {
                const int32_t sid = meta.row_to_slot[r];
                const int32_t pos = meta.row_pos[r];
                if (sid != last_batch_stride_slots_[static_cast<size_t>(r)]) {
                    need_reset = true;
                } else if (sid >= 0) {
                    if (pos != last_batch_stride_pos_[static_cast<size_t>(r)] + 1) {
                        need_reset = true;
                    } else if (pos == idx_budget_) {
                        need_reset = true;
                    }
                }
            }
            last_batch_stride_B_ = B;
            for (int r = 0; r < B; ++r) {
                last_batch_stride_slots_[static_cast<size_t>(r)] = meta.row_to_slot[r];
                last_batch_stride_pos_[static_cast<size_t>(r)]   = meta.row_pos[r];
            }
            if (need_reset) {
                OPTC_CK(cudaMemsetAsync(d_batch_stride_step_, 0, sizeof(int32_t), st_main_));
            }
        }

        // Upload tokens, metadata, sampling params, and sparse penalties
        std::memcpy(h_batch_tok_in_pinned_, flat_toks, static_cast<size_t>(B) * sizeof(int32_t));
        std::memcpy(h_batch_meta_pinned_, &meta, sizeof(fn_batch::FlashNextBatchStepMetaDevice));
        std::memcpy(h_batch_sp_pinned_, sp_rows, static_cast<size_t>(B) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_, static_cast<size_t>(B) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(fn_batch::FlashNextBatchStepMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_meta_pinned_->row_to_slot, B);
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                static_cast<size_t>(B) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice),
                                cudaMemcpyHostToDevice, st_main_));

        fn_batch::FlashNextBatchSparsePenalties penalties{};
        const bool pen_overflow = upload_batch_sparse_penalties_locked(
            B, pen_entries, n_pen_entries, pen_row_offsets, pen_use_pen, penalties);

        const int split_l = (ple_loaded_ && ple_layer_idx_ > 0 && ple_layer_idx_ < n_layers_)
            ? ple_layer_idx_ : 0;
        const bool launch_graphed = use_graph && !pen_overflow && (g_batch_dec_post_ple_[bucket_idx] != nullptr);

        if (split_l > 0) {
            // Segment 1: Embed + Layer 0 (async on GPU — immediately hides coalesced multi-slot NVMe PLE I/O!)
            if (launch_graphed && g_batch_dec_pre_ple_[bucket_idx] != nullptr) {
                OPTC_CK(cudaGraphLaunch(g_batch_dec_pre_ple_[bucket_idx], st_main_));
            } else {
                enqueue_batched_layers_range(
                    0, split_l, /*run_embed=*/true, /*run_head=*/false,
                    B, /*is_decode=*/true, /*n_seqs=*/0, /*n_emit=*/B, /*max_pos=*/-1,
                    kv_desc, slab, penalties, st_main_);
            }
            // ONE coalesced DirectNvmePleStore CLOCK/IOCP fetch + ONE async H2D DMA on `st_ple_`!
            fn_launch::ple_store_fetch_row_ids_async_h2d(
                ple_store_.get(), h_batch_ple_row_ids_.data(), B * 16, d_ple_raw_u16_, st_ple_);
            OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));

            // Segment 2: Layers 1..47 + Final HC + LM Head + Penalties + Sampler
            if (launch_graphed) {
                OPTC_CK(cudaGraphLaunch(g_batch_dec_post_ple_[bucket_idx], st_main_));
            } else {
                enqueue_batched_layers_range(
                    split_l, n_layers_, /*run_embed=*/false, /*run_head=*/true,
                    B, /*is_decode=*/true, /*n_seqs=*/0, /*n_emit=*/B, /*max_pos=*/-1,
                    kv_desc, slab, penalties, st_main_,
                    /*spec_read_only=*/false, /*capture_taps=*/false, nullptr, nullptr,
                    (n_lp_pen_rows > 0) ? lp_pen_rows.data() : nullptr, n_lp_pen_rows, fsm_mask);
            }
        } else {
            if (ple_loaded_) {
                fn_launch::ple_store_fetch_row_ids_async_h2d(
                    ple_store_.get(), h_batch_ple_row_ids_.data(), B * 16, d_ple_raw_u16_, st_ple_);
                OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            }
            if (launch_graphed) {
                OPTC_CK(cudaGraphLaunch(g_batch_dec_post_ple_[bucket_idx], st_main_));
            } else {
                enqueue_batched_layers_range(
                    0, n_layers_, /*run_embed=*/true, /*run_head=*/true,
                    B, /*is_decode=*/true, /*n_seqs=*/0, /*n_emit=*/B, /*max_pos=*/-1,
                    kv_desc, slab, penalties, st_main_,
                    /*spec_read_only=*/false, /*capture_taps=*/false, nullptr, nullptr,
                    (n_lp_pen_rows > 0) ? lp_pen_rows.data() : nullptr, n_lp_pen_rows, fsm_mask);
            }
        }

        if (want_lp) {
            std::memcpy(h_lp_top_ks_pinned_, lp_top_ks, static_cast<size_t>(B) * sizeof(int32_t));
            OPTC_CK(cudaMemcpyAsync(
                d_lp_top_ks_, h_lp_top_ks_pinned_, static_cast<size_t>(B) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st_main_));
            fn_launch::gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, d_lp_top_ks_, d_lp_out_,
                B, V_, static_cast<size_t>(V_), 0, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_, static_cast<size_t>(B) * sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
        if (want_lp) {
            std::memcpy(out_logprobs, h_lp_out_pinned_, static_cast<size_t>(B) * sizeof(GpuTokenLogprobPod));
        }
        if (h_batch_out_tok_mapped_ != nullptr && d_batch_out_tok_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(out_tokens, h_batch_out_tok_mapped_, static_cast<size_t>(B) * sizeof(int32_t));
        } else {
            OPTC_CK(cudaMemcpy(out_tokens, d_out_tok_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
    }

    void run_batched_varlen_step_locked(
        int n_rows,
        int n_seqs,
        int n_emit,
        int max_pos_in_step,
        const int32_t* flat_toks,
        const fn_batch::FlashNextBatchStepMetaDevice& meta,
        const fn_batch::FlashNextBatchSampleParamsDevice* sp_rows,
        const fn_batch::FlashNextSparsePenaltyEntry* pen_entries,
        size_t n_pen_entries,
        const int32_t* pen_row_offsets,
        const int32_t* pen_use_pen,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        const fn_batch::FlashNextBatchStateSlabDesc& slab,
        int32_t* out_tokens,
        const int32_t* lp_top_ks = nullptr,
        GpuTokenLogprobPod* out_logprobs = nullptr,
        const FsmGpuMaskBuffer::BatchUpload* fsm_mask = nullptr
    ) {
        if (n_rows <= 0 || n_rows > max_batch_cap_ || n_rows > fn_batch::kFnBatchMaxTokBudget ||
            n_seqs <= 0 || n_seqs > fn_batch::kFnBatchMaxSlots ||
            n_emit < 0  || n_emit > fn_batch::kFnBatchMaxSlots) {
            throw std::invalid_argument(
                "FlashNextRunner::run_batched_varlen_step: invalid shape (n_rows=" + std::to_string(n_rows) +
                ", n_seqs=" + std::to_string(n_seqs) + ", n_emit=" + std::to_string(n_emit) + ")");
        }
        init_batch_engine_scratch();
        ensure_batch_cold_kv_v2_locked();
        sync_pending_snapshot_locked();
        invalidate_solo_live_state_locked();

        // Assemble flat coalesced PLE `row_ids[n_rows * 16]` across all varlen sequences on host
        if (ple_loaded_) {
            h_batch_ple_row_ids_.resize(static_cast<size_t>(n_rows) * 16ULL);
            int first_real_row = -1;
            for (int s = 0; s < n_seqs; ++s) {
                const int32_t sid = meta.seq_slot_id[s];
                const int32_t r0  = meta.seq_row_start[s];
                const int32_t r1  = meta.seq_row_start[s + 1];
                const int32_t len = r1 - r0;
                if (len <= 0) continue;
                if (sid >= 0 && sid < batch_max_slots_configured_) {
                    if (first_real_row < 0) first_real_row = r0;
                    fn_launch::ple_store_compute_euclid_row_ids(
                        ple_store_.get(), flat_toks + r0, len,
                        slot_ple_histories_[static_cast<size_t>(sid)],
                        &h_batch_ple_row_ids_[static_cast<size_t>(r0) * 16ULL]);
                    for (int k = 0; k < len; ++k) {
                        advance_ple_hist(slot_ple_histories_[static_cast<size_t>(sid)], flat_toks[r0 + k]);
                    }
                }
            }
            for (int s = 0; s < n_seqs; ++s) {
                if (meta.seq_slot_id[s] >= 0) continue;
                const int32_t r0 = meta.seq_row_start[s];
                const int32_t r1 = meta.seq_row_start[s + 1];
                for (int r = r0; r < r1; ++r) {
                    if (first_real_row >= 0) {
                        std::memcpy(&h_batch_ple_row_ids_[static_cast<size_t>(r) * 16ULL],
                                    &h_batch_ple_row_ids_[static_cast<size_t>(first_real_row) * 16ULL],
                                    16ULL * sizeof(uint64_t));
                    } else {
                        std::memset(&h_batch_ple_row_ids_[static_cast<size_t>(r) * 16ULL], 0, 16ULL * sizeof(uint64_t));
                    }
                }
            }
        }

        std::memcpy(h_batch_tok_in_pinned_, flat_toks, static_cast<size_t>(n_rows) * sizeof(int32_t));
        std::memcpy(h_batch_meta_pinned_, &meta, sizeof(fn_batch::FlashNextBatchStepMetaDevice));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_, static_cast<size_t>(n_rows) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(fn_batch::FlashNextBatchStepMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_meta_pinned_->row_to_slot, n_rows);

        fn_batch::FlashNextBatchSparsePenalties penalties{};
        const bool want_lp = (n_emit > 0 && lp_top_ks != nullptr && out_logprobs != nullptr && d_logits_ != nullptr);
        std::array<int32_t, fn_batch::kFnBatchMaxSlots> lp_pen_rows{};
        int n_lp_pen_rows = 0;
        if (n_emit > 0) {
            std::memcpy(h_batch_sp_pinned_, sp_rows, static_cast<size_t>(n_emit) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice));
            OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                    static_cast<size_t>(n_emit) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice),
                                    cudaMemcpyHostToDevice, st_main_));
            (void)upload_batch_sparse_penalties_locked(
                n_emit, pen_entries, n_pen_entries, pen_row_offsets, pen_use_pen, penalties);
            if (want_lp) {
                ensure_gpu_logprobs_scratch_locked();
                for (int e = 0; e < n_emit; ++e) {
                    if (lp_top_ks[e] >= 0 && pen_use_pen != nullptr && pen_use_pen[e] != 0 &&
                        sp_rows[e].temperature > 0.0f && sp_rows[e].top_k > 1) {
                        lp_pen_rows[static_cast<size_t>(n_lp_pen_rows++)] = e;
                    }
                }
                if (n_lp_pen_rows > 0) {
                    ensure_gpu_logprobs_raw_stash_locked(n_lp_pen_rows);
                }
            }
        }

        const int split_l = (ple_loaded_ && ple_layer_idx_ > 0 && ple_layer_idx_ < n_layers_)
            ? ple_layer_idx_ : 0;

        if (split_l > 0) {
            enqueue_batched_layers_range(
                0, split_l, /*run_embed=*/true, /*run_head=*/false,
                n_rows, /*is_decode=*/false, n_seqs, n_emit, max_pos_in_step,
                kv_desc, slab, penalties, st_main_);
            fn_launch::ple_store_fetch_row_ids_async_h2d(
                ple_store_.get(), h_batch_ple_row_ids_.data(), n_rows * 16, d_ple_raw_u16_, st_ple_);
            OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            enqueue_batched_layers_range(
                split_l, n_layers_, /*run_embed=*/false, /*run_head=*/(n_emit > 0),
                n_rows, /*is_decode=*/false, n_seqs, n_emit, max_pos_in_step,
                kv_desc, slab, penalties, st_main_,
                /*spec_read_only=*/false, /*capture_taps=*/false, nullptr, nullptr,
                (n_lp_pen_rows > 0) ? lp_pen_rows.data() : nullptr, n_lp_pen_rows, fsm_mask);
        } else {
            if (ple_loaded_) {
                fn_launch::ple_store_fetch_row_ids_async_h2d(
                    ple_store_.get(), h_batch_ple_row_ids_.data(), n_rows * 16, d_ple_raw_u16_, st_ple_);
                OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            }
            enqueue_batched_layers_range(
                0, n_layers_, /*run_embed=*/true, /*run_head=*/(n_emit > 0),
                n_rows, /*is_decode=*/false, n_seqs, n_emit, max_pos_in_step,
                kv_desc, slab, penalties, st_main_,
                /*spec_read_only=*/false, /*capture_taps=*/false, nullptr, nullptr,
                (n_lp_pen_rows > 0) ? lp_pen_rows.data() : nullptr, n_lp_pen_rows, fsm_mask);
        }

        if (want_lp) {
            std::memcpy(h_lp_top_ks_pinned_, lp_top_ks, static_cast<size_t>(n_emit) * sizeof(int32_t));
            OPTC_CK(cudaMemcpyAsync(
                d_lp_top_ks_, h_lp_top_ks_pinned_, static_cast<size_t>(n_emit) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st_main_));
            fn_launch::gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, d_lp_top_ks_, d_lp_out_,
                n_emit, V_, static_cast<size_t>(V_), 0, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_, static_cast<size_t>(n_emit) * sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
        if (want_lp) {
            std::memcpy(out_logprobs, h_lp_out_pinned_, static_cast<size_t>(n_emit) * sizeof(GpuTokenLogprobPod));
        }
        if (n_emit > 0 && out_tokens != nullptr) {
            if (h_batch_out_tok_mapped_ != nullptr && d_batch_out_tok_mapped_ != nullptr) {
                std::atomic_thread_fence(std::memory_order_acquire);
                std::memcpy(out_tokens, h_batch_out_tok_mapped_, static_cast<size_t>(n_emit) * sizeof(int32_t));
            } else {
                OPTC_CK(cudaMemcpy(out_tokens, d_out_tok_, static_cast<size_t>(n_emit) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
        }
    }

    // PR #39: Batched DFlash-2 Speculation (`c = 2..8`, `T <= 32`, Protocol A TVD=0, 0 B checkpoint slab!)
    bool submit_batch_spec_step_locked(
        const BatchStepPlan& plan,
        const std::array<int32_t, fn_batch::kFnBatchMaxSlots>& decode_op_indices,
        int n_decode_ops,
        const std::array<bool, fn_batch::kFnBatchMaxSlots>& op_failed,
        const std::array<std::string, fn_batch::kFnBatchMaxSlots>& op_err,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        BatchStepResult& res,
        const std::chrono::steady_clock::time_point& t_step0
    ) {
        if (!optc_batch_spec_is_active_for_caps(batch_caps_) || plan.spec_draft_k <= 0) {
            return false;
        }
        const int active_slots       = count_active_batch_slots_locked();
        const int eff_max_spec_slots = optc_batch_spec_effective_max_slots(batch_caps_);
        if (active_slots > fn_batch::kFnBatchSpecMaxSlots ||
            active_slots > eff_max_spec_slots ||
            n_decode_ops < 1 ||
            n_decode_ops > fn_batch::kFnBatchSpecMaxSlots ||
            n_decode_ops > eff_max_spec_slots) {
            return false;
        }

        const int per_slot_ceil = (fn_batch::kFnBatchSpecMaxTokens / n_decode_ops) - 1;
        if (per_slot_ceil < 1) {
            return false;
        }

        // Step (a): Count `n_spec_eligible` (slots that can draft `K_i > 0` OR need 1-step warm-in)
        // BEFORE allocating spec resources so ineligible batches run the bucketed CUDA-graph path!
        std::array<bool,    fn_batch::kFnBatchSpecMaxSlots> slot_eligible{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> slot_cap_k{};
        int n_spec_eligible = 0;
        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i = decode_op_indices[static_cast<size_t>(di)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const bool wrap_active     = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());
            const int32_t rem_gen_cap  = (std::max)(int32_t{1}, sl.max_gen - sl.gen_n);
            const int32_t max_emit_cap = (std::max)(int32_t{1}, (std::min)(op.max_emit_tokens, rem_gen_cap));
            const int32_t ctx_rem_k    = (std::max)(int32_t{0}, (max_ctx_ - 1) - op.start_pos);
            const int32_t cap_k = (std::min)({
                plan.spec_draft_k,
                max_emit_cap - 1,
                ctx_rem_k,
                per_slot_ceil,
                int32_t{7}
            });
            slot_cap_k[static_cast<size_t>(di)] = cap_k;
            const bool eligible = op.allow_spec && !sl.use_pen && !wrap_active &&
                                  (op.max_emit_tokens >= 2) && (cap_k >= 1);
            slot_eligible[static_cast<size_t>(di)] = eligible;
            if (eligible) ++n_spec_eligible;
        }
        if (n_spec_eligible == 0) {
            return false;
        }

        // Step (b): Ensure ALL mandatory 1-token decode pages (`start_pos + 1`) are reserved FIRST
        // (with `allow_evict_draft = true`) BEFORE allocating spec resources!
        std::array<bool, fn_batch::kFnBatchMaxSlots> bt_dirty{};
        auto sync_dirty_bts = [&]() {
            if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_) ? cudaSuccess : cudaErrorUnknown);
                        bt_dirty[static_cast<size_t>(sid)] = false;
                    }
                }
            }
        };
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int di = 0; di < n_decode_ops; ++di) {
                const int op_i = decode_op_indices[static_cast<size_t>(di)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const int sid  = op.slot_id;
                auto& sl       = batch_slots_[static_cast<size_t>(sid)];
                const int32_t need_pages_base = (op.start_pos + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (need_pages_base > sl.num_qsa_pages) {
                    const int32_t delta = need_pages_base - sl.num_qsa_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        sync_dirty_bts();
                        return false;
                    }
                    std::vector<int32_t> new_pages;
                    if (!qsa_kv_pool_.alloc_pages_for_slot(sid, delta, new_pages, sl.lease_id)) {
                        sync_dirty_bts();
                        return false;
                    }
                    if (sl.lease_id != 0ULL) {
                        const int32_t lease_unmat = (std::max)(int32_t{0}, sl.lease_reserved - sl.lease_materialized);
                        sl.lease_materialized += (std::min)(delta, lease_unmat);
                    }
                    sl.num_qsa_pages += delta;
                    bt_dirty[static_cast<size_t>(sid)] = true;
                }
                const int32_t lp0 = op.start_pos / kKvPageTokens;
                if (lp0 < sl.registered_blocks) {
                    const auto bt_before = qsa_kv_pool_.slot_block_table_copy(sid);
                    const int32_t old_pid = (static_cast<size_t>(lp0) < bt_before.size())
                        ? bt_before[static_cast<size_t>(lp0)] : -1;
                    if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                        !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                        sync_dirty_bts();
                        return false;
                    }
                    const int32_t wp = qsa_kv_pool_.ensure_writable_page(sid, lp0, st_main_, sl.lease_id);
                    if (wp < 0) {
                        sync_dirty_bts();
                        return false;
                    }
                    if (wp != old_pid) {
                        bt_dirty[static_cast<size_t>(sid)] = true;
                    }
                }
            }
        }

        // Step (c): Allocate spec resources AFTER eligibility & mandatory 1-token page reservation.
        if (!ensure_batch_spec_resources_locked()) {
            sync_dirty_bts();
            return false; // Tight VRAM safety fallback -> run standard bucketed decode cleanly!
        }
        if (!batch_spec_arena_ || !h_bspec_meta_pinned_ || !d_bspec_meta_ || !h_bspec_draft_toks_pinned_) {
            sync_dirty_bts();
            return false;
        }

        init_batch_engine_scratch();
        ensure_batch_cold_kv_v2_locked();
        sync_pending_snapshot_locked();
        invalidate_solo_live_state_locked();

        const int n_ops      = static_cast<int>(plan.seq_ops.size());
        const int n_draft_l  = dflash_cfg_.n_layers;
        const int H_d        = dflash_cfg_.H;
        const int Hkv_d      = dflash_cfg_.Hkv;
        const int D_d        = dflash_cfg_.D;
        const int n_taps     = static_cast<int>(dflash_cfg_.target_layer_ids.size());

        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> slot_k{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> slot_anchor_tok{};
        bool any_draft_slab_owned = false;
        int  total_k_drafted      = 0;

        // Phase 0: Lazy per-slot `draft_kv_slab_` acquisition + `K_i` resolution + P0-6 lookahead QSA KV alloc!
        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i = decode_op_indices[static_cast<size_t>(di)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const int sid  = op.slot_id;
            auto& sl       = batch_slots_[static_cast<size_t>(sid)];
            slot_anchor_tok[static_cast<size_t>(di)] = normalize_tok_id(
                plan.flat_token_ids[static_cast<size_t>(op.token_offset)]);

            // Acquire uniform 8-slot `draft_kv_slab_` lazily for spec-eligible slots (safety valve: K_i=0 on decline!)
            if (slot_eligible[static_cast<size_t>(di)] && !sl.draft_kv_allocated && draft_kv_slab_.is_valid()) {
                const auto dst = draft_kv_slab_.stats();
                if (dst.active_slots < fn_batch::kFnBatchSpecMaxSlots) {
                    bool headroom_ok = true;
                    if (dst.using_vmm && dst.active_slots >= dst.committed_slabs) {
                        const size_t est_extra = paged_kv_align_up_any(
                            dst.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                        if (!check_unified_vram_headroom_locked(est_extra)) {
                            if (vram_ckpt_.allocated || vram_ckpt_.arena) {
                                release_vram_checkpoint_for_batch_locked();
                            }
                            if (!check_unified_vram_headroom_locked(est_extra)) {
                                headroom_ok = false;
                            }
                        }
                    }
                    if (headroom_ok) {
                        void* dptr = nullptr;
                        if (draft_kv_slab_.acquire_slot(sid, dptr, /*zero_on_acquire=*/false)) {
                            sl.draft_kv_allocated     = true;
                            sl.draft_kv_valid         = false;
                            sl.draft_kv_pos_base      = op.start_pos;
                            sl.draft_kv_len           = 0;
                            draft_kv_slab_ptrs_dirty_ = true;
                        }
                    }
                }
            }
            if (slot_eligible[static_cast<size_t>(di)] && sl.draft_kv_allocated) any_draft_slab_owned = true;

            int32_t ki = 0;
            if (slot_eligible[static_cast<size_t>(di)] &&
                sl.draft_kv_allocated && sl.draft_kv_valid && sl.draft_kv_len > 0) {
                ki = slot_cap_k[static_cast<size_t>(di)];
            }

            // Step (d): P0-6 Safe Speculative Lookahead QSA KV Page Allocation (clamp `ki` on decline — NEVER fail slot!)
            // ALWAYS pass `allow_evict_draft = false` so active draft slabs/arena are NEVER evicted mid-step,
            // and rely on `alloc_pages_for_slot`'s atomic headroom check (zero leaked `try_extend_lease` delta on decline!).
            if (ki > 0 && n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                const int32_t need_pages_spec = (op.start_pos + ki + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (need_pages_spec > sl.num_qsa_pages) {
                    const int32_t delta = need_pages_spec - sl.num_qsa_pages;
                    bool alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (alloc_ok) {
                        std::vector<int32_t> new_pages;
                        if (qsa_kv_pool_.alloc_pages_for_slot(sid, delta, new_pages, sl.lease_id)) {
                            if (sl.lease_id != 0ULL) {
                                const int32_t lease_unmat = (std::max)(int32_t{0}, sl.lease_reserved - sl.lease_materialized);
                                sl.lease_materialized += (std::min)(delta, lease_unmat);
                            }
                            sl.num_qsa_pages += delta;
                            bt_dirty[static_cast<size_t>(sid)] = true;
                        } else {
                            alloc_ok = false;
                        }
                    }
                    if (!alloc_ok) {
                        const int32_t max_pos_owned = sl.num_qsa_pages * kKvPageTokens - 1;
                        ki = (std::max)(int32_t{0}, (std::min)(ki, max_pos_owned - op.start_pos));
                    }
                }
                // CoW writable-page check across speculative lookahead pages `[first_lp .. last_lp]`
                if (ki > 0 && sl.registered_blocks > 0) {
                    const int32_t first_lp = op.start_pos / kKvPageTokens;
                    const int32_t last_lp  = (op.start_pos + ki) / kKvPageTokens;
                    const int32_t cow_lim  = (std::min)(last_lp, sl.registered_blocks - 1);
                    if (first_lp <= cow_lim) {
                        const auto bt_before = qsa_kv_pool_.slot_block_table_copy(sid);
                        for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            bool page_ok = true;
                            if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                page_ok = false;
                            }
                            if (page_ok) {
                                const int32_t wp = qsa_kv_pool_.ensure_writable_page(sid, lp, st_main_, sl.lease_id);
                                if (wp < 0) {
                                    page_ok = false;
                                } else if (wp != old_pid) {
                                    bt_dirty[static_cast<size_t>(sid)] = true;
                                }
                            }
                            if (!page_ok) {
                                const int32_t max_writable_pos = lp * kKvPageTokens - 1;
                                ki = (std::max)(int32_t{0}, (std::min)(ki, max_writable_pos - op.start_pos));
                                break;
                            }
                        }
                    }
                }
            }

            slot_k[static_cast<size_t>(di)] = ki;
            total_k_drafted += ki;
        }

        // If no slot can speculate AND no slot owns a draft KV slab to warm in, fall back to bucketed decode!
        if (total_k_drafted == 0 && !any_draft_slab_owned) {
            sync_dirty_bts();
            return false;
        }
        sync_dirty_bts();
        if (draft_kv_slab_ptrs_dirty_ && draft_kv_slab_.is_valid()) {
            OPTC_CK(draft_kv_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            draft_kv_slab_ptrs_dirty_ = false;
        }

        // Step (e): Defensive null check before Phase 1 dereference of `h_bspec_meta_pinned_` / `batch_spec_arena_`.
        if (!batch_spec_arena_ || !h_bspec_meta_pinned_ || !d_bspec_meta_ || !h_bspec_draft_toks_pinned_) {
            return false;
        }

        // Phase 1: Batched DFlash-2 Draft (only for slots with `K_i > 0`)
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> di_to_draft_row0{};
        di_to_draft_row0.fill(-1);
        if (total_k_drafted > 0) {
            fn_batch::FlashNextBatchSpecMetaDevice draft_meta{};
            std::memset(&draft_meta, 0, sizeof(draft_meta));
            int n_spec_seqs = 0;
            int draft_row   = 0;
            int max_b_draft = 0;
            for (int di = 0; di < n_decode_ops; ++di) {
                const int32_t ki = slot_k[static_cast<size_t>(di)];
                if (ki <= 0) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(di)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t b_i = ki + 1;
                draft_meta.draft_slot_id[n_spec_seqs]     = op.slot_id;
                draft_meta.draft_anchor_tok[n_spec_seqs]  = slot_anchor_tok[static_cast<size_t>(di)];
                draft_meta.draft_start_pos[n_spec_seqs]   = op.start_pos;
                draft_meta.draft_kv_pos_base[n_spec_seqs] = sl.draft_kv_pos_base;
                draft_meta.draft_row_start[n_spec_seqs]   = draft_row;
                di_to_draft_row0[static_cast<size_t>(di)] = draft_row;
                draft_row += b_i;
                if (b_i > max_b_draft) max_b_draft = b_i;
                ++n_spec_seqs;
            }
            draft_meta.draft_row_start[n_spec_seqs] = draft_row;
            const int T_draft = draft_row;

            cudaGraphExec_t draft_exec = nullptr;
            if (!fn_batch_no_graph() && fn_batch_draft_graph()) {
                // Dummy-capture BEFORE uploading real `d_bspec_meta_` inputs!
                draft_exec = ensure_batch_draft_graph_locked(T_draft, n_spec_seqs, max_b_draft);
            }

            std::memcpy(h_bspec_meta_pinned_, &draft_meta, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
            OPTC_CK(cudaMemcpyAsync(d_bspec_meta_, h_bspec_meta_pinned_,
                                    sizeof(fn_batch::FlashNextBatchSpecMetaDevice),
                                    cudaMemcpyHostToDevice, st_main_));

            if (draft_exec != nullptr) {
                OPTC_CK(cudaGraphLaunch(draft_exec, st_main_));
            } else {
                enqueue_batch_draft_body_locked(T_draft, n_spec_seqs, max_b_draft, st_main_);
            }

            OPTC_CK(cudaMemcpyAsync(h_bspec_draft_toks_pinned_, d_bspec_out_tok_,
                                    static_cast<size_t>(T_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaEventRecord(ev_done_, st_main_));
            fn_wddm_safe_wait(ev_done_);
        }

        // Phase 2: Mixed-Slot Ragged Read-Only Target Verify (`T_verify <= 32`) + Coalesced Multi-Token NVMe PLE!
        fn_batch::FlashNextBatchStepMetaDevice meta{};
        std::memset(&meta, 0, sizeof(meta));
        for (int r = 0; r < fn_batch::kFnBatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
        for (int s = 0; s < fn_batch::kFnBatchMaxSlots; ++s) {
            meta.seq_slot_id[s]  = -1;
            meta.emit_slot_id[s] = -1;
        }

        std::array<int32_t, fn_batch::kFnBatchSpecMaxTokens> verify_flat_toks{};
        std::array<fn_batch::FlashNextBatchSampleParamsDevice, fn_batch::kFnBatchSpecMaxTokens> sp_rows{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxTokens> row_k_flag{};
        int row_cursor      = 0;
        int max_pos_in_step = 0;

        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i    = decode_op_indices[static_cast<size_t>(di)];
            const auto& op    = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl    = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t ki  = slot_k[static_cast<size_t>(di)];
            const int32_t b_i = ki + 1;
            const int d_r0    = di_to_draft_row0[static_cast<size_t>(di)];

            meta.seq_slot_id[di]   = op.slot_id;
            meta.seq_row_start[di] = row_cursor;
            for (int j = 0; j < b_i; ++j) {
                const int32_t tk = (j == 0)
                    ? slot_anchor_tok[static_cast<size_t>(di)]
                    : normalize_tok_id(h_bspec_draft_toks_pinned_[d_r0 + j]);
                const int32_t p = op.start_pos + j;
                verify_flat_toks[static_cast<size_t>(row_cursor)] = tk;
                meta.row_to_slot[row_cursor]  = op.slot_id;
                meta.row_pos[row_cursor]      = p;
                meta.emit_row_idx[row_cursor] = row_cursor;
                meta.emit_slot_id[row_cursor] = op.slot_id;
                meta.emit_pos[row_cursor]     = p;
                sp_rows[static_cast<size_t>(row_cursor)]     = sl.sample_params;
                sp_rows[static_cast<size_t>(row_cursor)].pos = p;
                row_k_flag[static_cast<size_t>(row_cursor)]  = ki;
                if (p > max_pos_in_step) max_pos_in_step = p;
                ++row_cursor;
            }
        }
        meta.seq_row_start[n_decode_ops] = row_cursor;
        meta.n_rows = row_cursor;
        meta.n_seqs = n_decode_ops;
        meta.n_emit = row_cursor;
        const int T_verify = row_cursor;

        // Coalesced Multi-Token NVMe PLE Prefetch: NEVER mutate real `slot_ple_histories_[sid]` pre-accept!
        if (ple_loaded_) {
            h_batch_ple_row_ids_.resize(static_cast<size_t>(T_verify) * 16ULL);
            for (int di = 0; di < n_decode_ops; ++di) {
                const int32_t sid = meta.seq_slot_id[di];
                const int32_t r0  = meta.seq_row_start[di];
                const int32_t len = meta.seq_row_start[di + 1] - r0;
                const fn_launch::PleNgramHistoryPod tmp_hist = slot_ple_histories_[static_cast<size_t>(sid)];
                fn_launch::ple_store_compute_euclid_row_ids(
                    ple_store_.get(), verify_flat_toks.data() + r0, len, tmp_hist,
                    &h_batch_ple_row_ids_[static_cast<size_t>(r0) * 16ULL]);
            }
        }

        // Mixed-slot sparse penalties: `use_pen[e] = 1` ONLY for `K_i == 0` penalty rows!
        std::vector<fn_batch::FlashNextSparsePenaltyEntry> pen_entries;
        std::array<int32_t, fn_batch::kFnBatchMaxSlots + 1> pen_row_offsets{};
        std::array<int32_t, fn_batch::kFnBatchMaxSlots> pen_use_pen{};
        pack_sparse_penalties_to_host(meta.emit_slot_id, T_verify, pen_entries, pen_row_offsets, pen_use_pen);
        for (int e = 0; e < T_verify; ++e) {
            if (row_k_flag[static_cast<size_t>(e)] > 0) pen_use_pen[static_cast<size_t>(e)] = 0;
        }

        const int  B_budget          = (std::max)(1, (std::min)(idx_budget_ / 4, fn_batch::kFnBatchIdxBudgetBlocksMax));
        const int  eff_idx_budget    = B_budget * 4;
        const bool sparse_mode       = (max_pos_in_step < 0) || (max_pos_in_step >= eff_idx_budget);
        const bool cold_kv_active    = cold_kv_enabled_ && (batch_cold_kv_v2_ != nullptr);
        const bool pen_will_overflow = (pen_entries.size() > static_cast<size_t>(fn_batch::kFnBatchGraphPenEntriesCap));
        const bool use_spec_graph    = !tiered_moe_enabled_ && !pen_will_overflow && !fn_batch_no_graph() && fn_batch_spec_graph();
        cudaGraphExec_t spec_pre_exec  = nullptr;
        cudaGraphExec_t spec_post_exec = nullptr;
        if (use_spec_graph) {
            // Dummy-capture BEFORE uploading real step inputs so dummy capture never clobbers metadata/tokens!
            ensure_batch_spec_verify_graph_locked(
                T_verify, n_decode_ops, sparse_mode, cold_kv_active,
                kv_desc, slab_desc_, spec_pre_exec, spec_post_exec);
        }

        std::memcpy(h_batch_tok_in_pinned_, verify_flat_toks.data(), static_cast<size_t>(T_verify) * sizeof(int32_t));
        std::memcpy(h_batch_meta_pinned_, &meta, sizeof(fn_batch::FlashNextBatchStepMetaDevice));
        std::memcpy(h_batch_sp_pinned_, sp_rows.data(),
                    static_cast<size_t>(T_verify) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_,
                                sizeof(fn_batch::FlashNextBatchStepMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_meta_pinned_->row_to_slot, T_verify);
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice),
                                cudaMemcpyHostToDevice, st_main_));

        fn_batch::FlashNextBatchSparsePenalties penalties{};
        const bool pen_overflow = upload_batch_sparse_penalties_locked(
            T_verify, pen_entries.data(), pen_entries.size(),
            pen_row_offsets.data(), pen_use_pen.data(), penalties);

        const int split_l = (ple_loaded_ && ple_layer_idx_ > 0 && ple_layer_idx_ < n_layers_)
            ? ple_layer_idx_ : 0;
        if (split_l > 0) {
            if (spec_pre_exec != nullptr && spec_post_exec != nullptr && !pen_overflow) {
                OPTC_CK(cudaGraphLaunch(spec_pre_exec, st_main_));
            } else {
                enqueue_batched_layers_range(
                    0, split_l, /*run_embed=*/true, /*run_head=*/false,
                    T_verify, /*is_decode=*/false, n_decode_ops, T_verify, max_pos_in_step,
                    kv_desc, slab_desc_, penalties, st_main_,
                    /*spec_read_only=*/true, /*capture_taps=*/true, d_bspec_tap_buf_, d_bspec_idx_k_raw_spec_);
            }
            fn_launch::ple_store_fetch_row_ids_async_h2d(
                ple_store_.get(), h_batch_ple_row_ids_.data(), T_verify * 16, d_ple_raw_u16_, st_ple_);
            OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            if (spec_pre_exec != nullptr && spec_post_exec != nullptr && !pen_overflow) {
                OPTC_CK(cudaGraphLaunch(spec_post_exec, st_main_));
            } else {
                enqueue_batched_layers_range(
                    split_l, n_layers_, /*run_embed=*/false, /*run_head=*/true,
                    T_verify, /*is_decode=*/false, n_decode_ops, T_verify, max_pos_in_step,
                    kv_desc, slab_desc_, penalties, st_main_,
                    /*spec_read_only=*/true, /*capture_taps=*/true, d_bspec_tap_buf_, d_bspec_idx_k_raw_spec_);
            }
        } else {
            if (ple_loaded_) {
                fn_launch::ple_store_fetch_row_ids_async_h2d(
                    ple_store_.get(), h_batch_ple_row_ids_.data(), T_verify * 16, d_ple_raw_u16_, st_ple_);
                OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            }
            if (spec_post_exec != nullptr && !pen_overflow) {
                OPTC_CK(cudaGraphLaunch(spec_post_exec, st_main_));
            } else {
                enqueue_batched_layers_range(
                    0, n_layers_, /*run_embed=*/true, /*run_head=*/true,
                    T_verify, /*is_decode=*/false, n_decode_ops, T_verify, max_pos_in_step,
                    kv_desc, slab_desc_, penalties, st_main_,
                    /*spec_read_only=*/true, /*capture_taps=*/true, d_bspec_tap_buf_, d_bspec_idx_k_raw_spec_);
            }
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);

        std::array<int32_t, fn_batch::kFnBatchSpecMaxTokens> verify_out_tok{};
        if (h_batch_out_tok_mapped_ != nullptr && d_batch_out_tok_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(verify_out_tok.data(), h_batch_out_tok_mapped_, static_cast<size_t>(T_verify) * sizeof(int32_t));
        } else {
            OPTC_CK(cudaMemcpy(verify_out_tok.data(), d_out_tok_,
                               static_cast<size_t>(T_verify) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }

        // Phase 3A: Protocol A Coupled Acceptance (TVD = 0) + `<think>` Mid-Burst Wrap Handling
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> seq_n_commit{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> seq_start_pos{};
        std::array<bool,    fn_batch::kFnBatchSpecMaxSlots> seq_hit_eos{};
        std::array<BatchStepSlotOutput, fn_batch::kFnBatchSpecMaxSlots> decode_outs{};
        int total_accepted_draft = 0;

        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i    = decode_op_indices[static_cast<size_t>(di)];
            const auto& op    = plan.seq_ops[static_cast<size_t>(op_i)];
            const int sid     = op.slot_id;
            auto& sl          = batch_slots_[static_cast<size_t>(sid)];
            const int32_t ki  = slot_k[static_cast<size_t>(di)];
            const int32_t r0  = meta.seq_row_start[di];
            seq_start_pos[static_cast<size_t>(di)] = op.start_pos;

            BatchStepSlotOutput& out = decode_outs[static_cast<size_t>(di)];
            out = BatchStepSlotOutput{};
            out.slot_id         = sid;
            out.pages_allocated = sl.num_qsa_pages;

            auto arm_slot_think_wrap = [&]() {
                sl.pending_wrap_ids.resize(think_wrap_raw_ids_.size());
                for (size_t wi = 0; wi < think_wrap_raw_ids_.size(); ++wi) {
                    sl.pending_wrap_ids[wi] = normalize_tok_id(think_wrap_raw_ids_[wi]);
                }
                sl.pending_wrap_pos = 0;
                sl.wrap_triggered   = true;
                sl.in_think         = false;
                sl.think_tail_text.clear();
                sl.think_gen_ids.clear();
            };
            auto update_slot_think_closed = [&](int32_t tid_chk) {
                if (!sl.in_think) return;
                if (think_end_tok_ >= 0) {
                    if (tid_chk == think_end_tok_) {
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

            int32_t n_state_commit = 1;
            if (sl.pending_wrap_pos < sl.pending_wrap_ids.size()) {
                // Draining `<think>` wrap at `K_i == 0`
                const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                    sl.pending_wrap_ids.clear();
                    sl.pending_wrap_pos = 0;
                }
                out.n_emitted         = 1;
                out.emitted_tokens[0] = wtok;
                out.hit_eos           = false;
                sl.gen_n             += 1;
                res.decode_tokens_emitted += 1;
                if (sl.use_pen) sl.pen_counts[wtok] += 1;
                n_state_commit = 1;
            } else {
                const int32_t rem_gen_cap  = (std::max)(int32_t{1}, sl.max_gen - sl.gen_n);
                const int32_t max_emit_cap = (std::max)(int32_t{1}, (std::min)(op.max_emit_tokens, rem_gen_cap));
                const int wrap_sz          = static_cast<int>(think_wrap_raw_ids_.size());

                for (int32_t j = 0; j <= ki; ++j) {
                    n_state_commit = j + 1;
                    const int32_t tok        = verify_out_tok[static_cast<size_t>(r0 + j)];
                    const bool    is_eos     = (tok < 0 || tok >= V_ || is_eos_token(tok));
                    const int32_t pos_after  = op.start_pos + j + 1;
                    const bool    can_wrap   = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                               (wrap_sz > 0) &&
                                               (sl.gen_n + wrap_sz < sl.max_gen) &&
                                               (pos_after + wrap_sz + 2 < max_ctx_);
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
                        res.decode_tokens_emitted += 1;
                        if (sl.use_pen) sl.pen_counts[wtok] += 1;
                        break;
                    }
                    if (is_eos) {
                        out.hit_eos = true;
                        break;
                    }

                    out.emitted_tokens[out.n_emitted++] = tok;
                    sl.gen_n += 1;
                    res.decode_tokens_emitted += 1;
                    if (sl.use_pen) sl.pen_counts[tok] += 1;

                    bool armed_wrap_now = false;
                    if (sl.in_think) {
                        update_slot_think_closed(tok);
                        if (sl.in_think) {
                            sl.think_gen_ids.push_back(tok);
                            if (sl.think_gen_ids.size() > 1024ULL) {
                                sl.think_gen_ids.erase(
                                    sl.think_gen_ids.begin(),
                                    sl.think_gen_ids.begin() + static_cast<std::ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                            }
                            const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                        (wrap_sz > 0) &&
                                                        (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                        (pos_after + wrap_sz + 2 < max_ctx_);
                            if (can_wrap_after &&
                                (sl.gen_n >= sl.think_budget ||
                                 detect_thinking_loop(sl.think_gen_ids, cfg_.thinking_loop_tokens))) {
                                arm_slot_think_wrap();
                                armed_wrap_now = true;
                            }
                        }
                    }

                    if (armed_wrap_now || out.n_emitted >= max_emit_cap || j == ki) {
                        break;
                    }
                    // Protocol A coupled check: continue to `j + 1` iff target draw `tok == draft_tok[j]`!
                    if (tok != verify_flat_toks[static_cast<size_t>(r0 + j + 1)]) {
                        break;
                    }
                }
                if (ki > 0) {
                    total_accepted_draft += (std::max)(int32_t{0}, (std::min)(ki, n_state_commit - 1));
                }
            }

            seq_n_commit[static_cast<size_t>(di)] = n_state_commit;
            seq_hit_eos[static_cast<size_t>(di)]  = out.hit_eos;
            const int32_t new_pos = op.start_pos + n_state_commit;
            sl.cur_pos            = new_pos;
            out.new_pos           = new_pos;

            // Advance real `slot_ple_histories_[sid]` by exact `n_state_commit` accepted input tokens!
            if (ple_loaded_) {
                for (int32_t k = 0; k < n_state_commit; ++k) {
                    advance_ple_hist(slot_ple_histories_[static_cast<size_t>(sid)],
                                     verify_flat_toks[static_cast<size_t>(r0 + k)]);
                }
            }
        }

        // Phase 3B: Selective Commit (`GDN` + `PLE` + `QSA idx_k_raw`) & Accepted Tap Ingest into `draft_kv_slab_`!
        if (!batch_spec_arena_ || !h_bspec_meta_pinned_ || !d_bspec_meta_) {
            return false;
        }
        std::memset(h_bspec_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
        int n_ingest   = 0;
        int ingest_row = 0;
        std::array<int, fn_batch::kFnBatchSpecMaxSlots> ingest_di_list{};
        for (int di = 0; di < n_decode_ops; ++di) {
            h_bspec_meta_pinned_->commit_start_pos[di] = seq_start_pos[static_cast<size_t>(di)];
            h_bspec_meta_pinned_->commit_n_tokens[di]  = seq_n_commit[static_cast<size_t>(di)];

            const int sid = meta.seq_slot_id[di];
            const auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (sl.draft_kv_allocated && !seq_hit_eos[static_cast<size_t>(di)]) {
                const int32_t r0 = meta.seq_row_start[di];
                const int32_t nc = seq_n_commit[static_cast<size_t>(di)];
                h_bspec_meta_pinned_->ingest_slot_id[n_ingest]   = sid;
                h_bspec_meta_pinned_->ingest_start_pos[n_ingest] = seq_start_pos[static_cast<size_t>(di)];
                h_bspec_meta_pinned_->ingest_row_start[n_ingest] = ingest_row;
                for (int32_t k = 0; k < nc; ++k) {
                    h_bspec_meta_pinned_->ingest_src_rows[ingest_row++] = r0 + k;
                }
                ingest_di_list[static_cast<size_t>(n_ingest)] = di;
                ++n_ingest;
            }
        }
        h_bspec_meta_pinned_->ingest_row_start[n_ingest] = ingest_row;
        const int T_acc = ingest_row;

        OPTC_CK(cudaMemcpyAsync(d_bspec_meta_, h_bspec_meta_pinned_,
                                sizeof(fn_batch::FlashNextBatchSpecMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));

        if (n_gdn_layers_ > 0) {
            fn_batch::launch_fn_batch_gdn_spec_commit(
                slab_desc_, d_gdn_K_spec_, d_gdn_V_spec_, d_gdn_dec_spec_, d_gdn_beta_spec_, d_gdn_raw_spec_,
                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_bspec_meta_->commit_n_tokens,
                n_decode_ops, fn_launch::kMaxSpecCap, n_gdn_layers_, gdn_hk_, gdn_hv_, st_main_);
        }
        if (ple_loaded_) {
            fn_batch::launch_fn_batch_ple_spec_commit(
                slab_desc_, d_ple_normed_spec_,
                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_bspec_meta_->commit_n_tokens,
                n_decode_ops, 4 * H_, st_main_);
        }
        if (n_qsa_layers_ > 0) {
            fn_batch::launch_fn_batch_qsa_idx_k_spec_commit(
                d_bspec_idx_k_raw_spec_, qsa_idx_commit_desc_, slab_desc_, kv_desc,
                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start,
                d_bspec_meta_->commit_start_pos, d_bspec_meta_->commit_n_tokens,
                n_decode_ops, fn_batch::kFnBatchSpecMaxTokens, n_qsa_layers_, idx_d_,
                qsa_rope_theta_, rms_norm_eps_, st_main_);
        }

        if (T_acc > 0 && n_ingest > 0) {
            fn_batch::launch_fn_batch_compact_taps(
                d_bspec_tap_buf_, d_bspec_meta_->ingest_src_rows, d_bspec_tap_compact_,
                T_acc, n_taps * H_d, st_main_);
            run_dflash2_linear(d_bspec_tap_compact_, dflash_fc_, d_bspec_ctx_proj_, T_acc, st_main_);
            fn_launch::dflash2_rmsnorm_bf16_f32w(
                d_bspec_ctx_proj_, dflash_hidden_norm_, d_bspec_ctx_proj_,
                T_acc, H_d, dflash_cfg_.rms_norm_eps, st_main_);

            const int c_kv = 2 * Hkv_d * D_d;
            if (dflash_ingest_tree_desc_.kv_is_nvfp4 && T_acc <= 16 &&
                n_draft_l <= fn_launch::kDFlash2MaxLayers) {
                fn_launch::dflash2_nvfp4_batched_kv_slice(
                    d_bspec_ctx_proj_, dflash_ingest_tree_desc_.kv_nvfp4,
                    d_bspec_ctx_kv_, T_acc, c_kv, H_d, st_main_);
            } else {
                for (int l = 0; l < n_draft_l; ++l) {
                    __nv_bfloat16* y_l = d_bspec_ctx_kv_ + static_cast<size_t>(l) * static_cast<size_t>(T_acc) * c_kv;
                    run_dflash2_linear_kv_slice(
                        d_bspec_ctx_proj_, dflash_layers_[static_cast<size_t>(l)].qkv, y_l, T_acc, st_main_);
                }
            }

            fn_batch::launch_fn_dflash2_batch_ingest_ctx_kv_varlen(
                d_bspec_ctx_kv_, batch_ingest_desc_, draft_kv_slab_.d_slot_ptrs(),
                d_bspec_meta_->ingest_slot_id, d_bspec_meta_->ingest_row_start, d_bspec_meta_->ingest_start_pos,
                n_ingest, T_acc, st_main_);

            for (int ii = 0; ii < n_ingest; ++ii) {
                const int di  = ingest_di_list[static_cast<size_t>(ii)];
                const int sid = meta.seq_slot_id[di];
                auto& sl      = batch_slots_[static_cast<size_t>(sid)];
                const int32_t nc = seq_n_commit[static_cast<size_t>(di)];
                if (!sl.draft_kv_valid) {
                    sl.draft_kv_valid    = true;
                    sl.draft_kv_pos_base = seq_start_pos[static_cast<size_t>(di)];
                    sl.draft_kv_len      = nc;
                } else {
                    sl.draft_kv_len += nc;
                }
            }
        }

        // Wait for commits + tap ingest to complete before returning (safe against immediate slot release / VMM trim)
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);

        // Assemble outputs in original `plan.seq_ops` order
        res.ok            = true;
        res.spec_rounds   = (total_k_drafted > 0) ? 1 : 0;
        res.spec_drafted  = total_k_drafted;
        res.spec_accepted = total_accepted_draft;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));
        int cur_di = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op_failed[static_cast<size_t>(i)]) {
                BatchStepSlotOutput out{};
                out.slot_id   = op.slot_id;
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                if (op.slot_id < batch_max_slots_configured_ &&
                    batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                }
                res.slot_outputs.push_back(std::move(out));
            } else {
                res.slot_outputs.push_back(std::move(decode_outs[static_cast<size_t>(cur_di++)]));
            }
        }
        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return true;
    }

    // Batched grammar-collapsed speculation: out-of-line zero-sync parallel verify (`c = 1..8`, `100% TVD = 0`).
    // Works with or without DFlash-2 drafter, supports mixed FSM + unconstrained batches, and overlaps
    // CPU FSM bitmask computation behind Layer 0 + NVMe PLE fetch in ONE single sync!
#ifdef _MSC_VER
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    bool submit_batch_grammar_spec_step_locked(
        const BatchStepPlan& plan,
        const std::array<int32_t, fn_batch::kFnBatchMaxSlots>& decode_op_indices,
        int n_decode_ops,
        const std::array<bool, fn_batch::kFnBatchMaxSlots>& op_failed,
        const std::array<std::string, fn_batch::kFnBatchMaxSlots>& op_err,
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        BatchStepResult& res,
        const std::chrono::steady_clock::time_point& t_step0
    ) {
        if (!optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) || plan.spec_draft_k <= 0) return false;
        const int active_slots = count_active_batch_slots_locked();
        if (active_slots > fn_batch::kFnBatchSpecMaxSlots ||
            n_decode_ops < 1 || n_decode_ops > fn_batch::kFnBatchSpecMaxSlots) {
            return false;
        }

        const bool can_use_dflash =
            drafter_enabled_ &&
            optc_batch_spec_is_active_for_caps(batch_caps_) &&
            (n_decode_ops <= optc_batch_spec_effective_max_slots(batch_caps_)) &&
            (active_slots <= optc_batch_spec_effective_max_slots(batch_caps_));

        std::array<GrammarSpecPlan, fn_batch::kFnBatchSpecMaxSlots> slot_gplans{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots>         slot_k{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots>         slot_max_k{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots>         slot_anchor_tok{};
        std::array<bool, fn_batch::kFnBatchSpecMaxSlots>            slot_need_dflash{};
        std::array<bool, fn_batch::kFnBatchSpecMaxSlots>            slot_dflash_capable{};
        std::array<std::array<int32_t, 16>, fn_batch::kFnBatchSpecMaxSlots> slot_drafts{};

        int n_pure_bridge = 0;
        int n_need_dflash = 0;
        int n_cold_dflash = 0;

        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i = decode_op_indices[static_cast<size_t>(di)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            // Continuity guard: invalidate DFlash-2 draft KV if position has a gap.
            if (sl.draft_kv_valid &&
                (!sl.draft_kv_allocated || op.start_pos != (sl.draft_kv_pos_base + sl.draft_kv_len))) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
            slot_anchor_tok[static_cast<size_t>(di)] = normalize_tok_id(
                plan.flat_token_ids[static_cast<size_t>(op.token_offset)]);

            const bool wrap_active     = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());
            const int32_t rem_gen_cap  = (std::max)(int32_t{1}, sl.max_gen - sl.gen_n);
            const int32_t max_emit_cap = (std::max)(int32_t{1}, (std::min)({int32_t{16}, op.max_emit_tokens, rem_gen_cap}));
            const int32_t ctx_rem_k    = (std::max)(int32_t{0}, (max_ctx_ - 1) - op.start_pos);
            const int32_t max_k_i      = (std::min)({plan.spec_draft_k, max_emit_cap - 1, ctx_rem_k, int32_t{15}});
            slot_max_k[static_cast<size_t>(di)] = max_k_i;

            if (sl.fsm != nullptr) {
                const bool fsm_ok = op.allow_spec && !sl.use_pen && !wrap_active &&
                                    (max_k_i >= 1) && !sl.fsm->is_dead() && !sl.fsm->is_finished();
                if (!fsm_ok) continue;
                const bool df_warm = can_use_dflash && sl.draft_kv_allocated && sl.draft_kv_valid && (sl.draft_kv_len > 0);
                if (can_use_dflash) slot_dflash_capable[static_cast<size_t>(di)] = true;
                if (try_build_pure_bridge_plan(*sl.fsm, max_k_i, df_warm, slot_gplans[static_cast<size_t>(di)])) {
                    slot_k[static_cast<size_t>(di)] = static_cast<int32_t>(slot_gplans[static_cast<size_t>(di)].draft_tokens.size());
                    ++n_pure_bridge;
                } else if (df_warm) {
                    slot_need_dflash[static_cast<size_t>(di)] = true;
                    ++n_need_dflash;
                } else if (can_use_dflash) {
                    ++n_cold_dflash;
                }
            } else {
                const bool unc_ok = can_use_dflash && op.allow_spec && !sl.use_pen && !wrap_active && (max_k_i >= 1);
                if (!unc_ok) continue;
                slot_dflash_capable[static_cast<size_t>(di)] = true;
                if (sl.draft_kv_allocated && sl.draft_kv_valid && sl.draft_kv_len > 0) {
                    slot_need_dflash[static_cast<size_t>(di)] = true;
                    ++n_need_dflash;
                } else {
                    ++n_cold_dflash;
                }
            }
        }
        if (n_pure_bridge == 0 && n_need_dflash == 0 && n_cold_dflash == 0) {
            return false;
        }

        // Reserve mandatory 1-token anchor pages FIRST (`allow_evict_draft = true`)
        std::array<bool, fn_batch::kFnBatchMaxSlots> bt_dirty{};
        auto sync_dirty_bts = [&]() {
            if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_) ? cudaSuccess : cudaErrorUnknown);
                        bt_dirty[static_cast<size_t>(sid)] = false;
                    }
                }
            }
        };
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int di = 0; di < n_decode_ops; ++di) {
                const int op_i = decode_op_indices[static_cast<size_t>(di)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const int sid  = op.slot_id;
                auto& sl       = batch_slots_[static_cast<size_t>(sid)];
                const int32_t need_pages_base = (op.start_pos + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (need_pages_base > sl.num_qsa_pages) {
                    const int32_t delta = need_pages_base - sl.num_qsa_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        sync_dirty_bts();
                        return false;
                    }
                    std::vector<int32_t> new_pages;
                    if (!qsa_kv_pool_.alloc_pages_for_slot(sid, delta, new_pages, sl.lease_id)) {
                        sync_dirty_bts();
                        return false;
                    }
                    if (sl.lease_id != 0ULL) {
                        const int32_t lease_unmat = (std::max)(int32_t{0}, sl.lease_reserved - sl.lease_materialized);
                        sl.lease_materialized += (std::min)(delta, lease_unmat);
                    }
                    sl.num_qsa_pages += delta;
                    bt_dirty[static_cast<size_t>(sid)] = true;
                }
                const int32_t lp0 = op.start_pos / kKvPageTokens;
                if (lp0 < sl.registered_blocks) {
                    const auto bt_before = qsa_kv_pool_.slot_block_table_copy(sid);
                    const int32_t old_pid = (static_cast<size_t>(lp0) < bt_before.size())
                        ? bt_before[static_cast<size_t>(lp0)] : -1;
                    if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                        !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                        sync_dirty_bts();
                        return false;
                    }
                    const int32_t wp = qsa_kv_pool_.ensure_writable_page(sid, lp0, st_main_, sl.lease_id);
                    if (wp < 0) {
                        sync_dirty_bts();
                        return false;
                    }
                    if (wp != old_pid) bt_dirty[static_cast<size_t>(sid)] = true;
                }
            }
        }

        const bool need_full_drafter = can_use_dflash && (n_need_dflash > 0 || n_cold_dflash > 0);
        if (!ensure_batch_spec_resources_locked(need_full_drafter)) {
            if (!need_full_drafter || n_pure_bridge == 0 || !ensure_batch_spec_resources_locked(/*need_full_drafter=*/false)) {
                sync_dirty_bts();
                return false;
            }
        }
        if (!batch_spec_arena_ || !h_bspec_meta_pinned_ || !d_bspec_meta_ || !h_bspec_draft_toks_pinned_) {
            sync_dirty_bts();
            return false;
        }

        init_batch_engine_scratch();
        ensure_batch_cold_kv_v2_locked();
        sync_pending_snapshot_locked();
        invalidate_solo_live_state_locked();

        const bool dflash_ready = need_full_drafter && draft_kv_slab_.is_valid() && (d_bspec_tap_buf_ != nullptr);

        // Acquire `draft_kv_slab_` lazily ONLY for slots that want DFlash-2 neural speculation
        if (dflash_ready && (n_need_dflash > 0 || n_cold_dflash > 0)) {
            for (int di = 0; di < n_decode_ops; ++di) {
                if (!slot_dflash_capable[static_cast<size_t>(di)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(di)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                if (!sl.draft_kv_allocated && draft_kv_slab_.is_valid()) {
                    const auto dst = draft_kv_slab_.stats();
                    if (dst.active_slots < fn_batch::kFnBatchSpecMaxSlots) {
                        bool headroom_ok = true;
                        if (dst.using_vmm && dst.active_slots >= dst.committed_slabs) {
                            const size_t est_extra = paged_kv_align_up_any(
                                dst.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                            if (!check_unified_vram_headroom_locked(est_extra)) {
                                if (vram_ckpt_.allocated || vram_ckpt_.arena) {
                                    release_vram_checkpoint_for_batch_locked();
                                }
                                if (!check_unified_vram_headroom_locked(est_extra)) headroom_ok = false;
                            }
                        }
                        if (headroom_ok) {
                            void* dptr = nullptr;
                            if (draft_kv_slab_.acquire_slot(op.slot_id, dptr, /*zero_on_acquire=*/false)) {
                                sl.draft_kv_allocated     = true;
                                sl.draft_kv_valid         = false;
                                sl.draft_kv_pos_base      = op.start_pos;
                                sl.draft_kv_len           = 0;
                                draft_kv_slab_ptrs_dirty_ = true;
                            }
                        }
                    }
                }
            }
            if (draft_kv_slab_ptrs_dirty_) {
                OPTC_CK(draft_kv_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
                draft_kv_slab_ptrs_dirty_ = false;
            }
        }

        // Optional Batched DFlash-2 Draft Phase ONLY for non-bridge slots
        if (dflash_ready && n_need_dflash > 0) {
            fn_batch::FlashNextBatchSpecMetaDevice draft_meta{};
            std::memset(&draft_meta, 0, sizeof(draft_meta));
            std::array<int, fn_batch::kFnBatchSpecMaxSlots> df_to_di{};
            std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> df_k{};
            int n_spec_seqs = 0;
            int draft_row   = 0;
            int max_b_draft = 0;
            const int per_slot_ceil = (std::max)(1, (fn_batch::kFnBatchSpecMaxTokens / n_decode_ops) - 1);
            for (int di = 0; di < n_decode_ops; ++di) {
                if (!slot_need_dflash[static_cast<size_t>(di)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(di)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t kd = (std::min)({slot_max_k[static_cast<size_t>(di)], per_slot_ceil, int32_t{7}});
                if (kd <= 0 || draft_row + kd + 1 > fn_batch::kFnBatchSpecMaxTokens) continue;
                draft_meta.draft_slot_id[n_spec_seqs]     = op.slot_id;
                draft_meta.draft_anchor_tok[n_spec_seqs]  = slot_anchor_tok[static_cast<size_t>(di)];
                draft_meta.draft_start_pos[n_spec_seqs]   = op.start_pos;
                draft_meta.draft_kv_pos_base[n_spec_seqs] = sl.draft_kv_pos_base;
                draft_meta.draft_row_start[n_spec_seqs]   = draft_row;
                df_to_di[static_cast<size_t>(n_spec_seqs)] = di;
                df_k[static_cast<size_t>(n_spec_seqs)]     = kd;
                draft_row += kd + 1;
                if (kd + 1 > max_b_draft) max_b_draft = kd + 1;
                ++n_spec_seqs;
            }
            if (n_spec_seqs > 0) {
                draft_meta.draft_row_start[n_spec_seqs] = draft_row;
                const int T_draft = draft_row;
                cudaGraphExec_t draft_exec = nullptr;
                if (!fn_batch_no_graph() && fn_batch_draft_graph()) {
                    draft_exec = ensure_batch_draft_graph_locked(T_draft, n_spec_seqs, max_b_draft);
                }
                std::memcpy(h_bspec_meta_pinned_, &draft_meta, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
                OPTC_CK(cudaMemcpyAsync(d_bspec_meta_, h_bspec_meta_pinned_,
                                        sizeof(fn_batch::FlashNextBatchSpecMetaDevice),
                                        cudaMemcpyHostToDevice, st_main_));
                if (draft_exec != nullptr) {
                    OPTC_CK(cudaGraphLaunch(draft_exec, st_main_));
                } else {
                    enqueue_batch_draft_body_locked(T_draft, n_spec_seqs, max_b_draft, st_main_);
                }
                OPTC_CK(cudaMemcpyAsync(h_bspec_draft_toks_pinned_, d_bspec_out_tok_,
                                        static_cast<size_t>(T_draft) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                fn_wddm_safe_wait(ev_done_);

                for (int si = 0; si < n_spec_seqs; ++si) {
                    const int di   = df_to_di[static_cast<size_t>(si)];
                    const int kd   = df_k[static_cast<size_t>(si)];
                    const int d_r0 = draft_meta.draft_row_start[si];
                    const int op_i = decode_op_indices[static_cast<size_t>(di)];
                    const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                    int32_t raw_d[16]{};
                    for (int k = 0; k < kd; ++k) {
                        raw_d[k] = normalize_tok_id(h_bspec_draft_toks_pinned_[d_r0 + 1 + k]);
                    }
                    if (sl.fsm != nullptr) {
                        slot_gplans[static_cast<size_t>(di)] = sl.fsm->build_spec_plan(
                            raw_d, kd, slot_max_k[static_cast<size_t>(di)], nullptr,
                            /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
                        slot_k[static_cast<size_t>(di)] = static_cast<int32_t>(
                            slot_gplans[static_cast<size_t>(di)].draft_tokens.size());
                    } else {
                        slot_k[static_cast<size_t>(di)] = kd;
                        for (int k = 0; k < kd; ++k) {
                            slot_drafts[static_cast<size_t>(di)][static_cast<size_t>(k)] = raw_d[k];
                        }
                    }
                }
            }
        }

        // Fairly clamp total verify rows <= kFnBatchSpecMaxTokens (32)
        (void)clamp_batch_grammar_verify_rows(
            n_decode_ops, slot_k.data(), fn_batch::kFnBatchSpecMaxTokens, slot_gplans.data());

        // Safe speculative lookahead QSA KV page allocation (`allow_evict_draft = false`).
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int di = 0; di < n_decode_ops; ++di) {
                int32_t ki = slot_k[static_cast<size_t>(di)];
                if (ki <= 0) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(di)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const int sid  = op.slot_id;
                auto& sl       = batch_slots_[static_cast<size_t>(sid)];
                const int32_t need_pages_spec = (op.start_pos + ki + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (need_pages_spec > sl.num_qsa_pages) {
                    const int32_t delta = need_pages_spec - sl.num_qsa_pages;
                    bool alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (alloc_ok) {
                        std::vector<int32_t> new_pages;
                        if (qsa_kv_pool_.alloc_pages_for_slot(sid, delta, new_pages, sl.lease_id)) {
                            if (sl.lease_id != 0ULL) {
                                const int32_t lease_unmat = (std::max)(int32_t{0}, sl.lease_reserved - sl.lease_materialized);
                                sl.lease_materialized += (std::min)(delta, lease_unmat);
                            }
                            sl.num_qsa_pages += delta;
                            bt_dirty[static_cast<size_t>(sid)] = true;
                        } else {
                            alloc_ok = false;
                        }
                    }
                    if (!alloc_ok) {
                        const int32_t max_pos_owned = sl.num_qsa_pages * kKvPageTokens - 1;
                        ki = (std::max)(int32_t{0}, (std::min)(ki, max_pos_owned - op.start_pos));
                    }
                }
                if (ki > 0 && sl.registered_blocks > 0) {
                    const int32_t first_lp = op.start_pos / kKvPageTokens;
                    const int32_t last_lp  = (op.start_pos + ki) / kKvPageTokens;
                    const int32_t cow_lim  = (std::min)(last_lp, sl.registered_blocks - 1);
                    if (first_lp <= cow_lim) {
                        const auto bt_before = qsa_kv_pool_.slot_block_table_copy(sid);
                        for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            bool page_ok = true;
                            if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                page_ok = false;
                            }
                            if (page_ok) {
                                const int32_t wp = qsa_kv_pool_.ensure_writable_page(sid, lp, st_main_, sl.lease_id);
                                if (wp < 0) page_ok = false;
                                else if (wp != old_pid) bt_dirty[static_cast<size_t>(sid)] = true;
                            }
                            if (!page_ok) {
                                const int32_t max_writable_pos = lp * kKvPageTokens - 1;
                                ki = (std::max)(int32_t{0}, (std::min)(ki, max_writable_pos - op.start_pos));
                                break;
                            }
                        }
                    }
                }
                slot_k[static_cast<size_t>(di)] = ki;
                if (!slot_gplans[static_cast<size_t>(di)].draft_tokens.empty()) {
                    trim_grammar_spec_plan(slot_gplans[static_cast<size_t>(di)], ki);
                }
            }
        }
        sync_dirty_bts();

        int total_k_drafted = 0;
        for (int di = 0; di < n_decode_ops; ++di) total_k_drafted += slot_k[static_cast<size_t>(di)];
        if (total_k_drafted == 0 && (!dflash_ready || n_cold_dflash == 0)) {
            return false;
        }

        // Pack Mixed-Slot Ragged Verify CSR + Per-Row FSM Mask Entries
        fn_batch::FlashNextBatchStepMetaDevice meta{};
        std::memset(&meta, 0, sizeof(meta));
        for (int r = 0; r < fn_batch::kFnBatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
        for (int s = 0; s < fn_batch::kFnBatchMaxSlots; ++s) {
            meta.seq_slot_id[s]  = -1;
            meta.emit_slot_id[s] = -1;
        }
        std::array<int32_t, fn_batch::kFnBatchSpecMaxTokens> verify_flat_toks{};
        std::array<fn_batch::FlashNextBatchSampleParamsDevice, fn_batch::kFnBatchSpecMaxTokens> sp_rows{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxTokens> row_no_pen_flag{};
        std::vector<FsmGpuMaskBuffer::BatchSpecRowMaskEntry> mask_entries;
        mask_entries.reserve(fn_batch::kFnBatchSpecMaxTokens);

        int row_cursor      = 0;
        int max_pos_in_step = 0;
        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i    = decode_op_indices[static_cast<size_t>(di)];
            const auto& op    = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl    = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t ki  = slot_k[static_cast<size_t>(di)];
            const int32_t b_i = ki + 1;
            const auto& gp    = slot_gplans[static_cast<size_t>(di)];

            meta.seq_slot_id[di]   = op.slot_id;
            meta.seq_row_start[di] = row_cursor;
            for (int j = 0; j < b_i; ++j) {
                int32_t tk = 0;
                if (j == 0) {
                    tk = slot_anchor_tok[static_cast<size_t>(di)];
                } else if (sl.fsm != nullptr && static_cast<size_t>(j - 1) < gp.draft_tokens.size()) {
                    tk = normalize_tok_id(gp.draft_tokens[static_cast<size_t>(j - 1)]);
                } else {
                    tk = slot_drafts[static_cast<size_t>(di)][static_cast<size_t>(j - 1)];
                }
                const int32_t p = op.start_pos + j;
                verify_flat_toks[static_cast<size_t>(row_cursor)] = tk;
                meta.row_to_slot[row_cursor]  = op.slot_id;
                meta.row_pos[row_cursor]      = p;
                meta.emit_row_idx[row_cursor] = row_cursor;
                meta.emit_slot_id[row_cursor] = op.slot_id;
                meta.emit_pos[row_cursor]     = p;
                sp_rows[static_cast<size_t>(row_cursor)]     = sl.sample_params;
                sp_rows[static_cast<size_t>(row_cursor)].pos = p;
                row_no_pen_flag[static_cast<size_t>(row_cursor)] = (ki > 0) ? 1 : 0;
                if (p > max_pos_in_step) max_pos_in_step = p;

                FsmGpuMaskBuffer::BatchSpecRowMaskEntry me{};
                if (sl.fsm != nullptr) {
                    me.fsm = sl.fsm.get();
                    if (static_cast<size_t>(j) < gp.row_states.size()) {
                        me.snapshot = &gp.row_states[static_cast<size_t>(j)];
                    }
                    me.allow_finished_inactive = (j > 0);
                }
                mask_entries.push_back(me);
                ++row_cursor;
            }
        }
        meta.seq_row_start[n_decode_ops] = row_cursor;
        meta.n_rows = row_cursor;
        meta.n_seqs = n_decode_ops;
        meta.n_emit = row_cursor;
        const int T_verify = row_cursor;

        if (ple_loaded_) {
            h_batch_ple_row_ids_.resize(static_cast<size_t>(T_verify) * 16ULL);
            for (int di = 0; di < n_decode_ops; ++di) {
                const int32_t sid = meta.seq_slot_id[di];
                const int32_t r0  = meta.seq_row_start[di];
                const int32_t len = meta.seq_row_start[di + 1] - r0;
                const fn_launch::PleNgramHistoryPod tmp_hist = slot_ple_histories_[static_cast<size_t>(sid)];
                fn_launch::ple_store_compute_euclid_row_ids(
                    ple_store_.get(), verify_flat_toks.data() + r0, len, tmp_hist,
                    &h_batch_ple_row_ids_[static_cast<size_t>(r0) * 16ULL]);
            }
        }

        std::vector<fn_batch::FlashNextSparsePenaltyEntry> pen_entries;
        std::array<int32_t, fn_batch::kFnBatchMaxSlots + 1> pen_row_offsets{};
        std::array<int32_t, fn_batch::kFnBatchMaxSlots> pen_use_pen{};
        pack_sparse_penalties_to_host(meta.emit_slot_id, T_verify, pen_entries, pen_row_offsets, pen_use_pen);
        for (int e = 0; e < T_verify; ++e) {
            if (row_no_pen_flag[static_cast<size_t>(e)] != 0) pen_use_pen[static_cast<size_t>(e)] = 0;
        }

        std::memcpy(h_batch_tok_in_pinned_, verify_flat_toks.data(), static_cast<size_t>(T_verify) * sizeof(int32_t));
        std::memcpy(h_batch_meta_pinned_, &meta, sizeof(fn_batch::FlashNextBatchStepMetaDevice));
        std::memcpy(h_batch_sp_pinned_, sp_rows.data(),
                    static_cast<size_t>(T_verify) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_,
                                sizeof(fn_batch::FlashNextBatchStepMetaDevice), cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_meta_pinned_->row_to_slot, T_verify);
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(fn_batch::FlashNextBatchSampleParamsDevice),
                                cudaMemcpyHostToDevice, st_main_));

        fn_batch::FlashNextBatchSparsePenalties penalties{};
        (void)upload_batch_sparse_penalties_locked(
            T_verify, pen_entries.data(), pen_entries.size(),
            pen_row_offsets.data(), pen_use_pen.data(), penalties);

        const bool want_taps = dflash_ready && (n_need_dflash > 0 || n_cold_dflash > 0);
        const int split_l = (ple_loaded_ && ple_layer_idx_ > 0 && ple_layer_idx_ < n_layers_)
            ? ple_layer_idx_ : 0;

        // Overlap CPU FSM bitmask compute + async H2D behind Layer 0 + NVMe PLE!
        FsmGpuMaskBuffer::BatchUpload fsm_up{};
        if (split_l > 0) {
            enqueue_batched_layers_range(
                0, split_l, /*run_embed=*/true, /*run_head=*/false,
                T_verify, /*is_decode=*/false, n_decode_ops, T_verify, max_pos_in_step,
                kv_desc, slab_desc_, penalties, st_main_,
                /*spec_read_only=*/true, /*capture_taps=*/want_taps,
                want_taps ? d_bspec_tap_buf_ : nullptr, d_bspec_idx_k_raw_spec_);
            fn_launch::ple_store_fetch_row_ids_async_h2d(
                ple_store_.get(), h_batch_ple_row_ids_.data(), T_verify * 16, d_ple_raw_u16_, st_ple_);
            OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
            (void)cudaStreamQuery(st_main_);
            try {
                fsm_up = fsm_mask_buf_.upload_batch_spec_rows(mask_entries, V_, st_main_);
            } catch (...) {
                (void)cudaStreamSynchronize(st_ple_);
                (void)cudaStreamSynchronize(st_main_);
                throw;
            }
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            enqueue_batched_layers_range(
                split_l, n_layers_, /*run_embed=*/false, /*run_head=*/true,
                T_verify, /*is_decode=*/false, n_decode_ops, T_verify, max_pos_in_step,
                kv_desc, slab_desc_, penalties, st_main_,
                /*spec_read_only=*/true, /*capture_taps=*/want_taps,
                want_taps ? d_bspec_tap_buf_ : nullptr, d_bspec_idx_k_raw_spec_,
                nullptr, 0, (fsm_up.n_active_rows > 0) ? &fsm_up : nullptr);
        } else {
            if (ple_loaded_) {
                fn_launch::ple_store_fetch_row_ids_async_h2d(
                    ple_store_.get(), h_batch_ple_row_ids_.data(), T_verify * 16, d_ple_raw_u16_, st_ple_);
                OPTC_CK(cudaEventRecord(ev_ple_ready_, st_ple_));
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_ple_ready_, 0));
            }
            try {
                fsm_up = fsm_mask_buf_.upload_batch_spec_rows(mask_entries, V_, st_main_);
            } catch (...) {
                if (ple_loaded_) (void)cudaStreamSynchronize(st_ple_);
                (void)cudaStreamSynchronize(st_main_);
                throw;
            }
            enqueue_batched_layers_range(
                0, n_layers_, /*run_embed=*/true, /*run_head=*/true,
                T_verify, /*is_decode=*/false, n_decode_ops, T_verify, max_pos_in_step,
                kv_desc, slab_desc_, penalties, st_main_,
                /*spec_read_only=*/true, /*capture_taps=*/want_taps,
                want_taps ? d_bspec_tap_buf_ : nullptr, d_bspec_idx_k_raw_spec_,
                nullptr, 0, (fsm_up.n_active_rows > 0) ? &fsm_up : nullptr);
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);

        std::array<int32_t, fn_batch::kFnBatchSpecMaxTokens> verify_out_tok{};
        if (h_batch_out_tok_mapped_ != nullptr && d_batch_out_tok_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(verify_out_tok.data(), h_batch_out_tok_mapped_, static_cast<size_t>(T_verify) * sizeof(int32_t));
        } else {
            OPTC_CK(cudaMemcpy(verify_out_tok.data(), d_out_tok_,
                               static_cast<size_t>(T_verify) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }

        // Protocol A Coupled Acceptance (`100% TVD = 0`) + `<think>` Mid-Burst + `sl.fsm->advance_token`
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> seq_n_commit{};
        std::array<int32_t, fn_batch::kFnBatchSpecMaxSlots> seq_start_pos{};
        std::array<bool,    fn_batch::kFnBatchSpecMaxSlots> seq_hit_eos{};
        std::array<BatchStepSlotOutput, fn_batch::kFnBatchSpecMaxSlots> decode_outs{};
        int total_accepted_draft = 0;

        for (int di = 0; di < n_decode_ops; ++di) {
            const int op_i    = decode_op_indices[static_cast<size_t>(di)];
            const auto& op    = plan.seq_ops[static_cast<size_t>(op_i)];
            const int sid     = op.slot_id;
            auto& sl          = batch_slots_[static_cast<size_t>(sid)];
            const int32_t ki  = slot_k[static_cast<size_t>(di)];
            const int32_t r0  = meta.seq_row_start[di];
            seq_start_pos[static_cast<size_t>(di)] = op.start_pos;

            BatchStepSlotOutput& out = decode_outs[static_cast<size_t>(di)];
            out = BatchStepSlotOutput{};
            out.slot_id         = sid;
            out.pages_allocated = sl.num_qsa_pages;

            auto arm_slot_think_wrap = [&]() {
                sl.pending_wrap_ids.resize(think_wrap_raw_ids_.size());
                for (size_t wi = 0; wi < think_wrap_raw_ids_.size(); ++wi) {
                    sl.pending_wrap_ids[wi] = normalize_tok_id(think_wrap_raw_ids_[wi]);
                }
                sl.pending_wrap_pos = 0;
                sl.wrap_triggered   = true;
                sl.in_think         = false;
                sl.think_tail_text.clear();
                sl.think_gen_ids.clear();
            };
            auto update_slot_think_closed = [&](int32_t tid_chk) {
                if (!sl.in_think) return;
                if (think_end_tok_ >= 0) {
                    if (tid_chk == think_end_tok_) {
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

            int32_t n_state_commit = 1;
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
                res.decode_tokens_emitted += 1;
                if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                if (sl.use_pen) sl.pen_counts[wtok] += 1;
                n_state_commit = 1;
            } else {
                const int32_t rem_gen_cap  = (std::max)(int32_t{1}, sl.max_gen - sl.gen_n);
                const int32_t max_emit_cap = (std::max)(int32_t{1}, (std::min)({int32_t{16}, op.max_emit_tokens, rem_gen_cap}));
                const int wrap_sz          = static_cast<int>(think_wrap_raw_ids_.size());

                for (int32_t j = 0; j <= ki; ++j) {
                    n_state_commit = j + 1;
                    const int32_t tok       = verify_out_tok[static_cast<size_t>(r0 + j)];
                    const bool    is_eos    = (tok < 0 || tok >= V_ || is_eos_token(tok));
                    const int32_t pos_after = op.start_pos + j + 1;
                    const bool    can_wrap  = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                              (wrap_sz > 0) &&
                                              (sl.gen_n + wrap_sz < sl.max_gen) &&
                                              (pos_after + wrap_sz + 2 < max_ctx_);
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
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) (void)sl.fsm->advance_token(wtok);
                        if (sl.use_pen) sl.pen_counts[wtok] += 1;
                        break;
                    }
                    if (is_eos) {
                        out.hit_eos = true;
                        if (sl.fsm) (void)sl.fsm->advance_token(tok);
                        break;
                    }

                    out.emitted_tokens[out.n_emitted++] = tok;
                    sl.gen_n += 1;
                    res.decode_tokens_emitted += 1;
                    if (sl.fsm) (void)sl.fsm->advance_token(tok);
                    if (sl.use_pen) sl.pen_counts[tok] += 1;

                    bool armed_wrap_now = false;
                    if (sl.in_think) {
                        update_slot_think_closed(tok);
                        if (sl.in_think) {
                            sl.think_gen_ids.push_back(tok);
                            if (sl.think_gen_ids.size() > 1024ULL) {
                                sl.think_gen_ids.erase(
                                    sl.think_gen_ids.begin(),
                                    sl.think_gen_ids.begin() + static_cast<std::ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                            }
                            const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                        (wrap_sz > 0) &&
                                                        (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                        (pos_after + wrap_sz + 2 < max_ctx_);
                            if (can_wrap_after &&
                                (sl.gen_n >= sl.think_budget ||
                                 detect_thinking_loop(sl.think_gen_ids, cfg_.thinking_loop_tokens))) {
                                arm_slot_think_wrap();
                                armed_wrap_now = true;
                            }
                        }
                    }

                    if (armed_wrap_now || out.n_emitted >= max_emit_cap || j == ki ||
                        (sl.fsm && (sl.fsm->is_dead() || sl.fsm->is_finished()))) {
                        break;
                    }
                    if (tok != verify_flat_toks[static_cast<size_t>(r0 + j + 1)]) {
                        break;
                    }
                }
                if (ki > 0) {
                    total_accepted_draft += (std::max)(int32_t{0}, (std::min)(ki, n_state_commit - 1));
                }
            }

            seq_n_commit[static_cast<size_t>(di)] = n_state_commit;
            seq_hit_eos[static_cast<size_t>(di)]  = out.hit_eos;
            sl.cur_pos  = op.start_pos + n_state_commit;
            out.new_pos = sl.cur_pos;

            if (ple_loaded_) {
                for (int32_t k = 0; k < n_state_commit; ++k) {
                    advance_ple_hist(slot_ple_histories_[static_cast<size_t>(sid)],
                                     verify_flat_toks[static_cast<size_t>(r0 + k)]);
                }
            }
            if (!want_taps) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
        }

        // Selective Post-Verify Commit (`GDN` + `PLE` + `QSA idx_k_raw`) + optional DFlash-2 Tap Ingest
        std::memset(h_bspec_meta_pinned_, 0, sizeof(fn_batch::FlashNextBatchSpecMetaDevice));
        int n_ingest   = 0;
        int ingest_row = 0;
        std::array<int, fn_batch::kFnBatchSpecMaxSlots> ingest_di_list{};
        for (int di = 0; di < n_decode_ops; ++di) {
            h_bspec_meta_pinned_->commit_start_pos[di] = seq_start_pos[static_cast<size_t>(di)];
            h_bspec_meta_pinned_->commit_n_tokens[di]  = seq_n_commit[static_cast<size_t>(di)];
            const int sid = meta.seq_slot_id[di];
            auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (want_taps && sl.draft_kv_allocated && !seq_hit_eos[static_cast<size_t>(di)] &&
                slot_dflash_capable[static_cast<size_t>(di)]) {
                const int32_t r0 = meta.seq_row_start[di];
                const int32_t nc = seq_n_commit[static_cast<size_t>(di)];
                h_bspec_meta_pinned_->ingest_slot_id[n_ingest]   = sid;
                h_bspec_meta_pinned_->ingest_start_pos[n_ingest] = seq_start_pos[static_cast<size_t>(di)];
                h_bspec_meta_pinned_->ingest_row_start[n_ingest] = ingest_row;
                for (int32_t k = 0; k < nc; ++k) h_bspec_meta_pinned_->ingest_src_rows[ingest_row++] = r0 + k;
                ingest_di_list[static_cast<size_t>(n_ingest)] = di;
                ++n_ingest;
            } else {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
        }
        h_bspec_meta_pinned_->ingest_row_start[n_ingest] = ingest_row;
        const int T_acc = ingest_row;

        OPTC_CK(cudaMemcpyAsync(d_bspec_meta_, h_bspec_meta_pinned_,
                                sizeof(fn_batch::FlashNextBatchSpecMetaDevice),
                                cudaMemcpyHostToDevice, st_main_));

        if (n_gdn_layers_ > 0) {
            fn_batch::launch_fn_batch_gdn_spec_commit(
                slab_desc_, d_gdn_K_spec_, d_gdn_V_spec_, d_gdn_dec_spec_, d_gdn_beta_spec_, d_gdn_raw_spec_,
                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_bspec_meta_->commit_n_tokens,
                n_decode_ops, fn_launch::kMaxSpecCap, n_gdn_layers_, gdn_hk_, gdn_hv_, st_main_);
        }
        if (ple_loaded_) {
            fn_batch::launch_fn_batch_ple_spec_commit(
                slab_desc_, d_ple_normed_spec_,
                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start, d_bspec_meta_->commit_n_tokens,
                n_decode_ops, 4 * H_, st_main_);
        }
        if (n_qsa_layers_ > 0) {
            fn_batch::launch_fn_batch_qsa_idx_k_spec_commit(
                d_bspec_idx_k_raw_spec_, qsa_idx_commit_desc_, slab_desc_, kv_desc,
                d_batch_meta_->seq_slot_id, d_batch_meta_->seq_row_start,
                d_bspec_meta_->commit_start_pos, d_bspec_meta_->commit_n_tokens,
                n_decode_ops, fn_batch::kFnBatchSpecMaxTokens, n_qsa_layers_, idx_d_,
                qsa_rope_theta_, rms_norm_eps_, st_main_);
        }

        if (want_taps && T_acc > 0 && n_ingest > 0) {
            const int n_draft_l = dflash_cfg_.n_layers;
            const int H_d       = dflash_cfg_.H;
            const int Hkv_d     = dflash_cfg_.Hkv;
            const int D_d       = dflash_cfg_.D;
            const int n_taps    = static_cast<int>(dflash_cfg_.target_layer_ids.size());
            fn_batch::launch_fn_batch_compact_taps(
                d_bspec_tap_buf_, d_bspec_meta_->ingest_src_rows, d_bspec_tap_compact_,
                T_acc, n_taps * H_d, st_main_);
            run_dflash2_linear(d_bspec_tap_compact_, dflash_fc_, d_bspec_ctx_proj_, T_acc, st_main_);
            fn_launch::dflash2_rmsnorm_bf16_f32w(
                d_bspec_ctx_proj_, dflash_hidden_norm_, d_bspec_ctx_proj_,
                T_acc, H_d, dflash_cfg_.rms_norm_eps, st_main_);
            const int c_kv = 2 * Hkv_d * D_d;
            if (dflash_ingest_tree_desc_.kv_is_nvfp4 && T_acc <= 16 &&
                n_draft_l <= fn_launch::kDFlash2MaxLayers) {
                fn_launch::dflash2_nvfp4_batched_kv_slice(
                    d_bspec_ctx_proj_, dflash_ingest_tree_desc_.kv_nvfp4,
                    d_bspec_ctx_kv_, T_acc, c_kv, H_d, st_main_);
            } else {
                for (int l = 0; l < n_draft_l; ++l) {
                    __nv_bfloat16* y_l = d_bspec_ctx_kv_ + static_cast<size_t>(l) * static_cast<size_t>(T_acc) * c_kv;
                    run_dflash2_linear_kv_slice(
                        d_bspec_ctx_proj_, dflash_layers_[static_cast<size_t>(l)].qkv, y_l, T_acc, st_main_);
                }
            }
            fn_batch::launch_fn_dflash2_batch_ingest_ctx_kv_varlen(
                d_bspec_ctx_kv_, batch_ingest_desc_, draft_kv_slab_.d_slot_ptrs(),
                d_bspec_meta_->ingest_slot_id, d_bspec_meta_->ingest_row_start, d_bspec_meta_->ingest_start_pos,
                n_ingest, T_acc, st_main_);
            for (int ii = 0; ii < n_ingest; ++ii) {
                const int di  = ingest_di_list[static_cast<size_t>(ii)];
                const int sid = meta.seq_slot_id[di];
                auto& sl      = batch_slots_[static_cast<size_t>(sid)];
                const int32_t nc = seq_n_commit[static_cast<size_t>(di)];
                if (!sl.draft_kv_valid) {
                    sl.draft_kv_valid    = true;
                    sl.draft_kv_pos_base = seq_start_pos[static_cast<size_t>(di)];
                    sl.draft_kv_len      = nc;
                } else {
                    sl.draft_kv_len += nc;
                }
            }
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);

        const int n_ops   = static_cast<int>(plan.seq_ops.size());
        res.ok            = true;
        res.spec_rounds   = (total_k_drafted > 0) ? 1 : 0;
        res.spec_drafted  = total_k_drafted;
        res.spec_accepted = total_accepted_draft;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));
        int cur_di = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op_failed[static_cast<size_t>(i)]) {
                BatchStepSlotOutput out{};
                out.slot_id   = op.slot_id;
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                if (op.slot_id < batch_max_slots_configured_ &&
                    batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_qsa_pages;
                }
                res.slot_outputs.push_back(std::move(out));
            } else {
                res.slot_outputs.push_back(std::move(decode_outs[static_cast<size_t>(cur_di++)]));
            }
        }
        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return true;
    }

    void migrate_solo_qsa_kv_to_slot0_locked(
        const fn_batch::FlashNextBatchQsaKvDesc& kv_desc,
        const fn_batch::FlashNextBatchStateSlabDesc& slab,
        int32_t committed_pos
    ) {
        if (committed_pos <= 0 || n_qsa_layers_ <= 0) return;

        if (static_cast<size_t>(n_qsa_layers_) > d_batch_solo_qsa_srcs_cap_) {
            if (d_batch_solo_qsa_srcs_ != nullptr) {
                cudaFree(d_batch_solo_qsa_srcs_);
                d_batch_solo_qsa_srcs_     = nullptr;
                d_batch_solo_qsa_srcs_cap_ = 0;
            }
            OPTC_CK(cudaMalloc(&d_batch_solo_qsa_srcs_,
                               static_cast<size_t>(n_qsa_layers_) * sizeof(fn_batch::FlashNextSoloQsaLayerSrc)));
            d_batch_solo_qsa_srcs_cap_ = static_cast<size_t>(n_qsa_layers_);
        }

        std::vector<fn_batch::FlashNextSoloQsaLayerSrc> h_srcs(static_cast<size_t>(n_qsa_layers_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            auto& src = h_srcs[static_cast<size_t>(q)];
            src.kv_k4v4      = kv.KV_pages_k4v4;
            src.kv_sc        = kv.KV_pages_sc;
            src.idx_k_i8     = kv.k_blk_i8x4;
            src.idx_k_sc     = kv.k_blk_sc;
            src.idx_k_raw    = kv.k_raw_cache;
            src.k4_k_tail    = (tail_pages_ > 0) ? kv.K_tail : nullptr;
            src.k4_v_tail    = (tail_pages_ > 0) ? kv.V_tail : nullptr;
            src.k4_tail_pids = (tail_pages_ > 0) ? kv.tail_page_ids : nullptr;
        }
        OPTC_CK(cudaMemcpyAsync(d_batch_solo_qsa_srcs_, h_srcs.data(),
                                h_srcs.size() * sizeof(fn_batch::FlashNextSoloQsaLayerSrc),
                                cudaMemcpyHostToDevice, st_main_));
        if (cold_kv_enabled_ && cold_kv_v2_) {
            ensure_batch_cold_kv_v2_locked();
            if (d_batch_solo_uva_kv_ptrs_ == nullptr) {
                OPTC_CK(cudaMalloc(&d_batch_solo_uva_kv_ptrs_, static_cast<size_t>(n_qsa_layers_) * sizeof(uint8_t*)));
                OPTC_CK(cudaMalloc(&d_batch_solo_uva_sc_ptrs_, static_cast<size_t>(n_qsa_layers_) * sizeof(float*)));
                OPTC_CK(cudaMalloc(&d_batch_uva_kv_ptrs_,      static_cast<size_t>(n_qsa_layers_) * sizeof(uint8_t*)));
                OPTC_CK(cudaMalloc(&d_batch_uva_sc_ptrs_,      static_cast<size_t>(n_qsa_layers_) * sizeof(float*)));
            }
            std::vector<uint8_t*> h_skv(static_cast<size_t>(n_qsa_layers_)), h_bkv(static_cast<size_t>(n_qsa_layers_));
            std::vector<float*>   h_ssc(static_cast<size_t>(n_qsa_layers_)), h_bsc(static_cast<size_t>(n_qsa_layers_));
            for (int q = 0; q < n_qsa_layers_; ++q) {
                h_skv[static_cast<size_t>(q)] = fn_launch::cold_kv_v2_d_host_kv_uva(cold_kv_v2_.get(), q);
                h_ssc[static_cast<size_t>(q)] = fn_launch::cold_kv_v2_d_host_sc_uva(cold_kv_v2_.get(), q);
                h_bkv[static_cast<size_t>(q)] = fn_launch::cold_kv_v2_d_host_kv_uva(batch_cold_kv_v2_.get(), q);
                h_bsc[static_cast<size_t>(q)] = fn_launch::cold_kv_v2_d_host_sc_uva(batch_cold_kv_v2_.get(), q);
            }
            OPTC_CK(cudaMemcpyAsync(d_batch_solo_uva_kv_ptrs_, h_skv.data(), h_skv.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_batch_solo_uva_sc_ptrs_, h_ssc.data(), h_ssc.size() * sizeof(float*),   cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_batch_uva_kv_ptrs_,      h_bkv.data(), h_bkv.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_batch_uva_sc_ptrs_,      h_bsc.data(), h_bsc.size() * sizeof(float*),   cudaMemcpyHostToDevice, st_main_));
            fn_batch::launch_fn_migrate_solo_qsa_kv_to_paged_cold(
                d_batch_solo_qsa_srcs_, d_batch_solo_uva_kv_ptrs_, d_batch_solo_uva_sc_ptrs_,
                d_batch_uva_kv_ptrs_, d_batch_uva_sc_ptrs_, kv_desc, slab, /*slot_id=*/0, committed_pos,
                qsa_hkv_, idx_d_, raw_ring_mask_, tail_pages_, st_main_);
            OPTC_CK(cudaStreamSynchronize(st_main_));
            fn_launch::cold_kv_v2_reset(batch_cold_kv_v2_.get());
        } else {
            fn_batch::launch_fn_migrate_solo_qsa_kv_to_paged(
                d_batch_solo_qsa_srcs_, kv_desc, slab, /*slot_id=*/0, committed_pos,
                qsa_hkv_, idx_d_, raw_ring_mask_, tail_pages_, st_main_);
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
    }

    void init_batch_resources() {
        batch_ready_ = false;
        batch_caps_  = BatchCapabilities{};
        max_cow_gdn_bytes_ = fn_cow_gdn_max_bytes();
        for (auto& sl : batch_slots_) sl.reset();
        const int32_t ple_eos = batch_ple_eos_id();
        for (auto& h : slot_ple_histories_) h = fn_launch::PleNgramHistoryPod{ple_eos, ple_eos};

        auto disable_batching = [&](const char* reason) {
            batch_max_slots_hw_                        = 1;
            batch_max_slots_configured_                = 1;
            batch_caps_.supports_continuous_batching   = false;
            batch_caps_.supports_solo_promotion        = false;
            batch_caps_.supports_batch_speculation     = false;
            batch_caps_.supports_batch_logprobs        = false;
            batch_caps_.supports_response_format       = true;
            batch_caps_.batch_spec_default_on          = false;
            batch_caps_.separate_decode_prefill_budget = true;
            batch_caps_.max_slots_hardware             = 1;
            batch_caps_.max_slots_configured           = 1;
            batch_caps_.max_context_per_slot           = max_ctx_;
            batch_caps_.context_pool_tokens            = max_ctx_;
            batch_caps_.kv_page_tokens                 = kKvPageTokens;
            batch_caps_.total_kv_pages                 = (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens;
            batch_caps_.vram_weights_and_scratch       = static_vram_base_bytes_;
            batch_ready_                               = false;
            std::printf("[FLASH-NEXT] Continuous batching disabled (%s) -> c=1 solo mode only\n", reason);
        };

        if (kv_mode_ != KvMode::K4v4) {
            disable_batching(kv_mode_short_name());
            return;
        }
        if (solo_slab_info_.base_ptr == nullptr || solo_slab_info_.total_bytes == 0ULL) {
            disable_batching("solo_recurrent_slab_unavailable");
            return;
        }
        if (max_batch_cap_ < 2) {
            disable_batching("max_batch_cap < 2");
            return;
        }

        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        total_vram_bytes_ = total_vram;
        const double vram_gib = static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0);

        // Strict <= 30.40 GiB hardware WDDM safety ceiling on 32 GB RTX 5090 (`min(95%, total - 1.40 GiB)`);
        // `--vram-mb` is strictly a downward-only ceiling (NEVER raises above hardware safety ceiling!).
        const size_t pct95    = static_cast<size_t>(static_cast<double>(total_vram) * 0.95);
        const size_t gib140   = static_cast<size_t>(1.40 * 1024.0 * 1024.0 * 1024.0);
        const size_t minus140 = (total_vram > gib140)
            ? (total_vram - gib140)
            : (total_vram * 85ULL / 100ULL);
        size_t safe_total = (std::min)(pct95, minus140);
        if (cfg_.vram_mb_override > 0) {
            safe_total = (std::min)(safe_total, static_cast<size_t>(cfg_.vram_mb_override) << 20);
        }
        batch_vram_budget_bytes_ = safe_total;

        const size_t measured_used = (total_vram > free_vram) ? (total_vram - free_vram) : 0ULL;
        const size_t solo_vmm_now  = vmm_kv_committed_bytes();
        const size_t static_floor  =
            (weight_arena_ ? weight_arena_->capacity_bytes() : 0ULL) +
            (drafter_weight_arena_ ? drafter_weight_arena_->capacity_bytes() : 0ULL) +
            (runtime_arena_ ? runtime_arena_->capacity_bytes() : 0ULL) +
            (vram_ckpt_.arena ? vram_ckpt_.arena->capacity_bytes() : 0ULL);
        static_vram_base_bytes_ = (std::max)(
            static_floor,
            (measured_used > solo_vmm_now) ? (measured_used - solo_vmm_now) : 0ULL);

        // Solo VMM KV is trimmed to 0 B on batch admit/promote; reserve 64 MiB safety margin!
        const size_t static_used   = static_vram_base_bytes_ + (64ULL << 20);
        const size_t avail_dynamic = (safe_total > static_used) ? (safe_total - static_used) : 0ULL;

        batch_state_fp16_ = optc_env_bool_flag("OPTC_FLASH_NEXT_BATCH_STATE_FP16", true);
        const int max_slots_hw   = (std::max)(1, (std::min)(fn_batch::kFnBatchMaxSlots, max_batch_cap_));
        const int base_auto_slots = default_auto_max_slots("flash_next_exl3", vram_gib);
        const int max_slots_auto = (std::max)(1, (std::min)(batch_state_fp16_ ? (base_auto_slots * 2) : base_auto_slots, max_slots_hw));
        int max_slots_cfg = (cfg_.max_slots > 0)
            ? (std::max)(1, (std::min)(cfg_.max_slots, max_slots_hw))
            : max_slots_auto;

        // Exact K4V4 + Indexer 4-sub-tensor byte sizes per QSA layer per 512-token page (287,232 B/L on 125B).
        // Under Cold-KV (`A7-v2`), shrink `sub[0..1]` to 256 B placeholders so `VmmPagedBlockPool` holds ONLY
        // VRAM index pages (`sub[2..3]`, ~204 KiB/page across 12L -> 1.6 GiB covers 4x1M / 8x512K!) while K4V4
        // lives in Host-RAM UVA fronted by the shared GPU Hot-LRU!
        const size_t hkv = static_cast<size_t>(qsa_hkv_);
        std::array<size_t, kPagedKvMaxSubTensors> sub_bytes{};
        sub_bytes[0] = cold_kv_enabled_ ? 256ULL : (hkv * 128ULL * 1024ULL);
        sub_bytes[1] = cold_kv_enabled_ ? 256ULL : (hkv * 128ULL * 8ULL * sizeof(float));
        sub_bytes[2] = 128ULL * static_cast<size_t>(idx_d_ / 4) * sizeof(int32_t);
        sub_bytes[3] = 128ULL * sizeof(float);
        constexpr int num_sub = 4;

        size_t qsa_page_stride = 0ULL;
        if (n_qsa_layers_ > 0) {
            size_t lc = 0ULL;
            for (int s = 0; s < num_sub; ++s) {
                lc += paged_kv_align_up(sub_bytes[static_cast<size_t>(s)], kPagedKvAlignBytes);
            }
            const size_t layer_stride = paged_kv_align_up(lc, kPagedKvAlignBytes);
            qsa_page_stride = static_cast<size_t>(n_qsa_layers_) * layer_stride;
        }

        const size_t chunk = VmmLazyKvArena::kDefaultChunkBytes;
        const bool force_malloc_fallback = !vmm_kv_enabled_;
        const size_t min_qsa_budget = (n_qsa_layers_ > 0)
            ? (std::max)(chunk, paged_kv_align_up_any(qsa_page_stride, chunk))
            : 0ULL;

        if (n_qsa_layers_ > 0 && avail_dynamic < min_qsa_budget) {
            disable_batching("insufficient dynamic VRAM for QSA KV pool");
            return;
        }

        const size_t batch_gdn_s_layer_b = batch_state_fp16_
            ? (static_cast<size_t>(gdn_hv_) * gdn_d_ * gdn_d_ * sizeof(__half))
            : solo_slab_info_.gdn_s_layer_bytes;
        const size_t batch_off_gdn_conv = batch_state_fp16_
            ? fn_align256(solo_slab_info_.off_gdn_S + static_cast<size_t>(n_gdn_layers_) * batch_gdn_s_layer_b)
            : solo_slab_info_.off_gdn_conv;
        const size_t tail_bytes = (solo_slab_info_.total_bytes > solo_slab_info_.off_gdn_conv)
            ? (solo_slab_info_.total_bytes - solo_slab_info_.off_gdn_conv)
            : 0ULL;
        const size_t batch_off_ple_conv = batch_state_fp16_
            ? (batch_off_gdn_conv + (solo_slab_info_.off_ple_conv - solo_slab_info_.off_gdn_conv))
            : solo_slab_info_.off_ple_conv;
        const size_t batch_off_idx_k_raw = batch_state_fp16_
            ? (batch_off_gdn_conv + (solo_slab_info_.off_idx_k_raw - solo_slab_info_.off_gdn_conv))
            : solo_slab_info_.off_idx_k_raw;
        batch_slot_slab_bytes_ = batch_state_fp16_
            ? fn_align256(batch_off_gdn_conv + tail_bytes)
            : solo_slab_info_.total_bytes;

        const size_t slab_stride = paged_kv_align_up(batch_slot_slab_bytes_, kPagedKvAlignBytes);
        auto compute_slab_budget = [&](int slots_n) noexcept -> size_t {
            if (slots_n <= 0 || slab_stride == 0ULL) return 0ULL;
            const int vmm_slots = batch_state_fp16_ ? slots_n : (std::max)(0, slots_n - 1);
            if (vmm_slots <= 0) return 0ULL;
            const size_t raw = static_cast<size_t>(vmm_slots) * slab_stride;
            return force_malloc_fallback ? raw : (std::max)(chunk, paged_kv_align_up_any(raw, chunk));
        };
        auto compute_min_qsa_for_slots = [&](int slots_n, int pages_per_slot) noexcept -> size_t {
            if (n_qsa_layers_ <= 0 || qsa_page_stride == 0ULL) return 0ULL;
            const size_t raw = static_cast<size_t>((std::max)(1, slots_n * pages_per_slot)) * qsa_page_stride;
            return force_malloc_fallback ? raw : (std::max)(chunk, paged_kv_align_up_any(raw, chunk));
        };

        // Preserve >= 2 K4V4 pages/slot (1024 tok/slot) when max_ctx > 512, falling back to >= 1 page/slot if tight!
        const int want_min_pages_per_slot = (max_ctx_ > kKvPageTokens) ? 2 : 1;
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
        // Elastic VMM pooling: reserve `qsa_kv_pool_` VA up to `avail_dynamic - slab(2)` (0 B idle)
        // so low concurrency shares the full elastic pool while BatchScheduler + runner headroom
        // smoothly trade KV pages for 110.30 MiB recurrent slabs up to `max_slots_cfg`!
        const size_t min_dyn_slab  = compute_slab_budget(2);
        const size_t qsa_kv_budget = (!force_malloc_fallback && avail_dynamic > min_dyn_slab)
            ? (avail_dynamic - min_dyn_slab)
            : ((avail_dynamic > slab_budget) ? (avail_dynamic - slab_budget) : 0ULL);

        batch_max_slots_hw_         = max_slots_hw;
        batch_max_slots_configured_ = max_slots_cfg;

        // 1. Initialize LazySlotStateSlab (Slot[0] zero-copy aliases `solo_recurrent_slab_base_` in FP32; uniform FP16 slab under OPTC_FLASH_NEXT_BATCH_STATE_FP16=1!)
        {
            SlotStateSlabConfig scfg{};
            scfg.max_slots                  = batch_max_slots_configured_;
            scfg.slot_bytes                 = batch_slot_slab_bytes_;
            scfg.solo_slot0_alias           = batch_state_fp16_ ? nullptr : static_cast<void*>(solo_slab_info_.base_ptr);
            scfg.vram_budget_bytes          = (slab_budget > 0ULL) ? slab_budget : (std::max)(chunk, slab_stride);
            scfg.vmm_chunk_bytes            = chunk;
            scfg.device                     = 0;
            scfg.force_cuda_malloc_fallback = force_malloc_fallback;
            if (!state_slab_.init(scfg)) {
                disable_batching(("state_slab_.init failed: " + state_slab_.last_error()).c_str());
                return;
            }
            slab_desc_.d_slot_ptrs           = state_slab_.d_slot_ptrs();
            slab_desc_.off_gdn_S             = solo_slab_info_.off_gdn_S;
            slab_desc_.gdn_s_layer_bytes     = batch_gdn_s_layer_b;
            slab_desc_.off_gdn_conv          = batch_off_gdn_conv;
            slab_desc_.gdn_conv_layer_bytes  = solo_slab_info_.gdn_conv_layer_bytes;
            slab_desc_.off_ple_conv          = batch_off_ple_conv;
            slab_desc_.off_idx_k_raw         = batch_off_idx_k_raw;
            slab_desc_.idx_k_raw_layer_bytes = solo_slab_info_.idx_k_raw_layer_bytes;
            slab_desc_.n_gdn_layers          = solo_slab_info_.n_gdn_layers;
            slab_desc_.n_qsa_layers          = solo_slab_info_.n_qsa_layers;
            slab_desc_.max_slots             = batch_max_slots_configured_;
            slab_desc_.s_fp16                = batch_state_fp16_ ? 1 : 0;
            state_slab_ptrs_dirty_           = false;
        }

        // 2. Initialize single-arena packed 4-sub-tensor K4V4 + Indexer `VmmPagedBlockPool`
        int total_pool_pages = 0;
        if (n_qsa_layers_ > 0 && qsa_page_stride > 0ULL) {
            const int max_pages_per_slot = (std::max)(1, (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens);
            const size_t aligned_budget  = (!force_malloc_fallback && qsa_kv_budget >= chunk)
                ? ((qsa_kv_budget / chunk) * chunk)
                : qsa_kv_budget;
            const size_t budget_pages_u     = (std::max)(static_cast<size_t>(1ULL), aligned_budget / qsa_page_stride);
            const size_t max_useful_pages_u = static_cast<size_t>(batch_max_slots_configured_) * static_cast<size_t>(max_pages_per_slot);
            size_t chosen_pages_u           = (std::min)(budget_pages_u, max_useful_pages_u);
            if (cold_kv_enabled_) {
                // Keep batch Host-RAM UVA slab safely within available system RAM (default 24 GiB cap or OPTC_COLD_KV_BATCH_HOST_GB)
                const size_t host_gb_cap = static_cast<size_t>((std::max)(1, fn_env_int("OPTC_COLD_KV_BATCH_HOST_GB", 24)));
                const size_t uva_page_bytes = static_cast<size_t>(n_qsa_layers_) * 128ULL * static_cast<size_t>(qsa_hkv_) * (1024ULL + 32ULL);
                const size_t host_pages_cap = (uva_page_bytes > 0ULL) ? (std::max)(static_cast<size_t>(1ULL), (host_gb_cap << 30) / uva_page_bytes) : chosen_pages_u;
                chosen_pages_u = (std::min)(chosen_pages_u, host_pages_cap);
            }
            const int chosen_pages          = static_cast<int>(
                (std::min)(chosen_pages_u, static_cast<size_t>((std::numeric_limits<int>::max)())));

            PagedKvPoolConfig pcfg{};
            pcfg.max_slots                  = batch_max_slots_configured_;
            pcfg.max_pages_per_slot         = max_pages_per_slot;
            pcfg.total_pages                = chosen_pages;
            pcfg.page_tokens                = kKvPageTokens;
            pcfg.num_layers                 = n_qsa_layers_;
            pcfg.num_sub_tensors            = num_sub;
            pcfg.sub_tensor_bytes           = sub_bytes;
            pcfg.vram_budget_bytes          = aligned_budget;
            pcfg.vmm_chunk_bytes            = chunk;
            pcfg.device                     = 0;
            pcfg.force_cuda_malloc_fallback = force_malloc_fallback;
            pcfg.enable_cow_prefix_cache    = true;

            if (!qsa_kv_pool_.init(pcfg)) {
                state_slab_.reset();
                disable_batching(("qsa_kv_pool_.init failed: " + qsa_kv_pool_.last_error()).c_str());
                return;
            }
            total_pool_pages = qsa_kv_pool_.stats().total_pages;
        } else {
            total_pool_pages = (std::max)(1, (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens);
        }

        // 3. Populate BatchCapabilities
        batch_caps_.supports_continuous_batching   = true;
        batch_caps_.supports_solo_promotion        = true;
        batch_caps_.supports_batch_speculation     = drafter_enabled_ &&
                                                     (dflash_cfg_.n_layers > 0) &&
                                                     (dflash_cfg_.n_layers <= fn_batch::kFnBatchDFlash2MaxLayers);
        // Track D3b A1 live RTX 5090 paired A/B: graphed batch-spec beats plain graphed decode across c=2..8
        // (+38.2% @ c=2, +10.6% @ c=4, +15.8% @ c=8). Keep off if verify graph is disabled (Dead-End #9).
        batch_caps_.batch_spec_default_on          = batch_caps_.supports_batch_speculation &&
                                                     fn_batch_draft_graph() && fn_batch_spec_graph();
        batch_caps_.batch_spec_max_slots           = fn_batch::kFnBatchSpecMaxSlots;
        batch_caps_.batch_spec_auto_max_slots      = fn_batch::kFnBatchSpecMaxSlots;
        batch_caps_.batch_spec_max_k_low           = 7;
        batch_caps_.batch_spec_max_k_high          = 3;
        batch_caps_.separate_decode_prefill_budget = true;
        batch_caps_.max_slots_hardware             = batch_max_slots_configured_;
        batch_caps_.max_slots_configured           = batch_max_slots_configured_;
        batch_caps_.kv_page_tokens                 = kKvPageTokens;
        batch_caps_.total_kv_pages                 = total_pool_pages;
        const int64_t pool_tok_64                  = static_cast<int64_t>(total_pool_pages) * static_cast<int64_t>(kKvPageTokens);
        batch_caps_.context_pool_tokens            = (pool_tok_64 > static_cast<int64_t>(INT_MAX))
            ? INT_MAX : static_cast<int>(pool_tok_64);
        batch_caps_.kv_bytes_per_page              = (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid())
            ? qsa_kv_pool_.stats().page_stride_bytes : 0ULL;
        batch_caps_.fixed_state_bytes_per_slot     = slab_stride;
        batch_caps_.vram_budget_bytes              = batch_vram_budget_bytes_;
        batch_caps_.vram_weights_and_scratch       = static_vram_base_bytes_;
        batch_caps_.dynamic_vram_budget_bytes      = force_malloc_fallback ? 0ULL : avail_dynamic;
        batch_caps_.recommended_b_tok              = (std::min)(512, max_batch_cap_);
        batch_caps_.max_prefill_b_tok              = (std::min)(fn_batch::kFnBatchMaxTokBudget, max_batch_cap_);
        batch_caps_.max_spec_slots                 = 16;
        batch_caps_.uses_heavy_drafter             = drafter_enabled_;
        batch_caps_.max_context_per_slot           = max_ctx_;
        batch_caps_.supports_batch_logprobs        = true;
        batch_caps_.supports_response_format       = true;
        batch_ready_                               = true;

        std::printf("[FLASH-NEXT] Continuous Batching: ON (max_slots=%d/%d, kv_pages=%d [%d tok], "
                    "slab=%.2f MiB/slot [gdn_S=%s], qsa_page=%.2f MiB, b_tok=%d/%d, cow_gdn_cap=%zu MiB, vram_cap=%.2f GiB, 0 MiB idle)\n",
                    batch_max_slots_configured_, batch_max_slots_hw_, total_pool_pages,
                    batch_caps_.context_pool_tokens,
                    static_cast<double>(slab_stride) / (1024.0 * 1024.0),
                    batch_state_fp16_ ? "fp16" : "fp32",
                    static_cast<double>(batch_caps_.kv_bytes_per_page) / (1024.0 * 1024.0),
                    batch_caps_.recommended_b_tok, batch_caps_.max_prefill_b_tok,
                    max_cow_gdn_bytes_ >> 20,
                    static_cast<double>(batch_vram_budget_bytes_) / (1024.0 * 1024.0 * 1024.0));
    }

    static bool detect_thinking_loop(const std::vector<int32_t>& ids, int win_toks) noexcept {
        if (win_toks <= 0 || static_cast<int>(ids.size()) < win_toks) return false;
        const int n = static_cast<int>(ids.size());
        const int w = (std::min)(win_toks, 512);
        const int max_p = (std::min)(128, w / 3);
        for (int p = 1; p <= max_p; ++p) {
            const int need = (std::min)(w, (std::max)(48, p * 4));
            if (n < need + p) continue;
            bool match = true;
            for (int k = 1; k <= need; ++k) {
                if (ids[static_cast<size_t>(n - k)] != ids[static_cast<size_t>(n - k - p)]) { match = false; break; }
            }
            if (match) return true;
        }
        if (w >= 72) {
            constexpr int P = 24;
            int hits = 1;
            const int start = n - w;
            for (int pos = n - 2 * P; pos >= start; --pos) {
                if (ids[static_cast<size_t>(pos)] != ids[static_cast<size_t>(n - P)] ||
                    ids[static_cast<size_t>(pos + P - 1)] != ids[static_cast<size_t>(n - 1)]) continue;
                bool eq = true;
                for (int k = 1; k < P - 1; ++k) {
                    if (ids[static_cast<size_t>(pos + k)] != ids[static_cast<size_t>(n - P + k)]) { eq = false; break; }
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
            const int w16 = (std::min)(n, (std::max)(w, 512));
            if (w16 >= 4 * P16) {
                int hits = 1;
                const int start = n - w16;
                for (int pos = n - 2 * P16; pos >= start; --pos) {
                    if (ids[static_cast<size_t>(pos)] != ids[static_cast<size_t>(n - P16)] ||
                        ids[static_cast<size_t>(pos + P16 - 1)] != ids[static_cast<size_t>(n - 1)]) continue;
                    bool eq = true;
                    for (int k = 1; k < P16 - 1; ++k) {
                        if (ids[static_cast<size_t>(pos + k)] != ids[static_cast<size_t>(n - P16 + k)]) { eq = false; break; }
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

    enum class KvMode : uint8_t {
        K4v4   = 0,
        Defect = 1,
        Nvfp4  = 2,
        K6v4   = 3,
    };

    const char* kv_mode_short_name() const noexcept {
        switch (kv_mode_) {
            case KvMode::Defect: return "defect";
            case KvMode::Nvfp4:  return "nvfp4";
            case KvMode::K6v4:   return "k6v4";
            case KvMode::K4v4:   return "k4v4";
        }
        return "k4v4";
    }

    size_t qsa_blk_data_bytes() const noexcept {
        switch (kv_mode_) {
            case KvMode::Defect: return 544ULL;
            case KvMode::Nvfp4:  return 1152ULL; // 288 uint32 (packed E2M1 + FP8 E4M3 scales)
            case KvMode::K6v4:   return 1344ULL; // 336 uint32 (packed 6b K lo+hi + 4b V + FP8 E4M3 block-16 V scales)
            case KvMode::K4v4:   return static_cast<size_t>(qsa_d_) * 4ULL; // 1024 B
        }
        return static_cast<size_t>(qsa_d_) * 4ULL;
    }

    size_t qsa_blk_sc_bytes() const noexcept {
        switch (kv_mode_) {
            case KvMode::Defect: return 0ULL;
            case KvMode::Nvfp4:  // 32 B (4x K + 4x V per-token FP32 tensor scales)
            case KvMode::K6v4:   // 32 B (4x K + 4x V scales)
            case KvMode::K4v4:   return 8ULL * sizeof(float);
        }
        return 8ULL * sizeof(float);
    }

    size_t effective_prefix_ram_bytes() const noexcept {
        if (cfg_.prefix_ram_mb > 0) {
            return cfg_.prefix_ram_mb << 20;
        }
        return fn_snap_max_bytes();
    }

    fn_launch::ColdKvTier3ConfigPod build_cold_kv_tier3_config() const noexcept {
        fn_launch::ColdKvTier3ConfigPod t3{};
        // Flash-Next Cold-KV uses linear UVA rolling-tail flush & sparse TC prefill (`qsa_k4v4_tail_write_kv_uva` /
        // `qsa_k4v4_tail_sparse_prefill_tc`) without `d_blk_to_ram_slot` indirection yet -> keep Tier-3 disabled so
        // Flash-Next stays strictly on Tier-2 pinned Host-RAM UVA without OOB UVA indexing.
        if (!cfg_.cold_kv_spill_dir.empty()) {
            std::fprintf(stderr,
                "[FLASH-NEXT] Note: --cold-kv-spill-dir requested, but Flash-Next Cold-KV currently runs on Tier-2 "
                "pinned Host-RAM UVA (linear UVA rolling-tail kernels); ignoring Tier-3 NVMe spill.\n");
        }
        t3.enabled           = false;
        t3.spill_dir         = nullptr;
        t3.ram_budget_bytes  = 0ULL;
        t3.nvme_budget_bytes = 0ULL;
        return t3;
    }

    void stage_cold_kv_tier3_device_blocks_locked(
        fn_launch::ColdKvV2Handle* h,
        int q,
        const int32_t* d_blk_ids,
        int count,
        cudaStream_t stream
    ) {
        if (!h || !d_blk_ids || count <= 0 || !fn_launch::cold_kv_v2_tier3_enabled(h)) return;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            throw std::runtime_error("FlashNextRunner: Tier-3 Cold-KV staging attempted during CUDA Graph capture");
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(count));
        OPTC_CK(cudaMemcpyAsync(h_ids.data(), d_blk_ids, static_cast<size_t>(count) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
        OPTC_CK(cudaStreamSynchronize(stream));
        int valid = 0;
        for (int i = 0; i < count; ++i) {
            if (h_ids[static_cast<size_t>(i)] >= 0) {
                h_ids[static_cast<size_t>(valid++)] = h_ids[static_cast<size_t>(i)];
            }
        }
        if (valid > 0) {
            if (!fn_launch::cold_kv_v2_stage_tier3_blocks(h, q, h_ids.data(), valid, stream)) {
                throw std::runtime_error("FlashNextRunner: Tier-3 Cold-KV staging failed");
            }
        }
    }

private:
    // Configuration & metadata
    ServerConfig                         cfg_;
    std::shared_ptr<ITokenizer>          tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    ParsedModelMeta                      meta_;
    ModelShape                           shape_;
    RunnerInfo                           info_;
    LiveTelemetryHooks                   hooks_;
    std::mutex                           mu_;

    // Architecture geometry
    int   n_layers_       = 48;
    int   n_gdn_layers_   = 36;
    int   n_qsa_layers_   = 12;
    int   H_              = 2560;
    int   V_              = 248320;
    int   hc_count_       = 4;
    int   hc_lowrank_     = 320;
    int   ple_layer_idx_  = 1;
    int   ple_embed_dim_  = 2560;
    float rms_norm_eps_   = 1e-6f;
    int   gdn_hk_         = 16;
    int   gdn_hv_         = 48;
    int   gdn_d_          = 128;
    int   gdn_c_qkv_      = 10240;
    int   gdn_c_z_        = 6144;
    int   qsa_hq_         = 24;
    int   qsa_hkv_        = 2;
    int   qsa_d_          = 256;
    float qsa_rope_theta_ = 10000000.0f;
    int   idx_h_          = 4;
    int   idx_d_          = 128;
    int   idx_cr_         = 4;
    int   idx_budget_     = 2048;
    int   E_              = 512;
    int   top_k_          = 10;
    int   moe_inter_      = 640;
    int   shared_inter_   = 640;
    bool  use_fast_ops_   = true;

    int   max_ctx_             = 262144;
    int   num_kv_pages_        = 512;
    int   tail_pages_          = 2;
    int   max_idx_blocks_      = 65536;
    int   raw_ring_cap_        = 4096;
    int   raw_ring_mask_       = 4095;
    int   prefill_chunk_       = 2048;
    bool  prefill_chunk_explicit_ = false;
    int   idx_score_batch_cap_ = 64;
    size_t idx_score_buf_floats_ = 0;
    int   qsa_splits_          = 16;
    int   qsa_tree_splits_     = 32;

    std::string gpu_name_;
    double      boot_ms_ = 0.0;

    // EOS / Thinking wrap-up
    std::vector<int>     eos_ids_;
    bool                 supports_think_ = true;
    int                  think_start_tok_ = -1;
    int                  think_end_tok_   = -1;
    std::string          think_close_tag_;
    std::string          answer_room_mode_;
    std::string          think_wrap_str_;
    std::vector<int32_t> think_wrap_raw_ids_;

    // Direct-NVMe ng3 PLE store + Low-Latency Async Prefetcher (opaque handle in ops CUDA TU)
    std::unique_ptr<fn_launch::PleStoreHandle, decltype(&fn_launch::ple_store_destroy)>
                              ple_store_{nullptr, &fn_launch::ple_store_destroy};
    bool                      ple_prefetcher_running_ = false;
    bool                      ple_loaded_ = false;
    std::string               ple_path_resolved_;
    size_t                    ple_cache_bytes_ = 2ULL << 30;
    fn_launch::PleNgramHistoryPod ple_hist_{};
    uint32_t                  ple_seq_counter_        = 0;
    uint32_t                  ple_direct_seq_tmp_     = 0;
    uint32_t                  last_serviced_ple_seq_  = 0;
    uint32_t                  last_serviced_root_seq_ = 0;
    bool                      last_root_valid_        = false;
    int32_t                   last_root_tok_          = 0;
    fn_launch::PleNgramHistoryPod last_root_hist_{};
    uint64_t                  last_root_ticket_       = 0;

    // SessionSam K<=63 + Wave 2B Lever #3 Online Bayesian Speculation Controller
    SessionSam             session_sam_{262144};
    bool                   sam_enabled_   = true;
    int                    sam_max_k_     = 63;
    int                    sam_min_match_ = 6;
    BayesianSpecController bayesian_spec_{};
    uint64_t               bayesian_sam_short_rounds_   = 0;
    uint64_t               bayesian_sam_burst_rounds_   = 0;
    uint64_t               bayesian_spec_while_hijacks_ = 0;

    // Wave 2B Lever #4: Per-layer CUDA VMM Lazy KV Arenas (`OPTC_VMM_KV=1/0`)
    bool                        vmm_kv_enabled_ = true;
    KvMode                      kv_mode_        = KvMode::K4v4;
    bool                        defect_kv_      = false;
    // Track D3b (`A7-v2`): Cold-KV DeepSelect v2 + StrideKV + Row-Major `layer_prefill` state
    bool                        cold_kv_enabled_    = false;
    bool                        cold_kv_prefetch_   = false;
    int                         cold_kv_hot_blocks_ = 4096;
    int                         eff_kv_pages_       = 0;
    int                         kv_retrieve_stride_ = 1;
    uint8_t*                    qsa_KV_k4v4_pool_   = nullptr;
    float*                      qsa_KV_sc_pool_     = nullptr;
    int                         last_layer_prefill_passes_    = 0;
    int                         last_layer_prefill_width_     = 0;
    uint64_t                    last_layer_prefill_readbacks_ = 0;
    std::unique_ptr<fn_launch::ColdKvV2Handle, decltype(&fn_launch::cold_kv_v2_destroy)>
                                cold_kv_v2_{nullptr, &fn_launch::cold_kv_v2_destroy};
    std::unique_ptr<fn_launch::ColdKvV2Handle, decltype(&fn_launch::cold_kv_v2_destroy)>
                                batch_cold_kv_v2_{nullptr, &fn_launch::cold_kv_v2_destroy};
    std::vector<int>            tap_target_qsa_layer_;
    std::vector<bool>           has_prefetch_tap_;
    __half*                     d_pf_h_in_          = nullptr; // [kMaxSpecCap, H_] disjoint L-3 tap buffer
    __half*                     d_idx_q_prev_       = nullptr; // [n_qsa_layers_, idx_h_, idx_d_] rotated FP16 q_prev
    int32_t*                    d_idx_q_prev_valid_ = nullptr; // [n_qsa_layers_]
    int32_t*                    d_prev_sparse_blks_ = nullptr; // [n_qsa_layers_, kMaxSpecCap, kIdxSlotCap]
    int32_t*                    d_stride_step_      = nullptr; // [1] device step counter for StrideKV
    int32_t*                    d_pf_row_lens_      = nullptr; // [kMaxSpecCap]
    int32_t*                    d_pf_valid_k_       = nullptr; // [kMaxSpecCap]
    int32_t*                    d_pf_dense_ids_     = nullptr; // [kIdxTopKBlk]
    int32_t*                    d_pf_dense_valid_k_ = nullptr; // [1]
    // Batch Cold-KV / StrideKV scratch
    __half*                     d_batch_idx_q_prev_       = nullptr; // [n_qsa_layers_, kFnBatchMaxSlots, idx_h_, idx_d_]
    int32_t*                    d_batch_idx_q_prev_valid_ = nullptr; // [n_qsa_layers_, kFnBatchMaxSlots]
    int32_t*                    d_batch_prev_sparse_blks_ = nullptr; // [n_qsa_layers_, kFnBatchMaxSlots, kFnBatchIdxSlotCapMax]
    int32_t*                    d_batch_pf_global_blks_   = nullptr; // [kFnBatchMaxSlots, kFnBatchIdxSlotCapMax]
    int32_t*                    d_batch_pf_valid_k_       = nullptr; // [kFnBatchMaxSlots]
    int32_t*                    d_batch_stride_step_      = nullptr; // [1]
    uint8_t**                   d_batch_solo_uva_kv_ptrs_ = nullptr; // [n_qsa_layers_]
    float**                     d_batch_solo_uva_sc_ptrs_ = nullptr; // [n_qsa_layers_]
    uint8_t**                   d_batch_uva_kv_ptrs_      = nullptr; // [n_qsa_layers_]
    float**                     d_batch_uva_sc_ptrs_      = nullptr; // [n_qsa_layers_]
    std::vector<VmmLazyKvArena> vmm_qsa_k4v4_;
    std::vector<VmmLazyKvArena> vmm_qsa_sc_;
    std::vector<VmmLazyKvArena> vmm_qsa_blk_i8_;
    std::vector<VmmLazyKvArena> vmm_qsa_blk_sc_;

    // Wave 2B Lever #5 + D3a-1: Persistent NVMe Disk KV Cache + Lazy IOCP/DMA Staging Ring (0 B idle)
    std::unique_ptr<DiskKvCache> disk_kv_cache_;
    DiskKvDmaStagingRing         disk_kv_dma_ring_;
    std::string                  disk_kv_model_fp_;
    std::string                  disk_kv_mode_;
    uint64_t                     disk_kv_writes_     = 0;
    uint64_t                     disk_kv_hits_       = 0;
    uint64_t                     disk_kv_warm_loads_ = 0;

    // CUDA streams & events
    cudaStream_t st_main_        = nullptr;
    cudaStream_t st_shared_      = nullptr;
    cudaStream_t st_ple_         = nullptr;
    cudaStream_t st_if_cap_      = nullptr;
    cudaStream_t st_snap_        = nullptr;
    cudaStream_t st_hydra_       = nullptr;
    cudaEvent_t  ev_done_        = nullptr;
    cudaEvent_t  ev_ple_ready_   = nullptr;
    cudaEvent_t  ev_mlp_fork_    = nullptr;
    cudaEvent_t  ev_shared_done_ = nullptr;
    cudaEvent_t  ev_commit_fork_ = nullptr;
    cudaEvent_t  ev_commit_join_ = nullptr;
    cudaEvent_t  ev_snap_start_     = nullptr;
    cudaEvent_t  ev_snap_p1_        = nullptr;
    cudaEvent_t  ev_snap_all_       = nullptr;
    cudaEvent_t  ev_restore_start_  = nullptr;
    cudaEvent_t  ev_restore_target_ = nullptr;
    cudaEvent_t  ev_restore_dflash_ = nullptr;
    cudaEvent_t  ev_hydra_h0_       = nullptr;
    bool         restore_in_flight_ = false;
    bool         restore_dflash_pending_ = false;
    RadixPrefixPool<FnPrefixSnapshot>::NodeId restore_in_flight_node_ = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;

    // Weight arenas & target weights
    std::unique_ptr<StaticVramArena> weight_arena_;
    std::unique_ptr<StaticVramArena> drafter_weight_arena_;
    std::unique_ptr<StaticVramArena> runtime_arena_;

    const uint16_t*              embed_trellis_ = nullptr;
    const __half*                embed_signs_   = nullptr;
    HcMixerW                     final_hc_{};
    Exl3LinearW                  lm_head_{};
    PleWeights                   ple_w_{};
    std::vector<FlashNextLayerW> layers_;

    // DFlash-2 weights & state
    bool                         drafter_enabled_         = false;
    bool                         use_tree_dflash_         = true;
    int                          dflash_tree_verify_size_ = 8;
    int                          dflash_tree_max_depth_   = 5;
    int                          dflash_tree_max_width_   = 4;
    float                        dflash_tree_tau_         = 0.18f;
    int                          dflash_tree_ingest_cap_  = 6;
    DFlash2Config                dflash_cfg_{};
    DFlash2LinearW               dflash_fc_{};
    const float*                 dflash_hidden_norm_ = nullptr;
    const float*                 dflash_final_norm_  = nullptr;
    const __nv_bfloat16*         dflash_sel_hidden_proj_ = nullptr;
    const __nv_bfloat16*         dflash_sel_pred_cb_     = nullptr;
    const __nv_bfloat16*         dflash_sel_succ_cb_     = nullptr;
    const uint64_t*              dflash_draft_head_q4_   = nullptr;
    const uint8_t*               dflash_draft_head_s1_   = nullptr;
    const float*                 dflash_draft_head_s2_   = nullptr;
    const int32_t*               dflash_draft_head_vocab_ids_ = nullptr;
    std::vector<DFlash2LayerW>   dflash_layers_;
    std::vector<int>             tap_slot_for_layer_;
    std::vector<__nv_bfloat16*>  dflash_k_rings_;
    std::vector<__nv_bfloat16*>  dflash_v_rings_;
    fn_launch::DFlash2IngestTreePod dflash_ingest_tree_desc_{};

    // Runtime VRAM buffers
    int32_t*       d_tok_in_          = nullptr;
    int32_t*       d_pos_ids_         = nullptr;
    __nv_bfloat16* d_x_hc4_           = nullptr;
    __half*        d_h_in_            = nullptr;
    float*         d_post_w_          = nullptr;
    __half*        d_sub_out_         = nullptr;
    __half*        d_shared_out_      = nullptr;
    uint16_t*      d_ple_raw_u16_     = nullptr;
    __half*        d_ple_conv_state_  = nullptr;
    __half*        d_ple_conv_snap_   = nullptr;
    __half*        d_ple_normed_spec_ = nullptr;
    uint32_t*      d_ple_wait_seq_    = nullptr;
    void*          d_ple_ws_          = nullptr;
    size_t         ple_ws_bytes_      = 0;
    void*          d_hc_ws_           = nullptr;
    size_t         hc_ws_bytes_       = 0;
    void*          d_exl3_ws_         = nullptr;
    size_t         exl3_ws_bytes_     = 0;
    void*          d_exl3_ws_shared_  = nullptr;
    size_t         exl3_ws_shared_bytes_ = 0;
    void*          d_phase_scratch_   = nullptr;
    size_t         phase_scratch_bytes_ = 0;
    int            prefill_sub_cap_   = 2048;

    float*         d_gdn_S_all_        = nullptr;
    __nv_bfloat16* d_gdn_conv_all_     = nullptr;
    __nv_bfloat16* d_gdn_K_spec_       = nullptr;
    __nv_bfloat16* d_gdn_V_spec_       = nullptr;
    float*         d_gdn_dec_spec_     = nullptr;
    float*         d_gdn_beta_spec_    = nullptr;
    __nv_bfloat16* d_gdn_raw_spec_     = nullptr;
    float*         d_gdn_S_fork_stack_ = nullptr;
    size_t         gdn_fork_stack_bytes_ = 0;
    void*          d_gdn_t1_ws_        = nullptr;
    size_t         gdn_t1_ws_bytes_    = 0;
    __half*        d_gdn_qkv_raw_   = nullptr;
    __half*        d_gdn_z_         = nullptr;
    __nv_bfloat16* d_gdn_qkv_silu_  = nullptr;
    __nv_bfloat16* d_gdn_Q_         = nullptr;
    __nv_bfloat16* d_gdn_K_         = nullptr;
    __nv_bfloat16* d_gdn_V_         = nullptr;
    __half*        d_gdn_a_raw_     = nullptr;
    __half*        d_gdn_b_raw_     = nullptr;
    float*         d_gdn_decay_     = nullptr;
    float*         d_gdn_beta_      = nullptr;
    float*         d_gdn_Y_raw_     = nullptr;
    __half*        d_gdn_Y_out_     = nullptr;
    void*          d_gdn_tc_ws_     = nullptr;
    size_t         gdn_tc_ws_bytes_ = 0;

    int32_t*                     d_page_table_      = nullptr;
    __half2*                     d_defect_kv_cb_    = nullptr;
    uint64_t                     defect_kv_cb_hash_ = 0ULL;
    std::vector<QsaKvLayerState> qsa_kv_;
    fn_launch::QsaTreeLayerDescPod* d_qsa_tree_descs_ = nullptr;
    float*                       d_qsa_raw_rem_tmp_ = nullptr;
    void*                        d_qsa_tree_ws_     = nullptr;
    size_t                       qsa_tree_ws_bytes_ = 0;
    __half*                      d_qsa_qg_raw_      = nullptr;
    __half*                      d_qsa_k_raw_       = nullptr;
    __half*                      d_qsa_v_raw_       = nullptr;
    __nv_bfloat16*               d_qsa_Q_           = nullptr;
    __nv_bfloat16*               d_qsa_gate_        = nullptr;
    __nv_bfloat16*               d_qsa_K_           = nullptr;
    __nv_bfloat16*               d_qsa_V_           = nullptr;
    __nv_bfloat16*               d_qsa_Y_           = nullptr;
    __half*                      d_idx_qk_raw_      = nullptr;
    int32_t*                     d_idx_q_i8x4_      = nullptr;
    float*                       d_idx_q_sc_        = nullptr;
    float*                       d_idx_scores_      = nullptr;
    int32_t*                     d_idx_sparse_blks_ = nullptr;
    float*                       d_qsa_part_m_      = nullptr;
    float*                       d_qsa_part_l_      = nullptr;
    float*                       d_qsa_part_o_      = nullptr;
    __nv_bfloat16*               d_qsa_K_compact_   = nullptr;
    __nv_bfloat16*               d_qsa_V_compact_   = nullptr;
    int32_t*                     d_qsa_pos_compact_ = nullptr;

    void*    d_router_ws_       = nullptr;
    size_t   router_ws_bytes_   = 0;
    int32_t* d_moe_raw_exp_     = nullptr;
    float*   d_moe_raw_w_       = nullptr;
    int32_t* d_moe_U_active_    = nullptr;
    int32_t* d_moe_active_exp_  = nullptr;
    int32_t* d_moe_tok_offsets_ = nullptr;
    int32_t* d_moe_tok_ids_        = nullptr;
    int32_t* d_moe_identity_slots_ = nullptr;
    float*   d_moe_tok_weights_    = nullptr;
    int32_t* d_moe_slot_map_    = nullptr;
    float*   d_moe_w1_row_amax_ = nullptr;
    __half*  d_moe_gate_        = nullptr;
    __half*  d_moe_up_          = nullptr;
    __half*  d_moe_act_         = nullptr;
    __half*  d_moe_down_        = nullptr;
    __half*  d_sh_gate_         = nullptr;
    __half*  d_sh_up_           = nullptr;
    __half*  d_sh_act_          = nullptr;

    float*                              d_logits_       = nullptr;
    int32_t*                            d_token_counts_ = nullptr;
    fn_launch::SampleParamsDevice*     d_sp_           = nullptr;
    int32_t*                            d_use_pen_      = nullptr;
    float*                              d_samp_blk_val_ = nullptr;
    int32_t*                            d_samp_blk_idx_ = nullptr;
    int32_t*                            d_out_tok_      = nullptr;
    fn_launch::WhileControlDevice*     d_while_ctrl_   = nullptr;
    fn_launch::SpecWhileControlDevice* d_spec_ctrl_    = nullptr;
    fn_launch::PleHistDevice*          d_ple_hist_     = nullptr;
    int32_t*                            d_n_commit_tmp_ = nullptr;

    // DFlash-2 runtime scratch
    __nv_bfloat16*                  d_tap_buf_             = nullptr;
    __nv_bfloat16*                  d_tap_compact_         = nullptr;
    __nv_bfloat16*                  d_ctx_proj_            = nullptr;
    __nv_bfloat16*                  d_ctx_kv_              = nullptr;
    int32_t*                        d_draft_in_tok_        = nullptr;
    int32_t*                        d_draft_out_tok_       = nullptr;
    __nv_bfloat16*                  d_draft_h_             = nullptr;
    __nv_bfloat16*                  d_draft_norm_          = nullptr;
    __nv_bfloat16*                  d_draft_delta_         = nullptr;
    __nv_bfloat16*                  d_draft_conv_out_      = nullptr;
    __nv_bfloat16*                  d_draft_qkv_           = nullptr;
    __nv_bfloat16*                  d_draft_q_             = nullptr;
    __nv_bfloat16*                  d_draft_k_             = nullptr;
    __nv_bfloat16*                  d_draft_v_             = nullptr;
    __nv_bfloat16*                  d_draft_attn_out_      = nullptr;
    __nv_bfloat16*                  d_draft_sub_out_       = nullptr;
    __nv_bfloat16*                  d_draft_gu_            = nullptr;
    __nv_bfloat16*                  d_draft_act_           = nullptr;
    __nv_bfloat16*                  d_sel_z_               = nullptr;
    float*                          d_sel_blk_val_         = nullptr;
    int32_t*                        d_sel_blk_idx_         = nullptr;
    float*                          d_sel_cand_unary_      = nullptr;
    int32_t*                        d_sel_cand_ids_        = nullptr;
    int32_t*                        d_anchor_tok_          = nullptr;
    int32_t*                        d_anchor_pos_          = nullptr;
    float*                          d_draft_temp_          = nullptr;
    uint64_t*                       d_draft_seed_          = nullptr;
    float*                          d_tree_tau_            = nullptr;
    fn_launch::DFlash2TreePlanPod* d_tree_plan_           = nullptr;
    int32_t*                        d_tree_win_path_       = nullptr;
    int32_t*                        d_tree_n_commit_       = nullptr;
    int32_t*                        d_tree_pre_anchor_pos_ = nullptr;

    // Mapped pinned host I/O
    fn_launch::MappedStepIO*       h_mapped_io_     = nullptr;
    fn_launch::MappedStepIO*       d_mapped_io_     = nullptr;
    fn_launch::WhileMappedIO*      h_while_io_      = nullptr;
    fn_launch::WhileMappedIO*      d_while_io_      = nullptr;
    fn_launch::SpecWhileMappedIO*  h_spec_while_io_ = nullptr;
    fn_launch::SpecWhileMappedIO*  d_spec_while_io_ = nullptr;
    fn_launch::PleServiceMappedIO* h_ple_io_        = nullptr;
    fn_launch::PleServiceMappedIO* d_ple_io_        = nullptr;

    // CUDA Graphs (SS-1: raw `cudaGraph_t` templates destroyed immediately after `cudaGraphInstantiate`)
    cudaGraphExec_t g_dec_greedy_exec_        = nullptr;
    cudaGraphExec_t g_dec_sample_exec_        = nullptr;
    cudaGraphExec_t g_while_greedy_exec_      = nullptr;
    cudaGraphExec_t g_while_sample_exec_      = nullptr;
    cudaGraphExec_t g_spec_greedy_exec_       = nullptr;
    cudaGraphExec_t g_spec_sample_exec_       = nullptr;
    cudaGraphExec_t g_spec_while_greedy_exec_ = nullptr;
    cudaGraphExec_t g_spec_while_sample_exec_ = nullptr;

    static constexpr int kSamBuckets = 7; // {4, 8, 16, 24, 32, 48, 64}
    cudaGraphExec_t g_sam_greedy_exec_[kSamBuckets]{};
    cudaGraphExec_t g_sam_sample_exec_[kSamBuckets]{};

    struct ShortPfGraph {
        int             T           = 0;
        bool            want_logits = false;
        bool            greedy      = true;
        cudaGraphExec_t exec        = nullptr;
    };
    std::vector<ShortPfGraph> short_pf_graphs_;
    uint32_t                  short_pf_seen_counts_[33]{};
    cudaGraphExec_t           g_vckpt_restore_exec_ = nullptr;

    // Live KV, 1-Slot VRAM Checkpoint & D3a-2 Multi-Branch Radix Prefix Pool (0 B idle VRAM)
    int                          cur_pos_            = 0;
    std::vector<int32_t>         live_tokens_;
    std::vector<int32_t>         vram_append_tokens_;
    bool                         live_valid_         = false;
    bool                         live_has_logits_    = false;
    bool                         live_has_next_tok_  = false;
    int32_t                      live_next_tok_      = 0;
    FnVramCheckpoint             vram_ckpt_;
    bool                         vram_ckpt_released_for_batch_ = false;
    RadixPrefixPool<FnPrefixSnapshot>         prefix_pool_{1};
    RadixPrefixPool<FnPrefixSnapshot>::NodeId snap_in_flight_node_ = RadixPrefixPool<FnPrefixSnapshot>::kInvalidNode;
    std::vector<FnPinnedBuf>     snap_free_pool_;
    bool                         snap_in_flight_     = false;
    std::vector<int32_t>         deferred_snap_tokens_;
    bool                         has_deferred_snap_  = false;

    // Phase 4b Continuous Batching (`c=2..64`) — Contiguous Solo Slab, VMM Pools, 2-Segment Graphs & Promotion
    int                          max_batch_cap_            = 2048;
    uint8_t*                     solo_recurrent_slab_base_ = nullptr;
    float*                       d_solo_idx_k_raw_rem_     = nullptr;
    FnSoloRecurrentSlabInfo      solo_slab_info_{};
    bool                         batch_state_fp16_         = false;
    size_t                       batch_slot_slab_bytes_    = 0;

    // Zero-byte aliases inside `d_phase_scratch_` (0 B extra VRAM!)
    void*                        d_batch_qsa_split_ws_     = nullptr;
    size_t                       batch_qsa_split_ws_bytes_ = 0;
    __nv_bfloat16*               d_batch_x_emit_hc4_       = nullptr;
    float*                       d_batch_samp_blk_val_     = nullptr;
    int32_t*                     d_batch_samp_blk_idx_     = nullptr;

    // Lazy Track D5 GPU Top-K Logprobs scratch (0 B idle when logprobs == false!)
    static constexpr int kGpuLogprobsMaxRows = 64;
    GpuTokenLogprobPod* d_lp_out_             = nullptr;
    GpuTokenLogprobPod* h_lp_out_pinned_      = nullptr;
    int32_t*            d_lp_row_idx_         = nullptr;
    int32_t*            h_lp_row_idx_pinned_  = nullptr;
    int32_t*            d_lp_chosen_          = nullptr;
    int32_t*            h_lp_chosen_pinned_   = nullptr;
    int32_t*            d_lp_top_ks_          = nullptr;
    int32_t*            h_lp_top_ks_pinned_   = nullptr;
    float*              d_lp_raw_logits_      = nullptr;
    int                 d_lp_raw_logits_rows_ = 0;

    // Lazy Track D5 TVD=0 JSON Schema FSM GPU mask runtime (0 B idle when response_format == Text!)
    FsmVocabCache       fsm_vcache_;
    FsmGpuMaskBuffer    fsm_mask_buf_;

    // Slimmed lazy batch-only scratch (`< 600 KiB` device VRAM)
    bool                                         batch_scratch_initialized_      = false;
    bool                                         batch_pen_device_zeroed_        = true;
    fn_batch::FlashNextBatchStepMetaDevice*      d_batch_meta_                   = nullptr;
    fn_batch::FlashNextBatchStepMetaDevice*      h_batch_meta_pinned_            = nullptr;
    fn_batch::FlashNextBatchSampleParamsDevice*  d_batch_sp_                     = nullptr;
    fn_batch::FlashNextBatchSampleParamsDevice*  h_batch_sp_pinned_              = nullptr;
    int32_t*                                     h_batch_tok_in_pinned_          = nullptr;
    int32_t*                                     h_batch_out_tok_mapped_         = nullptr;
    int32_t*                                     d_batch_out_tok_mapped_         = nullptr;
    fn_batch::FlashNextSparsePenaltyEntry*       d_batch_pen_entries_            = nullptr;
    fn_batch::FlashNextSparsePenaltyEntry*       h_batch_pen_entries_pinned_     = nullptr;
    fn_batch::FlashNextSparsePenaltyEntry*       d_batch_pen_overflow_           = nullptr;
    size_t                                       d_batch_pen_overflow_cap_       = 0;
    int32_t*                                     d_batch_pen_row_offsets_        = nullptr;
    int32_t*                                     h_batch_pen_row_offsets_pinned_ = nullptr;
    int32_t*                                     d_batch_pen_use_pen_            = nullptr;
    int32_t*                                     h_batch_pen_use_pen_pinned_     = nullptr;
    fn_batch::FlashNextSoloQsaLayerSrc*          d_batch_solo_qsa_srcs_          = nullptr;
    size_t                                       d_batch_solo_qsa_srcs_cap_      = 0;
    std::vector<uint64_t>                        h_batch_ple_row_ids_;

    // 2-Segment Bucketed Decode CUDA Graphs (`pre_ple` = Embed+L0, `post_ple` = L1..47+Head)
    std::array<cudaGraphExec_t, fn_batch::kFnBatchNumBuckets> g_batch_dec_pre_ple_{};
    std::array<cudaGraphExec_t, fn_batch::kFnBatchNumBuckets> g_batch_dec_post_ple_{};
    // Track D3b Follow-Up A1: Graphed Batched-Spec Draft & 2-Segment Verify (cap 64 each)
    std::unordered_map<uint32_t, cudaGraphExec_t> g_batch_draft_;
    void* const* batch_draft_graph_slab_ptrs_ = nullptr;
    int          batch_draft_graph_rcap_      = 0;
    int          batch_draft_graph_win_       = 0;
    std::unordered_map<uint32_t, cudaGraphExec_t> g_batch_spec_pre_ple_;
    std::unordered_map<uint32_t, cudaGraphExec_t> g_batch_spec_post_ple_;
    __nv_bfloat16* batch_spec_graph_tap_buf_  = nullptr;
    float*         batch_spec_graph_idx_raw_  = nullptr;
    uint8_t*     batch_graph_kv_pool_base_ = nullptr;
    int32_t*     batch_graph_block_tables_ = nullptr;
    int32_t      batch_graph_max_slots_    = 0;
    int32_t      batch_graph_bt_stride_    = 0;
    void* const* batch_graph_slab_ptrs_    = nullptr;
    const void*  batch_graph_cold_kv_v2_   = nullptr;

    // VMM Paged K4V4 Pool, Lazy Slot State Slab & Per-Slot Batch State
    size_t                                                              total_vram_bytes_           = 0;
    size_t                                                              static_vram_base_bytes_     = 0;
    size_t                                                              batch_vram_budget_bytes_    = 0;
    int                                                                 batch_max_slots_hw_         = 1;
    int                                                                 batch_max_slots_configured_ = 1;
    bool                                                                batch_ready_                = false;
    bool                                                                state_slab_ptrs_dirty_      = false;
    fn_batch::FlashNextBatchStateSlabDesc                               slab_desc_{};
    BatchCapabilities                                                   batch_caps_{};
    VmmPagedBlockPool                                                   qsa_kv_pool_{};
    LazySlotStateSlab                                                   state_slab_{};
    std::array<FnBatchSlotState, fn_batch::kFnBatchMaxSlots>            batch_slots_{};
    std::array<fn_launch::PleNgramHistoryPod, fn_batch::kFnBatchMaxSlots> slot_ple_histories_{};
    int                                                                 last_batch_stride_B_        = -1;
    std::array<int32_t, fn_batch::kFnBatchMaxSlots>                     last_batch_stride_slots_{};
    std::array<int32_t, fn_batch::kFnBatchMaxSlots>                     last_batch_stride_pos_{};

    // PR #39 Batched DFlash-2 Speculation (`c = 2..8`, 0 B idle / c=1 / c>8)
    LazySlotStateSlab                                                   draft_kv_slab_{};
    bool                                                                draft_kv_slab_ptrs_dirty_ = false;
    int                                                                 batch_draft_win_          = 1024;
    int                                                                 batch_draft_rcap_         = 1040;
    fn_batch::FlashNextDFlash2IngestDesc                                batch_ingest_desc_{};
    fn_batch::FlashNextBatchIdxCommitDesc                               qsa_idx_commit_desc_{};
    std::unique_ptr<StaticVramArena>                                    batch_spec_arena_;
    size_t                                                              batch_spec_arena_bytes_   = 0;
    __nv_bfloat16*                                                      d_bspec_tap_buf_          = nullptr;
    __nv_bfloat16*                                                      d_bspec_tap_compact_      = nullptr;
    __nv_bfloat16*                                                      d_bspec_ctx_proj_         = nullptr;
    __nv_bfloat16*                                                      d_bspec_ctx_kv_           = nullptr;
    float*                                                              d_bspec_idx_k_raw_spec_   = nullptr;
    int32_t*                                                            d_bspec_in_tok_           = nullptr;
    int32_t*                                                            d_bspec_abs_pos_          = nullptr;
    int32_t*                                                            d_bspec_out_tok_          = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_h_          = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_norm_       = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_delta_      = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_conv_out_   = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_qkv_        = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_q_          = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_k_          = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_v_          = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_attn_out_   = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_sub_out_    = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_gu_         = nullptr;
    __nv_bfloat16*                                                      d_bspec_draft_act_        = nullptr;
    __nv_bfloat16*                                                      d_bspec_sel_z_            = nullptr;
    float*                                                              d_bspec_sel_blk_val_      = nullptr;
    int32_t*                                                            d_bspec_sel_blk_idx_      = nullptr;
    float*                                                              d_bspec_sel_cand_unary_   = nullptr;
    int32_t*                                                            d_bspec_sel_cand_ids_     = nullptr;
    fn_batch::FlashNextBatchSpecMetaDevice*                             d_bspec_meta_             = nullptr;
    fn_batch::FlashNextBatchSpecMetaDevice*                             h_bspec_meta_pinned_      = nullptr;
    int32_t*                                                            h_bspec_draft_toks_pinned_= nullptr;

    // Host-pinned GDN+PLE+idx_k_raw CoW prefix cache (reusable pinned pool, synced before recycling!)
    size_t                                            max_cow_gdn_bytes_   = 0;
    size_t                                            batch_cow_gdn_bytes_ = 0;
    uint64_t                                          batch_cow_gdn_tick_  = 0;
    std::unordered_map<uint64_t, FnBatchCowGdnEntry>  batch_cow_gdn_cache_;
    std::vector<FnPinnedBuf>                          batch_cow_pinned_pool_;

    // Solo -> Batch Mid-Generation Promotion Handoff State
    std::atomic<bool>                          solo_promote_requested_{false};
    bool                                       solo_promoted_pending_ = false;
    SoloPromoteHandoff                         pending_solo_handoff_{};
    fn_launch::PleNgramHistoryPod              pending_solo_ple_history_{};
    fn_batch::FlashNextBatchSampleParamsDevice pending_solo_sp_{};
    bool                                       pending_solo_use_pen_ = false;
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
    PendingSoloThinkState                      pending_solo_think_{};
    std::map<int32_t, int32_t>                 pending_solo_pen_counts_;
    static bool tree_geom_can_short(int S, int B_verify, int max_depth, int max_fanout) noexcept {
        const int B_eff = (B_verify < 1) ? 1 : ((B_verify > 32) ? 32 : B_verify);
        int D_eff = (max_depth > 0 && max_depth < S) ? max_depth : S;
        if (D_eff > B_eff - 1) D_eff = B_eff - 1;
        if (D_eff < 0) D_eff = 0;
        int W_eff = (max_fanout > 0) ? max_fanout : 6;
        if (W_eff > 8) W_eff = 8;
        int64_t cap = 1;
        int64_t lvl = 1;
        for (int d = 0; d < D_eff && cap < B_eff; ++d) {
            lvl *= W_eff;
            cap += lvl;
        }
        return cap < B_eff;
    }

    static fn_launch::DFlash2TreeDedcParamsPod build_dflash_tree_dedc_params(
        int B_verify, bool is_greedy = false
    ) noexcept {
        fn_launch::DFlash2TreeDedcParamsPod p{};
        if (!fn_env_bool("OPTC_DFLASH_TREE_DEDC", true) || B_verify <= 2) return p;
        if (is_greedy && !fn_dedc_greedy_enabled()) return p;
        int32_t min_nodes = 3;
        {
            int32_t parsed = 0;
            if (optc::tier_c::detail::parse_env_int32_strict("OPTC_DFLASH_TREE_DEDC_MIN_NODES", parsed)) {
                min_nodes = parsed;
            }
        }
        if (min_nodes < 2) min_nodes = 2;
        if (min_nodes > B_verify) min_nodes = B_verify;
        // Wave F5-D1: Flash-Next 125B calibrated defaults (c0=6.0 ms fixed floor, slope=0.25 ms/node sampled)
        float c0_ms = 6.0f;
        {
            float parsed = 0.0f;
            if (optc::tier_c::detail::parse_env_float_strict("OPTC_DFLASH_TREE_DEDC_C0_MS", parsed) && parsed > 0.0f) {
                c0_ms = parsed;
            }
        }
        float slope_ms = 0.25f;
        {
            float parsed = 0.0f;
            if (optc::tier_c::detail::parse_env_float_strict("OPTC_DFLASH_TREE_DEDC_SLOPE_MS", parsed) && parsed > 0.0f) {
                slope_ms = parsed;
            }
        }
        float margin = 0.02f;
        {
            float parsed = 0.0f;
            if (optc::tier_c::detail::parse_env_float_strict("OPTC_DFLASH_TREE_DEDC_MARGIN", parsed) && parsed >= 0.0f) {
                margin = parsed;
            }
        }
        p.min_nodes    = min_nodes;
        p.c0_ms        = c0_ms;
        p.slope_ms     = slope_ms;
        p.margin_scale = 1.0f + margin;
        return p;
    }

    static fn_launch::MoeRouterPrunePod parse_moe_prune_from_env() noexcept {
        const auto cfg = optc::tier_c::moe_router_prune_config_from_env();
        fn_launch::MoeRouterPrunePod p{};
        p.topp      = cfg.topp;
        p.min_rel_w = cfg.min_rel_w;
        p.min_k     = cfg.min_k;
        p.min_t     = cfg.min_t;
        return p;
    }

    void flush_router_telemetry_locked() noexcept {
        if (d_sticky_accum_ == nullptr) return;
        fn_launch::Exl3StickyRouterAccumPod h_acc{};
        if (cudaStreamSynchronize(st_main_) != cudaSuccess) return;
        if (cudaMemcpy(&h_acc, d_sticky_accum_, sizeof(h_acc), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        {
            std::lock_guard<std::mutex> rlk(router_tel_mu_);
            last_router_tel_ = h_acc;
        }
        if (h_acc.sample_count > 0) {
            const double mean_t = static_cast<double>(h_acc.sum_tokens) / static_cast<double>(h_acc.sample_count);
            const double mean_u = static_cast<double>(h_acc.sum_unique_experts) / static_cast<double>(h_acc.sample_count);
            const double k_eff  = (h_acc.sum_tokens > 0)
                ? (static_cast<double>(h_acc.sum_active_slots) / static_cast<double>(h_acc.sum_tokens)) : 0.0;
            const double pruned_pct = (h_acc.sum_nominal_slots > 0)
                ? (100.0 * (1.0 - static_cast<double>(h_acc.sum_active_slots) / static_cast<double>(h_acc.sum_nominal_slots))) : 0.0;
            const double jacc  = h_acc.sum_jaccard / static_cast<double>(h_acc.sample_count);
            const double hbm_r = h_acc.sum_hbm_ratio / static_cast<double>(h_acc.sample_count);
            std::fprintf(stderr,
                "[OPTC-ROUTER-TEL] samples=%llu mean_T=%.2f mean_U=%.2f k_eff=%.2f/%d pruned=%.1f%% jaccard=%.3f hbm_ratio=%.3f\n",
                static_cast<unsigned long long>(h_acc.sample_count),
                mean_t, mean_u, k_eff, top_k_, pruned_pct, jacc, hbm_r);
        }
    }

    void upload_batch_tl_row_scales_locked(const int32_t* row_to_slot, int n_rows) {
        if (!tl_loaded_ || !d_tl_batch_row_scales_ || !h_tl_batch_row_scales_pinned_ || n_rows <= 0) return;
        const int clamped = (std::min)(n_rows, fn_batch::kFnBatchMaxTokBudget);
        for (int r = 0; r < clamped; ++r) {
            const int32_t rsid = row_to_slot[r];
            h_tl_batch_row_scales_pinned_[r] = (rsid >= 0 && rsid < batch_max_slots_configured_)
                ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
        }
        OPTC_CK(cudaMemcpyAsync(
            d_tl_batch_row_scales_, h_tl_batch_row_scales_pinned_,
            static_cast<size_t>(clamped) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
    }

    void load_thinkingless_adapter_locked() {
        ThinkinglessEffortGate g = ThinkinglessEffortGate::High;
        if (!parse_thinkingless_effort_gate(cfg_.thinkingless_effort_gate, g) ||
            g == ThinkinglessEffortGate::Off) {
            throw std::invalid_argument(
                "FlashNextRunner: invalid --thinkingless-effort-gate '" + cfg_.thinkingless_effort_gate + "'");
        }
        ThinkinglessAdapter adapter;
        std::string err;
        auto dim_resolver = [&](int layer_id, ThinkinglessTargetKind target, int& in_dim, int& out_dim) -> bool {
            if (layer_id < 0 || layer_id >= n_layers_) return false;
            const FlashNextLayerW& L = layers_[static_cast<size_t>(layer_id)];
            switch (target) {
                case ThinkinglessTargetKind::AttnOProj:
                    in_dim  = L.is_qsa ? (qsa_hq_ * qsa_d_) : gdn_c_z_;
                    out_dim = H_;
                    return true;
                case ThinkinglessTargetKind::AttnGateProj:
                    in_dim  = H_;
                    out_dim = L.is_qsa ? (qsa_hq_ * qsa_d_) : gdn_c_z_;
                    return true;
                case ThinkinglessTargetKind::AttnResidual:
                    in_dim  = H_;
                    out_dim = H_;
                    return true;
            }
            return false;
        };
        if (!load_thinkingless_adapter_safetensors(cfg_.thinkingless_path, n_layers_, dim_resolver, adapter, err)) {
            throw std::invalid_argument("FlashNextRunner: " + err);
        }

        auto align4 = [](size_t n) noexcept -> size_t { return (n + 3ULL) & ~3ULL; };
        size_t total_floats = 0;
        for (const auto& e : adapter.entries) {
            if ((e.in_dim & 7) != 0 || (e.out_dim & 7) != 0) {
                throw std::invalid_argument(
                    "FlashNextRunner: thinkingless adapter dimensions must be multiples of 8 (got in=" +
                    std::to_string(e.in_dim) + ", out=" + std::to_string(e.out_dim) + ")");
            }
            if (e.target == ThinkinglessTargetKind::AttnGateProj &&
                layers_[static_cast<size_t>(e.layer_id)].is_qsa && (qsa_d_ & 7) != 0) {
                throw std::invalid_argument(
                    "FlashNextRunner: QSA head_dim must be a multiple of 8 for thinkingless gate steering");
            }
            total_floats += align4(static_cast<size_t>(e.in_dim)) + align4(static_cast<size_t>(e.out_dim));
        }
        std::vector<float> h_flat(total_floats, 0.0f);
        {
            size_t write_cur = 0;
            for (const auto& e : adapter.entries) {
                std::memcpy(h_flat.data() + write_cur, e.a_vec.data(), static_cast<size_t>(e.in_dim) * sizeof(float));
                write_cur += align4(static_cast<size_t>(e.in_dim));
                std::memcpy(h_flat.data() + write_cur, e.b_vec.data(), static_cast<size_t>(e.out_dim) * sizeof(float));
                write_cur += align4(static_cast<size_t>(e.out_dim));
            }
        }

        OPTC_CK(cudaMalloc(&d_tl_vecs_, total_floats * sizeof(float)));
        OPTC_CK(cudaMemcpyAsync(d_tl_vecs_, h_flat.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMalloc(&d_tl_solo_scale_, sizeof(float)));
        OPTC_CK(cudaMemsetAsync(d_tl_solo_scale_, 0, sizeof(float), st_main_));
        OPTC_CK(cudaMalloc(&d_tl_batch_row_scales_, static_cast<size_t>(fn_batch::kFnBatchMaxTokBudget) * sizeof(float)));
        OPTC_CK(cudaMemsetAsync(d_tl_batch_row_scales_, 0, static_cast<size_t>(fn_batch::kFnBatchMaxTokBudget) * sizeof(float), st_main_));
        OPTC_CK(cudaHostAlloc(&h_tl_batch_row_scales_pinned_, static_cast<size_t>(fn_batch::kFnBatchMaxTokBudget) * sizeof(float), cudaHostAllocDefault));
        std::memset(h_tl_batch_row_scales_pinned_, 0, static_cast<size_t>(fn_batch::kFnBatchMaxTokBudget) * sizeof(float));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        size_t cursor = 0;
        for (const auto& e : adapter.entries) {
            FlashNextLayerW& L = layers_[static_cast<size_t>(e.layer_id)];
            const float* a_ptr = d_tl_vecs_ + cursor;
            cursor += align4(static_cast<size_t>(e.in_dim));
            const float* b_ptr = d_tl_vecs_ + cursor;
            cursor += align4(static_cast<size_t>(e.out_dim));
            switch (e.target) {
                case ThinkinglessTargetKind::AttnOProj:    L.tl_a_o    = a_ptr; L.tl_b_o    = b_ptr; break;
                case ThinkinglessTargetKind::AttnGateProj: L.tl_a_gate = a_ptr; L.tl_b_gate = b_ptr; break;
                case ThinkinglessTargetKind::AttnResidual: L.tl_a_res  = a_ptr; L.tl_b_res  = b_ptr; break;
            }
        }

        tl_loaded_        = true;
        tl_fingerprint_   = adapter.fingerprint;
        tl_default_scale_ = canonicalize_thinkingless_scale(cfg_.thinkingless_scale);
        tl_gate_          = g;
        tl_entry_count_   = adapter.entries.size();
        std::printf("[FLASH-NEXT] Thinkingless Rank-1 Steering ACTIVE: %zu target(s) (%.1f KiB VRAM), default_scale=%.3f, gate=%s, fp=%016llx\n",
                    tl_entry_count_,
                    static_cast<double>(total_floats * sizeof(float)) / 1024.0,
                    static_cast<double>(tl_default_scale_),
                    thinkingless_effort_gate_name(tl_gate_),
                    static_cast<unsigned long long>(tl_fingerprint_));
    }

    std::string resolve_tiered_opme_path() const {
        if (auto it = cfg_.sections.find("moe_pack"); it != cfg_.sections.end() && !it->second.empty()) {
            return it->second;
        }
        if (const char* env_p = std::getenv("OPTC_FN_OPME_PATH"); env_p && *env_p) {
            return std::string(env_p);
        }
        std::filesystem::path mp(cfg_.model_path);
        if (!meta_.tiered_opme_file.empty()) {
            std::filesystem::path declared = mp.parent_path() / meta_.tiered_opme_file;
            if (std::filesystem::exists(declared)) return declared.string();
        }
        std::filesystem::path sib = mp;
        sib.replace_extension(".opme");
        if (std::filesystem::exists(sib)) return sib.string();
        std::filesystem::path alt = mp.parent_path() / (mp.stem().string() + "-experts.opme");
        if (std::filesystem::exists(alt)) return alt.string();
        throw std::runtime_error(
            "FlashNextRunner: .jane omits VRAM routed experts (tiered mode) but companion .opme pack not found "
            "(expected '" + sib.string() + "' or --section moe_pack=<path> or OPTC_FN_OPME_PATH)");
    }

    // M5 2-Tier VRAM+RAM EXL3 Routed Expert Subsystem (active when .jane delegates routed experts to .opme)
    bool                                        tiered_moe_enabled_ = false;
    std::unique_ptr<fn_tiered::FnTieredExl3Moe> tiered_moe_;

    // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering
    bool                   tl_loaded_                    = false;
    uint64_t               tl_fingerprint_               = 0ULL;
    float                  tl_default_scale_             = 1.0f;
    ThinkinglessEffortGate tl_gate_                      = ThinkinglessEffortGate::High;
    size_t                 tl_entry_count_               = 0;
    float                  solo_tl_scale_                = 0.0f;
    uint64_t               live_steering_salt_           = 0ULL;
    uint64_t               vram_append_steering_salt_    = 0ULL;
    float*                 d_tl_vecs_                    = nullptr;
    float*                 d_tl_solo_scale_              = nullptr;
    float*                 d_tl_batch_row_scales_        = nullptr;
    float*                 h_tl_batch_row_scales_pinned_ = nullptr;

    HydraEagleArchCRuntime                     hydra_;
    bool                                       hydra_enabled_ = false;
    fn_launch::MoeRouterPrunePod               moe_prune_cfg_{};
    bool                                       sticky_router_tel_enabled_ = false;
    bool                                       sticky_router_tel_per_req_ = true;
    fn_launch::Exl3StickyRouterAccumPod*       d_sticky_accum_            = nullptr;
    mutable std::mutex                         router_tel_mu_;
    fn_launch::Exl3StickyRouterAccumPod        last_router_tel_{};

    // Opt-in Prefill-Only Adaptive Sparse-MoE state
    optc::tier_c::SparsePrefillMoeConfig       sparse_pp_cfg_{};
    float*                                     d_sparse_beta_score_       = nullptr;
    float*                                     d_sparse_beta_sum_         = nullptr;
    int                                        sparse_beta_cap_           = 0;
    int                                        active_prefill_prompt_len_ = 0;
    fn_launch::SparsePrefillStatsAccumPod*     d_sparse_pp_stats_         = nullptr;

    struct ActivePrefillLenGuard {
        FlashNextRunner* r = nullptr;
        int prev_len       = 0;
        ActivePrefillLenGuard(FlashNextRunner* runner, int total_len) noexcept : r(runner) {
            if (r != nullptr) {
                prev_len = r->active_prefill_prompt_len_;
                r->active_prefill_prompt_len_ = total_len;
            }
        }
        ActivePrefillLenGuard(const ActivePrefillLenGuard&) = delete;
        ActivePrefillLenGuard& operator=(const ActivePrefillLenGuard&) = delete;
        ActivePrefillLenGuard(ActivePrefillLenGuard&&) = delete;
        ActivePrefillLenGuard& operator=(ActivePrefillLenGuard&&) = delete;
        ~ActivePrefillLenGuard() noexcept {
            if (r != nullptr) r->active_prefill_prompt_len_ = prev_len;
        }
    };

    void ensure_sparse_beta_buf(int T) {
        if (T <= sparse_beta_cap_ && d_sparse_beta_score_ != nullptr && d_sparse_beta_sum_ != nullptr) return;
        if (st_main_ != nullptr && (d_sparse_beta_score_ != nullptr || d_sparse_beta_sum_ != nullptr)) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        if (d_sparse_beta_score_ != nullptr) { cudaFree(d_sparse_beta_score_); d_sparse_beta_score_ = nullptr; }
        if (d_sparse_beta_sum_ != nullptr)   { cudaFree(d_sparse_beta_sum_);   d_sparse_beta_sum_   = nullptr; }
        sparse_beta_cap_ = 0;
        OPTC_CK(cudaMalloc(&d_sparse_beta_score_, static_cast<size_t>(T) * sizeof(float)));
        OPTC_CK(cudaMalloc(&d_sparse_beta_sum_, sizeof(float)));
        sparse_beta_cap_ = T;
    }

    void log_sparse_pp_stats_if_enabled() {
        if (d_sparse_pp_stats_ == nullptr) return;
        fn_launch::SparsePrefillStatsAccumPod st{};
        OPTC_CK(cudaStreamSynchronize(st_main_));
        OPTC_CK(cudaMemcpy(&st, d_sparse_pp_stats_, sizeof(st), cudaMemcpyDeviceToHost));
        if (st.invocations > 0 && st.sum_nominal_slots > 0) {
            const double keep_ratio = static_cast<double>(st.sum_active_slots) / static_cast<double>(st.sum_nominal_slots);
            const double k_eff      = (st.sum_total_tokens > 0)
                ? (static_cast<double>(st.sum_active_slots) / static_cast<double>(st.sum_total_tokens))
                : 0.0;
            fprintf(stderr,
                    "[SPARSE-PP] flash_next: layers_inv=%llu total_tok=%llu bulk_tok=%llu active_slots=%llu/%llu (keep=%.2f%%, pruned=%.2f%%, K_eff=%.3f)\n",
                    static_cast<unsigned long long>(st.invocations),
                    static_cast<unsigned long long>(st.sum_total_tokens),
                    static_cast<unsigned long long>(st.sum_bulk_tokens),
                    static_cast<unsigned long long>(st.sum_active_slots),
                    static_cast<unsigned long long>(st.sum_nominal_slots),
                    keep_ratio * 100.0, (1.0 - keep_ratio) * 100.0, k_eff);
            fflush(stderr);
        }
        OPTC_CK(cudaMemsetAsync(d_sparse_pp_stats_, 0, sizeof(fn_launch::SparsePrefillStatsAccumPod), st_main_));
    }
};

} // namespace

std::unique_ptr<IModelRunner> create_flash_next_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta
) {
    return std::make_unique<FlashNextRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

// Static factory registration for `ArchFamily::FLASH_NEXT_EXL3`
static FlashNextRunnerRegistrar g_flash_next_runner_registrar(&create_flash_next_runner);

} // namespace optc
