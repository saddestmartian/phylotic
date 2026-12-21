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
#include "optc/disk_kv_cache.hpp"

#include "flash_next_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
#include <type_traits>
#include <vector>

#ifdef _WIN32
#include <emmintrin.h>
#define FN_CPU_PAUSE() _mm_pause()
#else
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

static inline int fn_prefill_chunk_default() noexcept {
    const int v = fn_env_int("OPTC_FLASH_NEXT_PREFILL_CHUNK", 2048);
    return (std::max)(64, (std::min)(v, 2048));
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

static inline bool fn_dsa_graph_if_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_IDX_GRAPH_IF", true);
}

static inline bool fn_fused_moe_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_FUSED_MOE", true);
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
    return (std::max)(0, fn_env_int("OPTC_FLASH_NEXT_GDN_COMMIT_CTAS", 64));
}

static inline bool fn_prewarm_graphs_enabled() noexcept {
    return fn_env_bool("OPTC_FLASH_NEXT_PREWARM_GRAPHS", true);
}

static inline bool fn_vmm_kv_enabled() noexcept {
    return fn_env_bool("OPTC_VMM_KV", true);
}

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
};

struct PendingIdxIfCapture {
    int         layer_idx = 0;
    cudaGraph_t body_graph = nullptr;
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

struct FnPrefixSnapshot {
    std::vector<int32_t> tokens;
    int                  prefix_len = 0;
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

        // Context, Rolling Tail, Prefill chunk, SessionSam config
        const int default_ctx = (meta_.default_max_ctx > 0) ? meta_.default_max_ctx : 262144;
        max_ctx_ = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : default_ctx;
        if (max_ctx_ < 128) max_ctx_ = 128;
        num_kv_pages_   = (max_ctx_ + 511) / 512;
        tail_pages_     = fn_tail_pages_default();
        max_idx_blocks_ = (max_ctx_ + 3) / 4;
        raw_ring_cap_   = 4096; // Power of 2 >= prefill_chunk_ + 64 (saves 1.5 GiB VRAM!)
        raw_ring_mask_  = raw_ring_cap_ - 1;

        prefill_chunk_ = (cfg_.prefill_chunk_override > 0)
            ? (std::max)(32, (std::min)(cfg_.prefill_chunk_override, 2048))
            : fn_prefill_chunk_default();
        if (prefill_chunk_ > max_ctx_) prefill_chunk_ = max_ctx_;

        sam_enabled_   = !cfg_.no_sam && fn_env_bool("OPTC_FLASH_NEXT_SAM", true);
        const int env_sam_k = fn_env_int("OPTC_FLASH_NEXT_SAM_MAX_K", 63);
        sam_max_k_     = cfg_.sam_max_k_explicit
            ? (std::max)(1, (std::min)(cfg_.sam_max_k, 63))
            : (cfg_.sam_k_explicit ? (std::max)(1, (std::min)(cfg_.sam_k, 63))
                                   : (std::max)(1, (std::min)(env_sam_k, 63)));
        sam_min_match_ = cfg_.sam_min_match_explicit ? cfg_.sam_min_match : 6;
        vmm_kv_enabled_ = fn_vmm_kv_enabled();

        // 2) Open .jane (+ optional DFlash-2 .jane) & launch overlapped Win32 Direct IOCP pre-read!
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

        // 3) Auto-discover & open ng3 PLE Direct-NVMe CLOCK store (strictly <= 2.0 GiB default!)
        //    Runs while NVMe IOCP pre-read is already in flight!
        open_ple_store_from_config(target_rd.metadata_json());

        // 4) Initialize CUDA context, streams & events
        cudaDeviceProp prop{};
        OPTC_CK(cudaGetDeviceProperties(&prop, 0));
        gpu_name_ = prop.name;
        OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_shared_, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_ple_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_snap_,   cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_done_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ple_ready_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_mlp_fork_,    cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_shared_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_join_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_start_,  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_p1_,     cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_all_,    cudaEventDisableTiming));

        // 5) Allocate weight arenas + bind pointers + stream weights overlapped with runtime arena!
#if defined(_WIN32)
        if (use_fast_boot) {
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
            fn_launch::fast_boot_start_streaming_async(fast_loader.get(), d_dsts.data(), d_dsts.size());

            allocate_runtime_arena();
            allocate_mapped_io();
        } else
#endif
        {
            load_target_weights(target_rd, nullptr, 0ULL);
            if (draft_rd) {
                load_drafter_weights(*draft_rd, nullptr, 0ULL);
            }
            allocate_runtime_arena();
            allocate_mapped_io();
        }

        // 6) Finish tokenizer load (overlapped!)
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

#if defined(_WIN32)
        if (use_fast_boot) {
            fn_launch::fast_boot_wait_streaming(fast_loader.get());
        }
#endif

        reset_live_state_locked();
        allocate_vram_checkpoint();
        preallocate_snapshot_pool();
        OPTC_CK(cudaStreamSynchronize(st_main_));

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave F2: Pre-warm bucketed greedy SAM / Warm-Suffix graphs (`T={8,16,32,64}`) & VRAM-ckpt restore graph
        // on real models (`V >= 4096`) so first Cold/Warm prefill & SAM burst pay 0 ms `cudaGraphInstantiate` stall!
        if (fn_prewarm_graphs_enabled() && V_ >= 4096 && use_fast_ops_) {
            if (vram_ckpt_.allocated) {
                ensure_vckpt_restore_graph();
            }
            if (fn_sam_graphs_enabled()) {
                for (int b = 0; b < kSamBuckets; ++b) {
                    (void)ensure_sam_graph(b, /*greedy=*/true);
                }
            }
        }
#endif

        // 6b) Start lightweight non-blocking PLE vocab unigram pre-warm (strictly <= ple_cache_bytes_!)
        start_ple_background_warm();

        auto t_boot1 = std::chrono::steady_clock::now();
        boot_ms_ = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

        // 7) Initialize Online Bayesian Speculation Controller & Persistent NVMe Disk KV Cache
        init_bayesian_spec_controller();

        // 8) Populate RunnerInfo
        const bool ple_ram = ple_loaded_ && fn_launch::ple_store_is_ram_resident(ple_store_.get());
        info_.model_id      = cfg_.model_id_override.empty() ? shape_.name : cfg_.model_id_override;
        info_.arch_family   = "flash_next_exl3";
        info_.max_context   = max_ctx_;
        info_.vocab_size    = V_;
        info_.is_gpu_engine = true;
        info_.gpu_label     = gpu_name_;
        info_.kv_label      = std::string(vmm_kv_active_any() ? "VMM-Lazy K4V4 + FP16 Rolling Tail (" : "K4V4 + FP16 Rolling Tail (") +
                              std::to_string(tail_pages_ * 512) +
                              "t) + 36L GDN + " +
                              (ple_ram ? "RAM-Resident PLE (" : "Direct-NVMe PLE (") +
                              std::to_string(ple_cache_bytes_ >> 20) +
                              (ple_ram ? " MiB RAM)" : " MiB CLOCK)");
        info_.drafter_label = drafter_enabled_
            ? ((use_tree_dflash_ ? "DFlash-2 Tree (" : "DFlash-2 Linear (") +
               std::to_string(dflash_cfg_.n_layers) + "L, B=" +
               std::to_string(use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) +
               (sam_enabled_ ? (" + SAM K=" + std::to_string(sam_max_k_)) : "") +
               (bayesian_spec_.config().bayesian_enabled ? " + Bayes" : "") + ")")
            : (sam_enabled_ ? ("SessionSam K=" + std::to_string(sam_max_k_)) : "OFF");

        init_disk_kv_cache();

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
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (ple_store_) {
            fn_launch::ple_store_stop(ple_store_.get());
            ple_prefetcher_running_ = false;
        }
        auto destroy_ge = [](cudaGraphExec_t& e, cudaGraph_t& g) {
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
            if (g) { cudaGraphDestroy(g); g = nullptr; }
        };
        destroy_ge(g_dec_greedy_exec_, g_dec_greedy_);
        destroy_ge(g_dec_sample_exec_, g_dec_sample_);
        destroy_ge(g_while_greedy_exec_, g_while_greedy_);
        destroy_ge(g_while_sample_exec_, g_while_sample_);
        destroy_ge(g_spec_greedy_exec_, g_spec_greedy_);
        destroy_ge(g_spec_sample_exec_, g_spec_sample_);
        destroy_ge(g_spec_while_greedy_exec_, g_spec_while_greedy_);
        destroy_ge(g_spec_while_sample_exec_, g_spec_while_sample_);
        for (int b = 0; b < kSamBuckets; ++b) {
            destroy_ge(g_sam_greedy_exec_[b], g_sam_greedy_[b]);
            destroy_ge(g_sam_sample_exec_[b], g_sam_sample_[b]);
        }
        for (auto& spg : short_pf_graphs_) {
            destroy_ge(spg.exec, spg.gr);
        }
        short_pf_graphs_.clear();
        destroy_ge(g_vckpt_restore_exec_, g_vckpt_restore_);

        prefix_snaps_.clear();
        snap_free_pool_.clear();
        vram_ckpt_.arena.reset();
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

        if (ev_snap_all_)    cudaEventDestroy(ev_snap_all_);
        if (ev_snap_p1_)     cudaEventDestroy(ev_snap_p1_);
        if (ev_snap_start_)  cudaEventDestroy(ev_snap_start_);
        if (ev_commit_join_) cudaEventDestroy(ev_commit_join_);
        if (ev_commit_fork_) cudaEventDestroy(ev_commit_fork_);
        if (ev_shared_done_) cudaEventDestroy(ev_shared_done_);
        if (ev_mlp_fork_)    cudaEventDestroy(ev_mlp_fork_);
        if (ev_ple_ready_)   cudaEventDestroy(ev_ple_ready_);
        if (ev_done_)        cudaEventDestroy(ev_done_);
        if (st_snap_)        cudaStreamDestroy(st_snap_);
        if (st_if_cap_)      cudaStreamDestroy(st_if_cap_);
        if (st_ple_)         cudaStreamDestroy(st_ple_);
        if (st_shared_)      cudaStreamDestroy(st_shared_);
        if (st_main_)        cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override { hooks_ = hooks; }

    std::string health_extra_json() const override {
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "\"solospec_lora\":false,\"solospec_mode\":\"off\",\"drafter_v3\":false,\"drafter_dmtp\":false,"
            "\"drafter_dflash2\":%s,\"drafter_arch\":\"%s\",\"spec_tree_size\":%d,\"sam_max_k\":%d,"
            "\"tail_pages\":%d,\"ple_cache_mb\":%zu,\"boot_ms\":%.1f,"
            "\"vmm_kv\":%s,\"spec_bayesian\":%s,\"sam_short_hit\":%s,\"disk_kv_cache\":%s",
            drafter_enabled_ ? "true" : "false",
            drafter_enabled_ ? "flash_next_dflash2" : "none",
            drafter_enabled_ ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size) : 1,
            sam_enabled_ ? sam_max_k_ : 0,
            tail_pages_,
            ple_cache_bytes_ >> 20,
            boot_ms_,
            vmm_kv_active_any() ? "true" : "false",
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
        const auto pstats = ple_loaded_ ? fn_launch::ple_store_stats(ple_store_.get()) : fn_launch::PleCacheStatsPod{};
        char buf[1280];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"boot_ms\":%.1f,"
            "\"ple_hit_rate\":%.4f,\"ple_cache_mib\":%.1f,"
            "\"vmm_kv\":%s,\"vmm_kv_committed_mib\":%.1f,\"vmm_kv_reserved_mib\":%.1f,"
            "\"spec_bayesian\":%s,\"sam_short_rounds\":%llu,\"sam_burst_rounds\":%llu,\"spec_while_hijacks\":%llu,"
            "\"disk_kv_enabled\":%s,\"disk_kv_writes\":%llu,\"disk_kv_hits\":%llu,\"disk_kv_warm_loads\":%llu",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            max_ctx_, used_mib, tot_mib, boot_ms_,
            pstats.hit_rate,
            static_cast<double>(pstats.cache_allocated_bytes) / 1048576.0,
            vmm_kv_active_any() ? "true" : "false",
            static_cast<double>(vmm_kv_committed_bytes()) / 1048576.0,
            static_cast<double>(vmm_kv_reserved_bytes()) / 1048576.0,
            bayesian_spec_.config().bayesian_enabled ? "true" : "false",
            static_cast<unsigned long long>(bayesian_sam_short_rounds_),
            static_cast<unsigned long long>(bayesian_sam_burst_rounds_),
            static_cast<unsigned long long>(bayesian_spec_while_hijacks_),
            disk_kv_cache_ ? "true" : "false",
            static_cast<unsigned long long>(disk_kv_writes_),
            static_cast<unsigned long long>(disk_kv_hits_),
            static_cast<unsigned long long>(disk_kv_warm_loads_));
        return std::string(buf);
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_pending_snapshot_locked();
        for (auto& s : prefix_snaps_) {
            if (s.buf.ptr) snap_free_pool_.push_back(std::move(s.buf));
        }
        prefix_snaps_.clear();
        prefix_snaps_bytes_ = 0;
        vram_ckpt_.valid = false;
        vram_ckpt_.tokens.clear();
        vram_append_tokens_.clear();
        live_tokens_.clear();
        live_valid_ = false;
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        session_sam_.reset();
        bayesian_spec_.reset();
        reset_live_state_locked();
        OPTC_CK(cudaStreamSynchronize(st_main_));
        trim_vmm_kv_to_initial_locked();
    }

    size_t flush_prefix_cache_to_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        size_t flushed = 0;
        for (auto& snap : prefix_snaps_) {
            if (snap.prefix_len <= 0 || !snap.buf.ptr) continue;
            if (snap.disk_persisted) {
                const std::string key = DiskKvCache::hash_tokens_hex(snap.tokens);
                std::error_code ec;
                if (std::filesystem::exists(disk_kv_cache_->entry_path(disk_kv_model_fp_, key), ec)) {
                    ++flushed;
                    continue;
                }
            }
            if (write_snapshot_to_disk_locked(snap)) {
                ++flushed;
            }
        }
        return flushed;
    }

    size_t warm_prefix_cache_from_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        const size_t max_ram = fn_snap_max_bytes();
        if (max_ram == 0) return 0;

        const auto entries = disk_kv_cache_->list_entries(disk_kv_model_fp_);
        size_t loaded = 0;
        for (const auto& meta : entries) {
            if (meta.kv_mode != disk_kv_mode_) continue;
            if (meta.token_count == 0 || meta.token_count > static_cast<uint64_t>(max_ctx_)) continue;
            const int plen = static_cast<int>(meta.token_count);
            const size_t need_b = compute_snapshot_layout(plen, nullptr);
            if (need_b == 0 || need_b > max_ram) continue;
            if (!prefix_snaps_.empty() && prefix_snaps_bytes_ + need_b > max_ram) break;

            std::vector<uint8_t> payload;
            uint64_t tok_cnt = 0;
            const DiskKvStatus st = disk_kv_cache_->get(
                disk_kv_model_fp_, meta.prefix_hash_hex, disk_kv_mode_, payload, &tok_cnt);
            if (st != DiskKvStatus::kOk) continue;

            FnPrefixSnapshot snap{};
            if (!deserialize_snapshot_payload_locked(payload, snap, /*use_ram_pool=*/true, /*prefer_exact_alloc=*/entries.size() > 1)) {
                continue;
            }

            bool dup = false;
            for (const auto& ex : prefix_snaps_) {
                if (ex.tokens == snap.tokens && ex.has_drafter == snap.has_drafter) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                if (snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                continue;
            }
            if (prefix_snaps_bytes_ + snap.host_bytes > max_ram && !prefix_snaps_.empty()) {
                if (snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                break;
            }
            snap.disk_persisted = true;
            prefix_snaps_bytes_ += snap.host_bytes;
            prefix_snaps_.push_back(std::move(snap));
            ++loaded;
            ++disk_kv_warm_loads_;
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
        const size_t cache_mb = (cfg_.ple_cache_mb > 0)
            ? cfg_.ple_cache_mb
            : ((env_mb > 0) ? static_cast<size_t>(env_mb) : 2048ULL);
        ple_cache_bytes_ = cache_mb << 20;

        const size_t staging_max_rows = static_cast<size_t>((std::max)(prefill_chunk_, 64)) * 16ULL;
        ple_store_.reset(fn_launch::ple_store_create());
        ple_prefetcher_running_ = fn_launch::ple_store_open_ng3(
            ple_store_.get(), ple_path.c_str(), ple_cache_bytes_, staging_max_rows, fn_ple_async_enabled());
        ple_loaded_        = true;
        ple_path_resolved_ = ple_path;
    }

    void start_ple_background_warm() {
        if (!ple_loaded_ || !fn_ple_bg_warm_enabled()) return;
        // Skip tiny synthetic mini models or very small cache caps
        if (ple_cache_bytes_ < (256ULL << 20) || V_ < 4096) return;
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
        // Cap to 262,144 rows (~16 MiB CLOCK entries) so warm finishes quickly with zero RSS spike!
        fn_launch::ple_store_start_bg_warm(
            ple_store_.get(), hot_toks.data(), hot_toks.size(),
            hot_prev.data(), hot_prev.size(), /*max_rows=*/262144ULL);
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
            L.experts_gate     = qb(lp + ".mlp.experts_gate", E_, H_, moe_inter_);
            L.experts_up       = qb(lp + ".mlp.experts_up",   E_, H_, moe_inter_);
            L.experts_down     = qb(lp + ".mlp.experts_down", E_, moe_inter_, H_);
        }

        if (contiguous_base == nullptr && !jobs.empty()) {
            fn_bulk_upload_all(rd, jobs, fn_verify_checksum(), st_main_);
        }
    }

    void load_drafter_weights(
        const OptcReader& drd,
        uint8_t* contiguous_base = nullptr,
        uint64_t contiguous_fstart = 0ULL
    ) {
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
            DL.window       = DL.is_full_attn ? max_ctx_ : dflash_cfg_.swa_window;
            DL.ring_cap     = DL.is_full_attn ? max_ctx_ : (dflash_cfg_.swa_window + 16);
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
        const int max_T = (std::max)(prefill_chunk_, 64);
        const int max_slots = max_T * top_k_;
        const int n_taps = drafter_enabled_ ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;

        // Compute disjoint sublayer scratch union size (`PLE | GDN | QSA | MoE+Shared` NEVER run concurrently!)
        ple_ws_bytes_ = (std::max)(
            fn_launch::ple_workspace_bytes(max_T, H_),
            fn_align256(static_cast<size_t>(max_T) * 2560 * 2) +
            fn_align256(static_cast<size_t>(max_T) * 4 * H_ * 2) +
            fn_align256(static_cast<size_t>(max_T) * H_ * 2) +
            fn_align256(static_cast<size_t>(max_T) * 4 * H_ * 4) +
            fn_align256(static_cast<size_t>(max_T) * 4 * H_ * 2));

        gdn_tc_ws_bytes_ = fn_launch::gdn_tc_prefill_workspace_bytes(max_T, gdn_hv_);
        size_t gdn_phase_bytes = 0;
        {
            auto gadd = [&](size_t nb) { gdn_phase_bytes += fn_align256(nb); };
            gadd(static_cast<size_t>(max_T) * gdn_c_qkv_ * sizeof(__half));                 // d_gdn_qkv_raw_
            gadd(static_cast<size_t>(max_T) * gdn_c_z_ * sizeof(__half));                   // d_gdn_z_
            gadd(static_cast<size_t>(fn_launch::kMaxSpecCap) * gdn_c_qkv_ * sizeof(__nv_bfloat16)); // d_gdn_qkv_silu_ (T<16 fallback)
            gadd(static_cast<size_t>(max_T) * gdn_hk_ * gdn_d_ * sizeof(__nv_bfloat16));    // d_gdn_Q_
            gadd(static_cast<size_t>(max_T) * gdn_hk_ * gdn_d_ * sizeof(__nv_bfloat16));    // d_gdn_K_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * gdn_d_ * sizeof(__nv_bfloat16));    // d_gdn_V_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * sizeof(__half));                    // d_gdn_a_raw_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * sizeof(__half));                    // d_gdn_b_raw_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * sizeof(float));                     // d_gdn_decay_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * sizeof(float));                     // d_gdn_beta_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * gdn_d_ * sizeof(float));            // d_gdn_Y_raw_
            gadd(static_cast<size_t>(max_T) * gdn_hv_ * gdn_d_ * sizeof(__half));           // d_gdn_Y_out_
            gadd(gdn_tc_ws_bytes_);                                                         // d_gdn_tc_ws_
        }

        // Wave F2: Size `d_idx_scores_` to 64 MiB (`16M` FP32 scores -> fits inside `gdn_phase_bytes` 262.75 MiB union
        // for 0.00 MiB peak VRAM delta at 262,144 ctx! Gives batch_cap = 256 @ 256K, 512 @ 128K, 1024 @ 64K, 2048 @ <=32K!)
        const size_t max_score_floats = 16ULL * 1024ULL * 1024ULL;
        const int cap_from_budget = (max_idx_blocks_ > 0)
            ? static_cast<int>(max_score_floats / static_cast<size_t>(max_idx_blocks_))
            : max_T;
        idx_score_batch_cap_ = (std::min)(max_T, (std::max)(64, cap_from_budget));
        idx_score_buf_floats_ = static_cast<size_t>(idx_score_batch_cap_) * static_cast<size_t>(max_idx_blocks_);
        qsa_splits_ = 16;
        qsa_tree_splits_ = 32;
        qsa_tree_ws_bytes_ = fn_launch::qsa_tree_decode_workspace_bytes(
            fn_launch::kSpecMaxB, qsa_hq_, qsa_tree_splits_, qsa_d_);
        size_t qsa_phase_bytes = 0;
        {
            auto qadd = [&](size_t nb) { qsa_phase_bytes += fn_align256(nb); };
            qadd(static_cast<size_t>(max_T) * qsa_hq_ * 2 * qsa_d_ * sizeof(__half));       // d_qsa_qg_raw_
            qadd(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_ * sizeof(__half));          // d_qsa_k_raw_
            qadd(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_ * sizeof(__half));          // d_qsa_v_raw_
            qadd(static_cast<size_t>(max_T) * qsa_hq_ * qsa_d_ * sizeof(__nv_bfloat16));    // d_qsa_Q_
            qadd(static_cast<size_t>(max_T) * qsa_hq_ * qsa_d_ * sizeof(__nv_bfloat16));    // d_qsa_gate_
            qadd(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));   // d_qsa_K_
            qadd(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_ * sizeof(__nv_bfloat16));   // d_qsa_V_
            qadd(static_cast<size_t>(max_T) * qsa_hq_ * qsa_d_ * sizeof(__nv_bfloat16));    // d_qsa_Y_
            qadd(static_cast<size_t>(max_T) * (idx_h_ + 1) * idx_d_ * sizeof(__half));      // d_idx_qk_raw_
            qadd(static_cast<size_t>(max_T) * idx_h_ * 32 * sizeof(int32_t));               // d_idx_q_i8x4_
            qadd(static_cast<size_t>(max_T) * idx_h_ * sizeof(float));                      // d_idx_q_sc_
            qadd(idx_score_buf_floats_ * sizeof(float));                                    // d_idx_scores_
            qadd(static_cast<size_t>(max_T) * fn_launch::kIdxSlotCap * sizeof(int32_t));   // d_idx_sparse_blks_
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
            madd(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half));             // d_moe_gate_ (ablation fallback)
            madd(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half));             // d_moe_up_   (ablation fallback)
            madd(static_cast<size_t>(max_T) * shared_inter_ * sizeof(__half));              // d_sh_gate_
            madd(static_cast<size_t>(max_T) * shared_inter_ * sizeof(__half));              // d_sh_up_
            madd(static_cast<size_t>(max_T) * shared_inter_ * sizeof(__half));              // d_sh_act_
        }
        phase_scratch_bytes_ = (std::max)({ple_ws_bytes_, gdn_phase_bytes, qsa_phase_bytes, moe_phase_bytes});

        // Compute exact persistent + union arena size
        size_t total = 0;
        auto add = [&](size_t nb) { total += fn_align256(nb); };

        // Core tokens/positions/streams/activations
        add(static_cast<size_t>(max_T) * sizeof(int32_t));                                  // d_tok_in_
        add(static_cast<size_t>(max_T) * sizeof(int32_t));                                  // d_pos_ids_
        add(static_cast<size_t>(max_T) * 4 * H_ * sizeof(__nv_bfloat16));                   // d_x_hc4_
        add(static_cast<size_t>(max_T) * H_ * sizeof(__half));                              // d_h_in_
        add(static_cast<size_t>(max_T) * 4 * sizeof(float));                                // d_post_w_
        add(static_cast<size_t>(max_T) * H_ * sizeof(__half));                              // d_sub_out_
        add(static_cast<size_t>(max_T) * H_ * sizeof(__half));                              // d_shared_out_

        // PLE persistent state
        add(static_cast<size_t>(max_T) * 16 * 31 * sizeof(uint16_t));                       // d_ple_raw_u16_
        add(static_cast<size_t>(4 * H_) * 9 * sizeof(__half));                              // d_ple_conv_state_
        add(static_cast<size_t>(4 * H_) * 9 * sizeof(__half));                              // d_ple_conv_snap_
        add(static_cast<size_t>(fn_launch::kMaxSpecCap) * 4 * H_ * sizeof(__half));        // d_ple_normed_spec_
        add(sizeof(uint32_t));                                                              // d_ple_wait_seq_

        // HC workspace
        hc_ws_bytes_ = (std::max)(
            fn_launch::hc_workspace_bytes(max_T, H_, hc_lowrank_),
            fn_align256(static_cast<size_t>(max_T) * 4 * H_ * sizeof(float)) +
            fn_align256(static_cast<size_t>(max_T) * hc_lowrank_ * sizeof(float)));
        add(hc_ws_bytes_);

        // EXL3 workspaces: 64 MiB main (i8tc_bm64 @ pf_chunk=2048!) + dedicated shared-stream WS!
        exl3_ws_bytes_ = 64ULL << 20;
        add(exl3_ws_bytes_);
        exl3_ws_shared_bytes_ = (max_T >= 1024) ? (12ULL << 20) : (8ULL << 20);
        add(exl3_ws_shared_bytes_);

        // Disjoint-lifetime sublayer scratch union (saves >500 MiB VRAM at pf_chunk=2048!)
        add(phase_scratch_bytes_);

        // Persistent MoE identity slots (`[0..max_slots-1]`, initialized once at boot)
        add(static_cast<size_t>(max_slots) * sizeof(int32_t));                              // d_moe_identity_slots_

        // GDN persistent states + spec commit caches + L2-hot DFS fork-stack / SAM S_tmp scratch
        const size_t gdn_S_one = static_cast<size_t>(gdn_hv_) * gdn_d_ * gdn_d_;
        add(static_cast<size_t>(n_gdn_layers_) * gdn_S_one * sizeof(float));                // d_gdn_S_all_
        add(static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16));   // d_gdn_conv_all_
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

        // QSA K4V4 + Rolling FP16 Tail + Indexer state across all QSA layers
        add(static_cast<size_t>(num_kv_pages_) * sizeof(int32_t));                          // d_page_table_
        const size_t k4v4_page_bytes = static_cast<size_t>(num_kv_pages_) * qsa_hkv_ * 128ULL * (qsa_d_ * 4ULL);
        const size_t k4v4_sc_bytes   = static_cast<size_t>(num_kv_pages_) * qsa_hkv_ * 128ULL * 8ULL * sizeof(float);
        const size_t tail_one_bytes  = static_cast<size_t>((std::max)(tail_pages_, 1)) * qsa_hkv_ * 512ULL * qsa_d_ * sizeof(__half);
        const size_t idx_raw_bytes   = static_cast<size_t>(raw_ring_cap_) * 128ULL * sizeof(float);
        const size_t idx_i8_bytes    = static_cast<size_t>(max_idx_blocks_) * 32ULL * sizeof(int32_t);
        const size_t idx_sc_bytes    = static_cast<size_t>(max_idx_blocks_) * sizeof(float);

        // Wave 2B Lever #4: Per-layer CUDA VMM lazy backing for linearly-indexed QSA KV pages/scales/blocks.
        // Guarded by OPTC_VMM_KV (default ON=1; =0 reverts cleanly to static StaticVramArena allocation!).
        const bool use_vmm_k4v4   = vmm_kv_enabled_;
        const bool use_vmm_sc     = vmm_kv_enabled_ && (k4v4_sc_bytes > VmmLazyKvArena::kDefaultChunkBytes);
        const bool use_vmm_blk_i8 = vmm_kv_enabled_ && (idx_i8_bytes  > VmmLazyKvArena::kDefaultChunkBytes);
        const bool use_vmm_blk_sc = vmm_kv_enabled_ && (idx_sc_bytes  > VmmLazyKvArena::kDefaultChunkBytes);

        for (int q = 0; q < n_qsa_layers_; ++q) {
            if (!use_vmm_k4v4)   add(k4v4_page_bytes);
            if (!use_vmm_sc)     add(k4v4_sc_bytes);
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
        size_t dflash_ctx_kv_elems = 0;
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
            add(static_cast<size_t>(max_T) * H_d * sizeof(__nv_bfloat16));                  // d_ctx_proj_
            // Batched KV ingest only runs for `T <= block_size <= 16`; prefill (`T > 16`) runs layer-by-layer!
            dflash_ctx_kv_elems = (std::max)(
                static_cast<size_t>(max_T),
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
        d_ple_conv_state_  = A.alloc_typed<__half>(static_cast<size_t>(4 * H_) * 9);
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
            d_gdn_qkv_raw_  = slice.template operator()<__half>(static_cast<size_t>(max_T) * gdn_c_qkv_);
            d_gdn_z_        = slice.template operator()<__half>(static_cast<size_t>(max_T) * gdn_c_z_);
            d_gdn_qkv_silu_ = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(fn_launch::kMaxSpecCap) * gdn_c_qkv_);
            d_gdn_Q_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * gdn_hk_ * gdn_d_);
            d_gdn_K_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * gdn_hk_ * gdn_d_);
            d_gdn_V_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * gdn_hv_ * gdn_d_);
            d_gdn_a_raw_    = slice.template operator()<__half>(static_cast<size_t>(max_T) * gdn_hv_);
            d_gdn_b_raw_    = slice.template operator()<__half>(static_cast<size_t>(max_T) * gdn_hv_);
            d_gdn_decay_    = slice.template operator()<float>(static_cast<size_t>(max_T) * gdn_hv_);
            d_gdn_beta_     = slice.template operator()<float>(static_cast<size_t>(max_T) * gdn_hv_);
            d_gdn_Y_raw_    = slice.template operator()<float>(static_cast<size_t>(max_T) * gdn_hv_ * gdn_d_);
            d_gdn_Y_out_    = slice.template operator()<__half>(static_cast<size_t>(max_T) * gdn_hv_ * gdn_d_);
            d_gdn_tc_ws_    = static_cast<void*>(pbase + off);
        }
        {
            size_t off = 0;
            auto slice = [&]<typename T>(size_t count) -> T* {
                T* p = reinterpret_cast<T*>(pbase + off);
                off += fn_align256(count * sizeof(T));
                return p;
            };
            d_qsa_qg_raw_      = slice.template operator()<__half>(static_cast<size_t>(max_T) * qsa_hq_ * 2 * qsa_d_);
            d_qsa_k_raw_       = slice.template operator()<__half>(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_);
            d_qsa_v_raw_       = slice.template operator()<__half>(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_);
            d_qsa_Q_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * qsa_hq_ * qsa_d_);
            d_qsa_gate_        = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * qsa_hq_ * qsa_d_);
            d_qsa_K_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_);
            d_qsa_V_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * qsa_hkv_ * qsa_d_);
            d_qsa_Y_           = slice.template operator()<__nv_bfloat16>(static_cast<size_t>(max_T) * qsa_hq_ * qsa_d_);
            d_idx_qk_raw_      = slice.template operator()<__half>(static_cast<size_t>(max_T) * (idx_h_ + 1) * idx_d_);
            d_idx_q_i8x4_      = slice.template operator()<int32_t>(static_cast<size_t>(max_T) * idx_h_ * 32);
            d_idx_q_sc_        = slice.template operator()<float>(static_cast<size_t>(max_T) * idx_h_);
            d_idx_scores_      = slice.template operator()<float>(idx_score_buf_floats_);
            d_idx_sparse_blks_ = slice.template operator()<int32_t>(static_cast<size_t>(max_T) * fn_launch::kIdxSlotCap);
            d_qsa_part_m_      = slice.template operator()<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_);
            d_qsa_part_l_      = slice.template operator()<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_);
            d_qsa_part_o_      = slice.template operator()<float>(static_cast<size_t>(fn_launch::kMaxSpecCap) * qsa_hq_ * qsa_splits_ * qsa_d_);
            d_qsa_tree_ws_     = static_cast<void*>(pbase + off);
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
            d_moe_gate_        = slice.template operator()<__half>(static_cast<size_t>(max_slots) * moe_inter_);
            d_moe_up_          = slice.template operator()<__half>(static_cast<size_t>(max_slots) * moe_inter_);
            d_sh_gate_         = slice.template operator()<__half>(static_cast<size_t>(max_T) * shared_inter_);
            d_sh_up_           = slice.template operator()<__half>(static_cast<size_t>(max_T) * shared_inter_);
            d_sh_act_          = slice.template operator()<__half>(static_cast<size_t>(max_T) * shared_inter_);
        }

        d_moe_identity_slots_ = A.alloc_typed<int32_t>(static_cast<size_t>(max_slots));
        {
            std::vector<int32_t> h_id(static_cast<size_t>(max_slots));
            for (int i = 0; i < max_slots; ++i) h_id[static_cast<size_t>(i)] = i;
            OPTC_CK(cudaMemcpyAsync(d_moe_identity_slots_, h_id.data(),
                                    h_id.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        }

        d_gdn_S_all_        = A.alloc_typed<float>(static_cast<size_t>(n_gdn_layers_) * gdn_S_one);
        d_gdn_conv_all_     = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_);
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

        for (int q = 0; q < n_qsa_layers_; ++q) {
            const size_t qs = static_cast<size_t>(q);
            QsaKvLayerState& kv = qsa_kv_[qs];
            if (use_vmm_k4v4) {
                reserve_vmm_or_throw(vmm_qsa_k4v4_[qs], k4v4_page_bytes, "KV_pages_k4v4");
                kv.KV_pages_k4v4 = vmm_qsa_k4v4_[qs].data_as<uint8_t>();
            } else {
                kv.KV_pages_k4v4 = A.alloc_typed<uint8_t>(k4v4_page_bytes);
            }
            if (use_vmm_sc) {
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
        }
        // Commit initial >= 1 page/chunk (2 MiB) per VMM arena BEFORE any graph capture or kernel launch!
        if (vmm_kv_enabled_) {
            ensure_vmm_kv_committed_for_len_locked(512);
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
            d_ctx_proj_          = A.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_T) * H_d);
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
        const size_t need_k4v4  = used_pages * static_cast<size_t>(qsa_hkv_) * 128ULL * (static_cast<size_t>(qsa_d_) * 4ULL);
        const size_t need_sc    = used_pages * static_cast<size_t>(qsa_hkv_) * 128ULL * 8ULL * sizeof(float);
        const size_t used_blks  = static_cast<size_t>((eff_len + 3) / 4);
        const size_t need_bi8   = used_blks * 32ULL * sizeof(int32_t);
        const size_t need_bsc   = used_blks * sizeof(float);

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
        disk_kv_mode_ = "fn_k4v4_tail" + std::to_string(tail_pages_) +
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
        // Keep >= 384 MiB safety headroom for CUDA Graphs + WDDM
        if (free_b < need + (384ULL << 20)) return;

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
        const size_t max_ram = fn_snap_max_bytes();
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
            const uint32_t rrseq = h_ple_io_->root_req_seq;
            if (rrseq != last_serviced_root_seq_) {
                std::atomic_thread_fence(std::memory_order_acquire);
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
        const uint32_t rseq = h_ple_io_->req_seq;
        if (rseq == last_serviced_ple_seq_) return;
        std::atomic_thread_fence(std::memory_order_acquire);

        const int T        = (std::max)(1, (std::min)(static_cast<int>(h_ple_io_->req_T), fn_launch::kSpecMaxB));
        const bool is_tree = (h_ple_io_->req_is_tree != 0);
        const int32_t hp1  = h_ple_io_->hist_prev1;
        const int32_t hp2  = h_ple_io_->hist_prev2;
        const fn_launch::PleNgramHistoryPod hist{hp1, hp2};

        int32_t toks[fn_launch::kSpecMaxB];
        int32_t pars[fn_launch::kSpecMaxB];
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
        std::atomic_thread_fence(std::memory_order_release);
        h_ple_io_->ack_seq = rseq;
        last_serviced_ple_seq_ = rseq;
        if (rseq > ple_seq_counter_) ple_seq_counter_ = rseq;
    }

    // Submit host-known tokens (`T <= 64`) asynchronously to DirectNvmeAsyncPrefetcher -> mapped `h_ple_io_->raw_u16`
    // and upload monotonic `seq` to `d_ple_wait_seq_` so GPU overlaps embed+Layer 0 with 4-lane NVMe fetch!
    bool submit_async_ple_direct_locked(const int32_t* toks, int T, const fn_launch::PleNgramHistoryPod& hist, cudaStream_t stream) {
        if (!ple_loaded_ || !ple_prefetcher_running_ || T <= 0 || T > fn_launch::kMaxSpecCap) return false;
        ple_direct_seq_tmp_ = ++ple_seq_counter_;
        last_root_valid_ = false;
        OPTC_CK(cudaMemcpyAsync(d_ple_wait_seq_, &ple_direct_seq_tmp_, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        fn_launch::ple_store_submit_ng3_tokens(
            ple_store_.get(), toks, T, hist, const_cast<uint16_t*>(h_ple_io_->raw_u16),
            ple_direct_seq_tmp_, &h_ple_io_->ack_seq);
        return true;
    }

    // Upload PLE rows asynchronously on `st_ple_` for host-known tokens (prefill, T=1 single-step, SAM)
    void prefetch_ple_host_tokens(const int32_t* toks, int T, const fn_launch::PleNgramHistoryPod& hist, cudaStream_t stream) {
        if (!ple_loaded_ || T <= 0) return;
        fn_launch::ple_store_prefetch_host_async_h2d(ple_store_.get(), toks, T, hist, d_ple_raw_u16_, stream);
    }

    void reset_live_state_locked() {
        const size_t gdn_S_all_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_all_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        OPTC_CK(cudaMemsetAsync(d_gdn_S_all_, 0, gdn_S_all_b, st_main_));
        OPTC_CK(cudaMemsetAsync(d_gdn_conv_all_, 0, gdn_conv_all_b, st_main_));
        OPTC_CK(cudaMemsetAsync(d_ple_conv_state_, 0, static_cast<size_t>(4 * H_) * 9 * sizeof(__half), st_main_));
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            auto& kv = qsa_kv_[static_cast<size_t>(q)];
            fn_launch::RollingTailViewPod tv{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};
            fn_launch::qsa_k4v4_tail_reset(tv, st_main_);
        }
        cur_pos_ = 0;
        vram_append_tokens_.clear();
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
        cudaStream_t stream
    ) {
        if (use_fast_ops_) {
            OPTC_CK(fn_launch::hc_read_fast(
                d_x_hc4_, M.gamma, M.w_down, M.w_up, M.w_inj,
                h_out, post_out, d_hc_ws_, T, rms_norm_eps_, stream));
            return;
        }
        fn_launch::hc_read_generic(
            d_x_hc4_, M.gamma, M.w_down, M.w_up, M.w_inj,
            h_out, post_out, d_hc_ws_, T, H_, hc_lowrank_, rms_norm_eps_, stream);
    }

    void run_hc_write(
        const __half* y_out,
        const __half* y_add,
        int T,
        __nv_bfloat16* tap_out,
        int tap_slot,
        int tap_n_taps,
        cudaStream_t stream
    ) {
        if (use_fast_ops_) {
            OPTC_CK(fn_launch::hc_write_fast(
                d_x_hc4_, y_out, d_post_w_, T, y_add, tap_out, tap_slot, tap_n_taps, stream));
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
        cudaStream_t stream
    ) {
        if (use_fast_ops_) {
            OPTC_CK(fn_launch::hc_write_and_read_fast(
                d_x_hc4_, y_out, d_post_w_, next_M.gamma, next_M.w_down, next_M.w_up, next_M.w_inj,
                next_h_out, next_post_out, d_hc_ws_, T, y_add, tap_out, tap_slot, tap_n_taps, rms_norm_eps_, stream));
            return;
        }
        run_hc_write(y_out, y_add, T, tap_out, tap_slot, tap_n_taps, stream);
        run_hc_read(next_M, next_h_out, next_post_out, T, stream);
    }

    void run_hc_final_collapse(
        const __nv_bfloat16* x_src,
        __half* lm_in_out,
        int T_lm,
        cudaStream_t stream
    ) {
        if (use_fast_ops_) {
            OPTC_CK(fn_launch::hc_final_collapse_fast(
                x_src, final_hc_.gamma, final_hc_.w_down, final_hc_.w_up,
                lm_in_out, d_hc_ws_, T_lm, rms_norm_eps_, stream));
            return;
        }
        fn_launch::hc_final_collapse_generic(
            x_src, final_hc_.gamma, final_hc_.w_down, final_hc_.w_up,
            lm_in_out, d_hc_ws_, T_lm, H_, hc_lowrank_, rms_norm_eps_, stream);
    }

    void run_ple_layer1(
        int T,
        bool is_spec_verify,
        bool is_tree_verify,
        bool wait_mapped_ple,
        bool wait_direct_ple,
        cudaStream_t stream
    ) {
        if (!ple_loaded_) return;
        if (wait_mapped_ple || wait_direct_ple) {
            fn_launch::ple_wait_copy(
                d_ple_hist_, d_ple_io_, d_ple_raw_u16_, T,
                wait_direct_ple ? d_ple_wait_seq_ : nullptr, stream);
        }

        const int32_t* parent_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->parent_idx : nullptr;
        const bool write_state = !is_spec_verify;
        __half* snap_ptr = is_spec_verify ? d_ple_conv_snap_ : nullptr;

        const size_t emb_b  = fn_align256(static_cast<size_t>(T) * 2560 * sizeof(__half));
        const size_t key_b  = fn_align256(static_cast<size_t>(T) * 4 * H_ * sizeof(__half));
        const size_t val_b  = fn_align256(static_cast<size_t>(T) * H_ * sizeof(__half));
        const size_t gate_b = fn_align256(static_cast<size_t>(T) * 4 * H_ * sizeof(float));
        const __half* normed_src = reinterpret_cast<const __half*>(
            reinterpret_cast<const uint8_t*>(d_ple_ws_) + emb_b + key_b + val_b + gate_b);

        if (use_fast_ops_) {
            OPTC_CK(fn_launch::ple_ng3_decode_conv_fast(
                d_ple_raw_u16_, ple_w_.head_bias, ple_w_.key_proj, ple_w_.value_proj,
                ple_w_.norm_key, ple_w_.norm_query, ple_w_.norm_conv, ple_w_.conv_w,
                d_ple_conv_state_, d_x_hc4_, d_ple_ws_, T, rms_norm_eps_,
                write_state, snap_ptr, parent_ptr, stream));
        } else {
            OPTC_CK(fn_launch::ple_ng3_generic(
                d_ple_raw_u16_, ple_w_.head_bias, ple_w_.key_proj, ple_w_.value_proj,
                ple_w_.norm_key, ple_w_.norm_query, ple_w_.norm_conv, ple_w_.conv_w,
                d_ple_conv_state_, d_x_hc4_, d_ple_ws_, T, H_, rms_norm_eps_,
                write_state, snap_ptr, parent_ptr, stream));
        }
        if (is_spec_verify) {
            OPTC_CK(cudaMemcpyAsync(
                d_ple_normed_spec_, normed_src,
                static_cast<size_t>(T) * 4 * H_ * sizeof(__half),
                cudaMemcpyDeviceToDevice, stream));
        }
    }

    // Wave F2: Wide Split-K `flash_next_router_proj` (1..2048+ tokens) + Fast `T=1` PDL `flash_next_router_topk_csr_t1`
    // + existing SM120 cluster/PDL Top-K CSR compaction for `T > 1` (zero redundant `small_fp16_proj_gemm`!).
    void run_router_topk_csr(const __half* X, const __half* W_gate, int T, cudaStream_t stream) {
        OPTC_CK(fn_launch::router_topk_csr(
            X, W_gate, d_router_ws_, d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_, d_moe_active_exp_,
            d_moe_tok_offsets_, d_moe_tok_ids_, d_moe_tok_weights_, d_moe_slot_map_,
            T, H_, E_, top_k_, stream));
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
        bool wait_direct_ple = false
    ) {
        const int32_t* tok_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->token_ids : d_tok_in_;
        const int32_t* pos_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->abs_pos   : d_pos_ids_;

        // If running inside WHILE / SPEC_WHILE CUDA Graph, publish PLE request IMMEDIATELY so host services it during Layer 0!
        if (wait_mapped_ple && !wait_direct_ple && ple_loaded_) {
            const int32_t* par_ptr = (is_tree_verify && drafter_enabled_) ? d_tree_plan_->parent_idx : nullptr;
            fn_launch::ple_req_publish(tok_ptr, par_ptr, d_ple_hist_, d_ple_io_, T, stream);
        }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (idx_cond_handles != nullptr && idx_cond_handles->count > 0) {
            fn_launch::set_idx_cond_handles(pos_ptr, T, idx_budget_, *idx_cond_handles, stream);
        }
#endif

        // 0) EXL3 K=4 Embedding Lookup + 256-pt WHT -> 4-stream HC4 `[T, 4, H]`
        OPTC_CK(fn_launch::embed_exl3_k4_bf16(
            tok_ptr, embed_trellis_, embed_signs_, d_x_hc4_, T, V_, H_, /*expand_hc4=*/true, stream));

        const int  n_taps         = drafter_enabled_ ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        const bool use_fused_hc   = fn_fused_hc_enabled() && use_fast_ops_;
        const bool use_fused_moe  = fn_fused_moe_enabled();
        const bool use_qsa_tc     = fn_qsa_tc_enabled();
        const int  regime_bit     = (T == 1) ? 1 : ((T <= 16) ? 2 : ((T <= 64) ? 4 : 8));
        const bool overlap_shared = (fn_shared_overlap_mask() & regime_bit) != 0;
        const float gdn_q_scale   = use_fast_ops_ ? fn_launch::kGdnQScale : 1.0f;

        bool need_attn_hc_read    = true;
        bool fused_final_collapse = false;

        for (int l = 0; l < n_layers_; ++l) {
            const FlashNextLayerW& L = layers_[static_cast<size_t>(l)];

            // Layer 1 PLE Injection (`ple_layer_idx == 1`) — MUST run before Layer 1 Attn HC Read!
            if (l == ple_layer_idx_) {
                run_ple_layer1(T, is_spec_verify, is_tree_verify, wait_mapped_ple, wait_direct_ple, stream);
            }

            // A) Attention / GDN Sublayer HC Read (only when not fused into previous layer's MLP HC write!)
            if (need_attn_hc_read) {
                run_hc_read(L.attn_hc, d_h_in_, d_post_w_, T, stream);
                need_attn_hc_read = false;
            }

            if (!L.is_qsa) {
                // ============================================================
                // GDN Layer (`Hk=16, Hv=48, D=128, k=4`, sigmoid gate)
                // ============================================================
                const int g = L.gdn_idx;
                const size_t gdn_S_one = static_cast<size_t>(gdn_hv_) * gdn_d_ * gdn_d_;
                float* S_live = d_gdn_S_all_ + static_cast<size_t>(g) * gdn_S_one;
                __nv_bfloat16* conv_live = d_gdn_conv_all_ + static_cast<size_t>(g) * 3 * gdn_c_qkv_;

                fn_launch::Exl3BatchedProjItemPod qkvz_items[2] = {
                    {L.gdn_in_qkv.trellis, L.gdn_in_qkv.suh, L.gdn_in_qkv.svh, nullptr, d_gdn_qkv_raw_, gdn_c_qkv_, L.gdn_in_qkv.bits_x2},
                    {L.gdn_in_z.trellis,   L.gdn_in_z.suh,   L.gdn_in_z.svh,   nullptr, d_gdn_z_,       gdn_c_z_,   L.gdn_in_z.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    d_h_in_, qkvz_items, 2, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream));

                OPTC_CK(fn_launch::gdn_ab_proj(
                    d_h_in_, L.gdn_in_a, d_gdn_a_raw_, gdn_hv_, L.gdn_in_b, d_gdn_b_raw_, gdn_hv_, T, H_, stream));

                __nv_bfloat16* K_dst    = is_spec_verify ? (d_gdn_K_spec_    + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hk_ * gdn_d_) : d_gdn_K_;
                __nv_bfloat16* V_dst    = is_spec_verify ? (d_gdn_V_spec_    + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hv_ * gdn_d_) : d_gdn_V_;
                float*         dec_dst  = is_spec_verify ? (d_gdn_dec_spec_  + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hv_)          : d_gdn_decay_;
                float*         beta_dst = is_spec_verify ? (d_gdn_beta_spec_ + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_hv_)          : d_gdn_beta_;
                __nv_bfloat16* raw_save = is_spec_verify ? (d_gdn_raw_spec_  + static_cast<size_t>(g) * fn_launch::kMaxSpecCap * gdn_c_qkv_)       : nullptr;

                if (is_tree_verify && drafter_enabled_) {
                    OPTC_CK(fn_launch::gdn_conv1d_silu_tree_plan(
                        d_gdn_qkv_raw_, L.gdn_conv_w, conv_live, raw_save, d_tree_plan_,
                        d_gdn_Q_, K_dst, V_dst, T, gdn_hk_, gdn_hv_, gdn_q_scale, stream));
                    OPTC_CK(fn_launch::gdn_step_tree_dfs_plan(
                        S_live, d_gdn_S_fork_stack_, d_gdn_Q_, K_dst, V_dst,
                        d_tree_plan_, d_gdn_z_, L.gdn_norm_w, d_gdn_Y_out_, T, gdn_hk_, gdn_hv_, rms_norm_eps_,
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias, dec_dst, beta_dst, stream));
                } else if (!is_spec_verify && T == 1 && fn_gdn_fused_t1_enabled()) {
                    OPTC_CK(fn_launch::gdn_decode_fused_t1(
                        d_gdn_qkv_raw_, L.gdn_conv_w, conv_live,
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias,
                        d_gdn_z_, L.gdn_norm_w, S_live, d_gdn_Y_out_,
                        d_gdn_t1_ws_, /*write_state=*/true, gdn_hk_, gdn_hv_, gdn_q_scale, rms_norm_eps_, stream));
                } else {
                    if (gdn_d_ == fn_launch::kGdnD) {
                        OPTC_CK(fn_launch::gdn_conv1d_silu_qkv_l2norm(
                            d_gdn_qkv_raw_, L.gdn_conv_w, conv_live,
                            d_gdn_Q_, K_dst, V_dst, T, /*write_state=*/!is_spec_verify,
                            gdn_hk_, gdn_hv_, gdn_q_scale, raw_save, stream));
                    } else {
                        fn_launch::gdn_conv1d_silu_split_l2norm_generic(
                            d_gdn_qkv_raw_, L.gdn_conv_w, conv_live, d_gdn_qkv_silu_, raw_save,
                            d_gdn_Q_, K_dst, V_dst, /*write_state=*/!is_spec_verify,
                            T, gdn_c_qkv_, gdn_hk_, gdn_hv_, gdn_q_scale, stream);
                    }

                    fn_launch::gdn_ab_gate(
                        d_gdn_a_raw_, d_gdn_b_raw_, L.gdn_A_log, L.gdn_dt_bias, dec_dst, beta_dst, T, gdn_hv_, stream);

                    if (is_spec_verify) {
                        if (T >= 16 && fn_sam_gdn_tc_enabled()) {
                            OPTC_CK(cudaMemcpyAsync(d_gdn_S_fork_stack_, S_live, gdn_S_one * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, stream));
                            fn_launch::gdn_tc_prefill_ck16(
                                d_gdn_S_fork_stack_, d_gdn_tc_ws_, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst,
                                d_gdn_Y_raw_, T, gdn_hk_, gdn_hv_, stream);
                        } else {
                            fn_launch::gdn_step_splitdv(
                                S_live, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst, d_gdn_Y_raw_,
                                T, gdn_hk_, gdn_hv_, /*write_state=*/false, stream);
                        }
                    } else if (T <= 16) {
                        fn_launch::gdn_step_splitdv(
                            S_live, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst, d_gdn_Y_raw_,
                            T, gdn_hk_, gdn_hv_, /*write_state=*/true, stream);
                    } else {
                        fn_launch::gdn_tc_prefill_ck16(
                            S_live, d_gdn_tc_ws_, d_gdn_Q_, K_dst, V_dst, dec_dst, beta_dst,
                            d_gdn_Y_raw_, T, gdn_hk_, gdn_hv_, stream);
                    }

                    fn_launch::gdn_norm_sigmoid_gate(
                        d_gdn_Y_raw_, d_gdn_z_, L.gdn_norm_w, d_gdn_Y_out_, T, gdn_hv_, rms_norm_eps_, stream);
                }

                OPTC_CK(fn_launch::exl3_gemm_f16_f16(
                    d_gdn_Y_out_, L.gdn_out_proj.trellis, L.gdn_out_proj.suh, L.gdn_out_proj.svh,
                    d_sub_out_, T, gdn_c_z_, H_, L.gdn_out_proj.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
            } else {
                // ============================================================
                // QSA Layer (`24Q/2KV HD=256`, Rolling FP16 Tail + Indexer 4Q/1KV)
                // ============================================================
                const int q = L.qsa_idx;
                QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(q)];
                fn_launch::RollingTailViewPod      tail_rw{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};
                fn_launch::RollingTailConstViewPod tail_ro{kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_};

                fn_launch::Exl3BatchedProjItemPod qsa_projs[4] = {
                    {L.qsa_q_proj.trellis,  L.qsa_q_proj.suh,  L.qsa_q_proj.svh,  nullptr, d_qsa_qg_raw_, qsa_hq_ * 2 * qsa_d_,  L.qsa_q_proj.bits_x2},
                    {L.qsa_k_proj.trellis,  L.qsa_k_proj.suh,  L.qsa_k_proj.svh,  nullptr, d_qsa_k_raw_,  qsa_hkv_ * qsa_d_,     L.qsa_k_proj.bits_x2},
                    {L.qsa_v_proj.trellis,  L.qsa_v_proj.suh,  L.qsa_v_proj.svh,  nullptr, d_qsa_v_raw_,  qsa_hkv_ * qsa_d_,     L.qsa_v_proj.bits_x2},
                    {L.idx_qk_proj.trellis, L.idx_qk_proj.suh, L.idx_qk_proj.svh, nullptr, d_idx_qk_raw_, (idx_h_ + 1) * idx_d_, L.idx_qk_proj.bits_x2}
                };
                OPTC_CK(fn_launch::exl3_gemm_batched_f16_f16(
                    d_h_in_, qsa_projs, 4, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream));

                __nv_bfloat16* K_out_cur = (is_tree_verify && drafter_enabled_) ? kv.K_tree_spec : d_qsa_K_;
                __nv_bfloat16* V_out_cur = (is_tree_verify && drafter_enabled_) ? kv.V_tree_spec : d_qsa_V_;

                OPTC_CK(fn_launch::qsa_qk_norm_rope(
                    d_qsa_qg_raw_, d_qsa_k_raw_, L.qsa_q_norm, L.qsa_k_norm, pos_ptr,
                    d_qsa_Q_, d_qsa_gate_, K_out_cur, T, qsa_hq_, qsa_hkv_, qsa_rope_theta_, rms_norm_eps_, stream));

                const int v_elems = T * qsa_hkv_ * qsa_d_;
                fn_launch::f16_to_bf16(d_qsa_v_raw_, V_out_cur, v_elems, stream);

                if (is_tree_verify && drafter_enabled_) {
                    OPTC_CK(fn_launch::indexer_q_norm_rope_quant(
                        d_idx_qk_raw_, L.idx_q_norm, pos_ptr, d_idx_q_i8x4_, d_idx_q_sc_,
                        kv.idx_raw_tree, T, qsa_rope_theta_, rms_norm_eps_, /*raw_ring_mask=*/0, true, stream));
                    extract_tree_idx_raw_k(d_idx_qk_raw_, kv.idx_raw_tree, T, stream);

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
                        pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0]});
                        sblk_ptr = d_idx_sparse_blks_;
                    } else
#endif
                    {
                        const int idx_gx = (std::min)((max_idx_blocks_ + 7) / 8, (T >= 16) ? 64 : 256);
                        fn_launch::idx_score_dev_pos(
                            d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc, pos_ptr, d_idx_scores_,
                            T, max_idx_blocks_, idx_gx, d_anchor_pos_, stream);
                        OPTC_CK(fn_launch::indexer_topk_or_identity(
                            d_idx_scores_, pos_ptr, d_idx_sparse_blks_, T, max_idx_blocks_,
                            fn_launch::kIdxTopKBlk, d_anchor_pos_, stream));
                        sblk_ptr = d_idx_sparse_blks_;
                    }

                    OPTC_CK(fn_launch::qsa_tree_decode_plan(
                        d_qsa_Q_, K_out_cur, V_out_cur,
                        reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                        kv.K_tail, kv.V_tail, kv.tail_page_ids, tail_pages_, d_page_table_,
                        d_anchor_pos_, d_tree_plan_, sblk_ptr, fn_launch::kIdxSlotCap,
                        d_qsa_gate_, d_qsa_tree_ws_, d_qsa_Y_,
                        T, qsa_hq_, qsa_hkv_, qsa_tree_splits_, stream));
                } else {
                    fn_launch::qsa_k4v4_tail_write_kv(
                        K_out_cur, V_out_cur, tail_rw, kv.KV_pages_k4v4, kv.KV_pages_sc,
                        d_page_table_, pos_ptr, T, qsa_hkv_, stream);

                    OPTC_CK(fn_launch::indexer_q_norm_rope_quant(
                        d_idx_qk_raw_, L.idx_q_norm, pos_ptr, d_idx_q_i8x4_, d_idx_q_sc_,
                        kv.k_raw_cache, T, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_, true, stream));

                    fn_launch::idx_pool_dev_pos(
                        kv.k_raw_cache, L.idx_k_norm, kv.k_blk_i8x4, kv.k_blk_sc,
                        pos_ptr, T, max_idx_blocks_, qsa_rope_theta_, rms_norm_eps_, raw_ring_mask_, stream);

                    if (T <= 64 && prefill_kv_len == 0) {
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
                            pending_idx_ifs->push_back(PendingIdxIfCapture{l, np.conditional.phGraph_out[0]});

                            OPTC_CK(fn_launch::indexer_topk_or_identity(
                                d_idx_scores_, pos_ptr, d_idx_sparse_blks_, T, max_idx_blocks_,
                                fn_launch::kIdxTopKBlk, nullptr, stream));
                            if (T >= 16 && use_qsa_tc) {
                                fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_ptr, d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                            } else {
                                fn_launch::qsa_k4v4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_ptr,
                                    d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    T, qsa_hq_, qsa_hkv_, qsa_splits_, stream);
                            }
                        } else
#endif
                        {
                            const bool need_sparse = (cur_pos_ + T) > (idx_budget_ + 3);
                            if (need_sparse) {
                                const int nb_cur = (cur_pos_ + T) >> 2;
                                const int batch_cap = (std::max)(1, static_cast<int>(idx_score_buf_floats_ / static_cast<size_t>((std::max)(nb_cur, 1))));
                                for (int t0 = 0; t0 < T; t0 += batch_cap) {
                                    const int tb = (std::min)(batch_cap, T - t0);
                                    OPTC_CK(fn_launch::indexer_score_blocks(
                                        d_idx_q_i8x4_ + static_cast<size_t>(t0) * idx_h_ * 32,
                                        d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                        kv.k_blk_i8x4, kv.k_blk_sc, pos_ptr + t0, d_idx_scores_,
                                        tb, nb_cur, /*scale_already_folded=*/true, stream));
                                    OPTC_CK(fn_launch::indexer_topk_or_identity(
                                        d_idx_scores_, pos_ptr + t0,
                                        d_idx_sparse_blks_ + static_cast<size_t>(t0) * fn_launch::kIdxSlotCap,
                                        tb, nb_cur, fn_launch::kIdxTopKBlk, nullptr, stream));
                                }
                            }
                            if (T >= 16 && use_qsa_tc) {
                                if (need_sparse) {
                                    fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                        d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                        tail_ro, d_page_table_, pos_ptr, d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                        d_qsa_gate_, d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                                } else {
                                    fn_launch::qsa_k4v4_tail_prefill_tc(
                                        d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                        tail_ro, d_page_table_, pos_ptr, d_qsa_gate_, d_qsa_Y_,
                                        T, qsa_hq_, qsa_hkv_, stream);
                                }
                            } else {
                                fn_launch::qsa_k4v4_tail_decode(
                                    d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                    tail_ro, d_page_table_, pos_ptr,
                                    need_sparse ? d_idx_sparse_blks_ : nullptr,
                                    need_sparse ? fn_launch::kIdxSlotCap : 0,
                                    d_qsa_gate_, d_qsa_part_m_, d_qsa_part_l_, d_qsa_part_o_, d_qsa_Y_,
                                    T, qsa_hq_, qsa_hkv_, qsa_splits_, stream);
                            }
                        }
                    } else if (prefill_kv_len <= idx_budget_ + 3) {
                        if (use_qsa_tc) {
                            fn_launch::qsa_k4v4_tail_prefill_tc(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_ptr, d_qsa_gate_, d_qsa_Y_,
                                T, qsa_hq_, qsa_hkv_, stream);
                        } else {
                            fn_launch::qsa_k4v4_tail_prefill(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_ptr, d_qsa_gate_, d_qsa_Y_,
                                T, qsa_hq_, qsa_hkv_, stream);
                        }
                    } else {
                        const int nb_tot = prefill_kv_len >> 2;
                        const int batch_cap = (std::max)(1, static_cast<int>(idx_score_buf_floats_ / static_cast<size_t>((std::max)(nb_tot, 1))));
                        for (int t0 = 0; t0 < T; t0 += batch_cap) {
                            const int tb = (std::min)(batch_cap, T - t0);
                            OPTC_CK(fn_launch::indexer_score_blocks(
                                d_idx_q_i8x4_ + static_cast<size_t>(t0) * idx_h_ * 32,
                                d_idx_q_sc_   + static_cast<size_t>(t0) * idx_h_,
                                kv.k_blk_i8x4, kv.k_blk_sc, pos_ptr + t0, d_idx_scores_,
                                tb, nb_tot, /*scale_already_folded=*/true, stream));
                            OPTC_CK(fn_launch::indexer_topk_or_identity(
                                d_idx_scores_, pos_ptr + t0,
                                d_idx_sparse_blks_ + static_cast<size_t>(t0) * fn_launch::kIdxSlotCap,
                                tb, nb_tot, fn_launch::kIdxTopKBlk, nullptr, stream));
                        }
                        if (use_qsa_tc) {
                            fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_ptr, d_idx_sparse_blks_, fn_launch::kIdxSlotCap,
                                d_qsa_gate_, d_qsa_Y_, T, qsa_hq_, qsa_hkv_, stream);
                        } else {
                            fn_launch::qsa_k4v4_tail_sparse_prefill_generic(
                                d_qsa_Q_, reinterpret_cast<const uint32_t*>(kv.KV_pages_k4v4), kv.KV_pages_sc,
                                tail_ro, d_page_table_, pos_ptr, d_idx_sparse_blks_, d_qsa_gate_, d_qsa_Y_,
                                T, qsa_hq_, qsa_hkv_, 1.0f / std::sqrt(static_cast<float>(qsa_d_)), stream);
                        }
                    }
                }

                // QSA Output Projection (`BF16 [T, Hq*256]` -> `FP16 [T, H]`)
                OPTC_CK(fn_launch::exl3_gemm_bf16_f16(
                    d_qsa_Y_, L.qsa_o_proj.trellis, L.qsa_o_proj.suh, L.qsa_o_proj.svh,
                    d_sub_out_, T, qsa_hq_ * qsa_d_, H_, L.qsa_o_proj.bits_x2,
                    d_exl3_ws_, exl3_ws_bytes_, stream));
            }

            // B+C) Fused Attention/GDN HC Writeback + MoE Sublayer HC Read!
            if (use_fused_hc) {
                run_hc_write_and_read(d_sub_out_, nullptr, L.mlp_hc, d_h_in_, d_post_w_, T, nullptr, 0, 0, stream);
            } else {
                run_hc_write(d_sub_out_, nullptr, T, nullptr, 0, 0, stream);
                run_hc_read(L.mlp_hc, d_h_in_, d_post_w_, T, stream);
            }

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

                fn_launch::shared_expert_gate_scale(d_h_in_, L.shared_gate_w, d_shared_out_, T, H_, sh_st);
            };

            if (overlap_shared) {
                OPTC_CK(cudaEventRecord(ev_mlp_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_shared_, ev_mlp_fork_, 0));
                run_shared_expert(st_shared_, d_exl3_ws_shared_, exl3_ws_shared_bytes_);
                OPTC_CK(cudaEventRecord(ev_shared_done_, st_shared_));
            }

            run_router_topk_csr(d_h_in_, L.moe_gate_w, T, stream);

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

            fn_launch::moe_csr_reduce(d_moe_down_, d_moe_slot_map_, d_moe_raw_w_, d_sub_out_, T, H_, top_k_, stream);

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

            const bool is_last_layer = (l + 1 == n_layers_);
            const bool next_is_ple   = (!is_last_layer) && (l + 1 == ple_layer_idx_) && ple_loaded_;
            if (use_fused_hc && !is_last_layer && !next_is_ple) {
                run_hc_write_and_read(d_sub_out_, d_shared_out_, layers_[static_cast<size_t>(l + 1)].attn_hc,
                                      d_h_in_, d_post_w_, T, tap_ptr, tap_s, n_taps, stream);
                need_attn_hc_read = false;
            } else if (use_fused_hc && is_last_layer && compute_logits && (compute_all_logits || T == 1)) {
                run_hc_write_and_read(d_sub_out_, d_shared_out_, final_hc_,
                                      d_h_in_, nullptr, T, tap_ptr, tap_s, n_taps, stream);
                fused_final_collapse = true;
            } else {
                run_hc_write(d_sub_out_, d_shared_out_, T, tap_ptr, tap_s, n_taps, stream);
                need_attn_hc_read = true;
            }
        }

        // G) Final Combine-Less HC Collapse straight into `lm_head` (4.0 bpw EXL3 -> FP32 logits)
        if (compute_logits) {
            const int T_lm = compute_all_logits ? T : 1;
            if (!fused_final_collapse) {
                const int row_off = compute_all_logits ? 0 : (T - 1);
                const __nv_bfloat16* x_lm = d_x_hc4_ + static_cast<size_t>(row_off) * 4 * H_;
                run_hc_final_collapse(x_lm, d_h_in_, T_lm, stream);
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
                fn_launch::kMaxSpecCap, n_gdn_layers_, gdn_hk_, gdn_hv_, stream, 0));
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
            OPTC_CK(fn_launch::qsa_compact_tree_all_layers(
                d_qsa_tree_descs_, d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                n_qsa_layers_, qsa_hkv_, tail_pages_, max_idx_blocks_, raw_ring_mask_,
                qsa_rope_theta_, rms_norm_eps_, /*host_n_commit=*/0, /*host_pre_anchor=*/0, stream));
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
        const int H_d   = dflash_cfg_.H;
        const int Hkv_d = dflash_cfg_.Hkv;
        const int c_kv  = 2 * Hkv_d * dflash_cfg_.D;

        run_dflash2_linear(d_tap_buf_, dflash_fc_, d_ctx_proj_, T, stream);
        fn_launch::dflash2_rmsnorm_bf16_f32w(
            d_ctx_proj_, dflash_hidden_norm_, d_ctx_proj_, T, H_d, dflash_cfg_.rms_norm_eps, stream);

        if (T <= dflash_cfg_.block_size && dflash_cfg_.n_layers > 0 && dflash_cfg_.n_layers <= fn_launch::kDFlash2MaxLayers && dflash_ingest_tree_desc_.kv_is_nvfp4) {
            fn_launch::dflash2_nvfp4_batched_kv_slice(
                d_ctx_proj_, dflash_ingest_tree_desc_.kv_nvfp4, d_ctx_kv_, T, c_kv, H_d, stream);
            fn_launch::dflash2_ctx_kv_prep_ring_batched(
                d_ctx_kv_, dflash_ingest_tree_desc_.rings, pos_ids_dev,
                T, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps, stream);
        } else {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                run_dflash2_linear_kv_slice(d_ctx_proj_, DL.qkv, d_ctx_kv_, T, stream);
                fn_launch::dflash2_ctx_kv_prep_ring(
                    d_ctx_kv_, DL.k_norm_w, pos_ids_dev,
                    dflash_k_rings_[static_cast<size_t>(l)], dflash_v_rings_[static_cast<size_t>(l)],
                    T, Hkv_d, DL.window, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                    stream, DL.ring_cap, DL.apply_rope);
            }
        }
    }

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

        if (use_tree_dflash_) {
            const int S_head = fn_launch::dflash2_tree_effective_steps(S, dflash_tree_verify_size_, dflash_tree_max_depth_);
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
                    1.0f, stream, vocab_ids, V_, d_draft_out_tok_, d_tree_tau_, d_logits_);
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
                    stream, vocab_ids, V_, d_draft_out_tok_, d_tree_tau_);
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
        if (fn_dsa_graph_if_enabled() && n_qsa_layers_ > 0 && n_qsa_layers_ <= fn_launch::kMaxIdxIfHandles) {
            arr.count = n_qsa_layers_;
            for (int q = 0; q < arr.count; ++q) {
                OPTC_CK(cudaGraphConditionalHandleCreate(&arr.h[q], root_gr, 0u, cudaGraphCondAssignDefault));
            }
        }
        return arr;
    }

    void populate_pending_idx_ifs(const std::vector<PendingIdxIfCapture>& pending, int T, bool is_tree) {
        const int32_t* pos_ptr = (is_tree && drafter_enabled_) ? d_tree_plan_->abs_pos : d_pos_ids_;
        for (const auto& item : pending) {
            const FlashNextLayerW& L = layers_[static_cast<size_t>(item.layer_idx)];
            const QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(L.qsa_idx)];
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, item.body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            const int32_t* pref_ptr = is_tree ? d_anchor_pos_ : nullptr;
            const int idx_gx = (std::min)((max_idx_blocks_ + 7) / 8, (T >= 16) ? 64 : 256);
            fn_launch::idx_score_dev_pos(
                d_idx_q_i8x4_, d_idx_q_sc_, kv.k_blk_i8x4, kv.k_blk_sc, pos_ptr, d_idx_scores_,
                T, max_idx_blocks_, idx_gx, pref_ptr, st_if_cap_);
            if (is_tree) {
                OPTC_CK(fn_launch::indexer_topk_or_identity(
                    d_idx_scores_, pos_ptr, d_idx_sparse_blks_, T, max_idx_blocks_,
                    fn_launch::kIdxTopKBlk, pref_ptr, st_if_cap_));
            }
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_out));
        }
    }
#endif

    void ensure_decode_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_;
        cudaGraph_t&     gr   = greedy ? g_dec_greedy_      : g_dec_sample_;
        if (exec != nullptr) return;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + 1, 512));

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto idx_handles = create_idx_cond_handles(gr);
        std::vector<PendingIdxIfCapture> pending_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/false,
                       (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);
        if (drafter_enabled_) dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            /*T=*/1, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_idx_ifs(pending_ifs, /*T=*/1, /*is_tree=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#else
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_target(1, false, true, drafter_enabled_, st_main_);
        if (drafter_enabled_) dflash2_ingest_ctx_kv(1, d_pos_ids_, st_main_);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            1, V_, greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#endif
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    void ensure_while_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_while_greedy_exec_ : g_while_sample_exec_;
        cudaGraph_t&     gr   = greedy ? g_while_greedy_      : g_while_sample_;
        if (exec != nullptr) return;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + 1, 512));

        OPTC_CK(cudaGraphCreate(&gr, 0));
        cudaGraphConditionalHandle handle{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr, 1, cudaGraphCondAssignDefault));
        const auto idx_handles = create_idx_cond_handles(gr);
        std::vector<PendingIdxIfCapture> pending_ifs;

        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = handle;
        cond_params.conditional.type   = cudaGraphCondTypeWhile;
        cond_params.conditional.size   = 1;
        cudaGraphNode_t cond_node = nullptr;
        OPTC_CK(cudaGraphAddNode(&cond_node, gr, nullptr, nullptr, 0, &cond_params));

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(
            cap_stream, cond_params.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/false, cap_stream, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true, /*is_tree_verify=*/false, /*wait_mapped_ple=*/true,
                       (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);
        fn_launch::sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
            /*T=*/1, V_, greedy, cap_stream);
        fn_launch::while_epilogue(
            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_, d_ple_hist_,
            d_while_ctrl_, &d_while_io_->out_ring[0], &d_while_io_->host_cancel, handle, cap_stream);
        OPTC_CK(cudaStreamEndCapture(cap_stream, &cap_out));
        OPTC_CK(cudaStreamDestroy(cap_stream));
        populate_pending_idx_ifs(pending_ifs, /*T=*/1, /*is_tree=*/false);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    }

    void ensure_spec_graph_impl(bool greedy, bool is_while) {
        if (!drafter_enabled_) return;
        cudaGraphExec_t& exec = is_while
            ? (greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_)
            : (greedy ? g_spec_greedy_exec_       : g_spec_sample_exec_);
        cudaGraph_t& gr = is_while
            ? (greedy ? g_spec_while_greedy_      : g_spec_while_sample_)
            : (greedy ? g_spec_greedy_            : g_spec_sample_);
        if (exec != nullptr) return;

        const int B_draft  = dflash_cfg_.block_size;
        const int B_verify = use_tree_dflash_ ? dflash_tree_verify_size_ : B_draft;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + B_verify + 2, 512));
        const bool use_phase_rot = is_while && use_tree_dflash_ && fn_phase_rotate_enabled();
        fn_launch::PleServiceMappedIO* split_root_io =
            (ple_loaded_ && ple_prefetcher_running_ && fn_ple_split_root_enabled()) ? d_ple_io_ : nullptr;

        OPTC_CK(cudaGraphCreate(&gr, 0));
        cudaGraphConditionalHandle handle{};
        cudaGraphConditionalHandle if_draft_handle{};
        if (is_while) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr, 1, cudaGraphCondAssignDefault));
        }
        if (use_phase_rot) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&if_draft_handle, gr, 1, cudaGraphCondAssignDefault));
        }
        const auto idx_handles = create_idx_cond_handles(gr);
        std::vector<PendingIdxIfCapture> pending_ifs;

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        cudaGraphNode_t pre_draft_node = nullptr;
        if (use_phase_rot) {
            // Wave F1 Lever 4: Phase-Rotated Tree SPEC_WHILE — Draft round-0 tree once BEFORE WHILE!
            cudaGraph_t pre_draft_g = nullptr;
            OPTC_CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream);
            OPTC_CK(cudaStreamEndCapture(cap_stream, &pre_draft_g));
            OPTC_CK(cudaGraphAddChildGraphNode(&pre_draft_node, gr, nullptr, 0, pre_draft_g));
            OPTC_CK(cudaGraphDestroy(pre_draft_g));
        }

        cudaGraph_t body_graph = gr;
        if (is_while) {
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
            body_graph = cond_params.conditional.phGraph_out[0];
        }

        cudaGraph_t if_draft_body = nullptr;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(cap_stream, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));

        if (!use_phase_rot) {
            // 1) DFlash-2 Draft [anchor, mask x (B_draft-1)] -> d_tree_plan_ or d_draft_out_tok_
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream);
        }

        if (use_tree_dflash_) {
            // 2) Target T=B_verify Tree Verify (overlaps mapped Split-Children PLE fetch behind Layer 0!)
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true, /*wait_mapped_ple=*/true,
                           (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);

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

            // 5) Wave F2 Phase-Rotated 0-ULP Commit:
            //    Run `ingest_ctx_kv_tree` uncontested on `cap_stream` first, THEN fork persistent 64-CTA GDN commit
            //    + PLE + QSA compact on `st_shared_` (320 us, 106 SMs free!) strictly IN PARALLEL with Drafter 5L (487 us),
            //    and join `st_shared_` onto `cap_stream` BEFORE next round's Layer-0 GDN/QSA reads committed state!
            if (use_phase_rot) {
                fn_launch::dflash2_ingest_ctx_kv_tree(
                    dflash_ingest_tree_desc_, d_tap_buf_, d_tree_win_path_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_tap_compact_, d_ctx_proj_, d_ctx_kv_,
                    dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, cap_stream);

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
                           (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);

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

            // 7) 0-ULP Commit (GDN S+conv + PLE conv + QSA Rolling Tail rollback)!
            launch_spec_commit_linear(&d_spec_ctrl_->last_n_commit, -1, d_anchor_pos_, 0, cap_stream);
        }

        OPTC_CK(cudaStreamEndCapture(cap_stream, &cap_out));
        OPTC_CK(cudaStreamDestroy(cap_stream));

        if (if_draft_body != nullptr) {
            cudaGraph_t id_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, if_draft_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_if_cap_);
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &id_out));
        }
        populate_pending_idx_ifs(pending_ifs, B_verify, use_tree_dflash_);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    }

    // Wave F2: Bucketed SAM / Warm-Suffix CUDA Graphs (`T_bucket in {8, 16, 24, 32, 48, 64}`) with direct async PLE!
    static int sam_bucket_size(int b) noexcept {
        static constexpr int kSizes[kSamBuckets] = {8, 16, 24, 32, 48, 64};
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

    cudaGraphExec_t ensure_sam_graph(int bucket, bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_sam_greedy_exec_[bucket] : g_sam_sample_exec_[bucket];
        cudaGraph_t&     gr   = greedy ? g_sam_greedy_[bucket]      : g_sam_sample_[bucket];
        if (exec != nullptr) return exec;

        const int T = sam_bucket_size(bucket);
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + T, 512));
        const bool direct_ple = ple_loaded_ && ple_prefetcher_running_;

        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto idx_handles = create_idx_cond_handles(gr);
        std::vector<PendingIdxIfCapture> pending_ifs;

        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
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
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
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
            if (short_pf_graphs_.front().gr)   cudaGraphDestroy(short_pf_graphs_.front().gr);
            short_pf_graphs_.erase(short_pf_graphs_.begin());
        }
        ShortPfGraph spg{};
        spg.T           = T;
        spg.want_logits = want_logits;
        spg.greedy      = greedy;
        ensure_vmm_kv_committed_for_len_locked((std::max)(cur_pos_ + T, 512));
        const bool direct_ple = want_logits && ple_loaded_ && ple_prefetcher_running_;

        OPTC_CK(cudaGraphCreate(&spg.gr, 0));
        const auto idx_handles = create_idx_cond_handles(spg.gr);
        std::vector<PendingIdxIfCapture> pending_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, spg.gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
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
        OPTC_CK(cudaGraphInstantiate(&spg.exec, spg.gr, nullptr, nullptr, 0));
        short_pf_graphs_.push_back(spg);
        return spg.exec;
    }
#endif

    // ========================================================================
    // Section 4f: 1-Slot VRAM Mutable Checkpoint + Pinned Host LCP Snapshots
    // ========================================================================
    bool vram_append_prefix_intact_locked(const std::vector<int32_t>& prefix_toks) const noexcept {
        const size_t n = prefix_toks.size();
        if (n == 0 || vram_append_tokens_.size() < n) return false;
        return std::equal(prefix_toks.begin(), prefix_toks.end(), vram_append_tokens_.begin());
    }

    // Save ONLY mutable state into 1-slot VRAM checkpoint (`~0.10 ms` D2D, ZERO host alloc/PCIe stall!)
    void save_vram_checkpoint_locked(
        const std::vector<int32_t>& prefix_toks,
        int32_t greedy_tok,
        bool has_greedy,
        bool save_logits
    ) {
        if (!vram_ckpt_.allocated || prefix_toks.empty()) return;
        // Wait for any in-flight st_snap_ that might be reading vram_ckpt_ before overwriting it!
        sync_pending_snapshot_locked();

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

        vram_ckpt_.tokens      = prefix_toks;
        vram_ckpt_.prefix_len  = plen;
        vram_ckpt_.qsa_raw_rem = rem;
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
        OPTC_CK(cudaStreamEndCapture(st_main_, &g_vckpt_restore_));
        OPTC_CK(cudaGraphInstantiate(&g_vckpt_restore_exec_, g_vckpt_restore_, nullptr, nullptr, 0));
        return g_vckpt_restore_exec_;
    }

    // Restore ONLY mutable state from 1-slot VRAM checkpoint (`~0.20 ms` graphed D2D! Caller verified `vram_append_prefix_intact_locked`!)
    void restore_vram_checkpoint_locked(bool restore_logits) {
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
    }

    void sync_pending_snapshot_locked() {
        if (snap_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_snap_all_));
            snap_in_flight_ = false;
            if (disk_kv_cache_ && !prefix_snaps_.empty() && !prefix_snaps_.back().disk_persisted) {
                (void)write_snapshot_to_disk_locked(prefix_snaps_.back());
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
        const size_t k4v4_b  = static_cast<size_t>(used_pages) * qsa_hkv_ * 128ULL * (qsa_d_ * 4ULL);
        const size_t sc_b    = static_cast<size_t>(used_pages) * qsa_hkv_ * 128ULL * 8ULL * sizeof(float);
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
        // 2) Evict oldest snapshots into free pool until we find one or free enough budget
        while (!prefix_snaps_.empty() && prefix_snaps_bytes_ + need_b > max_ram) {
            prefix_snaps_bytes_ -= prefix_snaps_.front().host_bytes;
            FnPinnedBuf old = std::move(prefix_snaps_.front().buf);
            prefix_snaps_.pop_front();
            if (old.bytes >= need_b) {
                out = std::move(old);
                return true;
            }
            if (old.ptr) snap_free_pool_.push_back(std::move(old));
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
        bool from_vram_ckpt = false
    ) {
        const size_t max_ram = fn_snap_max_bytes();
        if (max_ram == 0 || prompt_ids.empty()) return;
        sync_pending_snapshot_locked();

        const int plen = static_cast<int>(prompt_ids.size());
        FnPrefixSnapshot snap{};
        const size_t total_b = compute_snapshot_layout(plen, &snap);
        if (total_b == 0 || total_b > max_ram) return;

        for (auto& s : prefix_snaps_) {
            if (s.tokens == prompt_ids && s.has_drafter == drafter_enabled_) {
                if (has_greedy && !s.has_greedy_next_tok) {
                    s.greedy_next_tok = first_tok;
                    s.has_greedy_next_tok = true;
                    s.disk_persisted = false;
                    if (disk_kv_cache_) (void)write_snapshot_to_disk_locked(s);
                }
                return;
            }
        }

        if (!acquire_snap_pinned_buf_locked(total_b, max_ram, snap.buf)) return;

        ensure_vmm_kv_committed_for_len_locked(plen);
        const bool snap_has_logits = !from_vram_ckpt || vram_ckpt_.has_logits;

        snap.tokens              = prompt_ids;
        snap.prefix_len          = plen;
        snap.greedy_next_tok     = first_tok;
        snap.has_greedy_next_tok = has_greedy;
        snap.has_drafter         = drafter_enabled_;
        snap.has_logits          = snap_has_logits;
        snap.disk_persisted      = false;
        snap.ple_hist            = from_vram_ckpt ? vram_ckpt_.ple_hist : ple_hist_;
        snap.used_bytes          = total_b;
        snap.host_bytes          = snap.buf.bytes;

        uint8_t* base = snap.buf.raw();
        if (!snap_has_logits) {
            std::memset(base + snap.off_logits, 0, static_cast<size_t>(V_) * sizeof(float));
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

        OPTC_CK(cudaMemcpyAsync(base + snap.off_gdn_S,    src_S,    gdn_S_b,    cudaMemcpyDeviceToHost, st_snap_));
        OPTC_CK(cudaMemcpyAsync(base + snap.off_gdn_conv, src_conv, gdn_conv_b, cudaMemcpyDeviceToHost, st_snap_));
        OPTC_CK(cudaMemcpyAsync(base + snap.off_ple_conv, src_ple,  ple_conv_b, cudaMemcpyDeviceToHost, st_snap_));
        if (snap_has_logits) {
            OPTC_CK(cudaMemcpyAsync(base + snap.off_logits, src_log, static_cast<size_t>(V_) * sizeof(float),
                                    cudaMemcpyDeviceToHost, st_snap_));
        }

        const int rem_start = plen & ~3;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            if (snap.qsa_tail_bytes > 0) {
                const __half*  src_kt = from_vram_ckpt ? vram_ckpt_.d_qsa_ktail[qs] : kv.K_tail;
                const __half*  src_vt = from_vram_ckpt ? vram_ckpt_.d_qsa_vtail[qs] : kv.V_tail;
                const int32_t* src_tp = from_vram_ckpt ? vram_ckpt_.d_qsa_tpid[qs]  : kv.tail_page_ids;
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_ktail[qs], src_kt, snap.qsa_tail_bytes, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_vtail[qs], src_vt, snap.qsa_tail_bytes, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_tpid[qs],  src_tp, snap.qsa_tpid_bytes, cudaMemcpyDeviceToHost, st_snap_));
            }
            if (snap.qsa_raw_rem > 0) {
                if (from_vram_ckpt) {
                    OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_raw[qs], vram_ckpt_.d_qsa_raw_rem[qs],
                                            snap.qsa_raw_b, cudaMemcpyDeviceToHost, st_snap_));
                } else {
                    fn_launch::qsa_k_raw_tail_xfer(
                        kv.k_raw_cache, d_qsa_raw_rem_tmp_, rem_start, snap.qsa_raw_rem, raw_ring_mask_, /*to_ring=*/false, st_snap_);
                    OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_raw[qs], d_qsa_raw_rem_tmp_,
                                            snap.qsa_raw_b, cudaMemcpyDeviceToHost, st_snap_));
                }
            }
        }
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int saved = snap.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                const bool use_ckpt_swa = from_vram_ckpt && !DL.is_full_attn && (vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)] != nullptr);
                const __nv_bfloat16* src_k = use_ckpt_swa ? vram_ckpt_.d_dflash_swa_k[static_cast<size_t>(l)] : dflash_k_rings_[static_cast<size_t>(l)];
                const __nv_bfloat16* src_v = use_ckpt_swa ? vram_ckpt_.d_dflash_swa_v[static_cast<size_t>(l)] : dflash_v_rings_[static_cast<size_t>(l)];
                const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t spitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                OPTC_CK(cudaMemcpy2DAsync(base + snap.off_dflash_k[static_cast<size_t>(l)], width, src_k, spitch,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpy2DAsync(base + snap.off_dflash_v[static_cast<size_t>(l)], width, src_v, spitch,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
            }
        }

        // Only stall `st_main_` on Phase 1 when reading LIVE mutable state (when `from_vram_ckpt`, `st_main_` is 100% free!)
        if (!from_vram_ckpt) {
            OPTC_CK(cudaEventRecord(ev_snap_p1_, st_snap_));
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_p1_, 0));
        }

        // Phase 2 (append-only K4V4 pages + Indexer pooled blocks) runs 100% asynchronously alongside decode!
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            if (snap.qsa_k4v4_bytes > 0) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k4v4[qs], kv.KV_pages_k4v4, snap.qsa_k4v4_bytes, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_sc[qs],   kv.KV_pages_sc,   snap.qsa_sc_bytes,   cudaMemcpyDeviceToHost, st_snap_));
            }
            if (snap.qsa_blk_i8_b > 0) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_blki8[qs], kv.k_blk_i8x4, snap.qsa_blk_i8_b, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_blksc[qs], kv.k_blk_sc,   snap.qsa_blk_sc_b, cudaMemcpyDeviceToHost, st_snap_));
            }
        }
        OPTC_CK(cudaEventRecord(ev_snap_all_, st_snap_));
        snap_in_flight_ = true;

        prefix_snaps_bytes_ += snap.host_bytes;
        prefix_snaps_.push_back(std::move(snap));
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
            const size_t max_ram = fn_snap_max_bytes();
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

    bool write_snapshot_to_disk_locked(FnPrefixSnapshot& snap) {
        if (!disk_kv_cache_) return false;
        std::vector<uint8_t> payload;
        if (!serialize_snapshot_payload_locked(snap, payload)) return false;
        const std::string prefix_hash = DiskKvCache::hash_tokens_hex(snap.tokens);
        const uint32_t flags = (snap.has_greedy_next_tok ? 1u : 0u) |
                               (snap.has_drafter ? 2u : 0u) |
                               (snap.has_logits ? 4u : 0u);
        const DiskKvStatus st = disk_kv_cache_->put(
            disk_kv_model_fp_, prefix_hash, disk_kv_mode_,
            static_cast<uint64_t>(snap.prefix_len),
            payload.data(), payload.size(), flags);
        if (st == DiskKvStatus::kOk) {
            snap.disk_persisted = true;
            ++disk_kv_writes_;
            return true;
        }
        return false;
    }

    const FnPrefixSnapshot* try_load_best_prefix_from_disk_locked(
        const std::vector<int32_t>& prompt_ids,
        int min_exclusive_len,
        bool greedy,
        int32_t use_pen,
        FnPrefixSnapshot& temp_snap_out
    ) {
        if (!disk_kv_cache_ || prompt_ids.empty()) return nullptr;
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (min_exclusive_len >= prompt_n) return nullptr;

        auto accept_and_commit = [&](const std::vector<uint8_t>& payload, int expect_len) -> const FnPrefixSnapshot* {
            const size_t max_ram = fn_snap_max_bytes();
            const size_t need_b  = compute_snapshot_layout(expect_len, nullptr);
            const bool into_ram  = (max_ram > 0 && need_b > 0 && need_b <= max_ram);
            FnPrefixSnapshot snap{};
            if (!deserialize_snapshot_payload_locked(payload, snap, /*use_ram_pool=*/into_ram)) {
                return nullptr;
            }
            if (snap.prefix_len != expect_len || snap.prefix_len <= min_exclusive_len || snap.prefix_len > prompt_n) {
                if (into_ram && snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                return nullptr;
            }
            if (!std::equal(snap.tokens.begin(), snap.tokens.end(), prompt_ids.begin())) {
                if (into_ram && snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                return nullptr;
            }
            if (snap.prefix_len == prompt_n && !snap.has_logits && !(greedy && use_pen == 0 && snap.has_greedy_next_tok)) {
                if (into_ram && snap.buf.ptr) snap_free_pool_.push_back(std::move(snap.buf));
                return nullptr;
            }
            ++disk_kv_hits_;
            if (into_ram) {
                prefix_snaps_bytes_ += snap.host_bytes;
                prefix_snaps_.push_back(std::move(snap));
                return &prefix_snaps_.back();
            }
            temp_snap_out = std::move(snap);
            return &temp_snap_out;
        };

        auto try_len = [&](int cand_len) -> const FnPrefixSnapshot* {
            if (cand_len <= min_exclusive_len || cand_len > prompt_n) return nullptr;
            const std::string h = DiskKvCache::hash_tokens_hex(prompt_ids.data(), static_cast<size_t>(cand_len));
            std::vector<uint8_t> payload;
            uint64_t tok_cnt = 0;
            const DiskKvStatus st = disk_kv_cache_->get(disk_kv_model_fp_, h, disk_kv_mode_, payload, &tok_cnt);
            if (st != DiskKvStatus::kOk || tok_cnt != static_cast<uint64_t>(cand_len)) return nullptr;
            return accept_and_commit(payload, cand_len);
        };

        // 1) O(1) exact prompt hit on NVMe
        if (const FnPrefixSnapshot* exact = try_len(prompt_n)) return exact;

        // 2) O(1) `<think>` multi-turn split-point hit on NVMe
        if (prompt_n >= 256 && think_start_tok_ >= 0) {
            const int scan_lo = (std::max)(1, prompt_n - 8);
            for (int i = prompt_n - 1; i >= scan_lo; --i) {
                if (prompt_ids[static_cast<size_t>(i)] == think_start_tok_) {
                    if (const FnPrefixSnapshot* sp_hit = try_len(i)) return sp_hit;
                    break;
                }
            }
        }

        // 3) Header-only scan for longest matching prefix on NVMe (only reads winning payload!)
        const auto entries = disk_kv_cache_->list_entries(disk_kv_model_fp_);
        int best_len = min_exclusive_len;
        std::string best_hash;
        for (const auto& meta : entries) {
            if (meta.kv_mode != disk_kv_mode_) continue;
            if (meta.token_count == 0 || meta.token_count > static_cast<uint64_t>(prompt_n)) continue;
            const int clen = static_cast<int>(meta.token_count);
            if (clen <= best_len) continue;
            const std::string ch = DiskKvCache::hash_tokens_hex(prompt_ids.data(), static_cast<size_t>(clen));
            if (ch == meta.prefix_hash_hex) {
                best_len  = clen;
                best_hash = ch;
            }
        }
        if (best_len > min_exclusive_len && !best_hash.empty()) {
            std::vector<uint8_t> payload;
            uint64_t tok_cnt = 0;
            const DiskKvStatus st = disk_kv_cache_->get(disk_kv_model_fp_, best_hash, disk_kv_mode_, payload, &tok_cnt);
            if (st == DiskKvStatus::kOk && tok_cnt == static_cast<uint64_t>(best_len)) {
                return accept_and_commit(payload, best_len);
            }
        }
        return nullptr;
    }

    const FnPrefixSnapshot* find_best_prefix_snapshot_locked(
        const std::vector<int32_t>& prompt_ids,
        bool greedy,
        int32_t use_pen
    ) const {
        const int prompt_n = static_cast<int>(prompt_ids.size());
        const FnPrefixSnapshot* best = nullptr;
        for (const auto& s : prefix_snaps_) {
            if (s.has_drafter != drafter_enabled_ || s.prefix_len <= 0 || s.prefix_len > prompt_n) continue;
            if (s.prefix_len == prompt_n && !s.has_logits && !(greedy && use_pen == 0 && s.has_greedy_next_tok)) continue;
            if (best && s.prefix_len <= best->prefix_len) continue;
            if (std::equal(s.tokens.begin(), s.tokens.end(), prompt_ids.begin())) best = &s;
        }
        return best;
    }

    void restore_prefix_snapshot_locked(const FnPrefixSnapshot& snap, bool restore_logits) {
        // CRITICAL (Lever #4): Commit VMM QSA KV pages/scales/blocks BEFORE H2D restore!
        ensure_vmm_kv_committed_for_len_locked(snap.prefix_len);
        const bool skip_append_only = vram_append_prefix_intact_locked(snap.tokens);
        const uint8_t* base = snap.buf.raw();
        const size_t gdn_S_b    = static_cast<size_t>(n_gdn_layers_) * gdn_hv_ * gdn_d_ * gdn_d_ * sizeof(float);
        const size_t gdn_conv_b = static_cast<size_t>(n_gdn_layers_) * 3 * gdn_c_qkv_ * sizeof(__nv_bfloat16);
        const size_t ple_conv_b = static_cast<size_t>(4 * H_) * 9 * sizeof(__half);
        OPTC_CK(cudaMemcpyAsync(d_gdn_S_all_,      base + snap.off_gdn_S,    gdn_S_b,    cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_gdn_conv_all_,   base + snap.off_gdn_conv, gdn_conv_b, cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_ple_conv_state_, base + snap.off_ple_conv, ple_conv_b, cudaMemcpyHostToDevice, st_main_));
        if (restore_logits) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, base + snap.off_logits, static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
        }
        const int rem_start = snap.prefix_len & ~3;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const auto& kv = qsa_kv_[static_cast<size_t>(q)];
            const size_t qs = static_cast<size_t>(q);
            if (!skip_append_only && snap.qsa_k4v4_bytes > 0) {
                OPTC_CK(cudaMemcpyAsync(kv.KV_pages_k4v4, base + snap.off_qsa_k4v4[qs], snap.qsa_k4v4_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.KV_pages_sc,   base + snap.off_qsa_sc[qs],   snap.qsa_sc_bytes,   cudaMemcpyHostToDevice, st_main_));
            }
            if (snap.qsa_tail_bytes > 0) {
                OPTC_CK(cudaMemcpyAsync(kv.K_tail,        base + snap.off_qsa_ktail[qs], snap.qsa_tail_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.V_tail,        base + snap.off_qsa_vtail[qs], snap.qsa_tail_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.tail_page_ids, base + snap.off_qsa_tpid[qs],  snap.qsa_tpid_bytes, cudaMemcpyHostToDevice, st_main_));
            }
            if (!skip_append_only && snap.qsa_blk_i8_b > 0) {
                OPTC_CK(cudaMemcpyAsync(kv.k_blk_i8x4, base + snap.off_qsa_blki8[qs], snap.qsa_blk_i8_b, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(kv.k_blk_sc,   base + snap.off_qsa_blksc[qs], snap.qsa_blk_sc_b, cudaMemcpyHostToDevice, st_main_));
            }
            if (snap.qsa_raw_rem > 0) {
                OPTC_CK(cudaMemcpyAsync(d_qsa_raw_rem_tmp_, base + snap.off_qsa_raw[qs], snap.qsa_raw_b, cudaMemcpyHostToDevice, st_main_));
                fn_launch::qsa_k_raw_tail_xfer(
                    kv.k_raw_cache, d_qsa_raw_rem_tmp_, rem_start, snap.qsa_raw_rem, raw_ring_mask_, /*to_ring=*/true, st_main_);
            }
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
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpy2DAsync(dflash_v_rings_[static_cast<size_t>(l)], dpitch, base + snap.off_dflash_v[static_cast<size_t>(l)], width,
                                          width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, st_main_));
            }
        }
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        cur_pos_  = snap.prefix_len;
        ple_hist_ = snap.ple_hist;
        vram_append_tokens_ = snap.tokens;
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

        int32_t last_tok = 0;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave F2: Bucketed CUDA Graph replay for small-T suffixes (`1 < total <= 64`, Warm 16K + `<think>` tail!)
        // Reuses pre-warmed `ensure_sam_graph(bucket in {8,16,32,64})` (`is_spec_verify=true`: GDN/PLE read-only!)
        // followed by exact-`total` `launch_spec_commit_linear` + exact-`total` DFlash-2 ingest -> ZERO state corruption,
        // ZERO eager WDDM gaps (`-5.29 ms` on Warm 16K!), and ZERO first-hit `cudaGraphInstantiate` stall!
        if (total > 1 && total <= fn_launch::kMaxSpecCap && compute_final_logits &&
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

                    const bool direct_ple = submit_async_ple_direct_locked(toks, T_b, ple_hist_, st_main_);
                    if (!direct_ple) {
                        prefetch_ple_host_tokens(toks, T_b, ple_hist_, st_main_);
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
        const bool use_short_pf_gr = (total > 0 && total <= 32 && fn_short_pf_graphs_enabled()) &&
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

            cudaGraphExec_t exec = ensure_short_pf_graph(total, compute_final_logits, greedy);
            OPTC_CK(cudaGraphLaunch(exec, st_main_));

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
                fn_launch::sample_logits(
                    d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (len - 1),
                    d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr, 1, V_, greedy, st_main_);
                OPTC_CK(cudaMemcpyAsync(&last_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
        }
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
            if (vram_ckpt_.allocated) {
                // Wave F1 Lever 6: Save ONLY 0.1 ms D2D VRAM checkpoint now; defer host D2H until AFTER t_pf1!
                save_vram_checkpoint_locked(pref_cut, /*greedy_tok=*/0, /*has_greedy=*/false, /*save_logits=*/false);
                deferred_snap_tokens_ = std::move(pref_cut);
                has_deferred_snap_    = true;
            } else {
                start_async_prefix_snapshot_locked(pref_cut, /*first_tok=*/0, /*has_greedy=*/false, /*from_vram_ckpt=*/false);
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

    int32_t decode_step_t1_graphed_locked(
        int32_t in_tok,
        const fn_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        ensure_vmm_kv_committed_for_len_locked(cur_pos_ + 1);
        ensure_decode_graph(greedy);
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
        OPTC_CK(cudaGraphLaunch(greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_, st_main_));
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        fn_wddm_safe_wait(ev_done_);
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
        int& out_accepted
    ) {
        const int T = K + 1;
        int32_t toks[fn_launch::kMaxSpecCap];
        int32_t poss[fn_launch::kMaxSpecCap];
        toks[0] = anchor;
        for (int i = 0; i < K; ++i) toks[1 + i] = draft_cands[i];
        for (int i = 0; i < T; ++i) poss[i] = cur_pos_ + i;

        const int32_t zpen = 0;
        OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_use_pen_, &zpen, sizeof(zpen), cudaMemcpyHostToDevice, st_main_));

        bool ran_graphed = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int bucket = fn_sam_graphs_enabled() ? choose_sam_bucket(T) : -1;
        if (bucket >= 0) {
            const int T_b = sam_bucket_size(bucket);
            if (cur_pos_ + T_b <= max_ctx_) {
                ensure_vmm_kv_committed_for_len_locked(cur_pos_ + T_b);
                for (int i = T; i < T_b; ++i) {
                    toks[i] = toks[T - 1];
                    poss[i] = cur_pos_ + i;
                }
                const bool direct_ple = submit_async_ple_direct_locked(toks, T_b, ple_hist_, st_main_);
                if (!direct_ple) {
                    prefetch_ple_host_tokens(toks, T_b, ple_hist_, st_main_);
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
        for (int i = 0; i < K; ++i) {
            const int32_t pt = h_mapped_io_->out_tok[i];
            out_emitted[i] = pt;
            if (is_eos_token(pt)) {
                out_accepted = accepted;
                const int n_commit = accepted + 1;
                if (drafter_enabled_) dflash2_ingest_ctx_kv(n_commit, d_pos_ids_, st_main_);
                launch_spec_commit_linear(nullptr, n_commit, nullptr, cur_pos_ + n_commit, st_main_);
                if (static_cast<int>(vram_append_tokens_.size()) == cur_pos_) {
                    vram_append_tokens_.insert(vram_append_tokens_.end(), toks, toks + n_commit);
                } else {
                    vram_append_tokens_.clear();
                }
                for (int c = 0; c < n_commit; ++c) advance_ple_hist(ple_hist_, toks[c]);
                cur_pos_ += n_commit;
                return n_commit;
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

        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(n_commit, d_pos_ids_, st_main_);
        }
        launch_spec_commit_linear(nullptr, n_commit, nullptr, cur_pos_ + n_commit, st_main_);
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

        GenerateRequest req = raw_req;
        if (!req.has_temperature)        req.temperature        = cfg_.default_temperature;
        if (!req.has_top_p)              req.top_p              = cfg_.default_top_p;
        if (!req.has_top_k)              req.top_k              = cfg_.default_top_k;
        if (!req.has_presence_penalty)   req.presence_penalty   = cfg_.default_presence_penalty;
        if (!req.has_frequency_penalty)  req.frequency_penalty  = cfg_.default_frequency_penalty;
        if (!req.has_repetition_penalty) req.repetition_penalty = cfg_.default_repetition_penalty;

        GenerateStats st{};
        const std::string prompt = cfg_.reasoning_effort.empty()
            ? chat_tmpl_->format_prompt(req.messages, req.enable_thinking, req.tools_json)
            : chat_tmpl_->format_prompt_with_effort(req.messages, req.enable_thinking, req.tools_json, cfg_.reasoning_effort);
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

        const bool greedy = (req.temperature <= 0.0f);
        const float eff_pres = (!greedy) ? req.presence_penalty : 0.0f;
        const float eff_freq = (!greedy) ? req.frequency_penalty : 0.0f;
        const int32_t use_pen = (eff_pres != 0.0f || eff_freq != 0.0f) ? 1 : 0;

        fn_launch::SampleParamsDevice sp{};
        sp.top_k             = greedy ? 1 : (std::max)(1, (std::min)(req.top_k, fn_launch::kMaxTopK));
        sp.temperature       = req.temperature;
        sp.top_p             = req.top_p;
        sp.min_p             = greedy ? 0.0f : 0.0f;
        sp.seed              = (req.seed != 0) ? req.seed : 0x517CC1B727220A95ULL;
        sp.presence_penalty  = eff_pres;
        sp.frequency_penalty = eff_freq;

        // 1) Live-VRAM + 1-Slot VRAM Mutable Checkpoint + Pinned Host Snapshot LCP Warm Prefix Reuse
        sync_pending_snapshot_locked();
        has_deferred_snap_ = false;
        auto t_pf0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        bool need_sync = false;
        bool should_snap = false;

        const int live_len = (live_valid_ && static_cast<int>(live_tokens_.size()) == cur_pos_)
            ? static_cast<int>(live_tokens_.size()) : 0;
        const bool live_is_pref = (live_len > 0 && live_len <= prompt_n &&
                                   std::equal(live_tokens_.begin(), live_tokens_.end(), prompt_ids.begin()));
        const bool live_exact_ok = live_is_pref && (live_len == prompt_n) &&
                                   ((greedy && use_pen == 0 && live_has_next_tok_) || live_has_logits_);
        const int eff_live_len = (live_is_pref && (live_len < prompt_n || live_exact_ok)) ? live_len : 0;

        // Check 1-Slot VRAM Mutable Checkpoint (`< 0.15 ms` D2D restore when live VRAM append-only pages are intact!)
        const bool vckpt_is_pref = vram_ckpt_.valid && vram_ckpt_.prefix_len > 0 && vram_ckpt_.prefix_len <= prompt_n &&
                                   std::equal(vram_ckpt_.tokens.begin(), vram_ckpt_.tokens.end(), prompt_ids.begin()) &&
                                   vram_append_prefix_intact_locked(vram_ckpt_.tokens);
        const bool vckpt_exact_ok = vckpt_is_pref && (vram_ckpt_.prefix_len == prompt_n) &&
                                    ((greedy && use_pen == 0 && vram_ckpt_.has_greedy) || vram_ckpt_.has_logits);
        const int eff_vckpt_len = (vckpt_is_pref && (vram_ckpt_.prefix_len < prompt_n || vckpt_exact_ok))
            ? vram_ckpt_.prefix_len : 0;

        const FnPrefixSnapshot* best_snap = find_best_prefix_snapshot_locked(prompt_ids, greedy, use_pen);
        int best_snap_len = best_snap ? best_snap->prefix_len : 0;

        // Wave 2B Lever #5: On RAM/VRAM prefix miss (or partial prefix), probe persistent NVMe Disk KV cache!
        FnPrefixSnapshot disk_temp_snap{};
        if (disk_kv_cache_) {
            const int best_in_mem = (std::max)({eff_live_len, eff_vckpt_len, best_snap_len});
            if (best_in_mem < prompt_n) {
                if (const FnPrefixSnapshot* disk_snap = try_load_best_prefix_from_disk_locked(
                        prompt_ids, best_in_mem, greedy, use_pen, disk_temp_snap)) {
                    best_snap     = disk_snap;
                    best_snap_len = disk_snap->prefix_len;
                }
            }
        }

        if (eff_live_len > 0 && eff_live_len >= eff_vckpt_len && eff_live_len >= best_snap_len) {
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
            st.cache_n = eff_live_len;
            if (eff_live_len == prompt_n) {
                if (greedy && use_pen == 0 && live_has_next_tok_) {
                    next_tok = live_next_tok_;
                    need_sync = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    if (greedy && use_pen == 0) { live_next_tok_ = next_tok; live_has_next_tok_ = true; }
                }
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, eff_live_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (greedy && use_pen == 0);
                should_snap = !did_snap;
            }
        } else if (eff_vckpt_len > 0 && eff_vckpt_len >= best_snap_len) {
            const bool exact_vckpt  = (eff_vckpt_len == prompt_n);
            const bool reuse_greedy = exact_vckpt && greedy && use_pen == 0 && vram_ckpt_.has_greedy;
            restore_vram_checkpoint_locked(exact_vckpt && !reuse_greedy);
            st.cache_n = eff_vckpt_len;
            if (exact_vckpt) {
                live_tokens_ = prompt_ids; live_valid_ = true;
                if (reuse_greedy) {
                    next_tok = vram_ckpt_.greedy_tok;
                    live_next_tok_ = next_tok; live_has_next_tok_ = true; live_has_logits_ = false;
                    need_sync = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_ = true; live_next_tok_ = next_tok; live_has_next_tok_ = (greedy && use_pen == 0);
                }
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, eff_vckpt_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (greedy && use_pen == 0);
                should_snap = !did_snap;
            }
        } else if (best_snap != nullptr) {
            const bool exact_snap = (best_snap_len == prompt_n);
            const bool reuse_greedy = exact_snap && greedy && use_pen == 0 && best_snap->has_greedy_next_tok;
            restore_prefix_snapshot_locked(*best_snap, exact_snap && !reuse_greedy);
            if (best_snap == &disk_temp_snap) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            st.cache_n = best_snap_len;
            if (exact_snap) {
                live_tokens_ = prompt_ids; live_valid_ = true;
                if (reuse_greedy) {
                    next_tok = best_snap->greedy_next_tok;
                    live_next_tok_ = next_tok; live_has_next_tok_ = true; live_has_logits_ = false;
                    need_sync = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_ = true; live_next_tok_ = next_tok; live_has_next_tok_ = (greedy && use_pen == 0);
                }
            } else {
                bool did_snap = false;
                next_tok = prefill_with_multiturn_snap_locked(prompt_ids, best_snap_len, sp, greedy, use_pen, did_snap);
                live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
                live_next_tok_ = next_tok; live_has_next_tok_ = (greedy && use_pen == 0);
                should_snap = !did_snap;
            }
        } else {
            reset_live_state_locked();
            live_tokens_.clear(); live_valid_ = false; live_has_logits_ = false; live_has_next_tok_ = false;
            bool did_snap = false;
            next_tok = prefill_with_multiturn_snap_locked(prompt_ids, 0, sp, greedy, use_pen, did_snap);
            st.cache_n = 0;
            live_tokens_ = prompt_ids; live_valid_ = true; live_has_logits_ = true;
            live_next_tok_ = next_tok; live_has_next_tok_ = (greedy && use_pen == 0);
            should_snap = !did_snap;
        }
        if (need_sync) OPTC_CK(cudaStreamSynchronize(st_main_));

        auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        hooks_.emit_prefill(st.prompt_tokens, st.cache_n);

        // Wave F1 Lever 6: Launch deferred host snapshot AFTER t_pf1 (zero TTFT stall, 100% overlapped with decode!)
        if (has_deferred_snap_) {
            start_async_prefix_snapshot_locked(deferred_snap_tokens_, /*first_tok=*/0, /*has_greedy=*/false, /*from_vram_ckpt=*/true);
            has_deferred_snap_ = false;
        } else if (should_snap) {
            if (vram_ckpt_.allocated) {
                save_vram_checkpoint_locked(prompt_ids, next_tok, greedy && use_pen == 0, /*save_logits=*/true);
                start_async_prefix_snapshot_locked(prompt_ids, next_tok, greedy && use_pen == 0, /*from_vram_ckpt=*/true);
            } else {
                start_async_prefix_snapshot_locked(prompt_ids, next_tok, greedy && use_pen == 0, /*from_vram_ckpt=*/false);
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
        bool client_ok = true, hit_eos = false, hit_user_stop = false;

        auto emit_token = [&](int32_t tid) -> bool {
            if (is_eos_token(tid)) { hit_eos = true; return false; }
            st.completion_tokens += 1;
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
            for (int32_t wtid : wrap_safe_ids) inject_seq.push_back(wtid);
            if (!cb(think_wrap_str_)) client_ok = false;
            const int counted_wrap = (std::min)(static_cast<int>(wrap_safe_ids.size()), (std::max)(1, wrap_cost));
            st.completion_tokens += counted_wrap;
            if (counted_wrap > 0) hooks_.emit_tokens(counted_wrap);
            const int32_t tok_after = prefill_sequence_locked(inject_seq, sp, greedy, use_pen);
            if (live_valid_) live_tokens_.insert(live_tokens_.end(), inject_seq.begin(), inject_seq.end());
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

        const bool can_use_dflash   = drafter_enabled_ && (use_pen == 0);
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

        while (client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen && cur_pos_ + 2 < max_ctx_) {
            if (in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                st.completion_tokens >= think_budget && st.completion_tokens + wrap_cost + 1 < max_gen) {
                next_tok = inject_think_wrap(next_tok);
                if (!client_ok) break;
                if (st.completion_tokens < max_gen && !emit_token(next_tok)) break;
                continue;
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
            const bool dflash_step_ready = can_use_dflash && fn_spec_while_enabled() &&
                                           chunk_cap >= 2 && cur_pos_ + B_spec + 2 <= max_ctx_;

            if (bayesian_active) {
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
            } else {
                // Exact Wave F2 static policy (`OPTC_SPEC_BAYESIAN=0`)
                if (sam_enabled_ && greedy && use_pen == 0 && chunk_cap >= 2) {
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
                int accepted = 0;
                const int32_t anchor = next_tok;
                const auto t_sam0 = std::chrono::steady_clock::now();
                const int n_commit = sam_verify_burst_locked(anchor, sam_cands, sam_k_run, sp, greedy, emitted, accepted);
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
                    if (!emit_token(next_tok) || st.completion_tokens >= max_gen) break;
                }
                continue;
            }

            // Path A: DFlash-2 SPEC_WHILE multi-round CUDA Graph (Linear OR Tree-DFlash2!)
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (dflash_step_ready && (!bayesian_active || chosen_action == SpecActionKind::DRAFTER)) {
                ensure_spec_graph_impl(greedy, /*is_while=*/true);

                // Wave 2B Lever #3: Unlock multi-round SPEC_WHILE even when SAM is enabled (mid-chunk
                // Bayesian/SAM hijack signals `host_cancel = 1` cleanly without violating TVD=0!).
                // Once a request has entered an active SAM_BURST code-edit session (`obs_steps > 0`),
                // tighten to 1-round chunks so edit boundaries re-enter `SAM K=63` with zero overshoot.
                // Reverts to `sam_enabled_ ? 1 : ...` when `OPTC_SPEC_BAYESIAN=0`.
                const bool sam_burst_warm =
                    (sam_enabled_ && bayesian_spec_.source_obs_steps(SpecSource::SAM_BURST) > 0);
                const int max_rounds = (std::min)(
                    ((bayesian_active && !sam_burst_warm) || !sam_enabled_) ? fn_spec_while_chunk_rounds() : 1,
                    fn_launch::kSpecWhileMaxRnd);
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
                h_spec_while_io_->rounds_executed = 0;
                h_spec_while_io_->next_anchor_tok = next_tok;
                h_spec_while_io_->next_anchor_pos = cur_pos_;
                for (int r = 0; r < max_rounds; ++r) h_spec_while_io_->rounds[r].n_commit_ready = 0;

                h_ple_io_->req_seq      = ple_seq_counter_;
                h_ple_io_->root_req_seq = last_serviced_root_seq_;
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
                OPTC_CK(cudaGraphLaunch(greedy ? g_spec_while_greedy_exec_ : g_spec_while_sample_exec_, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));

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
                            h_spec_while_io_->host_cancel = 1;
                        }
                        r_idx += 1;
                        continue;
                    }
                    if (cudaEventQuery(ev_done_) == cudaSuccess) {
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
                continue;
            }

            // Path B: Plain T=1 WHILE CUDA Graph (when drafter OFF!)
            if (!drafter_enabled_ && fn_while_decode_enabled() && chunk_cap >= 2) {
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
                for (int s = 0; s < steps; ++s) h_while_io_->out_ring[s] = -1;

                h_ple_io_->req_seq     = ple_seq_counter_;
                last_serviced_ple_seq_ = ple_seq_counter_;
                last_root_valid_       = false;

                const int32_t init_tok = next_tok;
                const int     start_pos = cur_pos_;
                fn_launch::while_init(
                    d_while_ctrl_, d_sp_, d_tok_in_, d_pos_ids_, d_token_counts_, d_ple_hist_,
                    sp, ctrl, init_tok, start_pos, ple_hist_.prev1, ple_hist_.prev2, ple_seq_counter_, st_main_);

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
                            h_while_io_->host_cancel = 1;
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
                continue;
            }
#endif

            // Path C: Single-step T=1 CUDA Graph fallback (also used when Bayesian selects PLAIN!)
            const int32_t fed = next_tok;
            const auto t_c0 = std::chrono::steady_clock::now();
            next_tok = decode_step_t1_graphed_locked(fed, sp, greedy, use_pen);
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
            if (!emit_token(next_tok)) {
                if (hit_eos && in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                    st.completion_tokens + wrap_cost + 1 < max_gen) {
                    hit_eos = false;
                    next_tok = inject_think_wrap(-1);
                    if (client_ok && st.completion_tokens < max_gen) (void)emit_token(next_tok);
                }
            }
        }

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
        if (drafter_enabled_) {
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
    std::vector<VmmLazyKvArena> vmm_qsa_k4v4_;
    std::vector<VmmLazyKvArena> vmm_qsa_sc_;
    std::vector<VmmLazyKvArena> vmm_qsa_blk_i8_;
    std::vector<VmmLazyKvArena> vmm_qsa_blk_sc_;

    // Wave 2B Lever #5: Persistent NVMe Disk KV Cache (`--kv-cache-dir` / `OPTC_KV_CACHE_DIR`)
    std::unique_ptr<DiskKvCache> disk_kv_cache_;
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
    cudaEvent_t  ev_done_        = nullptr;
    cudaEvent_t  ev_ple_ready_   = nullptr;
    cudaEvent_t  ev_mlp_fork_    = nullptr;
    cudaEvent_t  ev_shared_done_ = nullptr;
    cudaEvent_t  ev_commit_fork_ = nullptr;
    cudaEvent_t  ev_commit_join_ = nullptr;
    cudaEvent_t  ev_snap_start_  = nullptr;
    cudaEvent_t  ev_snap_p1_     = nullptr;
    cudaEvent_t  ev_snap_all_    = nullptr;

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

    // CUDA Graphs
    cudaGraph_t     g_dec_greedy_             = nullptr;
    cudaGraphExec_t g_dec_greedy_exec_        = nullptr;
    cudaGraph_t     g_dec_sample_             = nullptr;
    cudaGraphExec_t g_dec_sample_exec_        = nullptr;
    cudaGraph_t     g_while_greedy_           = nullptr;
    cudaGraphExec_t g_while_greedy_exec_      = nullptr;
    cudaGraph_t     g_while_sample_           = nullptr;
    cudaGraphExec_t g_while_sample_exec_      = nullptr;
    cudaGraph_t     g_spec_greedy_            = nullptr;
    cudaGraphExec_t g_spec_greedy_exec_       = nullptr;
    cudaGraph_t     g_spec_sample_            = nullptr;
    cudaGraphExec_t g_spec_sample_exec_       = nullptr;
    cudaGraph_t     g_spec_while_greedy_      = nullptr;
    cudaGraphExec_t g_spec_while_greedy_exec_ = nullptr;
    cudaGraph_t     g_spec_while_sample_      = nullptr;
    cudaGraphExec_t g_spec_while_sample_exec_ = nullptr;

    static constexpr int kSamBuckets = 6;
    cudaGraph_t     g_sam_greedy_[kSamBuckets]{};
    cudaGraphExec_t g_sam_greedy_exec_[kSamBuckets]{};
    cudaGraph_t     g_sam_sample_[kSamBuckets]{};
    cudaGraphExec_t g_sam_sample_exec_[kSamBuckets]{};

    struct ShortPfGraph {
        int             T           = 0;
        bool            want_logits = false;
        bool            greedy      = true;
        cudaGraph_t     gr          = nullptr;
        cudaGraphExec_t exec        = nullptr;
    };
    std::vector<ShortPfGraph> short_pf_graphs_;
    uint32_t                  short_pf_seen_counts_[33]{};
    cudaGraph_t               g_vckpt_restore_      = nullptr;
    cudaGraphExec_t           g_vckpt_restore_exec_ = nullptr;

    // Live KV, 1-Slot VRAM Checkpoint & Prefix Snapshot state
    int                          cur_pos_            = 0;
    std::vector<int32_t>         live_tokens_;
    std::vector<int32_t>         vram_append_tokens_;
    bool                         live_valid_         = false;
    bool                         live_has_logits_    = false;
    bool                         live_has_next_tok_  = false;
    int32_t                      live_next_tok_      = 0;
    FnVramCheckpoint             vram_ckpt_;
    std::deque<FnPrefixSnapshot> prefix_snaps_;
    std::vector<FnPinnedBuf>     snap_free_pool_;
    size_t                       prefix_snaps_bytes_ = 0;
    bool                         snap_in_flight_     = false;
    std::vector<int32_t>         deferred_snap_tokens_;
    bool                         has_deferred_snap_  = false;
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
